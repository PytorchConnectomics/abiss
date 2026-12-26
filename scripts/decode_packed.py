#!/usr/bin/env python3
"""Run a global max-score watershed on float16 CXYZ source affinities."""

import argparse
import ctypes as ct
import itertools
import math
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np


def gzip_decoder(dataset):
    """Use direct reads only when DEFLATE is the entire HDF5 filter pipeline."""
    if (
        dataset.compression != "gzip"
        or dataset.id.get_create_plist().get_nfilters() != 1
        or not hasattr(dataset.id, "read_direct_chunk")
    ):
        return None
    try:
        lib = ct.CDLL("libdeflate.so.0")
    except OSError:
        return None
    lib.libdeflate_alloc_decompressor.restype = ct.c_void_p
    lib.libdeflate_free_decompressor.argtypes = (ct.c_void_p,)
    lib.libdeflate_free_decompressor.restype = None
    inflate = lib.libdeflate_zlib_decompress
    inflate.argtypes = (
        ct.c_void_p,
        ct.c_char_p,
        ct.c_size_t,
        ct.c_void_p,
        ct.c_size_t,
        ct.c_void_p,
    )
    shape, dtype = dataset.chunks, dataset.dtype

    def decode(data, source, dest):
        block = np.empty(shape, dtype=dtype)
        handle = lib.libdeflate_alloc_decompressor()
        if not handle:
            raise MemoryError("cannot allocate DEFLATE decoder")
        try:
            if inflate(handle, data, len(data), block.ctypes.data, block.nbytes, None):
                raise ValueError("invalid DEFLATE chunk")
            dest[...] = block[source]
        finally:
            lib.libdeflate_free_decompressor(handle)

    return decode


def read_slab(dataset, origin, slab, decode, pool, threads):
    # Transposed destination views let workers write disjoint chunks directly
    # into the ZCYX output buffer. Only the caller touches the HDF5 handle.
    dest = slab.transpose(1, 3, 2, 0)
    start = (0, *origin)
    stop = tuple(a + b for a, b in zip(start, dest.shape))
    if decode is None:
        for c in range(3):
            dest[c] = dataset[(c,) + tuple(map(slice, origin, stop[1:]))]
        return

    chunks = dataset.chunks
    axes = [range(a - a % n, b, n) for a, b, n in zip(start, stop, chunks)]
    pending = deque()
    for pos in itertools.product(*axes):
        lo = tuple(map(max, pos, start))
        hi = tuple(min(p + n, b) for p, n, b in zip(pos, chunks, stop))
        target = dest[tuple(slice(l - a, h - a) for a, l, h in zip(start, lo, hi))]
        try:
            skipped, data = dataset.id.read_direct_chunk(pos)
        except (OSError, RuntimeError):
            # Unallocated chunks must use the dataset's fill value.
            skipped = True
        if skipped:
            target[...] = dataset[tuple(map(slice, lo, hi))]
            continue
        source = tuple(slice(l - p, h - p) for p, l, h in zip(pos, lo, hi))
        pending.append(pool.submit(decode, data, source, target))
        if len(pending) >= 2 * threads:
            pending.popleft().result()
    for task in pending:
        task.result()


def qc_mask(directory, shape, origin, extent):
    """Read just the intersecting bits of the 3x3x3 XYZ, MSB-first QC tiles."""
    if any(n % 3 for n in shape):
        raise ValueError("QC tiles require three equal subdivisions per axis")
    tile = np.array(shape) // 3
    keep = np.empty(extent, dtype=bool)
    for index in np.ndindex(3, 3, 3):
        base = tile * index
        lo = np.maximum(origin, base)
        hi = np.minimum(np.add(origin, extent), base + tile)
        if np.any(lo >= hi):
            continue
        path = directory / ("".join(map(str, index)) + ".qc")
        if path.stat().st_size != (math.prod(map(int, tile)) + 7) // 8:
            raise ValueError(f"invalid QC tile size for {path}")
        bits = np.memmap(path, mode="r", dtype="u1")
        dst = keep[tuple(map(slice, lo - origin, hi - origin))]
        x, y, z = lo - base
        nx, ny, nz = dst.shape
        # Rows can start mid-byte. Group rows by bit alignment so only the
        # requested Z interval and its two partial bytes need unpacking.
        rows = np.arange(x, x + nx)[:, None] * tile[1] + np.arange(y, y + ny)
        offsets = rows * tile[2] + z
        xstep = 8 // math.gcd(8, tile[1] * tile[2])
        ystep = 8 // math.gcd(8, tile[2])
        for i, j in np.ndindex(min(nx, xstep), min(ny, ystep)):
            shift = offsets[i, j] % 8
            starts = offsets[i::xstep, j::ystep] // 8
            packed = bits[starts[..., None] + np.arange((shift + nz + 7) // 8)]
            dst[i::xstep, j::ystep] = np.unpackbits(packed, axis=-1)[
                ..., shift : shift + nz
            ]
    return keep


def stage(args, work):
    with ExitStack() as stack:
        source = stack.enter_context(h5py.File(args.input, "r"))[args.dataset]
        if (
            not isinstance(source, h5py.Dataset)
            or source.ndim != 4
            or source.shape[0] != 3
            or source.dtype.kind != "f"
            or source.dtype.itemsize != 2
        ):
            raise ValueError("expected float16 CXYZ source affinities with 3 channels")
        shape = source.shape[1:]
        x, y, z, nx, ny, nz = args.crop or (0, 0, 0, *shape)
        if (
            min(x, y, z) < 0
            or min(nx, ny, nz) <= 0
            or any(a > b for a, b in zip((x + nx, y + ny, z + nz), shape))
        ):
            raise ValueError(f"invalid crop for XYZ shape {shape}")
        mask = None
        if args.mask:
            mask = stack.enter_context(h5py.File(args.mask, "r"))["main"]
            if not isinstance(mask, h5py.Dataset) or mask.shape != shape:
                raise ValueError(f"mask must have XYZ shape {shape}")
        decode = gzip_decoder(source)
        pool = stack.enter_context(ThreadPoolExecutor(args.threads))
        raw = stack.enter_context((work / "aff.raw").open("wb"))
        buffer = np.empty((min(nz, args.slab_depth), 3, ny, nx), dtype="<f2")
        for k in range(z, z + nz, args.slab_depth):
            depth = min(args.slab_depth, z + nz - k)
            slab = buffer[:depth]
            read_slab(source, (x, y, k), slab, decode, pool, args.threads)
            bits = slab.view("<u2")
            if bits.max() > 0x3C00:
                bits[bits == 0x8000] = 0  # Normalize negative zero.
                if bits.max() > 0x3C00:
                    raise ValueError("affinities must be finite and within [0, 1]")
            if args.qc_tiles or mask is not None:
                if args.qc_tiles:
                    keep = qc_mask(args.qc_tiles, shape, (x, y, k), (nx, ny, depth))
                else:
                    keep = mask[x : x + nx, y : y + ny, k : k + depth].astype(bool)
                np.copyto(bits, 0, where=~keep.T[:, None])
                del keep
            slab[:, 0, :, -1] = 0
            slab[:, 1, -1, :] = 0
            if k + depth == z + nz:
                slab[-1, 2] = 0
            slab.tofile(raw)
            print(f"Staged {k + depth - z}/{nz} planes", file=sys.stderr)
    return nx, ny, nz


def write_labels(stream, path, shape, slab_depth):
    nx, ny, nz = shape
    depth = min(slab_depth, nz, 16)
    slab = np.empty((depth, ny, nx), dtype="<u4")
    with h5py.File(path, "x") as output:
        labels = output.create_dataset(
            "main",
            shape,
            dtype="u8",
            chunks=(min(nx, 128), min(ny, 128), depth),
            compression="gzip",
            compression_opts=1,
            shuffle=True,
        )
        for z in range(0, nz, depth):
            planes = slab[: nz - z]
            if stream.readinto(planes) != planes.nbytes:
                raise RuntimeError(f"ws_packed returned too few labels at z={z}")
            for x in range(0, nx, 128):
                labels[x : x + 128, :, z : z + depth] = planes[:, :, x : x + 128].T
        if stream.read(1):
            raise RuntimeError("ws_packed returned extra label bytes")


def run(args):
    binary = shutil.which(args.binary)
    if not binary:
        raise FileNotFoundError(f"cannot find executable {args.binary}")
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    with (
        TemporaryDirectory(dir=args.scratch) as scratch,
        TemporaryDirectory(dir=args.output.parent) as publication,
    ):
        start = time.monotonic()
        shape = stage(args, Path(scratch))
        print(f"Staging took {time.monotonic() - start:.2f} s", file=sys.stderr)
        params = (*shape, args.high, args.low, args.size, args.merge, args.dust)
        cmd = [str(Path(binary).resolve()), *map(str, params)]
        path = Path(publication) / "labels.h5"
        env = dict(os.environ, OMP_NUM_THREADS=str(args.threads))
        with subprocess.Popen(
            cmd, cwd=scratch, stdout=subprocess.PIPE, env=env
        ) as proc:
            try:
                write_labels(proc.stdout, path, shape, args.slab_depth)
            except BaseException:
                proc.kill()
                raise
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)
        os.link(path, args.output)
        print(f"Total elapsed {time.monotonic() - start:.2f} s", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="new XYZ uint64 HDF5 file")
    parser.add_argument("--dataset", default="main")
    parser.add_argument("--binary", default="ws_packed")
    parser.add_argument("--high", type=float, default=0.8)
    parser.add_argument("--low", type=float, default=0.66)
    parser.add_argument("--size", type=int, default=2_000_000)
    parser.add_argument("--merge", type=float, default=0.3)
    parser.add_argument("--dust", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--slab-depth", type=int, default=43)
    parser.add_argument("--scratch", type=Path, help="directory for staged affinities")
    parser.add_argument(
        "--crop", type=int, nargs=6, metavar=("X", "Y", "Z", "NX", "NY", "NZ")
    )
    masks = parser.add_mutually_exclusive_group()
    masks.add_argument(
        "--qc-tiles", type=Path, help="directory of 27 packed XYZ .qc tiles"
    )
    masks.add_argument("--mask", type=Path, help="XYZ HDF5 source mask in dataset main")
    args = parser.parse_args()
    if not 0 <= args.low < args.high <= 1 or not 0 <= args.merge <= 1:
        parser.error("require 0 <= low < high <= 1 and 0 <= merge <= 1")
    if min(args.size, args.dust) < 0 or min(args.threads, args.slab_depth) <= 0:
        parser.error(
            "size and dust must be nonnegative, threads and slab depth positive"
        )
    try:
        run(args)
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
