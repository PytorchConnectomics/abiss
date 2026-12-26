"""Compare the packed decoder with a single full-boundary ws64 watershed."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

DRIVER = Path(__file__).resolve().parents[1] / "scripts/decode_packed.py"


def reference(work, ws64, source, settings, precision="f"):
    x, y, z = source.shape[1:]
    dest = np.zeros((3, z + 2, y + 2, x + 2), dtype=precision)
    dest[0, 1:-1, 1:-1, 2:-1] = source[0, :-1].T
    dest[1, 1:-1, 2:-1, 1:-1] = source[1, :, :-1].T
    dest[2, 2:-1, 1:-1, 1:-1] = source[2, :, :, :-1].T
    dest.tofile(work / "ref.raw")
    (work / "param").write_text(f"{x + 2} {y + 2} {z + 2}\n1 1 1 1 1 1\n0\n")
    high, low, size, merge, dust = settings
    cmd = [ws64, "param", "ref.raw", high, low, size, dust, "ref", "max", merge]
    subprocess.run(list(map(str, cmd)), cwd=work, check=True, stdout=subprocess.DEVNULL)
    return np.fromfile(work / "seg_ref.data", "u8").reshape((x, y, z), order="F")


def check_native(work, ws64, packed, source, settings, threads, precision="f"):
    expected = reference(work, ws64, source, settings, precision)
    raw = source.copy()
    raw[0, -1] = raw[1, :, -1] = raw[2, :, :, -1] = 0
    raw.transpose(3, 0, 2, 1).tofile(work / "aff.raw")
    cmd = [packed, *source.shape[1:], *settings]
    labels = subprocess.check_output(
        list(map(str, cmd)),
        cwd=work,
        env=dict(os.environ, OMP_NUM_THREADS=str(threads)),
    )
    np.testing.assert_array_equal(np.frombuffer(labels, "<u4"), expected.T.ravel())
    assert (work / "counts_ref.data").read_bytes() == (
        work / "counts_packed.data"
    ).read_bytes()

    # Native tuples contain two uint64 IDs, a score and optional trailing padding.
    def dend(tag):
        records = np.fromfile(work / f"dend_{tag}.data", "u1").reshape(-1, 24)
        return records[:, : 16 + np.dtype(precision).itemsize]

    np.testing.assert_array_equal(dend("ref"), dend("packed"))


def check_hdf5(work, ws64, packed, precision, rng):
    data = rng.random((3, 15, 12, 9)).astype("f2")
    mask = rng.random(data.shape[1:]) > 0.25
    with h5py.File(work / "input.h5", "w") as f:
        f.create_dataset("main", data=data, chunks=(1, 4, 5, 3), compression="gzip")
    with h5py.File(work / "mask.h5", "w") as f:
        f["main"] = mask
    for i, j, k in np.ndindex(3, 3, 3):
        tile = mask[5 * i : 5 * i + 5, 4 * j : 4 * j + 4, 3 * k : 3 * k + 3]
        np.packbits(tile).tofile(work / f"{i}{j}{k}.qc")
    crop = (data * mask)[:, 2:14, 1:11, 2:8]
    expected = reference(work, ws64, crop, (0.83, 0.5, 17, 0.31, 2), precision)
    cmd = [
        sys.executable,
        DRIVER,
        "input.h5",
        "out.h5",
        "--binary",
        packed,
        "--high",
        ".83",
        "--low",
        ".5",
        "--size",
        "17",
        "--merge",
        ".31",
        "--dust",
        "2",
        "--crop",
        "2",
        "1",
        "2",
        "12",
        "10",
        "6",
    ]
    for extra in (
        ["--mask", "mask.h5", "--slab-depth", "1", "--threads", "1"],
        ["--qc-tiles", ".", "--slab-depth", "4", "--threads", "3"],
    ):
        subprocess.run(cmd + extra, cwd=work, check=True)
        with h5py.File(work / "out.h5") as f:
            assert f["main"].dtype == np.uint64
            np.testing.assert_array_equal(f["main"][:], expected)
        (work / "out.h5").unlink()
    with h5py.File(work / "input.h5", "r+") as f:
        f["main"][0, 3, 2, 3] = np.nan
    assert subprocess.run(cmd, check=False, cwd=work).returncode != 0
    assert not (work / "out.h5").exists()


def main(ws64, packed, precision):
    rng = np.random.default_rng(37)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for shape in [(1, 1, 1), (1, 1, 129), (64, 2, 1), (17, 13, 11)]:
            a = rng.choice(
                [0, 0.2, 0.5, 0.66, 0.7, 0.75, 0.8, 0.875, 1], (3, *shape)
            ).astype("f2")
            for settings in [
                (0.8, 0.66, 2000000, 0.3, 0),
                (0.875, 0.5, 0, 0, 0),
                (0.75, 0.2, 12, 0.5, 2),
                (1, 0, 7, 0.75, 0),
            ]:
                for threads in (1, 3):
                    check_native(work, ws64, packed, a, settings, threads, precision)
        for level in (0, 0.625, 1):
            a = np.full((3, 33, 8, 5), level, dtype="f2")
            check_native(work, ws64, packed, a, (0.8, 0.5, 9, 0.3, 0), 2, precision)
        check_hdf5(work, ws64, packed, precision, rng)


if __name__ == "__main__":
    main(*sys.argv[1:])
