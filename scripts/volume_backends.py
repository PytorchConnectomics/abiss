"""Pluggable volume backends for ABISS: precomputed (CloudVolume), zarr, HDF5.

ABISS talks to volumes through a very small slice of the CloudVolume API:

    v.shape        # (X, Y, Z, C)
    v.dtype
    v[x0:x1, y0:y1, z0:z1]        # -> (X, Y, Z, C)
    v[x0:x1, y0:y1, z0:z1] = arr  # writes

so any store that can present that can be dropped in. `open_volume()` dispatches on
the path and returns either a real CloudVolume (unchanged default) or one of the
adapters below.

Why this exists: affinity produced by inference is naturally (C, Z, Y, X) HDF5 or
zarr. Without a backend it has to be converted into a precomputed layer first --
a full second copy of the volume (3.1 TB for zebrafinch) purely for format.

Storage convention for the adapters: arrays are (C, Z, Y, X) for multi-channel or
(Z, Y, X) for single-channel, i.e. what the rest of this codebase writes. The
adapter transposes to CloudVolume's (X, Y, Z, C) view on read and back on write.

Concurrency: ABISS runs many chunk workers at once.
  - zarr: safe to write concurrently only for DISJOINT, storage-chunk-aligned
    regions. This is ENFORCED on write (see _require_storage_chunk_alignment), not
    merely assumed -- a misaligned write raises rather than racing under load.
  - HDF5: READ-ONLY here. HDF5 has no multi-process writer support (SWMR is
    single-writer), so concurrent chunk writes would silently corrupt the file.
    Attempting to write raises instead of quietly producing garbage.
"""
import collections
import itertools
import json
import re
import os

# HDF5 reads this during library initialization, so it must be set before h5py (and
# therefore libhdf5) is imported anywhere -- setting it inside H5Volume.__init__ is
# already too late. File locking breaks on many networked filesystems; these adapters
# only ever read HDF5.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import numpy as np

__all__ = ["open_volume", "is_zarr_path", "is_h5_path"]

_ZARR_SUFFIXES = (".zarr",)
_H5_SUFFIXES = (".h5", ".hdf5")


def _strip_scheme(path):
    """Local filesystem path for a possibly-URI path.

    `file://` URIs are PERCENT-ENCODED (Path.as_uri() turns `test_step=0010` into
    `test_step%3D0010`), so the scheme has to be unquoted, not just chopped. Skipping
    that made every path containing `=` fail its backend predicate and silently fall
    through to CloudVolume, which then failed on a missing `info`.
    """
    for scheme in ("zarr://", "h5://", "hdf5://"):
        if path.startswith(scheme):
            return path[len(scheme) :]
    if path.startswith("file://"):
        from urllib.parse import unquote
        from urllib.request import url2pathname

        return url2pathname(unquote(path[len("file://") :]))
    return path


def is_zarr_path(path):
    p = _strip_scheme(str(path)).rstrip("/")
    return str(path).startswith("zarr://") or p.endswith(_ZARR_SUFFIXES)


def is_h5_path(path):
    p = _strip_scheme(str(path))
    return str(path).startswith(("h5://", "hdf5://")) or any(
        p.split("::")[0].endswith(s) for s in _H5_SUFFIXES
    )


def _restore_sigmoid(a, scale):
    """sigmoid(scale*x) -> sigmoid(x), i.e. sigmoid(logit(p)/scale). Elementwise."""
    p = np.clip(np.asarray(a, dtype=np.float32), 1e-6, 1.0 - 1e-6)
    logit = np.log(p) - np.log1p(-p)
    return (1.0 / (1.0 + np.exp(-logit / float(scale)))).astype(np.float32)


class _ArrayVolume(object):
    """Common (X, Y, Z, C) view over an array stored as (C, Z, Y, X) or (Z, Y, X).

    ``convention='banis'`` additionally converts BANIS-native affinity into what
    ABISS expects, mirroring dev/zebrafinch/upload_affinity_full_masked.py, which
    used to do this as a separate whole-volume pass before uploading:

      * edge shift ``dst[c, v] = src[c, v-1]`` along spatial axis ``c`` -- the model
        stores an edge on its SOURCE voxel (v -> v+1), ABISS reads it on the
        DESTINATION. Implemented by reading one extra voxel on each low face, so a
        chunk boundary pulls the true neighbour; only a real volume edge is
        zero-filled.
      * ``restore_sigmoid`` (optional): sigmoid(scale*x) -> sigmoid(x), needed only
        for affinity written with BANIS' `scale_sigmoid` (scale 0.2). Inference that
        emits a plain sigmoid needs no restore, so this defaults to off.
      * channel reversal ``[z,y,x] -> [x,y,z]``: ABISS reads channel 0 as
        x-affinity, the model emits channel 0 as z-affinity.
      * clip to [0, 1].

    The FFN tissue/border keep-mask that script also applied is deliberately NOT
    reproduced: it was measured to be ~inert for reconstruction quality and it
    needs volumes (tissue mask, raw EM) that are not available here.
    """

    def __init__(self, array, writable=False, label="", convention=None,
                 restore_sigmoid_scale=None, channels=None):
        # Applied FIRST, so the channel check below and every downstream transform
        # (convention shift, sigmoid restore, keep-mask) see the selected channels only.
        if channels is not None and getattr(array, "ndim", 0) == 4:
            array = _ChannelSubsetArray(array, channels)
        self._a = array
        self._writable = writable
        self._label = label
        self._convention = (convention or "none").lower()
        if self._convention not in ("none", "banis"):
            raise ValueError(
                "%s: unknown affinity convention %r (expected 'none' or 'banis')"
                % (label, convention)
            )
        self._restore_scale = restore_sigmoid_scale
        if array.ndim == 4:
            self._channels = int(array.shape[0])
            if self._convention == "banis" and self._channels != 3:
                # The conversion reverses the whole channel axis, so a 4-channel
                # affinity+myelin volume (which ABISS supports) would come out with
                # myelin in channel 0 and the affinities shifted -- plausible-looking
                # but wrong. Refuse rather than corrupt.
                raise ValueError(
                    "%s: AFF_CONVENTION='banis' requires exactly 3 channels, got %d. "
                    "Convert the affinity separately, or drop the auxiliary channel."
                    % (label, self._channels)
                )
        elif array.ndim == 3:
            self._channels = 1
        else:
            raise ValueError(
                "%s: expected (C, Z, Y, X) or (Z, Y, X), got shape %r"
                % (label, tuple(array.shape))
            )

    def attach_keep_mask(self, mask_array, ratio_zyx=(1, 1, 1)):
        """Zero affinity outside ``mask_array`` (non-zero == keep), in (Z, Y, X).

        The affinity a segmentation pipeline consumes is often masked to tissue
        before use; reading the RAW inference output instead lets segments grow
        through blood vessel / myelin / out-of-bounds and chain neurons together.
        Masking is applied AFTER the convention shift, so a kept voxel still draws
        its edge from the correct source even when that source is masked.

        ``ratio_zyx`` lets the mask sit on a DOWNSAMPLED grid sharing this volume's
        origin -- one mask voxel covers ``ratio`` volume voxels, nearest-neighbour
        upsampled at read time. A vessel mask at 4x8x8 is 256x smaller than the
        volume, so this is the difference between a 5 MB artifact and a
        full-resolution copy of a 158-Gvoxel volume.
        """
        self._mask_ratio = _validate_keep_mask(
            self._label, self._a.shape[-3:], mask_array, ratio_zyx
        )
        self._mask = mask_array
        return self

    def _apply_keep_mask(self, out, zs, ys, xs):
        """out is (X, Y, Z, C); slices are in volume (Z, Y, X) coordinates."""
        if getattr(self, "_mask", None) is None:
            return out
        keep = _keep_block(self._mask, getattr(self, "_mask_ratio", (1, 1, 1)), zs, ys, xs)
        out = out.copy()
        out[np.transpose(~keep, (2, 1, 0))] = 0  # (Z,Y,X) -> (X,Y,Z)
        return out

    @property
    def shape(self):
        z, y, x = self._a.shape[-3:]
        return (int(x), int(y), int(z), self._channels)

    @property
    def dtype(self):
        return self._a.dtype

    @property
    def num_channels(self):
        return self._channels

    @staticmethod
    def _xyz_slices(key):
        """CloudVolume-style [x, y, z] or [x, y, z, c] -> (xs, ys, zs, cs)."""
        if not isinstance(key, tuple):
            key = (key,)
        xs, ys, zs = (key + (slice(None),) * 3)[:3]
        cs = key[3] if len(key) > 3 else slice(None)
        return xs, ys, zs, cs

    def _norm(self, sl, dim):
        if isinstance(sl, slice):
            start, stop, _ = sl.indices(dim)
            return slice(start, stop)
        return slice(sl, sl + 1)

    def __getitem__(self, key):
        xs, ys, zs, cs = self._xyz_slices(key)
        if self._a.ndim == 4:
            if self._convention == "banis":
                out = self._read_banis(xs, ys, zs, cs)
            else:
                out = self._read_plain(xs, ys, zs, cs)
            if getattr(self, "_mask", None) is None:
                return out
            zdim, ydim, xdim = (int(v) for v in self._a.shape[-3:])
            return self._apply_keep_mask(
                out, self._norm(zs, zdim), self._norm(ys, ydim), self._norm(xs, xdim)
            )
        block = np.asarray(self._a[zs, ys, xs])  # (Z, Y, X)
        return np.transpose(block, (2, 1, 0))[..., np.newaxis]

    def _read_plain(self, xs, ys, zs, cs):
        block = self._a[cs, zs, ys, xs]  # (C, Z, Y, X)
        block = np.asarray(block)
        if block.ndim == 3:  # a single channel was selected by an int
            block = block[np.newaxis, ...]
        if self._restore_scale is not None:
            # Undoing scale_sigmoid is a property of how the affinity was WRITTEN, not
            # of the edge convention. Applying it only on the banis path meant a config
            # with AFF_RESTORE_SIGMOID and no AFF_CONVENTION silently read compressed
            # values -- affinity spanning ~0.08 instead of a bimodal 0..1.
            block = _restore_sigmoid(block.astype(np.float32), self._restore_scale)
        return np.transpose(block, (3, 2, 1, 0))  # -> (X, Y, Z, C)

    def _read_banis(self, xs, ys, zs, cs):
        """Read with a 1-voxel low-side margin, apply the BANIS->ABISS conversion."""
        zdim, ydim, xdim = (int(v) for v in self._a.shape[-3:])
        starts, stops, pads = [], [], []
        for sl, dim in ((zs, zdim), (ys, ydim), (xs, xdim)):
            start, stop, step = sl.indices(dim) if isinstance(sl, slice) else (sl, sl + 1, 1)
            if step != 1:
                raise ValueError("%s: strided reads are not supported" % self._label)
            # One extra voxel on the low side feeds dst[v] = src[v-1]; at v == 0
            # there is no source, so pad with a zero plane instead (volume edge).
            margin = 1 if start > 0 else 0
            starts.append(start - margin)
            stops.append(stop)
            pads.append(1 - margin)  # zero-plane needed when we could not read one

        block = np.asarray(self._a[:, starts[0]:stops[0], starts[1]:stops[1],
                                   starts[2]:stops[2]]).astype(np.float32)
        if any(pads):
            block = np.pad(block, ((0, 0),) + tuple((p, 0) for p in pads), mode="constant")

        if self._restore_scale is not None:
            block = _restore_sigmoid(block, self._restore_scale)

        shifted = np.zeros_like(block)
        for c in range(min(3, block.shape[0])):
            dst = [slice(None)] * 4
            src = [slice(None)] * 4
            dst[0] = src[0] = c
            dst[c + 1] = slice(1, None)
            src[c + 1] = slice(0, -1)
            shifted[tuple(dst)] = block[tuple(src)]
        # Drop the margin plane we added for the shift.
        shifted = shifted[:, 1:, 1:, 1:]
        shifted = np.clip(shifted[::-1], 0.0, 1.0)  # channels [z,y,x] -> [x,y,z]
        out = np.transpose(shifted, (3, 2, 1, 0))  # -> (X, Y, Z, C)
        if not isinstance(cs, slice) or cs != slice(None):
            out = out[..., cs]
            if out.ndim == 3:
                out = out[..., np.newaxis]
        return out

    def __setitem__(self, key, value):
        if not self._writable:
            raise NotImplementedError(
                "%s is read-only. HDF5 has no multi-process writer support, and ABISS "
                "writes chunk outputs in parallel; use zarr or precomputed for outputs."
                % self._label
            )
        xs, ys, zs, cs = self._xyz_slices(key)
        value = np.asarray(value)
        if self._a.ndim == 4:
            if value.ndim == 3:
                value = value[..., np.newaxis]
            self._a[cs, zs, ys, xs] = np.transpose(value, (3, 2, 1, 0))
        else:
            if value.ndim == 4:
                value = value[..., 0]
            self._a[zs, ys, xs] = np.transpose(value, (2, 1, 0))


class H5Volume(_ArrayVolume):
    """Read-only HDF5 volume. Path may be ``file.h5`` or ``file.h5::dataset``."""

    def __init__(self, path, convention=None, restore_sigmoid_scale=None, channels=None):
        import h5py

        raw = _strip_scheme(str(path))
        dataset = None
        if "::" in raw:
            raw, dataset = raw.split("::", 1)
        # locking=False is the RELIABLE form. The HDF5_USE_FILE_LOCKING env var set at
        # the top of this module only works if nothing imported h5py first, since the
        # C library reads it once at initialization; this kwarg is per-open and cannot
        # be defeated by import order. Requires h5py >= 3.5.
        try:
            self._handle = h5py.File(raw, "r", locking=False)
        except TypeError:  # h5py < 3.5: fall back to the env var set on import
            self._handle = h5py.File(raw, "r")
        if dataset is None:
            names = []
            self._handle.visititems(
                lambda name, obj: names.append(name)
                if isinstance(obj, h5py.Dataset)
                else None
            )
            if len(names) != 1:
                raise ValueError(
                    "%s contains %d datasets %r; specify one as path.h5::dataset"
                    % (raw, len(names), names)
                )
            dataset = names[0]
        super(H5Volume, self).__init__(
            self._handle[dataset], writable=False,
            label="HDF5 %s::%s" % (raw, dataset),
            convention=convention, restore_sigmoid_scale=restore_sigmoid_scale, channels=channels,
        )


class ZarrVolume(_ArrayVolume):
    """Zarr volume. Concurrent writes are safe only for disjoint chunk-aligned regions."""

    def __init__(self, path, writable=False, convention=None, restore_sigmoid_scale=None,
                 channels=None):
        import zarr

        raw = _strip_scheme(str(path))
        # mode="a" creates a store on a typo; readers get "r" so a wrong path fails loudly.
        self._array = zarr.open(raw, mode="a" if writable else "r")
        super(ZarrVolume, self).__init__(
            self._array, writable=writable, label="zarr %s" % raw,
            convention=convention, restore_sigmoid_scale=restore_sigmoid_scale, channels=channels,
        )

    def __setitem__(self, key, value):
        if self._writable:
            self._require_storage_chunk_alignment(key)
        super(ZarrVolume, self).__setitem__(key, value)

    def _require_storage_chunk_alignment(self, key):
        """Enforce the concurrency precondition instead of only documenting it.

        Two workers writing DIFFERENT logical chunks that land in the SAME zarr
        storage chunk read-modify-write that chunk concurrently, and one write is
        lost -- silently, and only under load. Alignment is what makes the writes
        independent, so check it rather than assert it in a docstring.
        """
        chunks = getattr(self._array, "chunks", None)
        if not chunks:
            return
        # Storage is (C,Z,Y,X) or (Z,Y,X); the incoming key is (X,Y,Z[,C]).
        spatial = list(chunks[-3:])  # (Z, Y, X)
        xs, ys, zs, _ = self._xyz_slices(key)
        shape = self._array.shape[-3:]  # (Z, Y, X)
        for axis, (sl, csize, extent) in enumerate(
            zip((zs, ys, xs), spatial, shape)
        ):
            start = sl.start or 0
            stop = extent if sl.stop is None else sl.stop
            # A ragged final block legitimately stops at the volume edge.
            if start % csize or (stop % csize and stop != extent):
                name = "ZYX"[axis]
                raise ValueError(
                    "%s: write [%d:%d) on axis %s is not aligned to the storage "
                    "chunk size %d. Concurrent ABISS chunk writes would share a "
                    "storage chunk and lose data. Recreate the array with chunks "
                    "that divide the ABISS CHUNK_SIZE."
                    % (self._label, start, stop, name, csize)
                )



class _ChunkedH5Array(object):
    """The 726-file grid-1008 affinity store, presented as one (C, Z, Y, X) array.

    Chunked inference writes one HDF5 per grid cell (``chunk_z2_y3_x3.h5``), each
    holding the halo-trimmed interior. ABISS wants a single volume. Building one
    would duplicate 2.7 TB -- the exact copy this backend exists to avoid -- so
    assemble reads on the fly instead.

    Only basic slicing is supported, which is all _ArrayVolume needs; because this
    sits UNDER _ArrayVolume, the BANIS conversion (including its 1-voxel low-side
    margin, which may fall in the neighbouring file) works across file seams for
    free.
    """

    _NAME_RE = re.compile(r"^chunk_z(\d+)_y(\d+)_x(\d+)\.h5$")
    _MAX_OPEN = 8

    @staticmethod
    def _configured_bbox_zyx(directory):
        """Return the required affinity grid from the production parameter file.

        A large Slurm array can create thousands of simultaneous NFS ``readdir``
        calls.  On the zebrafinch run, a few workers received an incomplete
        directory listing; the old adapter interpreted omitted files as absent
        tiles and silently filled those regions with zero affinity.  Atomic
        chunks spanning such a seam then disagreed with their neighbours.

        ``BBOX`` is the authoritative set of cells required by ABISS.  Construct
        their deterministic filenames directly instead of rediscovering them in
        every worker.  Reads of a genuinely missing file then fail in h5py rather
        than manufacturing valid-looking zeros.
        """
        param_json = os.environ.get("PARAM_JSON")
        if not param_json or not os.path.exists(param_json):
            return None
        try:
            with open(param_json) as handle:
                param = json.load(handle)
        except Exception:
            return None
        aff_path = param.get("AFF_PATH")
        bbox = param.get("BBOX")
        if not aff_path or not isinstance(bbox, (list, tuple)) or len(bbox) != 6:
            return None
        configured = _strip_scheme(str(aff_path)).split("::", 1)[0].rstrip("/")
        if os.path.abspath(configured) != os.path.abspath(directory.rstrip("/")):
            return None
        # Parameter BBOX is XYZXYZ; storage and filenames are ZYX.
        return tuple(
            (int(bbox[axis]), int(bbox[axis + 3])) for axis in (2, 1, 0)
        )

    def __init__(self, directory, dataset=None):
        import h5py

        self._dir = directory
        self._dataset = dataset
        self._h5py = h5py
        self._open = collections.OrderedDict()

        required_bbox = self._configured_bbox_zyx(directory)
        self._index = {}
        if required_bbox is not None:
            # Production whole-volume stores start at grid zero.  Opening a
            # deterministic probe avoids the unreliable per-worker readdir.
            probe_key = (0, 0, 0)
            self._index[probe_key] = os.path.join(
                directory, "chunk_z0_y0_x0.h5"
            )
        else:
            for name in os.listdir(directory):
                m = self._NAME_RE.match(name)
                if m:
                    self._index[tuple(int(v) for v in m.groups())] = os.path.join(
                        directory, name
                    )
            if not self._index:
                raise ValueError("%s: no chunk_z*_y*_x*.h5 files found" % directory)
            probe_key = min(self._index)

        with h5py.File(self._index[probe_key], "r") as f:
            if self._dataset is None:
                names = [k for k in f if isinstance(f[k], h5py.Dataset)]
                if len(names) != 1:
                    raise ValueError(
                        "%s: expected exactly one dataset per chunk, got %r" % (directory, names)
                    )
                self._dataset = names[0]
            ds = f[self._dataset]
            if ds.ndim != 4:
                raise ValueError(
                    "%s: expected (C, Z, Y, X) chunks, got %r" % (directory, ds.shape)
                )
            self._channels = int(ds.shape[0])
            self._cshape = tuple(int(v) for v in ds.shape[1:])  # (Z, Y, X)
            self.dtype = ds.dtype
            # Placement is derived from the filename grid index; the attrs are
            # authoritative, so verify the two agree rather than trusting the name.
            start = ds.attrs.get("chunk_start_zyx")
            if start is not None:
                expected = [probe_key[i] * self._cshape[i] for i in range(3)]
                got = json.loads(str(start))
                if list(got) != expected:
                    raise ValueError(
                        "%s: chunk_start_zyx %r does not match grid index %r x chunk "
                        "shape %r; the filename grid is not the storage layout."
                        % (directory, got, probe_key, self._cshape)
                    )

        if required_bbox is not None:
            ranges = []
            for axis, (lo, hi) in enumerate(required_bbox):
                first = lo // self._cshape[axis]
                last = max(first, (hi - 1) // self._cshape[axis])
                ranges.append(range(first, last + 1))
            self._index = {
                key: os.path.join(
                    directory,
                    "chunk_z%d_y%d_x%d.h5" % key,
                )
                for key in itertools.product(*ranges)
            }

        grid = [max(k[i] for k in self._index) + 1 for i in range(3)]
        self._grid = tuple(grid)
        self.shape = (self._channels,) + tuple(
            grid[i] * self._cshape[i] for i in range(3)
        )
        self.ndim = 4

    def _handle(self, key):
        handle = self._open.pop(key, None)
        if handle is None:
            handle = self._h5py.File(self._index[key], "r", locking=False)
            if len(self._open) >= self._MAX_OPEN:
                _, old = self._open.popitem(last=False)
                old.close()
        self._open[key] = handle
        return handle

    @staticmethod
    def _bounds(sl, dim):
        if isinstance(sl, slice):
            start, stop, step = sl.indices(dim)
            if step != 1:
                raise ValueError("strided reads are not supported")
            return start, stop
        return sl, sl + 1

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        key = key + (slice(None),) * (4 - len(key))
        c0, c1 = self._bounds(key[0], self.shape[0])
        box = [self._bounds(key[i + 1], self.shape[i + 1]) for i in range(3)]

        out = np.zeros(
            (c1 - c0,) + tuple(hi - lo for lo, hi in box), dtype=self.dtype
        )
        ranges = []
        for axis, (lo, hi) in enumerate(box):
            first = lo // self._cshape[axis]
            last = max(first, (hi - 1) // self._cshape[axis])
            ranges.append(range(first, last + 1))

        for gz in ranges[0]:
            for gy in ranges[1]:
                for gx in ranges[2]:
                    gk = (gz, gy, gx)
                    if gk not in self._index:
                        continue  # absent cell stays zero, like a missing tile
                    src, dst = [], []
                    for axis, gi in enumerate(gk):
                        base = gi * self._cshape[axis]
                        lo, hi = box[axis]
                        s0 = max(lo, base)
                        s1 = min(hi, base + self._cshape[axis])
                        src.append(slice(s0 - base, s1 - base))
                        dst.append(slice(s0 - lo, s1 - lo))
                    ds = self._handle(gk)[self._dataset]
                    out[:, dst[0], dst[1], dst[2]] = ds[
                        c0:c1, src[0], src[1], src[2]
                    ]
        return out


class H5ChunkStoreVolume(_ArrayVolume):
    """Read-only view over a directory of grid-indexed affinity HDF5 chunks."""

    def __init__(self, path, convention=None, restore_sigmoid_scale=None, channels=None):
        raw = _strip_scheme(str(path))
        dataset = None
        if "::" in raw:
            raw, dataset = raw.split("::", 1)
        array = _ChunkedH5Array(raw, dataset=dataset)
        super(H5ChunkStoreVolume, self).__init__(
            array, writable=False, label="h5-chunkstore %s" % raw,
            convention=convention, restore_sigmoid_scale=restore_sigmoid_scale, channels=channels,
        )


def is_h5_chunkstore_path(path):
    """A directory holding chunk_z*_y*_x*.h5 files (chunked-inference output)."""
    raw = _strip_scheme(str(path)).split("::", 1)[0]
    if not os.path.isdir(raw):
        return False
    # Production stores are zero-based.  Prefer a deterministic lookup: using
    # readdir here would reintroduce the same NFS omission that the adapter's
    # configured grid avoids below.
    if os.path.isfile(os.path.join(raw, "chunk_z0_y0_x0.h5")):
        return True
    try:
        return any(_ChunkedH5Array._NAME_RE.match(n) for n in os.listdir(raw))
    except OSError:
        return False


def _affinity_conversion_for(path):
    """Convention/restore-scale to apply, from the ABISS param file.

    Only the volume named by ``AFF_PATH`` is converted -- watershed/segmentation
    volumes read through the same backend must not be touched. Opt in with:

        "AFF_CONVENTION": "banis"          # edge v->v-1 + channels [z,y,x]->[x,y,z]
        "AFF_RESTORE_SIGMOID": 0.2         # optional, only for scale_sigmoid output
    """
    param_json = os.environ.get("PARAM_JSON")
    if not param_json or not os.path.exists(param_json):
        return None, None
    try:
        import json

        with open(param_json) as handle:
            param = json.load(handle)
    except Exception:
        return None, None
    aff_path = param.get("AFF_PATH")
    if not aff_path or str(aff_path) != str(path):
        return None, None
    convention = param.get("AFF_CONVENTION")
    scale = param.get("AFF_RESTORE_SIGMOID")
    return convention, (float(scale) if scale is not None else None)


class _ChannelSubsetArray(object):
    """Present channels ``keep`` of a (C, Z, Y, X) array as a dense (len(keep), Z, Y, X).

    Multi-radius inference writes several affinities into one file -- arm2_ft_mix is
    (6, 1008, 1008, 1008), r1 in channels 0-2 and a second radius in 3-5. ABISS wants one
    3-channel affinity, and the BANIS convention REVERSES the channel axis, so handing it
    all six would put the wrong radius into x/y/z: plausible-looking and wrong. Selecting
    here, UNDERNEATH _ArrayVolume, means the convention shift, sigmoid restore and
    keep-mask all see exactly the three channels they expect.
    """

    def __init__(self, array, keep):
        self._a = array
        n = int(array.shape[0])
        self._keep = [int(c) for c in keep]
        bad = [c for c in self._keep if not 0 <= c < n]
        if bad:
            raise ValueError(
                "AFF_CHANNELS %r out of range for a %d-channel volume (bad: %r)"
                % (self._keep, n, bad)
            )
        self.shape = (len(self._keep),) + tuple(int(v) for v in array.shape[1:])
        self.ndim = 4
        self.dtype = array.dtype

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        key = key + (slice(None),) * (4 - len(key))
        csel, rest = key[0], key[1:]
        squeeze = not isinstance(csel, slice)
        idx = [self._keep[csel]] if squeeze else self._keep[csel]
        # One read per selected channel: the channel axis is tiny, so a loop is both
        # correct and cheap. Ask with a length-1 SLICE rather than an int, because
        # _ChunkedH5Array KEEPS the channel axis for an int index while h5py DROPS it --
        # stacking those two shapes silently produced a 5-D block.
        planes = []
        for c in idx:
            a = np.asarray(self._a[(slice(c, c + 1),) + tuple(rest)])
            planes.append(a[0] if a.ndim == len(rest) + 1 else a)
        out = np.stack(planes, axis=0)
        return out[0] if squeeze else out


def _channels_for(path):
    """Channel subset for ``path`` from AFF_CHANNELS in the ABISS param file.

    Scoped to AFF_PATH like the other affinity-format keys. ``"AFF_CHANNELS": [0, 1, 2]``
    takes the first three channels of a multi-radius volume.
    """
    param_json = os.environ.get("PARAM_JSON")
    if not param_json or not os.path.exists(param_json):
        return None
    try:
        with open(param_json) as handle:
            param = json.load(handle)
    except Exception:
        return None
    aff_path = param.get("AFF_PATH")
    if not aff_path or str(aff_path) != str(path):
        return None
    chans = param.get("AFF_CHANNELS")
    if chans is None:
        return None
    if isinstance(chans, (int, str)):
        chans = [int(chans)]
    return [int(c) for c in chans]


def _validate_keep_mask(label, volume_zyx, mask_array, ratio_zyx):
    """Check a keep-mask covers at most ``volume_zyx``; return the validated ratio."""
    if len(mask_array.shape) != 3:
        raise ValueError(
            "%s: keep-mask must be (Z, Y, X), got %r" % (label, tuple(mask_array.shape))
        )
    ratio = tuple(int(v) for v in ratio_zyx)
    if len(ratio) != 3 or any(v < 1 for v in ratio):
        raise ValueError(
            "%s: keep-mask ratio must be three positive ints, got %r" % (label, ratio_zyx)
        )
    expected = tuple(int(v) for v in volume_zyx)
    got = tuple(int(v) for v in mask_array.shape[-3:])
    # The mask may be SMALLER than a chunk-grid-padded volume; every masked read is
    # clipped to its extent (outside == keep, matching how the reference mask was
    # built). It must not have a whole mask voxel past the far face: that is what a
    # mask built in a different frame looks like, and a silently mis-registered mask
    # produces a plausible segmentation that is wrong everywhere.
    if any((g - 1) * r >= e for g, r, e in zip(got, ratio, expected)):
        raise ValueError(
            "%s: keep-mask %r at ratio %r is larger than the volume %r"
            % (label, got, ratio, expected)
        )
    return ratio


def _keep_block(mask, ratio, zs, ys, xs):
    """Boolean (Z, Y, X) keep block for the volume window ``zs, ys, xs``.

    Outside the mask's extent == keep, so a chunk-grid-padded volume and the
    rounding cell of a downsampled mask both behave as "not masked out".
    """
    starts = (int(zs.start), int(ys.start), int(xs.start))
    stops = (int(zs.stop), int(ys.stop), int(xs.stop))
    keep = np.ones(tuple(stops[i] - starts[i] for i in range(3)), dtype=bool)
    msize = [int(v) for v in mask.shape[-3:]]
    cells, place = [], []
    for axis in range(3):
        r = ratio[axis]
        c0 = max(0, starts[axis] // r)
        c1 = min(-(-stops[axis] // r), msize[axis])
        lo, hi = max(starts[axis], c0 * r), min(stops[axis], c1 * r)
        if c1 <= c0 or hi <= lo:
            return keep                      # window lies outside the mask: all keep
        cells.append((c0, c1))
        place.append((lo - starts[axis], lo - c0 * r, hi - lo))
    sub = np.asarray(mask[cells[0][0]:cells[0][1],
                          cells[1][0]:cells[1][1],
                          cells[2][0]:cells[2][1]]) != 0
    for axis in range(3):
        if ratio[axis] != 1:
            sub = np.repeat(sub, ratio[axis], axis=axis)
    sub = sub[place[0][1]:place[0][1] + place[0][2],
              place[1][1]:place[1][1] + place[1][2],
              place[2][1]:place[2][1] + place[2][2]]
    keep[place[0][0]:place[0][0] + place[0][2],
         place[1][0]:place[1][0] + place[1][2],
         place[2][0]:place[2][0] + place[2][2]] = sub
    return keep


class _KeepMaskedVolume(object):
    """A CloudVolume whose reads are keep-masked. Everything else delegates.

    AFF_KEEP_MASK used to be honoured only by the HDF5/zarr adapters, so an AFF_PATH
    pointing at a PRECOMPUTED affinity -- what chunked inference writes, and what the
    j0126 config uses after its copy step -- read the volume unmasked while the config
    said otherwise. The run still completes; the segmentation is just quietly worse
    (0.045 NERL at whole-volume scale, see the note above the keep-mask tests).
    """

    def __init__(self, volume, mask, ratio_zyx=(1, 1, 1)):
        offset = [int(v) for v in getattr(volume, "voxel_offset", (0, 0, 0))]
        if any(offset):
            # Reads are in absolute layer coordinates while the mask is indexed from
            # its own origin, so a non-zero offset would shift the mask by exactly that
            # much -- masked tissue, unmasked vessel, and nothing to see in the output.
            raise ValueError(
                "keep-mask on a layer with voxel_offset %r is not supported: the mask "
                "would be applied at the wrong origin." % (offset,)
            )
        size = [int(v) for v in volume.shape[:3]]          # CloudVolume is (X, Y, Z, C)
        self._ratio = _validate_keep_mask(
            str(getattr(volume, "cloudpath", "volume")), size[::-1], mask, ratio_zyx
        )
        self._v = volume
        self._mask = mask

    def __getattr__(self, name):
        return getattr(self._v, name)

    def __setitem__(self, key, value):
        self._v[key] = value

    def __getitem__(self, key):
        out = self._v[key]
        if not isinstance(key, tuple):
            key = (key,)
        spatial = key[:3]
        if len(spatial) != 3 or not all(isinstance(s, slice) for s in spatial):
            raise ValueError(
                "keep-masked reads need three explicit slices (x, y, z), got %r. "
                "A Bbox or integer index would be masked at the wrong offset." % (key,)
            )
        size = [int(v) for v in self._v.shape[:3]]
        norm = [
            slice(0 if s.start is None else int(s.start),
                  size[i] if s.stop is None else int(s.stop))
            for i, s in enumerate(spatial)
        ]
        want = tuple(s.stop - s.start for s in norm)
        if tuple(int(v) for v in out.shape[:3]) != want:
            raise ValueError(
                "keep-mask: read returned %r for a %r window; refusing to mask at a "
                "guessed offset." % (tuple(out.shape[:3]), want)
            )
        keep = _keep_block(self._mask, self._ratio, norm[2], norm[1], norm[0])
        # CloudVolume allocates a fresh cutout per read, so this is masked in place --
        # a copy of a whole ABISS chunk is ~18 GB.
        out[np.transpose(~keep, (2, 1, 0))] = 0            # (Z,Y,X) -> (X,Y,Z)
        return out


def _keep_mask_for(path):
    """Keep-mask volume and ratio for ``path``, from AFF_KEEP_MASK in the param file.

    Scoped to AFF_PATH exactly like the convention keys: watershed/segmentation
    volumes read through the same backend must not be masked.
    """
    param_json = os.environ.get("PARAM_JSON")
    if not param_json or not os.path.exists(param_json):
        return None
    try:
        with open(param_json) as handle:
            param = json.load(handle)
    except Exception:
        return None
    aff_path = param.get("AFF_PATH")
    if not aff_path or str(aff_path) != str(path):
        return None
    mask_path = param.get("AFF_KEEP_MASK")
    if not mask_path:
        return None
    ratio = param.get("AFF_KEEP_MASK_RATIO", [1, 1, 1])
    raw = _strip_scheme(str(mask_path))
    if raw.endswith(".zarr") or os.path.isdir(raw):
        import zarr

        return zarr.open(raw, mode="r"), ratio
    import h5py

    handle = h5py.File(raw, "r", locking=False)
    names = [k for k in handle if isinstance(handle[k], h5py.Dataset)]
    if len(names) != 1:
        raise ValueError("%s: expected exactly one dataset in the keep-mask" % raw)
    return handle[names[0]], ratio


def _with_keep_mask(volume, path):
    spec = _keep_mask_for(path)
    if spec is None:
        return volume
    if hasattr(volume, "attach_keep_mask"):
        return volume.attach_keep_mask(*spec)
    return _KeepMaskedVolume(volume, *spec)


def open_volume(path, **kwargs):
    """Open ``path`` with the backend its name implies.

    Unrecognised paths fall through to CloudVolume, so precomputed/gs:// behaviour is
    unchanged. CloudVolume-only kwargs are REJECTED rather than ignored by the
    single-scale adapters when they would change what gets read (see below).
    """
    text = str(path)
    if text.endswith(".cores.json"):
        from abiss_tasks.cores import CoreVolume
        if kwargs.get("writable"):
            raise ValueError("committed ABISS cores are read-only")
        return CoreVolume(text)
    convention = kwargs.pop("convention", None)
    restore = kwargs.pop("restore_sigmoid_scale", None)
    # Pop before the CloudVolume fallback: `writable` is ours, and forwarding it to
    # the CloudVolume constructor is a TypeError.
    writable = bool(kwargs.pop("writable", False))
    # Only consult the param file when the CALLER supplied neither. Keying this on
    # `convention is None` alone silently discarded an explicit restore_sigmoid_scale
    # whenever convention was omitted, so the caller got raw stored values while
    # believing they were restored.
    if convention is None and restore is None:
        convention, restore = _affinity_conversion_for(text)
    # Channel subset is independent of the convention keys: a multi-radius affinity
    # needs it even when no conversion is requested.
    channels = kwargs.pop("channels", None)
    if channels is None:
        channels = _channels_for(text)
    if is_h5_path(text) or is_zarr_path(text) or is_h5_chunkstore_path(text):
        # These backends expose a single scale. Silently ignoring a mip would read
        # full-resolution voxels while the chunk coordinates refer to another scale,
        # which degrades the segmentation without ever crashing.
        mip = kwargs.get("mip", 0)
        if isinstance(mip, (list, tuple)):
            mip = 0 if len(mip) == 3 else mip  # a resolution triple selects scale 0 here
        if mip not in (0, None):
            raise ValueError(
                "%s: mip=%r requested but HDF5/zarr backends are single-scale. "
                "Set AFF_RESOLUTION to 0 or use a precomputed layer." % (text, mip)
            )
        # fill_missing / bounded change what a read RETURNS, so ignoring them is the
        # same silent-corruption class as ignoring mip: fill_missing=True asks for
        # zeros outside the stored data, and these adapters would instead raise or
        # clip. HDF5/zarr here are dense and fully materialized, so the only safe
        # values are the defaults.
        for name, default in (("fill_missing", False), ("bounded", True)):
            value = kwargs.get(name, default)
            if bool(value) != default:
                raise ValueError(
                    "%s: %s=%r is a CloudVolume behaviour the HDF5/zarr backends do "
                    "not implement. Remove it, or use a precomputed layer."
                    % (text, name, value)
                )
    if is_h5_chunkstore_path(text):
        return _with_keep_mask(
            H5ChunkStoreVolume(text, convention=convention, restore_sigmoid_scale=restore,
                               channels=channels),
            text,
        )
    if is_h5_path(text):
        return _with_keep_mask(
            H5Volume(text, convention=convention, restore_sigmoid_scale=restore,
                     channels=channels), text
        )
    if is_zarr_path(text):
        return _with_keep_mask(
            ZarrVolume(
                text,
                writable=writable,
                convention=convention,
                restore_sigmoid_scale=restore,
                channels=channels,
            ),
            text,
        )
    from cloudvolume import CloudVolume

    return _with_keep_mask(CloudVolume(text, **kwargs), text)
