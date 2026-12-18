"""Exact nearest-neighbour support, before global share filtering."""
import math
from collections import Counter

import numpy as np

import nucleus_competition as nc

MAX_PAIRS = 1_000_000
UINT64_MAX = (1 << 64) - 1


def count_core(labels, origin, nucleus, ratio_zyx, offset_zyx, *, slab=16):
    """Read a disjoint, already remapped XYZ core. Never extrapolate source edges."""
    ratio, offset = tuple(reversed(ratio_zyx)), tuple(reversed(offset_zyx))
    if labels.dtype != np.uint64 or labels.ndim != 3 or min(*ratio, slab) < 1:
        raise ValueError("expected uint64 XYZ labels and positive sampling steps")
    start, stop = nc._volume_bounds_xyz(nucleus)
    counts = Counter()
    for box in nc._iter_boxes((0, 0, 0, *labels.shape), (256, 256, slab)):
        indices = []
        slices = []
        for i, r in enumerate(ratio):
            a = max(origin[i] + box[i], (start[i] - offset[i]) * r - r // 2)
            b = min(origin[i] + box[i + 3], (stop[i] - offset[i]) * r - r // 2)
            if b <= a:
                break
            slices.append(slice(a - origin[i], b - origin[i]))
            indices.append((np.arange(a, b) + r // 2) // r + offset[i])
        else:
            low = tuple(int(x[0]) for x in indices)
            high = tuple(int(x[-1]) + 1 for x in indices)
            tile = nc._read_scalar(nucleus, low + high)
            if tile.dtype.kind not in 'ui' or tile.min() < 0:
                raise ValueError("invalid nucleus IDs")
            if not tile.any():
                continue
            # Only expand the current slab. Keep both IDs integral throughout.
            tags = tile[np.ix_(*(x - x[0] for x in indices))]
            seg = labels[tuple(slices)]
            hit = (tags != 0) & (seg != 0)
            for tag in np.unique(tags[hit]):
                ids, sizes = np.unique(seg[hit & (tags == tag)], return_counts=True)
                for sid, size in zip(ids.tolist(), sizes.tolist()):
                    counts[int(tag), sid] += size
                if len(counts) > MAX_PAIRS:
                    raise ValueError("support pair cap exceeded for one core")
    return [[tag, sid, n] for (tag, sid), n in sorted(counts.items())]


def validate_rows(rows, voxels):
    if not isinstance(rows, list) or len(rows) > MAX_PAIRS:
        raise ValueError("invalid support table")
    previous = (0, 0)
    for row in rows:
        if (not isinstance(row, list) or len(row) != 3
                or not all(type(x) is int and 0 < x <= UINT64_MAX for x in row)):
            raise ValueError("invalid support fields")
        tag, sid, count = row
        voxels -= count
        if (tag, sid) <= previous or voxels < 0:
            raise ValueError("invalid support order or volume")
        previous = tag, sid


def reduce_counts(expected, parts, stats, ratio_zyx):
    pending = set(expected)
    counts = {int(tag): Counter() for tag in stats}
    for key, rows in parts:
        if key not in pending:
            raise ValueError(f"duplicate or unexpected core {key}")
        pending.remove(key)
        validate_rows(rows, UINT64_MAX)
        for tag, sid, n in rows:
            if tag not in counts:
                raise ValueError(f"invalid support in {key}")
            counts[tag][sid] += n
            if counts[tag][sid] > UINT64_MAX:
                raise OverflowError("support count exceeded uint64")
    if pending:
        raise ValueError(f"missing {len(pending)} support cores")
    scale = math.prod(ratio_zyx)
    return {tag: {sid: n / scale for sid, n in sorted(hist.items())}
            for tag, hist in sorted(counts.items())}
