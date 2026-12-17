"""A local scalar volume assembled from immutable attempt files, indexed by core."""
import itertools
import json
from pathlib import Path

import numpy as np


def make_index(plan, inputs, op, name='labels.raw'):
    cores = {}
    for key, record in inputs.items():
        if key.startswith(op + '.'):
            tag = key.split('.')[1]
            cores[tag] = dict(path=str(Path(record['directory']) / name),
                              sha256=record['result']['files'][name])
    p = plan['params']
    return dict(plan=plan['id'], bbox=p['BBOX'], chunk=p['CHUNK_SIZE'],
                 dtype='uint8' if name == 'size.raw' else 'uint64', cores=cores)


def write_index(path, plan, inputs, op, name='labels.raw'):
    path.write_text(json.dumps(make_index(plan, inputs, op, name), sort_keys=True))


class CoreVolume:
    def __init__(self, path):
        index = json.loads(Path(path).read_text())
        self.cores = index['cores']
        self.chunk = np.array(index['chunk'])
        self.voxel_offset = np.array(index['bbox'][:3])
        self.stop = np.array(index['bbox'][3:])
        self.shape = tuple(self.stop - self.voxel_offset) + (1,)
        self.dtype = np.dtype(index['dtype'])

    def __getitem__(self, key):
        if len(key) != 3 or any(s.step not in (None, 1) for s in key):
            raise ValueError("expected three unit-stride XYZ slices")
        a = np.array([s.start for s in key])
        b = np.array([s.stop for s in key])
        if np.any(a < self.voxel_offset) or np.any(b > self.stop) or np.any(a >= b):
            raise ValueError("cutout outside the core index")
        out = np.empty(tuple(b - a) + (1,), self.dtype)
        first = (a - self.voxel_offset) // self.chunk
        last = (b - 1 - self.voxel_offset) // self.chunk
        for xyz in itertools.product(*(range(i, j+1) for i, j in zip(first, last))):
            start = self.voxel_offset + np.array(xyz) * self.chunk
            end = np.minimum(start + self.chunk, self.stop)
            lo, hi = np.maximum(start, a), np.minimum(end, b)
            tag = '0_' + '_'.join(map(str, xyz))
            raw = np.memmap(self.cores[tag]['path'], dtype=self.dtype, mode='r',
                            shape=tuple(end-start), order='F')
            dst = tuple(map(slice, lo-a, hi-a)) + (0,)
            out[dst] = raw[tuple(map(slice, lo-start, hi-start))]
        return out
