"""Resolve ABISS geometry and data dependencies. No resource allocation."""
import hashlib
import itertools
import json
import math
from pathlib import Path

from chunkiterator import ChunkIterator

import chunk_utils as cu
import nucleus_competition as nc

SCRIPTS = Path(__file__).resolve().parents[1]
BINARIES = ('ws', 'ws2', 'ws3', 'acme', 'meme', 'agg', 'assort', 'split_remap', 'size_map')


def digest(value):
    body = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(body.encode()).hexdigest()


def _check_build(build, params):
    # Without size extraction acme omits ns.data. A shell touch would mask the error.
    cache = Path(build) / "CMakeCache.txt"
    flags = {line.split(":", 1)[0]: line.split("=", 1)[1].upper() in {"ON", "1", "TRUE", "YES"}
             for line in cache.read_text().splitlines() if "=" in line and ":" in line}
    if not flags.get("EXTRACT_SIZE") or any(flags.get(key) for key in
                                            ("MST_EDGE", "EXTRACT_COM", "EXTRACT_BBOX")):
        raise ValueError("build the standard mean worker with -DEXTRACT_SIZE=ON")
    dtype = "float64" if flags.get("DOUBLE") else "float32"
    if params.get("ABISS_AFF_DTYPE", "float32") != dtype:
        raise ValueError(f"build requires ABISS_AFF_DTYPE={dtype}")


def identity(params, replay, build):
    files = sorted(p for p in SCRIPTS.rglob('*') if p.suffix in ('.py', '.sh'))
    code = {str(p.relative_to(SCRIPTS)): nc._sha256_file(p) for p in files}
    if not replay:
        _check_build(build, params)
        code.update({b: nc._sha256_file(Path(build) / b) for b in BINARIES})
    sources = {}
    for key in ['AFF_PATH', 'NUC_PATH', 'SEM_PATH', 'AFF_KEEP_MASK'] + (['WS_PATH'] if replay else []):
        if not params.get(key):
            continue
        path = nc._local_path(params[key], key)
        if not path.is_absolute() or not str(params[key]).startswith(('/', 'file:///')):
            raise ValueError(f"{key} requires an absolute local path")
        # Directory inputs must be immutable releases, pinned by their manifest.
        if path.is_dir():
            path = path / 'manifest.json'
            if not path.is_file():
                raise ValueError(f"{key} directory requires an immutable manifest.json")
        sources[key] = nc._sha256_file(path)
    return dict(code=digest(code), sources=sources)


def _chunks(params):
    bbox, size = params['BBOX'], params['CHUNK_SIZE']
    if (len(bbox) != 6 or len(size) != 3 or any(type(x) is not int for x in [*bbox, *size])
            or min(size) < 1 or any(bbox[i] >= bbox[i+3] for i in range(3))):
        raise ValueError("invalid XYZ BBOX or CHUNK_SIZE")
    it = ChunkIterator(bbox, size)
    top = it.top_mip_level()
    chunks = {}
    for c in it:
        level, xyz = c.mip_level(), c.coordinate()
        item = dict(mip_level=level, top_mip_level=top, indices=xyz, bbox=c.data_bbox(),
                    boundary_flags=c.boundary_flags(), ac_offset=cu.chunk_voxels)
        if level:
            item['children'] = {k: v.coordinate() for k, v in c.possible_children().items()
                                if v.has_data()}
        else:
            item['offset'] = cu.get_chunk_offset(1, *xyz)
        chunks[cu.chunk_tag(level, xyz)] = item
    return chunks


def _chain(op, item):
    return [op + '.' + cu.chunk_tag(k, [x >> k for x in item['indices']])
            for k in range(item['top_mip_level'] + 1)]


def _halo(item):
    steps = [range(2 - flag) for flag in item['boundary_flags'][3:]]
    for delta in itertools.product(*steps):
        yield 'remap.' + cu.chunk_tag(0, [x+d for x, d in zip(item['indices'], delta)])


def plan(params, *, replay=False, build=None, memory_mib=4096):
    """Replay starts at WS_PATH and ends with a validated competition manifest."""
    p = dict(params)
    for key in ('NUC_PATH', 'SEM_PATH', 'GT_PATH', 'CLEFT_PATH', 'ADJUSTED_AFF_PATH'):
        if not p.get(key):
            p.pop(key, None)
    if not p.get('AFF_PATH') or (replay and not (p.get('WS_PATH') and p.get('NUC_PATH'))):
        raise ValueError("missing source volumes")
    if not replay:
        for key in ('WS_HIGH_THRESHOLD', 'WS_LOW_THRESHOLD', 'WS_SIZE_THRESHOLD',
                    'WS_DUST_THRESHOLD', 'AGG_THRESHOLD', 'REMAP_SIZE_MAP_THRESHOLD'):
            if type(p.get(key)) not in (int, float) or not math.isfinite(p[key]):
                raise ValueError(f"explicit numeric {key} required")
        if any(p.get(k) for k in ('GT_PATH', 'CLEFT_PATH', 'CHUNKED_AGG_OUTPUT',
                                  'ADJUSTED_AFF_PATH', 'OVERLAP', 'WS_FILL_MISSING')):
            raise ValueError("only non-overlap mean with disjoint outputs is supported")
    if type(memory_mib) is not int or memory_mib < 1:
        raise ValueError("invalid worker memory estimate")
    p.setdefault('AFF_RESOLUTION', 0)
    build = None if replay else str(Path(build or SCRIPTS.parent / 'build').resolve())
    chunks = _chunks(p)
    leaves = {k: v for k, v in chunks.items() if not v['mip_level']}
    tasks = []

    def unit(op, needs, tag=None):
        return dict(id=op if tag is None else f'{op}.{tag}', op=op, tag=tag,
                    group=op, cpus=1, memory_mib=memory_mib, needs=list(needs))

    def tree(op):
        for tag, item in reversed(chunks.items()):
            if item['mip_level']:
                level = item['mip_level'] - 1
                needs = [op + '.' + cu.chunk_tag(level, c) for c in item['children'].values()]
            elif op == 'mean':
                needs = list(_halo(item)) + (['merge'] if p.get('NUC_PATH') else [])
            else:
                needs = []
            tasks.append(unit(op, needs, tag))

    if not replay:
        tree('ws')
    for tag, item in leaves.items():
        tasks.append(unit('remap', [] if replay else _chain('ws', item), tag))
    if p.get('NUC_PATH'):
        scan = unit('scan', ('remap.' + t for t in leaves))
        scan['fanout'] = dict(limit=nc._settings(p)['max_units'], join='merge',
                              template=unit('flood', ['scan']))
        tasks.extend([scan, unit('merge', ['scan'])])
    if not replay:
        tree('mean')
        for tag, item in leaves.items():
            needs = _chain('mean', item) + ['remap.' + tag]
            if p.get('NUC_PATH'):
                needs.append('merge')
            tasks.append(unit('finish', needs, tag))
        tasks.append(unit('publish', ('finish.' + t for t in leaves)))
    result = dict(schema='portable-units/v1', worker='abiss_tasks', params=p,
                  identity=identity(p, replay, build), build=build, replay=replay,
                  chunks=chunks, tasks=tasks)
    return dict(result, id=digest(result))


def validate(spec):
    """Recompute once per run, including source, configuration and executable pins."""
    if spec != plan(spec['params'], replay=spec['replay'], build=spec['build'],
                    memory_mib=spec['tasks'][0]['memory_mib']):
        raise ValueError("ABISS plan or release identity changed")
