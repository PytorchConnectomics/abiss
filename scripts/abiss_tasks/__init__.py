"""ABISS portable unit API. The host supplies committed inputs and a fresh directory."""
import json
import math
import os
import resource
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import nucleus_competition as nc
from volume_backends import open_volume

from .cores import make_index, write_index
from .native import OPS, native, required
from .planning import digest, plan, validate
from .support import count_core, reduce_counts, validate_rows


@contextmanager
def _parameters(path):
    previous = os.environ.get('PARAM_JSON')
    os.environ['PARAM_JSON'] = str(path)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop('PARAM_JSON')
        else:
            os.environ['PARAM_JSON'] = previous


def _support(spec, task, out):
    p = spec['params']
    settings = nc._settings(p)
    box = spec['chunks'][task['tag']]['bbox']
    shape = tuple(b-a for a, b in zip(box[:3], box[3:]))
    nucleus = open_volume(p['NUC_PATH'], mip=p.get('NUC_MIP', p['AFF_RESOLUTION']))
    if spec['replay']:
        ws = open_volume(p['WS_PATH'], mip=p['AFF_RESOLUTION'])
        labels = nc._read_scalar(ws, box)
    else:
        labels = np.memmap(out / 'labels.raw', mode='r', dtype=np.uint64, shape=shape, order='F')
    if labels.shape != shape:
        raise ValueError("truncated watershed")
    rows = count_core(labels, box[:3], nucleus, settings['ratio_zyx'], settings['offset_zyx'])
    (out / 'counts.json').write_text(json.dumps(rows))


def _competition(spec, task, inputs, out):
    run_id = spec['id']
    op = task['op']
    param_path = out / 'param.json'
    ws = out / 'watershed.cores.json'
    if op == 'scan':
        p = dict(spec['params'])
        if spec['replay']:
            ws.write_text(json.dumps(spec['identity']['sources']))
        else:
            write_index(ws, spec, inputs, 'remap')
            p['WS_PATH'] = str(ws)
        p.update(NUC_COMPETITION_MANIFEST=str(out / 'manifest.json'), WS_MANIFEST=str(ws))
        param_path.write_text(json.dumps(p, sort_keys=True))
        fingerprints = {'param': {'sha256': nc._sha256_file(param_path)},
                        'watershed': nc.watershed_fingerprint(p),
                        'release': spec['identity'], 'plan': run_id}

        def support(stats, ratio):
            parts = ((k, json.loads((Path(v['directory']) / 'counts.json').read_text()))
                     for k, v in inputs.items())
            return reduce_counts(task['needs'], parts, stats, ratio)

        with _parameters(param_path):
            result, _ = nc.scan_stage(p, param_path, run_id, support=support,
                                      fingerprints=fingerprints)
        return len(result['units'])

    scan = Path(inputs['scan']['directory'])
    param_path = scan / 'param.json'
    p = json.loads(param_path.read_text())
    # The parameter pin is the scan's immutable file. Redirect only private outputs.
    p['NUC_COMPETITION_MANIFEST'] = str(out / 'manifest.json')
    run = nc._run_dir(p, run_id)
    run.mkdir(parents=True)
    source = scan / '.nuccomp-runs' / run_id
    shutil.copyfile(source / 'units.json', run / 'units.json')
    if op == 'flood':
        with _parameters(param_path):
            nc.flood_stage(p, param_path, run_id, task['index'])
    else:
        shutil.copyfile(source / 'scan_report.json', run / 'scan_report.json')
        shutil.copyfile(scan / ws.name, ws)
        units = json.loads((run / 'units.json').read_text())['units']
        for i in range(len(units)):
            d = Path(inputs[f'flood.{i}']['directory']) / '.nuccomp-runs' / run_id
            name = f'unit_{i:05d}.json'
            rec = json.loads((d / name).read_text())
            territory = rec['territory_file']
            if territory != f"terr_{i:05d}_{units[i]['parent_id']}.npz":
                raise ValueError("unexpected territory path")
            for item in (name, territory):
                shutil.copyfile(d / item, run / item)
        nc.merge_stage(p, param_path, run_id)


def _files(out):
    files = {}
    for path in out.rglob('*'):
        if path.is_symlink():
            raise ValueError("attempt files must be private")
        if path.is_file():
            files[str(path.relative_to(out))] = nc._sha256_file(path)
    return files


def _binding(spec, task, inputs):
    if set(task['needs']) != inputs.keys():
        raise ValueError("wrong input coverage")
    for key, record in inputs.items():
        if record['result']['unit'] != key or record['result']['plan'] != spec['id']:
            raise ValueError("wrong dependency identity")
    return dict(plan=spec['id'], unit=task['id'], inputs=digest(inputs))


def execute(spec, task, inputs, directory):
    start = time.monotonic()
    result = _binding(spec, task, inputs)
    out = Path(directory).resolve()
    out.mkdir(parents=True, exist_ok=False)
    op = task['op']
    if op in OPS:
        if not spec['replay']:
            native(spec, task, inputs, out)
        if op == 'remap' and 'NUC_PATH' in spec['params']:
            _support(spec, task, out)
    elif op == 'publish':
        write_index(out / 'seg.cores.json', spec, inputs, 'finish')
        write_index(out / 'size.cores.json', spec, inputs, 'finish', 'size.raw')
    elif op in ('scan', 'flood', 'merge'):
        count = _competition(spec, task, inputs, out)
        if op == 'scan':
            result['count'] = count
    else:
        raise ValueError(f"unknown ABISS op {op}")
    result.update(files=_files(out), wall_s=time.monotonic() - start,
                  process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  child_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return result


def verify(spec, task, inputs, directory, result):
    out = Path(directory)
    binding = _binding(spec, task, inputs)
    if any(result[k] != v for k, v in binding.items()) or _files(out) != result['files']:
        raise ValueError("ABISS input identity or artifact hash mismatch")
    op, tag = task['op'], task['tag']
    run = out / '.nuccomp-runs' / spec['id']
    if op in OPS:
        item = spec['chunks'][tag]
        names = [] if spec['replay'] else required(op, tag, item['mip_level'])
        if op == 'remap' and spec['params'].get('NUC_PATH'):
            names.append('counts.json')
        if not set(names) <= result['files'].keys():
            raise ValueError(f"missing native outputs {set(names) - result['files'].keys()}")
        box = item['bbox']
        n = math.prod(b-a for a, b in zip(box[:3], box[3:]))
        if 'counts.json' in names:
            validate_rows(json.loads((out / 'counts.json').read_text()), n)
        for name, width in [('labels.raw', 8), ('size.raw', 1)]:
            if name in names and (out / name).stat().st_size != n * width:
                raise ValueError("wrong core byte length")
    elif op == 'scan':
        count = len(json.loads((run / 'units.json').read_text())['units'])
        if result['count'] != count or count > task['fanout']['limit']:
            raise ValueError("wrong fanout")
    elif op == 'flood':
        source = Path(inputs['scan']['directory']) / '.nuccomp-runs' / spec['id'] / 'units.json'
        units = json.loads(source.read_text())
        nc._validated_unit_record(units, nc._sha256_file(source), run, units['units'][task['index']])
    elif op == 'merge':
        manifest = json.loads((out / 'manifest.json').read_text())
        nc.validate_publication_identity(manifest)
        if len(manifest['repairs']) != inputs['scan']['result']['count']:
            raise ValueError("incomplete repairs")
    elif op == 'publish':
        for name, raw in [('seg', 'labels.raw'), ('size', 'size.raw')]:
            idx = json.loads((out / (name + '.cores.json')).read_text())
            if idx != make_index(spec, inputs, 'finish', raw):
                raise ValueError("publication differs from committed inputs")
    else:
        raise ValueError("unknown task")
    return True


def _walk(spec, root, read):
    validate(spec)
    root = Path(root).resolve()
    records = {}
    if read:
        records = json.loads((root / 'records.json').read_text())
    else:
        root.mkdir(parents=True)
    extra = {}
    visited = set()

    def visit(task):
        key = task['id']
        inputs = {k: records[k] for k in task['needs']}
        directory = root / key
        if not read:
            result = execute(spec, task, inputs, directory)
            records[key] = dict(directory=str(directory), result=result)
        rec = records[key]
        if rec['directory'] != str(directory):
            raise ValueError("attempt outside run")
        verify(spec, task, inputs, directory, rec['result'])
        visited.add(key)
        if 'fanout' in task:
            fan = task['fanout']
            template = fan['template']
            children = []
            for i in range(rec['result']['count']):
                name = f"{template['id']}.{i}"
                visit(dict(template, id=name, index=i))
                children.append(name)
            extra[fan['join']] = children

    for task in spec['tasks']:
        visit(dict(task, needs=task['needs'] + extra.get(task['id'], [])))
    if visited != records.keys():
        raise ValueError("unexpected units")
    if not read:
        nc._atomic_write_json(root / 'records.json', records)
    return records


def run(spec, root):
    return _walk(spec, root, False)


def check_run(spec, root):
    return _walk(spec, root, True)
