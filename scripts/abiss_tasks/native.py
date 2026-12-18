"""One native operation per scratch tree. Inputs never alias mutable output paths."""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .cores import write_index
from .planning import SCRIPTS

OPS = {'ws': ('atomic_chunk_ws', 'composite_chunk_ws'), 'remap': ('remap_chunk_ws',),
       'mean': ('atomic_chunk_me', 'composite_chunk_me'), 'finish': ('remap_chunk_agg',)}


def required(op, tag, parent):
    if op == 'ws':
        files = [f'ws/dend/{tag}.tar.zst']
        if parent:
            files.extend(f'ws/remap/done_{k}_{tag}.data' for k in ('pre', 'post'))
        else:
            files.append(f'ws/seg/seg_{tag}.data.zst')
        return files
    if op == 'mean':
        return [f'agg/scratch/{tag}.tar.zst', f'agg/remap/done_{tag}.data',
                f'agg/remap/size_{tag}.data']
    if op == 'finish':
        return ['labels.raw', 'size.raw']
    return ['labels.raw', f'ws/chunkmap/chunkmap_{tag}.data.zst']


def _link_inputs(stage, op, inputs):
    # Descendant tarballs, ancestor slices or +XYZ chunkmaps, as appropriate.
    for ref in inputs.values():
        for name in ref['result']['files']:
            if not name.startswith(('ws/', 'agg/')):
                continue
            if op in ('ws', 'mean') and not name.endswith('.zst'):
                continue
            if op in ('remap', 'finish') and not ('/remap/' in name or '/seg/' in name):
                continue
            dest = stage / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(Path(ref['directory']) / name)


def native(plan, task, inputs, out):
    tag, op = task['tag'], task['op']
    chunk = plan['chunks'][tag]
    script = OPS[op][int(chunk['mip_level'] > 0)]
    p = dict(plan['params'])
    if any(c.isspace() for c in str(out) + str(SCRIPTS)):
        raise ValueError("the native shell scripts require paths without whitespace")
    with tempfile.TemporaryDirectory(dir=out) as work:
        tmp = Path(work)
        home = tmp / 'home'
        home.mkdir()
        (home / 'scripts').symlink_to(SCRIPTS)
        (home / 'build').symlink_to(plan['build'])
        scratch = tmp / 'scratch'
        maps = scratch / 'ws' / 'chunkmap'
        maps.mkdir(parents=True)
        _link_inputs(scratch, op, inputs)
        (tmp / 'config.sh').touch()
        (tmp / f'{tag}.json').write_text(json.dumps(chunk))
        ws = tmp / 'ws.cores.json'
        p.update(WS_PATH=str(ws), SEG_PATH=str(tmp / 'seg'))
        if op in ('mean', 'finish') and not chunk['mip_level']:
            write_index(ws, plan, inputs, 'remap')
            if 'merge' in inputs:
                repair = Path(inputs['merge']['directory'])
                p.update(NUC_COMPETITION_MANIFEST=str(repair / 'manifest.json'),
                         WS_MANIFEST=str(repair / 'watershed.cores.json'))
        (tmp / 'param').write_text(json.dumps(p))
        env = {k: v for k, v in os.environ.items() if k in
               ('PATH', 'HOME', 'LD_LIBRARY_PATH', 'PYTHONPATH', 'LANG', 'LC_ALL')}
        for key, value in p.items():
            if key.startswith(('AGG_', 'WS_', 'ABISS_NUC_', 'REMAP_SIZE_MAP_')):
                env[key] = str(value)
        env.update(WORKER_HOME=str(home), AIRFLOW_TMP_DIR=work, SECRETS=work,
                   STAGE='ws' if op in ('ws', 'remap') else 'agg',
                   CHUNKMAP_INPUT=maps.as_uri(), CHUNKMAP_OUTPUT=str(maps),
                   IO_SCRATCH_PATH=str(scratch), SCRATCH_PATH=scratch.as_uri(),
                   DOWNLOAD_CMD='cp', UPLOAD_CMD='cp -r', OVERLAP='0', PARANOID='0',
                   CHUNKED_AGG_OUTPUT='0', SEG_PATH=p['SEG_PATH'], ABISS_UNIT_OUTPUT=str(out),
                   PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   ABISS_AFF_DTYPE=p.get('ABISS_AFF_DTYPE', 'float32'))
        cpu = sorted(os.sched_getaffinity(0))
        cmd = ['taskset', '-c', str(cpu[os.getpid() % len(cpu)]),
               'bash', str(SCRIPTS / (script + '.sh')), str(tmp / f'{tag}.json')]
        with (out / 'native.log').open('w') as log:
            subprocess.run(cmd, cwd=tmp, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        for file in scratch.rglob('*'):
            if not file.is_symlink() and file.is_file():
                dest = out / file.relative_to(scratch)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(file, dest)
