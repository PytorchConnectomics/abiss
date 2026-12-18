"""Local tests. No service, secrets or release data."""
import json
from pathlib import Path

import numpy as np
import pytest

import abiss_tasks as tasks
import nucleus_competition as nc
from abiss_tasks.support import count_core, reduce_counts


def test_support():
    ws = np.arange(23 * 7 * 6, dtype=np.uint64).reshape(23, 7, 6) % 5 + (1 << 60)
    ws[::7] = 0
    nuc = np.arange(4 * 3 * 2, dtype=np.uint16).reshape(4, 3, 2) % 4
    case = (4, 3, 6), (0, 0, -1)
    box = (0, 0, 0, *ws.shape)
    stats = nc.scan_nucleus_geometry(nuc, box, *case)
    ref = nc.nucleus_segment_histograms(nuc, ws, stats, *case)
    parts = {}
    for a, b in [(0, 11), (11, 23)]:
        parts[str(a)] = count_core(ws[a:b], (a, 0, 0), nuc, *case, slab=2)
    assert reduce_counts(parts, reversed(list(parts.items())), stats, case[0]) == ref
    with pytest.raises(ValueError, match="missing"):
        reduce_counts(parts, [], stats, case[0])
    with pytest.raises(ValueError, match="duplicate"):
        reduce_counts(parts, list(parts.items()) * 2, stats, case[0])
    assert count_core(ws, (0, 0, 0), nuc * 0, *case) == []


def fixture(root, contact):
    import h5py

    shape = (8, 10, 16)
    nuc = np.zeros(shape, dtype=np.uint16)
    if contact:
        nuc[2:6, 2:6, 3:6] = 1
        nuc[2:6, 2:6, 10:13] = 2
    params = dict(BBOX=[0, 0, 0, *shape[::-1]], CHUNK_SIZE=[8, 10, 8],
                  NUC_VOXEL_SIZE_ZYX_NM=[10, 10, 10], NUC_COMPETITION_FACTOR=1,
                  AFF_RESOLUTION=0, NUC_MAX_UNITS=2)
    for key, array in [('WS_PATH', np.full(shape, 79, np.uint64)),
                       ('NUC_PATH', nuc), ('AFF_PATH', np.ones((3, *shape), np.float32))]:
        path = root / (key + '.h5')
        with h5py.File(path, 'w') as h:
            h.create_dataset('main', data=array)
        params[key] = str(path) + '::main'
    return params


@pytest.mark.parametrize("contact", [False, True])
def test_replay(tmp_path, contact):
    p = fixture(tmp_path, contact)
    plan = tasks.plan(p, replay=True)
    assert plan == tasks.plan(p, replay=True)
    records = tasks.run(plan, tmp_path / 'run')
    assert ('flood.0' in records) == contact
    manifest = Path(records['merge']['directory']) / 'manifest.json'
    assert json.loads(manifest.read_text())['zero_repairs'] == (not contact)
    tasks.check_run(plan, tmp_path / 'run')
    manifest.write_text('{}')
    with pytest.raises(ValueError):
        tasks.check_run(plan, tmp_path / 'run')


def native_params(root):
    import h5py

    p = fixture(root, True)
    del p['WS_PATH']
    # Two anchors in the same native WS core. The second core exercises the halo.
    with h5py.File(root / 'NUC_PATH.h5', 'r+') as h:
        h['main'][:] = 0
        h['main'][2:6, 2:6, 1:3] = 1
        h['main'][2:6, 2:6, 5:7] = 2
    p.update(WS_HIGH_THRESHOLD=0.8, WS_LOW_THRESHOLD=0.25, WS_SIZE_THRESHOLD=1,
             WS_DUST_THRESHOLD=1, AGG_THRESHOLD=0.5, REMAP_SIZE_MAP_THRESHOLD=1)
    return p


def test_reject_disabled_size_extraction(tmp_path):
    params = native_params(tmp_path)
    (tmp_path / 'CMakeCache.txt').write_text('EXTRACT_SIZE:BOOL=OFF\n')
    with pytest.raises(ValueError, match="EXTRACT_SIZE"):
        tasks.plan(params, build=tmp_path)


def test_odd_clipped_tree_and_halo(tmp_path, monkeypatch):
    import abiss_tasks.planning as planning

    monkeypatch.setattr(planning, "identity", lambda *args: {})
    p = native_params(tmp_path)
    p.update(BBOX=[0, 0, 0, 19, 16, 9])
    plan = tasks.plan(p)
    by_id = {t['id']: t['needs'] for t in plan['tasks']}
    assert len(by_id['ws.1_1_0_0']) == 4
    assert by_id['ws.2_0_0_0'] == ['ws.1_0_0_0', 'ws.1_1_0_0']
    assert len(by_id['mean.0_0_0_0']) == 9
    assert by_id['mean.0_2_1_1'] == ['remap.0_2_1_1', 'merge']
    assert by_id['remap.0_2_1_1'] == ['ws.0_2_1_1', 'ws.1_1_0_0', 'ws.2_0_0_0']
    assert plan['chunks']['0_2_1_1']['bbox'] == [16, 10, 8, 19, 16, 9]
    p.pop('NUC_PATH')
    assert 'scan' not in {t['id'] for t in tasks.plan(p)['tasks']}


def test_identity_and_pins(tmp_path):
    p = fixture(tmp_path, False)
    s = tasks.plan(p, replay=True)
    s['tasks'][0]['needs'].append('merge')
    with pytest.raises(ValueError, match="identity"):
        tasks.validate(s)
    s = tasks.plan(p, replay=True)
    (tmp_path / 'NUC_PATH.h5').write_bytes(b'changed')
    with pytest.raises(ValueError, match="identity"):
        tasks.validate(s)


def test_native_with_repair(tmp_path):
    import os
    from volume_backends import open_volume

    build = os.getenv("ABISS_TEST_BUILD")
    if not build:
        pytest.skip("set ABISS_TEST_BUILD to a native build with EXTRACT_SIZE enabled")
    spec = tasks.plan(native_params(tmp_path), build=build)
    records = tasks.run(spec, tmp_path / "standalone")
    assert records == tasks.check_run(spec, tmp_path / "standalone")
    assert 'flood.0' in records
    root = Path(records['publish']['directory'])
    seg = open_volume(root / "seg.cores.json")[0:16, 0:10, 0:8]
    assert seg.shape == (16, 10, 8, 1)
    assert seg[1, 3, 3, 0] != seg[5, 3, 3, 0]
    assert np.all(seg > 0)
    size = open_volume(root / "size.cores.json")[0:16, 0:10, 0:8]
    # Every nonzero segment has at least one voxel. Missing owner sizes would
    # otherwise default to zero and cause a real segment to be removed.
    assert not size.any()


def test_self_consistent_invalid_records(tmp_path):
    spec = tasks.plan(fixture(tmp_path, True), replay=True)
    task = spec['tasks'][0]
    out = tmp_path / 'bad'
    receipt = tasks.execute(spec, task, {}, out)
    for bad in [[[1, 1, 641]], [[1, 1, 1], [1, 1, 1]], [[1, -1, 4]],
                [[1, 3, 0.5]], [[1, 1]], [[1, 2, 1], [1, 1, 1]]]:
        (out / 'counts.json').write_text(json.dumps(bad))
        receipt['files'] = tasks._files(out)
        with pytest.raises(ValueError, match='support'):
            tasks.verify(spec, task, {}, out, receipt)


def test_index_pins_winner(tmp_path):
    spec = tasks.plan(fixture(tmp_path, True), replay=True)
    key = 'finish.0_0_0_0'
    task = dict(id="publish", op="publish", tag=None, needs=[key])
    source = dict(unit=key, plan=spec["id"], files={'labels.raw': 'a'*64, 'size.raw': 'b'*64})
    inputs = {key: dict(directory=str(tmp_path / "winner"), result=source)}
    out = tmp_path / "publication"
    rec = tasks.execute(spec, task, inputs, out)
    path = out / "seg.cores.json"
    path.write_text(path.read_text().replace('winner', 'loser'))
    rec["files"] = tasks._files(out)
    with pytest.raises(ValueError, match="publication"):
        tasks.verify(spec, task, inputs, out, rec)
