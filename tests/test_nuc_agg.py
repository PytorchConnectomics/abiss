#!/usr/bin/env python3
"""Exercise the nucleus veto through the compiled mean-edge binary."""

from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def wire(sid, state, nucleus_id=0, count=0, total=0):
    return struct.pack("<QBIQQ", sid, state, nucleus_id, count, total)


def run_case(binary, records, sizes=(100, 100), pairs=((100, 200),)):
    with tempfile.TemporaryDirectory(prefix="abiss-nuc-agg-") as name:
        path = Path(name)
        (path / "input_rg.data").write_bytes(
            b"".join(struct.pack("<QQfQ", a, b, 407.4, 420) for a, b in pairs)
        )
        (path / "frozen.data").write_bytes(b"")
        counts = b"".join(struct.pack("<QQQQ", a, sizes[0], b, sizes[1]) for a, b in pairs)
        (path / "ns.data").write_bytes(counts)
        (path / "ongoing_semantic_labels.data").write_bytes(b"")
        (path / "ongoing_nuclei_labels.data").write_bytes(b"".join(records))
        (path / "ongoing_seg_size.data").write_bytes(counts)
        result = subprocess.run(
            [str(binary), "0.25", "input_rg.data", "frozen.data", "ns.data"],
            cwd=path,
            text=True,
            capture_output=True,
        )
        if result.returncode:
            raise AssertionError(
                f"agg exited {result.returncode}\nstdout:\n{result.stdout}"
                f"\nstderr:\n{result.stderr}"
            )
        cuts = (path / "nuc_cuts.data").read_bytes()
        remaps = (path / "remap.data").read_bytes()
        return cuts, remaps


def main():
    binary = Path(sys.argv[1]).resolve()
    proper_1 = wire(100, 1, 1, 100, 100)
    proper_2 = wire(200, 1, 2, 100, 100)
    same_1 = wire(200, 1, 1, 100, 100)
    conflict = wire(100, 2, 0, 0, 100)

    cuts, remaps = run_case(binary, [proper_1, proper_2])
    assert len(cuts) == 16 and set(struct.unpack("<QQ", cuts)) == {100, 200}
    assert remaps == b""

    cuts, remaps = run_case(binary, [proper_1, same_1])
    assert cuts == b"" and len(remaps) == 16

    cuts, remaps = run_case(binary, [proper_1])
    assert cuts == b"" and len(remaps) == 16

    # A tagged component must remain the representative even when it is the
    # smaller side.  Otherwise the same global untagged watershed id can
    # absorb different nucleus owners in separate atomic chunks and collide
    # before the parent RAG veto gets a chance to run.
    cuts, remaps = run_case(binary, [proper_1], sizes=(1, 100))
    assert cuts == b"" and struct.unpack("<QQ", remaps) == (200, 100)

    cuts, remaps = run_case(binary, [wire(200, 1, 1, 100, 100)], sizes=(100, 1))
    assert cuts == b"" and struct.unpack("<QQ", remaps) == (100, 200)

    cuts, remaps = run_case(binary, [conflict, proper_2])
    assert len(cuts) == 16 and remaps == b""

    cuts, remaps = run_case(binary, [])
    assert cuts == b"" and len(remaps) == 16

    pairs = [(100, 200), (300, 400)]
    cuts, remaps = run_case(binary, [], pairs=pairs)
    assert not cuts
    assert sorted(tuple(sorted(edge)) for edge in struct.iter_unpack("<QQ", remaps)) == pairs
    print("test_nuc_agg: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
