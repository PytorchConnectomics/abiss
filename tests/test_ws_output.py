"""Exercise label widths and chunk faces through the native file formats."""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def check_labels(binary, precision):
    limit = 2**32 - 1
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # Two pairs of voxels share a contact exactly at the second threshold.
        aff = [0.0] * (6 * 3 * 3 * 3)
        aff[26:29] = [1, 0.5, 1]
        (root / "aff").write_bytes(struct.pack("162" + precision, *aff))
        cmd = [binary, "param", "aff", ".9", ".1", "3", "0"]
        for tag, fmt, flags in [("wide", "Q", []), ("small", "I", ["--seg-dtype=uint32"])]:
            (root / "param").write_text(f"6 3 3 1 1 1 1 1 1 {limit - 2}")
            subprocess.run([*cmd, tag, "max", ".4", ".5", *flags], cwd=root, check=True)
            merged = (root / f"seg_{tag}_0.data").read_bytes()
            split = (root / f"seg_{tag}_1.data").read_bytes()
            assert struct.unpack("4" + fmt, merged) == (limit - 1,) * 4
            assert struct.unpack("4" + fmt, split) == (limit - 1,) * 2 + (limit,) * 2
            assert (root / f"counts_{tag}_1.data").read_bytes() == struct.pack("4Q", limit - 1, 2, limit, 2)

        for bits, fmt in [(32, "I"), (64, "Q")]:
            tag = f"overflow{bits}"
            last = 2**bits - 1
            (root / "param").write_text(f"6 3 3 1 1 1 1 1 1 {last - 1}")
            result = subprocess.run([*cmd, tag, ".4", ".5", f"--seg-dtype=uint{bits}"], cwd=root)
            assert result.returncode == 3
            assert (root / f"seg_{tag}_0.data").read_bytes() == struct.pack("4" + fmt, *([last] * 4))
            assert not (root / f"seg_{tag}_1.data").exists()

        (root / "aff").write_bytes(b"")
        assert subprocess.run([*cmd, "short"], cwd=root).returncode == 4
        assert not (root / "seg_short.data").exists()


def check_faces(binary, precision):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "param").write_text("2 2 2 0 1 1 1 1 1 4 4 0 0 100")
        (root / "counts.data").write_bytes(struct.pack("8Q", 10, 10, 20, 10, 30, 10, 40, 10))
        (root / "aff_b.data").write_bytes(struct.pack("4" + precision, .99, .7, .99, .7))
        for face, ids in {
            "fi": (10, 10, 20, 20), "fo": (10, 0, 20, 0),
            "bi": (30, 40, 30, 40), "bo": (30, 0, 30, 0),
            "i_0_test": (10, 10, 20, 20), "o_0_test": (10, 0, 20, 0),
        }.items():
            (root / f"seg_{face}.data").write_bytes(struct.pack("4Q", *ids))
        subprocess.run([binary, "param", ".95", ".05", "5", "0", "test"], cwd=root, check=True)
        assert (root / "seg_i_0_test.data").read_bytes() == struct.pack("4Q", 30, 30, 30, 30)
        assert (root / "seg_o_0_test.data").read_bytes() == struct.pack("4Q", 30, 0, 30, 0)


if __name__ == "__main__":
    _, ws, ws64, ws2, precision = sys.argv
    check_labels(ws, precision)
    check_labels(ws64, precision)
    check_faces(ws2, precision)
