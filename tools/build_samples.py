"""Rebuild the offline exercises from the two recorded release samples.

Only named data and video files are copied. The HTML, split indices and
checksums are rebuilt from local evidence. No simulator runtime is required.
"""

from __future__ import annotations

import argparse
import base64
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from sim2hand import __version__
from sim2hand.inspect import require
from sim2hand.windows import windows

HERE = Path(__file__).resolve().parent


def sources():
    for name in ("reacher", "handover"):
        for rel in (
            "state/manifest.json",
            "state/trajectory.hdf5",
            "path/index.html",
            "path/path.csv",
            "path/trace.json",
            "video/columns.json",
            "video/index.html",
            "video/trajectory.npz",
        ):
            yield name + "/" + rel
    for name in (
        "contacts.csv",
        "contacts.json",
        "index.html",
        "ticks.csv",
        "windows.csv",
    ):
        yield "handover/contacts/" + name
    for view in ("front", "detail"):
        yield "handover/video/" + view + ".mp4"
    yield "reacher/transitions.npz"
    for episode in range(4):
        for view in ("top", "detail"):
            yield f"reacher/video/{view}.part-{episode:06d}.mp4"


def fields(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def preview(root):
    rows = fields(root / "reacher/path/path.csv")
    reach = []
    for a, b in zip(rows[:50], rows[50:100], strict=True):
        ta = float(a["time_s"]) - float(rows[0]["time_s"])
        tb = float(b["time_s"]) - float(rows[50]["time_s"])
        require(
            a["segment"] == "0" and b["segment"] == "1" and abs(ta - tb) < 1e-7,
            "Reacher episode times disagree",
        )
        poses = [[float(r[k + "_m"]) for k in "xyz"] for r in (a, b)]
        reach.append(
            [
                int(a["sample"]),
                int(b["sample"]),
                round(ta, 8),
                round(1000 * math.dist(*poses), 7),
            ]
        )
    require(
        len(rows) == 200 and max(range(50), key=lambda i: reach[i][-1]) == 18,
        "Unexpected Reacher path",
    )
    contacts = json.loads((root / "handover/contacts/contacts.json").read_bytes())
    ticks = fields(root / "handover/contacts/ticks.csv")
    active = {}
    for row in fields(root / "handover/contacts/contacts.csv"):
        if row["substep"] != "2":
            continue
        obj, key = contacts["channels"][int(row["channel"])]
        if obj == "Amber" and key != "table":
            active.setdefault(int(row["source"]), set()).add(key)
    with np.load(root / "handover/video/trajectory.npz", allow_pickle=False) as data:
        arm = []
        for row, t in zip(data["samples_source"], data["samples_time"], strict=True):
            tick = ticks[2 * row + 1]
            require(
                int(tick["source"]) == row and abs(float(tick["time_s"]) - t) < 1e-6,
                "Physics log and video time disagree",
            )
            keys = active.get(row, set())
            require(keys <= {"L1", "L2", "R1", "R2"}, "Unknown contact channel")
            arm.append(
                [
                    int(row),
                    round(float(t), 9),
                    int(bool(keys & {"L1", "L2"})),
                    int(bool(keys & {"R1", "R2"})),
                ]
            )
    require(len(arm) == 300 and arm[80][2:] == [1, 1], "Expected a shared grasp")
    with np.load(root / "reacher/transitions.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["episode"], np.repeat(np.arange(4), 50))
        np.testing.assert_array_equal(data["step"], np.tile(np.arange(50), 4))
        actions = data["action"].astype(float).round(7).tolist()
    return dict(reach=reach, arm=arm, actions=actions)


def build(source, archive):
    from release import _write_archive, scan

    source = source.resolve(strict=True)
    with TemporaryDirectory(dir=archive.parent) as tmp:
        root = Path(tmp)
        for name in sources():
            path = source / name
            require(
                path.resolve(strict=True) == path and path.is_file(),
                "Unexpected sample link",
            )
            (root / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(path, root / name)
        result = windows(
            root / "reacher/transitions.npz",
            frames=root / "reacher/state",
            holdout=3,
            out=root / "reacher/windows",
        )
        require(
            (result["train"], result["evaluation"]) == (123, 41),
            "Unexpected Reacher split",
        )
        result = windows(
            root / "handover/video/trajectory.npz", out=root / "handover/windows"
        )
        require(
            (result["train"], result["evaluation"]) == (1191, 0),
            "Unexpected handover split",
        )
        result = windows(
            root / "reacher/transitions.npz",
            frames=root / "reacher/state",
            holdout=3,
            image_history=True,
            out=root / "reacher/vision",
        )
        require(
            (result["train"], result["evaluation"]) == (120, 40),
            "Unexpected camera-aligned Reacher split",
        )
        result = windows(
            root / "handover/video/trajectory.npz",
            image_history=True,
            out=root / "handover/vision",
        )
        require(
            (result["train"], result["evaluation"]) == (296, 0),
            "Unexpected camera-aligned handover split",
        )
        data = json.dumps(preview(root), separators=(",", ":"), allow_nan=False)
        logo = (HERE.parent / "docs/media/logo.svg").read_text(encoding="utf-8")
        template = (HERE / "sample_lab.html").read_text(encoding="utf-8")
        text = template.replace("__DATA__", data).replace("__LOGO__", logo)
        code = text.split("<script>", 1)[1].split("</script>", 1)[0]
        check = base64.b64encode(sha256(code.encode()).digest()).decode()
        (root / "index.html").write_bytes(text.replace("__DIGEST__", check).encode())
        shutil.copyfile(HERE / "read_samples.py", root / "read_samples.py")
        shutil.copyfile(HERE.parent / "LICENSE", root / "LICENSE")
        payload = {
            p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()
        }
        lines = []
        for key, p in sorted(payload.items()):
            content = p.read_bytes()
            scan(key, content)
            lines.append(sha256(content).hexdigest() + "  " + key + "\n")
        sums = root / "SHA256SUMS"
        sums.write_bytes("".join(lines).encode("ascii"))
        payload["SHA256SUMS"] = sums
        _write_archive(archive, payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Extracted sample pack with handover and reacher"
    )
    parser.add_argument("--out", type=Path, default=Path("dist"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    archive = args.out / f"Sim2Hand-{__version__}-samples.zip"
    build(args.source, archive)
    print(archive, archive.stat().st_size)
