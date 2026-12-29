"""Verify both camera views against the replayable Panda gallery recordings."""

import json
from pathlib import Path
import shutil

from sim2hand.episode import metadata
from sim2hand.storage import digest
from sim2hand.suites import ROBOSUITE, TASKS

PANDA = tuple(k for k, v in TASKS.items() if v.suite == ROBOSUITE)
MEDIA = Path(__file__).resolve().parents[1] / "docs/media"


def checked(folder, media=MEDIA, *, copy=False):
    stats = json.loads((folder / "tasks.json").read_bytes())
    tasks = [row["task"] for row in stats]
    if (
        not tasks
        or len(set(tasks)) != len(tasks)
        or not set(tasks) <= set(PANDA)
        or (copy and tuple(tasks) != PANDA)
    ):
        raise ValueError("Choose the matching Panda recordings from gallery.py")
    files = []
    sources = []
    for row in stats:
        task = row["task"]
        state = folder / task / "state"
        meta = metadata(state)
        if (
            not row["final_success"]
            or not row["native_qpos_exact"]
            or meta["scene"]["task"] != task
            or meta["trajectory_sha256"] != row["source_sha256"]
            or meta["samples"] != row["controls"]
            or meta["scene"]["clock"]["hz"] != row["hz"]
            or row["hz"] != TASKS[task].record_hz
        ):
            raise ValueError(f"Recording mismatch for {task}")
        for dest in (media / f"{task}.mp4", media / "tasks" / f"{task}-wrist.mp4"):
            file = folder / dest.name
            checksum = row["files"][file.name]
            if digest(file) != checksum or (not copy and digest(dest) != checksum):
                raise ValueError(f"Use the matching {dest.name} from gallery.py")
            files.append((file, dest))
        sources.append((task, state, TASKS[task].target[1], row["hz"]))
    if copy:
        (media / "tasks").mkdir(parents=True, exist_ok=True)
        for src, dest in files:
            shutil.copyfile(src, dest)
        shutil.copyfile(folder / "tasks.json", media / "tasks.json")
    return sources


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gallery", type=Path, help="Complete gallery.py output")
    p.add_argument("--out", type=Path, default=MEDIA)
    args = p.parse_args()
    checked(args.gallery, args.out, copy=True)
