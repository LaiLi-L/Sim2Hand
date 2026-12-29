"""Make the two Panda camera films, a motion path and a contact timeline.

Use robosuite 1.5.1, MuJoCo 3.2.3, Pillow and FFmpeg. The recording can be
opened later in Studio, or with s2h inspect <output>/<task>/state.
"""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from sim2hand.contacts import contacts
from sim2hand.examples import run_example
from sim2hand.extract import _encoder, extract
from sim2hand.storage import digest
from sim2hand.suites import ROBOSUITE, TASKS

PANDA = tuple(name for name, spec in TASKS.items() if spec.suite == ROBOSUITE)


def record(out, task, ffmpeg, *, seed=1, width=960):
    folder = out / task
    trial = run_example(task, folder, seed=seed, width=width, images=False)
    if not trial["passed"] or not trial["reached"] or trial["max_abs_qpos_error"] != 0:
        raise RuntimeError(f"Inspect the recorded trial in {folder}")
    state = folder / "state"
    events = contacts(state, folder / "contacts")
    files = {}
    # Encode directly from the replay states, with one camera in memory.
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        clips = Path(tmp) / "clips"
        export = extract(state, clips, video=True, ffmpeg=ffmpeg)
        if export["samples"] != trial["controls"] or set(export["cameras"]) != {
            "overview",
            "wrist",
        }:
            raise ValueError("Unexpected gallery cameras or sample count")
        for camera, name in (
            ("overview", task + ".mp4"),
            ("wrist", task + "-wrist.mp4"),
        ):
            shutil.copyfile(clips / (camera + ".mp4"), out / name)
            files[name] = digest(out / name)
    hz = trial["record_hz"]
    stats = dict(
        task=task,
        seed=seed,
        controls=trial["controls"],
        physics_steps=trial["physics_steps"],
        hz=hz,
        seconds=trial["controls"] / hz,
        final_success=trial["reached"],
        success_frames=trial["success_frames"],
        first_success=trial["first_success"],
        native_qpos_exact=trial["max_abs_qpos_error"] == 0,
        controller_replay=trial["controller_replay"],
        source_sha256=events["source_sha256"],
        contact_windows=events["windows"],
        files=files,
    )
    print(
        task,
        trial["samples"],
        "samples,",
        events["windows"],
        "contact windows",
        flush=True,
    )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", choices=PANDA, help="Record only the selected task")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--ffmpeg", type=Path, help="Path to a trusted FFmpeg executable"
    )
    args = parser.parse_args()
    ffmpeg = args.ffmpeg.resolve(strict=True) if args.ffmpeg else _encoder()
    args.out.mkdir(parents=True, exist_ok=False)
    selected = (args.task,) if args.task else PANDA
    results = [
        record(args.out, t, ffmpeg, seed=args.seed, width=args.width) for t in selected
    ]
    (args.out / "tasks.json").write_bytes(
        (json.dumps(results, indent=2) + "\n").encode()
    )
