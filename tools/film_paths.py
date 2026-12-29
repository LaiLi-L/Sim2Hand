"""Build the gallery's offline 3D paths from the recordings used by each film.

Run once per simulator environment with a shared --out file. Supply the directories
used to make the films, with one <task>/state recording for each MuJoCo example.
"""

import argparse
from contextlib import closing
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from check_films import recordings
from sim2hand.examples import PATH_TARGETS
from sim2hand.motion import path_page, save_trace
from film_panda import checked

ROOT = Path(__file__).resolve().parents[1]
GYM = {
    "Reacher-v5": ("body", "fingertip"),
    "InvertedDoublePendulum-v5": ("site", "tip"),
    "Swimmer-v5": ("body", "torso"),
}
ROBOTS = {
    "FetchPickAndPlace-v4": ("object", "object0:joint"),
    "FetchPush-v4": ("object", "object0:joint"),
    "FetchSlide-v4": ("object", "object0:joint"),
    "FetchReach-v4": ("site", "robot0:grip"),
    "HandReach-v3": ("site", "robot0:S_thtip"),
}


def payload(page):
    return json.loads(page.split('id="data">', 1)[1].split("</script>", 1)[0])


def build(args, work, paths, *, visit=None):
    films = {task: (hz, n, breaks) for task, hz, n, _, breaks in recordings()}

    def add(task, path, kind, name, *, model=None):
        target_model = model if kind in ("body", "site") else None
        info, page = save_trace(path, work / task, model=target_model, **{kind: name})
        data = payload(page)
        hz, n, breaks = films[task]
        samples = [s["rows"][0][0] for s in data["segments"]]
        if (
            samples != [0, *breaks]
            or sum(len(s["rows"]) for s in data["segments"]) != n
        ):
            raise ValueError(f"Need every measured sample for {task}")
        if sum(info["segment_distance_m"].values()) <= 1e-6:
            raise ValueError(f"Choose a moving target for {task}")
        if visit:
            visit(task, path, model, data)
        paths[task] = data
        print(task, name, n, "samples at", hz, "Hz")

    if args.native:
        for task, target in PATH_TARGETS.items():
            add(task, args.native / task / "state", *target)
    if args.gym or args.robotics:
        import gymnasium as gym

        if args.robotics:
            import gymnasium_robotics

            gym.register_envs(gymnasium_robotics)
        for root, tasks in ((args.gym, GYM), (args.robotics, ROBOTS)):
            if not root:
                continue
            for task, (kind, name) in tasks.items():
                state = root / task / "state"
                if kind == "object" and not visit:
                    add(task, state, kind, name)
                else:
                    with gym.make(task) as env:
                        add(task, state, kind, name, model=env.unwrapped.model)
    if args.control:
        example = runpy.run_path(str(ROOT / "examples/mujoco/control.py"))
        for task, (_, _, target) in example["TASKS"].items():
            run = args.control / task
            result = json.loads((run / "result.json").read_bytes())
            with closing(example["load"](task, result["seed"])) as env:
                env.reset()
                add(task, run / "state", *target, model=env.physics.model.ptr)
    if args.handover:
        folder = work / "panda"
        folder.mkdir()
        with ZipFile(args.handover) as sample:
            for name in ("manifest.json", "trajectory.hdf5"):
                (folder / name).write_bytes(sample.read("panda/" + name))
        add("Handover", folder, "object", "Amber")
    if args.tower:
        add("tower", args.tower, "object", "Teal")
    if args.desk:
        add("desk", args.desk, "object", "Target")
    for directory in args.gallery:
        for task, state, body, _ in checked(directory):
            add(task, state, "object", body)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "gym", "robotics", "control", "desk", "tower"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--gallery", type=Path, action="append", default=[])
    p.add_argument("--handover", type=Path, help="Path to panda-sample.zip")
    p.add_argument("--out", type=Path, default=ROOT / "docs/media/tasks/paths.html")
    args = p.parse_args()
    paths = {}
    if args.out.is_file():
        paths = payload(args.out.read_text(encoding="utf-8"))["paths"]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        build(args, Path(tmp), paths)
    if not paths:
        p.error("Choose at least one set of recordings")
    ordered = sorted(paths, key=lambda k: (k != "flight", k.casefold()))
    args.out.write_bytes(path_page({"paths": {k: paths[k] for k in ordered}}).encode())
    print(len(paths), "paths saved")


if __name__ == "__main__":
    main()
