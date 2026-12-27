"""Compare the same scripted Isaac host with and without an attached recorder."""

import argparse
import json
from pathlib import Path

from sim2hand import Config
from sim2hand.bench import read
from sim2hand.evidence import compare_motion
from sim2hand.inspect import require
from sim2hand.storage import write_json


def request(folder):
    run = read(folder / "capture.json")
    job = read(folder / "logs" / Path(run["jobdir"]).name / "request.json")
    require(
        run["ok"]
        and job["mode"] == "capture"
        and not any(
            job.get(k)
            for k in ("specs", "keyboard", "intents", "diagnostic", "save_preview")
        ),
        "Use a completed scripted state capture without live cameras or --save-preview",
    )
    return job


def compare(reference, candidate):
    recorded, bare = request(reference), request(candidate)
    require(
        not recorded["bare"]
        and bare["bare"]
        and not (candidate / "trajectory.hdf5").exists()
        and Config(**recorded["config"]) == Config(**bare["config"])
        and all(
            recorded.get(key, default) == bare.get(key, default)
            for key, default in (
                ("variant", "desk"),
                ("seed", 1),
                ("steps", None),
                ("camera_width", 320),
                ("fixed_preview", False),
                ("shuttle", False),
                ("visible", None),
                ("graphics", None),
                ("version", None),
                ("gpu_uuid", None),
            )
        ),
        "Mismatched host, seed, script or recorder mode",
    )
    result = compare_motion(reference, candidate)
    require(
        result["controls"] == recorded["steps"]
        and result["steps"] == 2 * recorded["steps"],
        "Host trace is incomplete",
    )
    return result


def rerun(attached, bare):
    from sim2hand.workflow import collect

    require(not bare.exists(), "Choose a new directory for the bare run")
    job = request(attached)
    require(not job["bare"], "Provide an attached episode first")
    collect(
        bare,
        config=Config(**job["config"]),
        steps=job["steps"],
        variant=job["variant"],
        seed=job["seed"],
        width=job.get("camera_width", 320),
        fixed_preview=job.get("fixed_preview", False),
        shuttle=job.get("shuttle", False),
        reserve=job["reserve_mib"],
        disk=job["disk_mib"],
        graphics=job["graphics"],
        bare=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("attached", type=Path)
    p.add_argument("bare", type=Path)
    p.add_argument(
        "--run", action="store_true", help="Recreate the host with recording disabled"
    )
    args = p.parse_args()
    if args.run:
        rerun(args.attached, args.bare)
    check = compare(args.attached, args.bare)
    write_json(args.bare / "comparison.json", check)
    print(json.dumps(check, indent=2))
    raise SystemExit(0 if check["pass"] else 1)
