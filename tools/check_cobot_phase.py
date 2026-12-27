"""Check timing with held frames in deliberately non-sequential order and a command pulse."""

import argparse
from pathlib import Path

from sim2hand.compat import compat_version, inspect_compat
from sim2hand.runtime import launch
from sim2hand.storage import write_json


def main():
    p = argparse.ArgumentParser()
    for name in ("output", "original", "assets", "mdl"):
        p.add_argument(name, type=Path)
    p.add_argument("--camera", action="append")
    args = p.parse_args()
    d = args.output.resolve()
    version = compat_version(d)
    report = inspect_compat(d)
    for name in args.camera or report["cameras"]:
        if name not in report["cameras"]:
            raise ValueError("Unknown rendered camera")
        job = dict(
            mode="cobot_probe",
            assets=str(args.assets.resolve()),
            mdl=str(args.mdl.resolve()),
            original=str(args.original.resolve()),
            source=str(version / "native.hdf5"),
            rendered=str(version / "images.hdf5"),
            specs=[dict(id=name, resolution=[320, 240])],
        )
        run = launch(job, d / "logs")
        write_json(d / (name + "-timing.json"), run["result"])
        print(name, run["result"]["summary"], flush=True)


if __name__ == "__main__":
    main()
