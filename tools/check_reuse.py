"""Measure calibrated, sequential views on one device using a fresh render folder.

Input: a diagnostic recording from examples/isaac/portable.py. The optional mixed
case changes the middle view to 640x480 and the first view's clipping range.
"""

import argparse
from copy import deepcopy
from pathlib import Path

from sim2hand.episode import metadata
from sim2hand.inspect import require
from sim2hand.render import render, version_path
from sim2hand.storage import digest, write_json

if __package__:
    from .check_visual import audit
else:
    from check_visual import audit


def setup(scene, mixed):
    cameras = deepcopy(scene["cameras"])
    require(
        scene.get("diagnostic")
        and [c["id"] for c in cameras] == ["high", "left", "right"]
        and len({tuple(c["resolution"]) for c in cameras}) == 1,
        "Select a three-view dual Panda calibration recording",
    )
    if mixed:
        require(
            cameras[0]["resolution"] == [320, 240], "Use a 320x240 source for --mixed"
        )
        cameras[0]["clip_m"] = [0.01, 8.0]
        cameras[1]["resolution"] = [640, 480]
        cameras[1]["fx_px"] *= 2
    return cameras


def verify(source, out, mixed=False):
    meta = metadata(source)
    cameras = setup(meta["scene"], mixed)
    out.mkdir(exist_ok=False, parents=True)
    args = dict(preset="reuse", cameras=cameras, online=False)
    result = render(source, out, **args)
    checks = audit(out)
    workers = [s["worker"]["result"] for s in result["stages"] if "worker" in s]
    expected = [["high", "right"], ["left"]] if mixed else [["high", "left", "right"]]
    require(len(workers) == len(expected), "Wrong number of workers")
    for worker, views in zip(workers, expected, strict=True):
        passes = worker["passes"]
        products = worker["training_products"]
        require(
            [item["camera_ids"] for item in passes] == [[name] for name in views]
            and len(products) == 1
            and all(p["training_products"] == products for p in passes)
            and len({p["tick"] for p in passes}) == 1,
            "A worker changed products, camera order or physics tick",
        )
    require(
        len(checks["rejected"]) == 8
        and result["decoded"] == meta["samples"] * 3
        and all(
            item["alignment"]["best_lag"] == 0 for item in checks["positive"].values()
        ),
        "Unexpected calibration result",
    )
    images = version_path(out) / "images.hdf5"
    sha = digest(images)
    repeat = render(source, out, **args)
    require(
        result["render_id"] == repeat["render_id"] == checks["render_id"]
        and result["released_cache_bytes"] > 0
        and repeat["released_cache_bytes"] == 0
        and not list((out / "cache").glob("*.hdf5"))
        and repeat["decoded"] == result["decoded"]
        and all(s.get("reused") and "worker" not in s for s in repeat["stages"])
        and sha == digest(version_path(out) / "images.hdf5")
        and metadata(source)["trajectory_sha256"] == meta["trajectory_sha256"],
        "A repeated render did not reuse the intact publication",
    )
    receipt = dict(
        render_id=result["render_id"],
        images_sha256=sha,
        trajectory_sha256=meta["trajectory_sha256"],
        decoded=result["decoded"],
        released_cache_bytes=result["released_cache_bytes"],
        repeat_workers=0,
        views_by_worker=expected,
        resolutions={c["id"]: c["resolution"] for c in cameras},
        calibration={
            name: {
                key: item["alignment"][key]
                for key in ("best_lag", "eligible", "p95_px")
            }
            for name, item in checks["positive"].items()
        },
        rejected=sorted(checks["rejected"]),
    )
    write_json(out / "calibration.json", receipt)
    print(
        "Calibration passed",
        receipt["decoded"],
        "images,",
        len(workers),
        "worker(s). Repeat used no Kit worker.",
    )
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New render directory")
    parser.add_argument("--mixed", action="store_true")
    verify(**vars(parser.parse_args()))
