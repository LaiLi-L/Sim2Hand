"""Build one offline viewport / RGB comparison. No Kit and no web server required."""

import base64
import json
from pathlib import Path, PureWindowsPath

import h5py
import numpy as np

from .adapters.isaac.handover import PER_PASS, PROFILE as PANDA, transfer
from .episode import metadata
from .inspect import decode, require
from .render import identity, inspect_render, version_path
from .results import csv_rows
from .storage import digest
from .pages import page_template


PREVIEW_LIMIT = 180


def b64(data):
    return base64.b64encode(data).decode("ascii")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _capture_file(src, *names):
    path = src.joinpath(*names)
    require(path.is_file() and path.resolve() == path, "Missing or linked capture file")
    return path


def _telemetry_file(src, jobdir):
    # A recording may move between Windows and Linux. Only use the job name.
    folder = PureWindowsPath(jobdir).name
    require(folder.startswith("capture-") and ":" not in folder, "Invalid capture job")
    return _capture_file(src, "logs", folder, "telemetry.csv")


def image_sources(src, capture, recipe, streams):
    """Distinguish cameras allocated at capture from the live JPEGs actually reused."""
    names = {"high", "left", "right"}
    requested = capture["result"].get("camera_ids", [])
    cameras = set(requested)
    kept = recipe.get("live", {})
    require(
        cameras <= names
        and len(cameras)
        == len(requested)
        == len(capture["result"]["training_products"])
        and isinstance(kept, dict)
        and set(kept) <= cameras,
        "The recorded and reused camera lists disagree",
    )
    modes = {
        0: ("serial", "parallel", "reuse"),
        1: ("hybrid-serial", "hybrid-parallel", "hybrid-reuse"),
        2: ("hybrid-serial", "hybrid-parallel", "hybrid-reuse"),
        3: ("online",),
    }
    require(
        recipe["mode"] in modes[len(kept)],
        "Missing or inconsistent live camera provenance",
    )
    if kept:
        saved = read_json(_capture_file(src, "live", "index.json"))
        require(
            saved["source"] == recipe["source"]
            and saved["quality"] == recipe["quality"]
            and set(saved["streams"]) == cameras,
            "Live image index differs from the capture",
        )
        specs = {cam["id"]: cam for cam in recipe["cameras"]}
        for name, expected in kept.items():
            path = _capture_file(src, "live", name + ".hdf5")
            recorded = saved["streams"][name]
            require(
                digest(path) == expected == recorded["sha256"]
                and specs[name] == recorded["spec"],
                f"{name} live source changed",
            )
            with h5py.File(path, "r") as original:
                merged = streams[name]
                require(
                    all(
                        np.array_equal(original[k][:], merged[k][:])
                        for k in ("sample_id", "control_id", "frame_id")
                    )
                    and len(original["jpeg"]) == len(merged["jpeg"])
                    and all(
                        np.array_equal(original["jpeg"][i], merged["jpeg"][i])
                        for i in range(len(merged["jpeg"]))
                    ),
                    f"{name} merged frames differ from the live capture",
                )
    return dict(captured=sorted(cameras), live=sorted(kept), mode=recipe["mode"])


def showcase(source, rgb, out):
    dst = Path(out).resolve()
    require(dst.suffix.lower() == ".html", "Choose an HTML output path")
    page = showcase_html(source, rgb)
    dst.parent.mkdir(exist_ok=True, parents=True)
    dst.write_text(page, encoding="utf-8")
    return dst


def showcase_html(source, rgb):
    """Build a player from the verified capture and RGB data only."""
    src = Path(source).resolve()
    meta = metadata(src)
    version = version_path(rgb)
    require(
        metadata(version / "episode") == meta,
        "The images and preview belong to different episodes",
    )
    info = inspect_render(rgb)
    require(
        set(info["cameras"]) == {"high", "left", "right"},
        "The showcase needs three views",
    )
    index = src / "preview" / "index.json"
    cap = read_json(src / "capture.json")
    require(
        index.is_file() and cap.get("preview_sha256") == digest(index),
        "Use demo --backend isaac --save-preview first",
    )
    recipe = read_json(version / "index.json")["recipe"]
    require(recipe["source"] == identity(meta), "The render and preview sources differ")
    preview = read_json(index)
    require(
        preview["schema"] == "s2h.preview.v1" and not meta["scene"]["diagnostic"],
        "Expected a public task recording with viewport samples",
    )
    require(
        len(preview["samples"]) == meta["samples"]
        and 1 <= meta["samples"] <= PREVIEW_LIMIT,
        f"Choose a short, complete demonstration (1–{PREVIEW_LIMIT} frames)",
    )
    telemetry = list(csv_rows(_telemetry_file(src, cap["jobdir"])))
    require(
        len(telemetry) > 1 and len({r["gpu_uuid"] for r in telemetry}) == 1,
        "Missing or mixed device telemetry",
    )
    t0 = int(telemetry[0]["monotonic_ns"])
    gpu = np.array(
        [
            [(int(r["monotonic_ns"]) - t0) * 1e-9, float(r["device_mib"])]
            for r in telemetry
        ]
    )
    require(
        np.all(np.diff(gpu[:, 0]) > 0) and np.isfinite(gpu).all(),
        "Invalid GPU timestamps",
    )
    require(abs(max(gpu[:, 1]) - cap["device_peak_mib"]) < 1e-6, "Incomplete telemetry")
    is_panda = meta["scene"]["profile"] == PANDA
    frames = []
    last_event = 0
    with (
        h5py.File(src / "trajectory.hdf5") as f,
        h5py.File(version / "images.hdf5") as g,
    ):
        origins = image_sources(src, cap, recipe, g["streams"])
        s = f["samples"]
        initial = f["initial/time"][0]
        for i, row in enumerate(preview["samples"]):
            for k in ("sample_id", "control_id", "physics_step"):
                require(s[k][i] == row[k], f"Viewport {k} mismatch at row {i}")
            require(
                row["event"] > last_event
                and abs(row["sim_time"] - s["time"][i]) < 1e-7,
                "Stale or misplaced viewport sample",
            )
            last_event = row["event"]
            jpg = _capture_file(src, "preview", f"{i:06d}.jpg")
            require(digest(jpg) == row["sha256"], f"Viewport JPEG changed at {i}")
            data = jpg.read_bytes()
            decode(np.frombuffer(data, dtype=np.uint8), tuple(row["resolution"]))
            online = (row["monotonic_ns"] - t0) * 1e-9
            require(0 <= online <= gpu[-1, 0], "Preview outside telemetry range")
            k = int(np.argmin(np.abs(online - gpu[:, 0])))
            # A sample is the post-command state. Keep the complete event row for
            # inspection, but display contacts at the final physics substep.
            part = 0
            focus = {}
            if is_panda:
                phase = row["control_id"] // PER_PASS
                part, giver, _, _ = transfer(phase)
                focus = dict(
                    phase=phase,
                    part=part,
                    giver=giver,
                    touch=s["events"][i].reshape(2, 2, 5)[-1, part].tolist(),
                )
            frames.append(
                dict(
                    id=i,
                    control=row["control_id"],
                    sim=round(float(s["time"][i] - initial), 5),
                    tick=row["physics_step"],
                    near=k,
                    gap_ms=round(abs(gpu[k, 0] - online) * 1000, 1),
                    events=s["events"][i].tolist(),
                    height=round(float(s["objects"][i, part, 2]) * 1000, 1),
                    **focus,
                    images=[b64(data)]
                    + [
                        b64(g["streams/" + name + "/jpeg"][i])
                        for name in ("high", "left", "right")
                    ],
                )
            )
    payload = dict(
        profile=meta["scene"]["profile"],
        origins=origins,
        frames=frames,
        gpu=gpu.round(3).tolist(),
        sha=meta["trajectory_sha256"],
        render=info["render_id"],
        decoded=info["decoded"],
        passed=cap["result"]["success"],
    )
    return page_template("showcase").replace(
        "__PAYLOAD__",
        json.dumps(payload, allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )
