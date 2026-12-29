"""Measure world-space paths from saved poses or from MuJoCo kinematics."""

import csv
import json
from pathlib import Path

import h5py
import numpy as np

from .episode import inspect_episode, metadata
from .inspect import require
from .pages import page_template
from .scenes import new_folder
from .storage import write_json

# The CSV keeps every row. The embedded plot stays small even on long captures.
MAX_POINTS = 8192
MAX_SEGMENTS = 256
FIELDS = (
    "sample",
    "segment",
    "source",
    "time_s",
    "x_m",
    "y_m",
    "z_m",
    "distance_m",
    "speed_m_s",
)


def _episode(source):
    root = Path(source).resolve(strict=True)
    if (root / "render.json").is_file():
        from .render import version_path

        path = version_path(root) / "episode"
        require(path.resolve() == path, "Choose a local rendered recording")
        return path
    return root


def recorded_targets(scene):
    targets = {}
    for kind in ("object", "mount"):
        names = scene.get(kind + "s", [])
        if names:
            require(
                isinstance(names, list)
                and all(isinstance(s, str) and s for s in names)
                and len(set(names)) == len(names),
                "Invalid recorded pose names",
            )
            targets[kind] = names
    return targets


def model_targets(model):
    from .mj.registry import body_names, site_names

    return {
        k: v
        for k, v in (("body", body_names(model)[1:]), ("site", site_names(model)))
        if v
    }


def list_targets(source, *, model=None):
    """List pose columns. Add body and site names when the matching model is available."""
    root = _episode(source)
    meta = metadata(root)
    scene = meta["scene"]
    choices = recorded_targets(scene)
    if model is None and "example" in scene:
        from .suites._restore import settings

        settings(scene)
        choices.update(scene["example"]["targets"])
    elif model is not None or (
        scene.get("builtin") and scene["backend"] == "mujoco" and "integration" in scene
    ):
        from .mj.replay import Source

        try:
            import mujoco
        except ImportError:
            if model is not None:
                raise
        else:
            if model is not None or mujoco.__version__ == scene["version"]:
                choices.update(model_targets(Source(root, model).model))
    return dict(
        targets=choices,
        segments=[dict(id=p["id"], samples=p["samples"]) for p in meta["segments"]],
    )


def _poses(root, kind, index, segment):
    """Read bounded blocks of one saved pose. No engine or graphics imports."""
    with h5py.File(root / "trajectory.hdf5") as f:
        rows = f["samples"]
        for lo in range(0, len(rows["time"]), 2048):
            batch = slice(lo, lo + 2048)
            ids = rows["segment"][batch]
            indices = rows["source"][batch]
            times = rows["time"][batch]
            xyz = rows[kind + "s"][batch, index, :3]
            for n, part in enumerate(ids):
                if segment is None or int(part) == segment:
                    yield lo + n, int(part), int(indices[n]), float(times[n]), xyz[n]


def _write_path(path, rows, parts):
    counts = {p["id"]: p["samples"] for p in parts}
    limits = {}
    remaining = MAX_POINTS
    for k, part in enumerate(parts[:MAX_SEGMENTS]):
        n = part["samples"]
        budget = remaining // (min(MAX_SEGMENTS, len(parts)) - k)
        limits[part["id"]] = set(np.linspace(0, n - 1, min(n, budget), dtype=int))
        remaining -= len(limits[part["id"]])
    traces, stats = {}, {}
    previous, last_time, last = None, None, None
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for i, part, source, t, point in rows:
            speed = None
            if previous != part:
                require(part not in stats, "Out-of-order recording segments")
                origin = point.copy()
                start = t
                stats[part] = dict(samples=0, distance_m=0.0, peak_speed_m_s=None)
                if part in limits:
                    traces[part] = []
            else:
                dt = t - last_time
                require(dt > 0, "Non-increasing sample time")
                step = float(np.linalg.norm(point - last))
                speed = step / dt
                stats[part]["distance_m"] += step
                stats[part]["peak_speed_m_s"] = max(
                    speed, stats[part]["peak_speed_m_s"] or 0
                )
            data = stats[part]
            row = (i, part, source, t, *map(float, point), data["distance_m"], speed)
            writer.writerow(row)
            if part in limits and data["samples"] in limits[part]:
                traces[part].append(row)
            data["samples"] += 1
            if data["samples"] == counts[part]:
                data["displacement_m"] = float(np.linalg.norm(point - origin))
                data["duration_s"] = t - start
            previous, last_time, last = part, t, point.copy()
    require(
        {p: s["samples"] for p, s in stats.items()} == counts, "Incomplete trajectory"
    )
    return stats, traces


def trace(
    source,
    out,
    *,
    body=None,
    site=None,
    object_name=None,
    mount=None,
    model=None,
    camera=None,
    segment=None,
    tail=50,
):
    """Export a measured path. Use object_name or mount to read saved xyz directly."""
    return save_trace(
        source,
        out,
        body=body,
        site=site,
        object=object_name,
        mount=mount,
        model=model,
        camera=camera,
        segment=segment,
        tail=tail,
    )[0]


def save_trace(
    source, out, *, model=None, camera=None, segment=None, tail=50, **selection
):
    """Return the generated viewer in memory for Studio."""
    chosen = {k: v for k, v in selection.items() if v is not None}
    require(len(chosen) == 1, "Choose one body, site, object or mount")
    kind, name = next(iter(chosen.items()))
    require(
        kind in ("body", "site", "object", "mount") and isinstance(name, str) and name,
        "Choose a named target",
    )
    require(
        segment is None or type(segment) is int and segment >= 0,
        "Choose a segment containing samples",
    )
    root = _episode(source)
    dest = Path(out).resolve()
    require(
        not dest.is_relative_to(Path(source).resolve()),
        "Write the trace outside the recording",
    )
    if kind in ("object", "mount"):
        require(
            model is None and camera is None, "For a movie select a MuJoCo body or site"
        )
        report = inspect_episode(root, images=False)
        require(
            not report["missed"] and not report["missing_ticks"],
            "Incomplete control stream",
        )
        meta = metadata(root, verify=False)
        available = recorded_targets(meta["scene"]).get(kind, [])
        require(name in available, f"Unknown {kind}. Use s2h trace with --list")
        rows = _poses(root, kind, available.index(name), segment)
    else:
        from .mj.replay import Source
        from .mj.trace import _target, samples

        src = Source(root, model)
        target = _target(src.model, selection.get("body"), selection.get("site"))
        meta = src.meta
        rows = samples(src, target, segment)
    parts = [
        p
        for p in meta["segments"]
        if p["samples"] and (segment is None or p["id"] == segment)
    ]
    require(parts, "Choose a segment containing samples")
    if camera is not None:
        from .extract import _encoder, _video
        from .mj.trace import frames, jpeg

        require(len(parts) == 1, "Select one --segment for a trace video")
        views = {v["id"]: v for v in meta["scene"]["cameras"]}
        require(camera in views, f"Choose a camera from {list(views)}")
        require(
            type(tail) is int and 2 <= tail <= 500, "Choose a trail of 2 to 500 samples"
        )
        encoder = _encoder()
    with new_folder(out) as stage:
        stats, traces = _write_path(stage / "path.csv", rows, parts)
        result = dict(
            body=selection.get("body"),
            site=selection.get("site"),
            target=dict(kind=kind, name=name),
            backend=meta["scene"]["backend"],
            source_sha256=meta["trajectory_sha256"],
            camera=camera,
            samples=sum(p["samples"] for p in parts),
            segments={str(k): v for k, v in stats.items()},
            segment_distance_m={str(k): v["distance_m"] for k, v in stats.items()},
            report="index.html",
        )
        if camera is not None:
            movie = frames(src, target, views[camera], segment=segment, tail=tail)
            fps = meta["plan"]["requested"]["record_hz"]
            _video(
                encoder, (jpeg(image) for _, image in movie), fps, stage / "trace.mp4"
            )
            result.update(fps=fps, tail=tail)
        write_json(stage / "trace.json", result)
        payload = dict(
            target=result["target"],
            backend=result["backend"],
            total_segments=len(parts),
            fields=FIELDS,
            segments=[dict(id=k, **stats[k], rows=rows) for k, rows in traces.items()],
        )
        page = path_page(payload)
        (stage / "index.html").write_bytes(page.encode())
    return result, page


def path_page(data):
    """Encode positions as inert JSON, with the same offline viewer for every host."""
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    return page_template("motion").replace("__TRACE__", encoded)
