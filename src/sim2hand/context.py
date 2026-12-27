"""Read a bounded neighborhood after validation fails. Never infer missing samples."""

from __future__ import annotations

import base64
import io
from contextlib import ExitStack
from pathlib import Path
import math

import h5py
import numpy as np

from .contracts import CAMERAS
from .inspect import dataset, decode


def numeric(f, path, k):
    column = dataset(f, path)
    if (
        column.dtype.kind not in "fiub"
        or not 1 <= column.ndim <= 3
        or not 0 <= k < len(column)
    ):
        raise ValueError("Invalid preview column")
    if math.prod(column.shape[1:]) > 4096:
        raise ValueError("Wide preview column")
    value = np.asarray(column[k])
    values = value.ravel().tolist()
    # Keep the first bad component in view, even in a wide state vector.
    invalid = np.flatnonzero(~np.isfinite(value))
    start = max(0, int(invalid[0]) - 6) if len(invalid) else 0
    short = [x if math.isfinite(x) else str(x) for x in values[start : start + 32]]
    if not value.ndim:
        return short[0]
    if len(values) > len(short):
        return dict(start=start, size=len(values), values=short)
    return short


def thumbnail(data, *, edge=384):
    """Bound offline HTML separately from the source. Original images stay untouched."""
    from PIL import Image

    raw = np.asarray(data, dtype=np.uint8).tobytes()
    with Image.open(io.BytesIO(raw)) as image:
        if image.format != "JPEG" or image.mode != "RGB" or max(image.size) > 8192:
            raise ValueError("Expected a supported RGB JPEG")
        if max(image.size) > edge or len(raw) > 64 * 1024:
            image.draft("RGB", (edge, edge))
            image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
            with io.BytesIO() as reduced:
                image.save(reduced, format="JPEG", quality=82)
                raw = reduced.getvalue()
    return base64.b64encode(raw).decode("ascii")


def thumb(file, camera, k, size):
    item = dataset(file, f"observations/images/{camera}")
    if item.ndim != 1 or not 0 <= k < len(item):
        return None
    data = item[k]
    if (
        not isinstance(data, np.ndarray)
        or data.dtype != np.uint8
        or data.nbytes > 4 * 1024**2
    ):
        return None
    if size is None or not all(1 <= n <= 8192 for n in size):
        return None
    decode(data, tuple(size))
    return thumbnail(data)


def failure_context(source, location, *, pictures=False):
    """Index into the reported stream only. Raw columns are intentionally not remapped."""
    path = Path(source).resolve()
    stream, k, field = location["stream"], location["row"], location["field"]
    sizes = {}
    frames = None
    with ExitStack() as stack:

        def open_file(f):
            if path.is_dir() and not f.resolve().is_relative_to(path):
                raise ValueError("Context escaped episode")
            return stack.enter_context(h5py.File(f, "r"))

        if stream == "legacy":
            data = frames = open_file(path)
            sizes = {c: (320, 240) for c in CAMERAS}
            action = "data/demo_0/actions" if "data" in data else "action"
            fields = ["physics_steps", "sim_time", "observations/qpos", action]
            if field != "jpeg" and field not in fields:
                fields.append(field)
            primary = action
        else:
            root = path
            if (root / "render.json").is_file():
                import json
                from .render import version_path

                version = version_path(root)
                if not version.resolve().is_relative_to(path):
                    raise ValueError("Invalid render context")
                root = version / "episode"
                if stream == "images":
                    frames = open_file(version / "images.hdf5")
                    index = version / "index.json"
                    if index.resolve().parent != version.resolve():
                        raise ValueError("Invalid index")
                    camera_info = json.loads(index.read_text(encoding="utf-8"))[
                        "recipe"
                    ]["cameras"]
                    sizes = {c["id"]: c["resolution"] for c in camera_info}
            data = open_file(root / "trajectory.hdf5")
            group = "samples" if stream == "images" else stream
            fields = [
                f"{group}/{name}"
                for name in ("segment", "tick", "time", "physics_step")
            ]
            if group == "samples":
                fields.extend(
                    "samples/" + name
                    for name in ("sample_id", "source", "control_id", "q")
                )
            elif group == "commands":
                fields.extend(
                    "commands/" + name
                    for name in ("source", "control_id", "pre_q", "action", "post_q")
                )
            if stream != "images" and f"{group}/{field}" not in fields:
                fields.append(f"{group}/{field}")
            primary = f"{group}/segment"
        count = len(dataset(data, primary))
        segment = numeric(data, primary, k) if stream != "legacy" else None
        rows = []
        images = {}
        cameras = list(sizes)
        if location.get("camera") in cameras:
            cameras.remove(location["camera"])
            cameras.insert(0, location["camera"])
        for idx in range(max(0, k - 1), min(k + 2, count)):
            if segment is not None and numeric(data, primary, idx) != segment:
                continue
            values = {}
            for key in fields:
                try:
                    values[key] = numeric(data, key, idx)
                except (OSError, KeyError, ValueError, TypeError, IndexError):
                    continue
            if stream == "images" and field != "jpeg" and frames is not None:
                key = f"streams/{location['camera']}/{field}"
                values[key] = numeric(frames, key, idx)
            if stream == "samples" and "samples/source" in values:
                source_id = values["samples/source"]
                if isinstance(source_id, int) and 0 <= source_id < len(
                    dataset(data, "commands/source")
                ):
                    if (
                        numeric(data, "commands/segment", source_id) == segment
                        and numeric(data, "commands/control_id", source_id)
                        == values.get("samples/control_id")
                        and numeric(data, "commands/source", source_id) == source_id
                    ):
                        values["commands/post_q"] = numeric(
                            data, "commands/post_q", source_id
                        )
                        values["commands/action"] = numeric(
                            data, "commands/action", source_id
                        )
            rows.append(dict(row=idx, focus=idx == k, values=values))
            if pictures and frames is not None:
                for name in cameras[:3]:
                    try:
                        blob = thumb(frames, name, idx, sizes[name])
                    except (
                        ValueError,
                        OSError,
                        KeyError,
                        IndexError,
                        TypeError,
                        RuntimeError,
                    ):
                        continue
                    if blob:
                        images.setdefault(str(idx), {})[name] = blob
        return rows, images
