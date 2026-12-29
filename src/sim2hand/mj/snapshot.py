"""Aligned optical depth, geometry labels and world points from one MuJoCo sample."""

from base64 import b64encode
from copy import copy
from io import BytesIO
import json
from pathlib import Path
import zlib

import h5py
import numpy as np

from ..geometry import rotation
from ..inspect import require
from ..pages import page_template
from ..storage import write_json
from .models import engine
from .registry import body_names, check_views
from .replay import Source
from .view import frame as render_frame, renderer


def _capture(src, view):
    # Renderer converts the GL depth buffer using model.vis.map, even when
    # the rendered frustum is edited. Set both on a private model. One ray
    # per pixel keeps depth, IDs and color aligned at silhouettes.
    m = copy(src.model)
    m.vis.quality.offsamples = 0
    w, h = view["resolution"]
    m.vis.global_.offwidth, m.vis.global_.offheight = w, h
    if "clip_m" in view:
        near, far = view["clip_m"]
        m.vis.map.znear = near / m.stat.extent
        m.vis.map.zfar = far / m.stat.extent
    bounds = [float(v) * m.stat.extent for v in (m.vis.map.znear, m.vis.map.zfar)]
    require(0 < bounds[0] < bounds[1] < np.inf, "Check the camera clipping range")
    with renderer(m, (w, h)) as gl:
        rgb, pose = render_frame(gl, m, src.data, dict(view, clip_m=bounds))
        gl.enable_depth_rendering()
        depth = gl.render()
        gl.disable_depth_rendering()
        gl.enable_segmentation_rendering()
        labels = gl.render()
    require(
        rgb.shape == (h, w, 3) and depth.shape == (h, w) and labels.shape == (h, w, 2),
        "Unexpected MuJoCo camera output",
    )
    obj, kind = labels[..., 0], labels[..., 1]
    background = (kind < 0) | (obj < 0)
    depth[background] = 0
    require(
        np.isfinite(depth).all() and np.all(depth[~background] > 0),
        "Non-finite or negative depth in camera image",
    )
    geom = np.where(kind == int(engine().mjtObj.mjOBJ_GEOM), obj, -1).astype(np.int32)
    body = np.full_like(geom, -1)
    mask = geom >= 0
    body[mask] = m.geom_bodyid[geom[mask]]
    # Integer image coordinates refer to pixel centers. R maps OpenCV axes
    # (right, down, forward) into the simulation world.
    K = np.array(
        [
            [view["fx_px"], 0, (w - 1) / 2],
            [0, view["fx_px"], (h - 1) / 2],
            [0.0, 0.0, 1.0],
        ]
    )
    T = np.eye(4)
    T[:3, :3] = rotation(pose[3:]) * [1, -1, -1]
    T[:3, 3] = pose[:3]
    data = dict(
        rgb=rgb,
        depth_m=depth,
        geom_id=geom,
        body_id=body,
        object_id=obj,
        object_type=kind,
        K=K,
        T_world_camera=T,
    )
    return data, bounds


def _cloud(path, rgb, depth_m, K, T_world_camera, **_):
    """Stream binary PLY in rows to bound memory on wide views."""
    count = int(np.count_nonzero(depth_m))
    vertex = np.dtype([("xyz", "<f4", 3), ("color", "u1", 3)])
    with path.open("xb") as f:
        f.write(
            (
                "ply\nformat binary_little_endian 1.0\ncomment world coordinates in metres\n"
                f"element vertex {count}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            ).encode("ascii")
        )
        for start in range(0, len(depth_m), 64):
            y, x = np.nonzero(depth_m[start : start + 64])
            y += start
            z = depth_m[y, x]
            camera = np.column_stack(
                ((x - K[0, 2]) * z / K[0, 0], (y - K[1, 2]) * z / K[1, 1], z)
            )
            chunk = np.empty(len(x), dtype=vertex)
            chunk["xyz"] = camera @ T_world_camera[:3, :3].T + T_world_camera[:3, 3]
            chunk["color"] = rgb[y, x]
            f.write(chunk.tobytes())


def _previews(out, data):
    from PIL import Image

    depth = data["depth_m"]
    ids = data["body_id"]
    # A robust display range gives useful contrast even with a distant floor.
    valid = depth[depth > 0]
    lo, hi = np.percentile(valid, [2, 98]) if len(valid) else (0.0, 1.0)
    stops = np.array(
        [[12, 20, 43], [48, 67, 154], [28, 156, 182], [92, 222, 173], [255, 226, 124]],
        float,
    )
    colors = np.stack(
        [np.interp(np.linspace(0, 4, 256), np.arange(5), row) for row in stops.T],
        axis=1,
    ).astype(np.uint8)
    # Inverse depth keeps the task surface legible in front of a distant floor.
    fraction = (
        (hi - depth) / max(hi - lo, 1e-6) * (lo / np.maximum(depth, max(lo, 1e-9)))
    )
    index = np.clip(fraction * 255, 0, 255).astype(np.uint8)
    image = colors[index]
    image[depth == 0] = 0
    palette = np.array(
        [
            [250, 131, 63],
            [57, 147, 255],
            [47, 197, 163],
            [182, 135, 245],
            [237, 92, 120],
            [255, 209, 92],
            [78, 194, 226],
            [187, 221, 87],
        ],
        np.uint8,
    )
    labels = palette[(ids - 1) % len(palette)]
    labels[ids == 0] = [62, 76, 99]
    labels[ids < 0] = 0
    images = dict(rgb=data["rgb"], depth=image, bodies=labels)
    for key, pixels in images.items():
        Image.fromarray(pixels).save(out / f"{key}.png")
    return [float(lo), float(hi)], images


def _inspector(result, data, images):
    """Use actual pixel centers on a bounded grid, not interpolated IDs or depths."""
    from PIL import Image

    w, h = result["resolution"]
    scale = min(1, 720 / w, 540 / h)
    xs, ys = [
        np.rint(np.linspace(0, n - 1, max(2, round(n * scale)))).astype(int)
        for n in (w, h)
    ]
    selection = np.ix_(ys, xs)
    layers = {}
    for name, image in images.items():
        with BytesIO() as buf:
            Image.fromarray(image[selection]).save(buf, format="PNG")
            layers[name] = b64encode(buf.getvalue()).decode("ascii")
    raw = (
        data["depth_m"][selection].astype("<f4").tobytes()
        + data["geom_id"][selection].astype("<i4").tobytes()
    )
    payload = dict(
        frame=result,
        layers=layers,
        x=xs.tolist(),
        y=ys.tolist(),
        values=b64encode(zlib.compress(raw, 6)).decode("ascii"),
    )
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    return page_template("snapshot").replace("__SNAPSHOT__", encoded)


def snapshot(source, out, *, camera, frame=0, model=None, cloud=False):
    """Save one color/depth/ID sample with OpenCV intrinsics and camera-to-world pose.

    Frame is a zero-based sample index across all segments. Depth is axial
    distance in metres. Zero marks background. Non-geom pixels have geometry
    and body ID -1. The raw MuJoCo object ID and type are also retained.
    """
    result, _ = save_snapshot(
        source, out, camera=camera, frame=frame, model=model, cloud=cloud
    )
    return result


def save_snapshot(source, out, *, camera, frame, model, cloud):
    """Return the generated HTML in memory so Studio never serves an arbitrary file."""
    src = Source(source, model)
    count = src.meta["samples"]
    require(
        type(frame) is int and 0 <= frame < count,
        f"Choose a frame between 0 and {count - 1}",
    )
    views = {v["id"]: v for v in src.scene["cameras"]}
    require(camera in views, f"Choose a camera from {list(views)}")
    view = views[camera]
    check_views([view], src.scene["mounts"])
    out = Path(out).resolve()
    require(not out.is_relative_to(src.path), "Save the snapshot outside the recording")
    require(not out.exists(), "Choose a new snapshot folder")
    with h5py.File(src.file, "r") as f:
        samples = f["samples"]
        src.restore(samples, frame)
        segment = int(samples["segment"][frame])
        row = int(samples["source"][frame])
        t = float(samples["time"][frame])
    arrays, bounds = _capture(src, view)
    names = body_names(src.model)
    geoms = []
    labels, pixels = np.unique(arrays["geom_id"], return_counts=True)
    for i, n in zip(labels.tolist(), pixels.tolist()):
        if i >= 0:
            b = int(src.model.geom_bodyid[i])
            geoms.append(
                dict(
                    geom_id=i,
                    geom=src.model.geom(i).name,
                    body_id=b,
                    body=names[b],
                    pixels=n,
                )
            )
    out.mkdir(parents=True, exist_ok=False)
    display, images = _previews(out, arrays)
    np.savez_compressed(out / "frame.npz", **arrays)
    if cloud:
        _cloud(out / "cloud.ply", **arrays)
    result = dict(
        camera=camera,
        frame=frame,
        segment=segment,
        source=row,
        time_s=t,
        resolution=view["resolution"],
        clip_m=bounds,
        K=arrays["K"].tolist(),
        T_world_camera=arrays["T_world_camera"].tolist(),
        axes="right, down, forward",
        pixel_origin="center of the top-left pixel",
        depth="axial, metres, 0 for background",
        preview_depth_m=display,
        points=int(np.count_nonzero(arrays["depth_m"])),
        cloud=cloud,
        geoms=geoms,
    )
    write_json(out / "frame.json", result)
    page = _inspector(result, arrays, images)
    (out / "index.html").write_bytes(page.encode("utf-8"))
    return result, page
