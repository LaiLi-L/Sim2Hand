"""Measure world-space paths and render short motion trails from saved state."""

from collections import deque
from io import BytesIO

import h5py
import numpy as np

from ..inspect import require
from ..motion import trace as trace
from .models import engine
from .registry import body_names, site_names
from .view import frame, renderer


def _target(model, body, site):
    require(bool(body) != bool(site), "Choose one body or site")
    if body:
        names = body_names(model)
        require(body in names, f"Unknown body {body}. Use a name from s2h scene")
        return "xpos", names.index(body)
    sites = site_names(model)
    require(site in sites, f"Unknown site {site}. Choose a named MuJoCo site")
    return "site_xpos", sites.index(site)


def samples(src, target, segment=None):
    """Yield the global sample number, reset segment, command row, time and xyz."""
    name, index = target
    with h5py.File(src.file, "r") as f:
        group = f["samples"]
        for i in range(src.meta["samples"]):
            current = int(group["segment"][i])
            if segment is not None and segment != current:
                continue
            src.restore(group, i)
            point = getattr(src.data, name)[index].copy()
            yield i, current, int(group["source"][i]), float(group["time"][i]), point


def draw_trail(scene, trail, radius):
    """Add line segments to this visual frame only. Older points fade to blue."""
    mj = engine()
    kind = mj.mjtGeom.mjGEOM_CAPSULE
    if scene.ngeom + len(trail) - 1 > scene.maxgeom:
        raise ValueError("Too little space in the visual scene. Choose a shorter trail")
    last = None
    for i, point in enumerate(trail):
        if last is not None and np.linalg.norm(point - last) > 1e-10:
            f = i / len(trail)
            color = np.array(
                [0.18 + 0.13 * f, 0.39 + 0.59 * f, 0.99 - 0.24 * f, 1], np.float32
            )
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(geom, kind, np.zeros(3), point, np.eye(3).ravel(), color)
            mj.mjv_connector(geom, kind, radius * (0.35 + 0.65 * f), last, point)
            geom.emission = 0.38
            scene.ngeom += 1
        last = point


def frames(src, target, view, *, segment=None, tail=50, overlay=None, radius=None):
    """Stream RGB frames through a single context, breaking trails at resets."""
    require(
        type(tail) is int and 2 <= tail <= 500, "Choose a trail of 2 to 500 samples"
    )
    trail = deque(maxlen=tail)
    if radius is None:
        radius = float(src.model.stat.extent) * 0.002
    require(np.isfinite(radius) and radius > 0, "Choose a positive trail radius")
    previous = None
    with renderer(src.model, view["resolution"]) as gl:
        for i, current, _, _, point in samples(src, target, segment):
            if current != previous:
                trail.clear()
                previous = current
            trail.append(point)

            def draw(scene):
                if overlay is not None:
                    overlay(scene, src.model, src.data)
                draw_trail(scene, trail, radius)

            rgb, _ = frame(gl, src.model, src.data, view, overlay=draw)
            yield i, rgb


def jpeg(pixels):
    from PIL import Image

    with BytesIO() as buf:
        Image.fromarray(pixels).save(buf, format="JPEG", quality=95, subsampling=0)
        return np.frombuffer(buf.getvalue(), dtype=np.uint8)
