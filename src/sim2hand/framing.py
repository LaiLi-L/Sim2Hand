"""CPU-only preview of recorded point tracks with the renderer's actual pinhole convention."""

from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np

from .episode import metadata
from .geometry import camera_pose, rotation
from .inspect import dataset, require
from .render import validate_spec


def _column(file, key, shape):
    ds = dataset(file, "samples/" + key, shape)
    require(ds.dtype.kind in "iuf", "Expected numeric " + key)
    return ds


def preview(source, spec):
    """At most 121 observations, 32 object origins and 64 link origins. Never allocate a sensor."""
    source = Path(source).resolve()
    path = source / "trajectory.hdf5"
    require(
        path.resolve() == path
        and (source / "manifest.json").resolve().parent == source,
        "Expected a local episode",
    )
    meta = metadata(source, verify=False)
    scene = meta["scene"]
    validate_spec(spec, scene)
    mounts, objects = scene.get("mounts", []), scene.get("objects", [])
    n = meta["samples"]
    require(
        type(n) is int and 0 < n <= 2**53 and (objects or mounts), "No point tracks"
    )
    indices = np.linspace(0, n - 1, min(n, 121), dtype=np.int64)
    count, links = min(len(objects), 32), min(len(mounts), 64)
    parent = spec["parent"]
    size = np.array(spec["resolution"])
    near, far = spec.get("clip_m", (0.005, 10.0))
    rows = []
    with h5py.File(path, "r") as f:
        time = _column(f, "time", (n,))[indices]
        ids = _column(f, "sample_id", (n,))[indices]
        segment = _column(f, "segment", (n,))[indices]
        require(np.isfinite(time).all(), "Invalid sample time")
        points = []
        if count:
            points.append(
                _column(f, "objects", (n, len(objects), 7))[indices, :count, :3]
            )
        if links:
            ds = _column(f, "mounts", (n, len(mounts), 7))
            points.append(ds[indices, :links, :3])
        if parent != "world":
            parents = ds[indices, mounts.index(parent), :]
        xyz = np.concatenate(points, axis=1)
        require(np.isfinite(xyz).all(), "Invalid point position")
    for j, points in enumerate(xyz):
        pose = camera_pose(spec, {} if parent == "world" else {parent: parents[j]})
        local = (points - pose[:3]) @ rotation(pose[3:])
        depth = -local[:, 2]
        keep = (near <= depth) & (depth <= far)
        xy = np.full((len(points), 2), np.nan)
        xy[keep] = 0.5 + (local[keep, :2] * [1, -1] / depth[keep, None]) * (
            spec["fx_px"] / size
        )
        inside = ((xy >= 0) & (xy < 1)).all(axis=1)
        rows.append(
            dict(
                id=int(ids[j]),
                time=round(float(time[j]), 6),
                segment=int(segment[j]),
                xy=[p.tolist() if ok else None for p, ok in zip(xy.round(6), inside)],
            )
        )
    return dict(
        camera=spec["id"],
        resolution=spec["resolution"],
        fov=round(math.degrees(2 * math.atan(size[0] / (2 * spec["fx_px"]))), 1),
        objects=objects[:count],
        mounts=mounts[:links],
        samples=n,
        rows=rows,
        edges=[
            [count + a, count + b]
            for a, b in scene.get("joint_edges", [])
            if type(a) is int and type(b) is int and 0 <= a < b < links
        ],
        omitted=len(objects) + len(mounts) - count - links,
    )
