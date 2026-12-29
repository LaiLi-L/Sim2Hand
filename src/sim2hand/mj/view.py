"""Deferred MuJoCo RGB. Every frame has a checked state and optical pose."""

from contextlib import contextmanager
from copy import copy
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import h5py
import numpy as np

from ..geometry import camera_pose, quaternion, rotation
from ..inspect import require
from ..render import (
    _batches,
    _cached_view,
    _commit_shard,
    _compact,
    _merge,
    _published,
    _verify_version,
    check_file,
    exclusive,
    identity,
    inspect_render_version,
    select_views,
    resolve_preset,
)
from ..shard import Shards
from ..storage import digest, write_json
from .models import engine
from .registry import check_views, mount_ids, mount_pose
from .replay import Source


@contextmanager
def renderer(model, resolution, *, shadow_limit=None):
    """Size the offscreen framebuffer without modifying a user's MjModel."""
    mj = engine()
    width, height = resolution
    cap_shadows = (
        shadow_limit is not None and model.vis.quality.shadowsize > shadow_limit
    )
    if cap_shadows or (width, height) != (
        model.vis.global_.offwidth,
        model.vis.global_.offheight,
    ):
        model = copy(model)
        model.vis.global_.offwidth, model.vis.global_.offheight = width, height
        if cap_shadows:
            model.vis.quality.shadowsize = shadow_limit
    try:
        gl = mj.Renderer(model, height=height, width=width)
    except Exception as exc:
        raise RuntimeError(
            f"Cannot open a MuJoCo offscreen context. Check OpenGL or select MUJOCO_GL=egl on headless Linux. {exc}"
        ) from exc
    try:
        yield gl
    finally:
        gl.close()


def frame(gl, model, data, spec, *, mount=None, overlay=None):
    """Set the two eyes to the same pinhole and read back the rendered extrinsics."""
    mounts = {}
    name = spec["parent"]
    if name != "world":
        mounts[name] = mount_pose(data, mount or mount_ids(model)[name])
    pose = camera_pose(spec, mounts)
    axes = rotation(pose[3:])
    near, far = spec.get(
        "clip_m",
        [
            model.stat.extent * model.vis.map.znear,
            model.stat.extent * model.vis.map.zfar,
        ],
    )
    half = near * spec["resolution"][1] / (2 * spec["fx_px"])
    # mjr_render can modify scene ordering for a specific eye. Rebuild it for
    # the next view even though all cameras share one physical state.
    gl.update_scene(data)
    for cam in gl.scene.camera:
        cam.pos[:] = pose[:3]
        cam.forward[:] = -axes[:, 2]
        cam.up[:] = axes[:, 1]
        cam.frustum_bottom, cam.frustum_top = -half, half
        cam.frustum_center = cam.frustum_width = 0
        cam.frustum_near, cam.frustum_far = near, far
        cam.orthographic = 0
    # update_scene built the headlight from its default free camera.
    # Refresh it at the actual optical pose, including edited and wrist views.
    engine().mjv_makeLights(model, data, gl.scene)
    if overlay is not None:
        # Optional local presentation layers operate on the temporary visual
        # scene. Production renders call this function without an overlay.
        overlay(gl.scene)
    rgb = gl.render()
    cam = gl.scene.camera[0]
    r = np.column_stack((np.cross(cam.forward, cam.up), cam.up, -cam.forward))
    return rgb, np.r_[cam.pos, quaternion(r)]


def _pass(src, samples, specs, gl, paths):
    """One restore per state. Stream images directly to their shards."""
    from contextlib import ExitStack

    mounts = mount_ids(src.model)
    segments, controls = samples["segment"], samples["control_id"]
    job = dict(shards=paths, quality=90)
    with ExitStack() as stack:
        streams = [
            (s, mounts.get(s["parent"]), stack.enter_context(Shards(job, [s])))
            for s in specs
        ]
        for k in range(src.meta["samples"]):
            start = perf_counter()
            errors = src.restore(samples, k)
            segment, control = int(segments[k]), int(controls[k])
            t = src.data.time
            for spec, mount, writer in streams:
                rgb, pose = frame(gl, src.model, src.data, spec, mount=mount)
                row = dict(
                    rgb=rgb,
                    pose=pose,
                    frame_id=k,
                    attempts=1,
                    errors=errors,
                    physics_delta=0,
                    time_delta=src.data.time - t,
                    elapsed=perf_counter() - start,
                )
                writer.append(k, segment, control, {spec["id"]: row})
                del rgb, row
                start = perf_counter()


def _publish(out, src, recipe, views, shards):
    complete = dict(recipe, cameras=views)
    token = identity(complete)
    versions = out / "versions"
    if (versions / token).exists():
        complete["revision"] = uuid4().hex
        token = identity(complete)
    with TemporaryDirectory(dir=versions, suffix=".inprogress") as tmp:
        staging = Path(tmp) / "publish"
        (staging / "episode").mkdir(parents=True)
        for file in ("manifest.json", "trajectory.hdf5"):
            shutil.copyfile(src.path / file, staging / "episode" / file)
        images = staging / "images.hdf5"
        _merge(images, src.path, src.meta, views, shards)
        write_json(
            staging / "index.json",
            dict(render_id=token, recipe=complete, images_sha256=digest(images)),
        )
        report = _verify_version(staging)
        os.replace(staging, versions / token)
    return report


def render(
    source,
    out,
    *,
    model=None,
    cameras=None,
    names=None,
    width=None,
    preset="serial",
    force=False,
    after_camera=None,
):
    """Render selected views using one OpenGL context at a time and compact checkpoints."""
    start = perf_counter()
    src = Source(source, model)
    out = Path(out).resolve()
    require(
        not out.is_relative_to(src.path) and not src.path.is_relative_to(out),
        "Use a separate render folder",
    )
    views = select_views(
        src.scene["cameras"] if cameras is None else cameras, names, width
    )
    check_views(views, src.scene["mounts"])
    preset = resolve_preset(preset, views, backend="mujoco")
    recipe = dict(
        source=identity(src.meta),
        mode=preset,
        mujoco=src.scene["version"],
        graphics=os.getenv("MUJOCO_GL", "default"),
        quality=dict(jpeg=90, projection="pinhole-v1"),
    )
    options = {}
    if preset == "preview":
        # Keep the sensor model and multisampling. Only cap the light's depth buffer.
        options["shadow_limit"] = 512
        recipe["quality"]["shadow_size"] = min(512, src.model.vis.quality.shadowsize)
    token = identity(dict(recipe, cameras=views))
    stages, shards, verified = [], {}, {}
    with exclusive(out):
        cache = out / "cache"
        for folder in (cache, out / "versions"):
            require(folder.resolve() == folder, "Choose a local folder without links")
            folder.mkdir(exist_ok=True)
        active = _published(out, token)
        report = None
        if not force and active.is_dir():
            try:
                report = inspect_render_version(active)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError):
                pass
        if report is not None:
            stages = [
                dict(camera=v["id"], reused=True, version=active.name) for v in views
            ]
        else:
            todo = []
            for spec in views:
                name = spec["id"]
                key = identity(dict(recipe, camera=spec))
                path = cache / (key + ".hdf5")
                if not force and path.with_suffix(".json").is_file():
                    try:
                        cached, checksum = _cached_view(path, spec, verified)
                        check_file(cached, src.path, src.meta, spec)
                    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
                        pass
                    else:
                        shards[name] = cached
                        stages.append(dict(camera=name, reused=True, sha256=checksum))
                        continue
                shards[name] = path
                todo.append(spec)
            with h5py.File(src.file, "r") as f:
                for items in _batches(todo, preset):
                    pending = {
                        s["id"]: cache / (uuid4().hex + ".inprogress") for s in items
                    }
                    try:
                        with renderer(
                            src.model, items[0]["resolution"], **options
                        ) as gl:
                            _pass(src, f["samples"], items, gl, pending)
                        for spec in items:
                            name = spec["id"]
                            path = shards[name]
                            stages.append(
                                _commit_shard(
                                    pending[name],
                                    src.path,
                                    src.meta,
                                    spec,
                                    path,
                                    path.stem,
                                )
                            )
                            if after_camera:
                                after_camera(name)
                    finally:
                        for tmp in pending.values():
                            tmp.unlink(missing_ok=True)
            report = _publish(out, src, recipe, views, shards)
        token = report["render_id"]
        write_json(out / "render.json", dict(render_id=token))
        released = _compact(cache, token, shards)
        log = dict(
            render_id=token,
            stages=stages,
            decoded=report["decoded"],
            status="complete",
            released_cache_bytes=released,
            duration_s=perf_counter() - start,
        )
        write_json(out / "last-run.json", log)
        return log
