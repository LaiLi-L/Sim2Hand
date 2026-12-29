"""Validate each camera before publishing. Immutable versions share verified camera shards."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import h5py
import numpy as np

from .adapters.isaac.desk import VERSION
from .adapters.isaac.bundle import PROFILE as PORTABLE, verified_files, copy_scene
from .adapters.isaac.handover import PROFILE as PANDA
from .adapters.isaac.rigid import (
    PROFILE as RIGID,
    TOLERANCE as RIGID_TOLERANCE,
    validate_factory,
)
from .config import Config
from .episode import inspect_episode, metadata
from .geometry import alignment, angle_deg, camera_pose, marker, project
from .inspect import RowError, check_rows, decode, require
from .runtime import launch
from .storage import digest, write_json

QUALITY = dict(
    renderer="PathTracing",
    spp=8,
    denoiser=True,
    anti_aliasing=0,
    subframes=2,
    warmup=3,
    jpeg=90,
    implementation="desk-r2",
    axes="USD",
    pose_tolerance=[0.001, 0.001, 0.001, 0.5],
)


def quality(profile):
    if profile in (RIGID, PANDA, PORTABLE):
        return dict(
            QUALITY,
            implementation={
                PANDA: "panda-r1",
                RIGID: "rigid-v1",
                PORTABLE: "portable-v1",
            }[profile],
            pose_tolerance=list(RIGID_TOLERANCE),
        )
    return QUALITY


def identity(data):
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def select_views(specs, names=None, width=None):
    """Preserve the requested order. Camera edits never mutate the recording."""
    specs = list(specs)
    Config().resolve(specs)
    if names is not None:
        require(not isinstance(names, (str, bytes)), "Supply a list of camera IDs")
        names = list(names)
        index = {s["id"]: s for s in specs}
        require(
            all(isinstance(n, str) and n in index for n in names),
            "Unknown requested camera. Available: " + ", ".join(index),
        )
        require(len(set(names)) == len(names), "Repeated camera ID")
        specs = [index[n] for n in names]
    require(1 <= len(specs) <= 16, "Choose 1 to 16 cameras")
    if width is None:
        return specs
    require(
        type(width) is int and 32 <= width <= 4096, "Choose a width from 32 to 4096"
    )
    updated = []
    for spec in specs:
        w, h = spec["resolution"]
        require(
            all(type(x) is int and 16 <= x <= 8192 for x in (w, h)),
            "Invalid camera size",
        )
        height = round(h * width / w)
        require(16 <= height <= 8192, "Scaled height outside 16 to 8192 pixels")
        require(
            type(spec["fx_px"]) in (int, float) and 0 < spec["fx_px"] < 1e6,
            "Invalid focal length",
        )
        updated.append(
            spec
            if w == width
            else dict(spec, resolution=[width, height], fx_px=spec["fx_px"] * width / w)
        )
    return updated


def resolve_preset(preset, specs, *, backend="isaac"):
    """Static sizing rule, independent of GPU access. Restrict parallelism to small jobs."""
    require(backend in ("isaac", "mujoco"), "Choose an Isaac or MuJoCo scene")
    if preset != "auto":
        require(
            preset in ("reuse", "serial")
            or (backend == "mujoco" and preset == "preview")
            or (backend == "isaac" and preset == "parallel"),
            "Unknown render preset for " + backend,
        )
        return preset
    if backend == "isaac" and 1 < len(specs) <= 3:
        pixels = sum(w * h for w, h in (s["resolution"] for s in specs))
        if pixels <= 3 * 320 * 240:
            return "parallel"
    return "reuse"


def validate_spec(spec, scene):
    require(isinstance(spec, dict), "Expected a camera declaration")
    require(spec["projection"] == "pinhole", "Only pinhole cameras supported")
    w, h = spec["resolution"]
    require(
        all(type(v) is int and 16 <= v <= 8192 for v in (w, h)), "Invalid camera size"
    )
    require(
        type(spec["fx_px"]) in (int, float) and 0 < spec["fx_px"] < 1e6,
        "Invalid focal length",
    )
    if "clip_m" in spec:
        near, far = spec["clip_m"]
        require(
            all(type(x) in (int, float) for x in (near, far))
            and 0 < near < far < float("inf"),
            "Invalid camera clipping range",
        )
    require(spec["parent"] in ["world", *scene["mounts"]], "Unregistered camera mount")
    if "up" in spec:
        camera_pose(dict(spec, parent="world"), {})
    for key in ("offset", "look_at"):
        x = np.asarray(spec[key], dtype=float)
        require(x.shape == (3,) and np.isfinite(x).all(), f"Invalid camera {key}")
    require(
        np.linalg.norm(np.subtract(spec["offset"], spec["look_at"])) > 1e-6,
        "Invalid camera direction",
    )


def check_stream(f, source, scene, spec, *, diagnostic=False, full=True):
    n = len(source["samples/sample_id"])
    name = spec["id"]
    require(
        f.attrs["camera"] == name and f.attrs["complete"],
        "Incomplete or swapped camera",
    )
    for key in (
        "sample_id",
        "segment",
        "control_id",
        "frame_id",
        "pose",
        "jpeg",
        "errors",
        "physics_delta",
        "time_delta",
        "attempts",
        "elapsed",
    ):
        require(len(f[key]) == n, f"{name} missing {key} rows")
    frames = 0
    prior = -1
    observed, predicted = [], []
    maxima = np.zeros(4)
    for start in range(0, n, 128):
        sl = slice(start, start + 128)
        for key in ("sample_id", "segment", "control_id"):
            check_rows(
                f[key][sl] == source["samples/" + key][sl],
                f"{name} {key} mismatch",
                key,
                start,
                "images",
                name,
            )
        ids = f["frame_id"][sl].astype(np.int64)
        check_rows(
            np.r_[ids[0] > prior, np.diff(ids) > 0],
            f"{name} repeated or reordered renderer frame",
            "frame_id",
            start,
            "images",
            name,
        )
        prior = ids[-1]
        err = f["errors"][sl]
        limits = (
            RIGID_TOLERANCE
            if scene.get("profile") in (RIGID, PANDA, PORTABLE)
            else QUALITY["pose_tolerance"]
        )
        require(err.shape == (len(ids), 4), f"{name} state fidelity dimensions")
        check_rows(
            (err >= 0) & (err <= limits),
            f"{name} state fidelity",
            "errors",
            start,
            "images",
            name,
        )
        maxima = np.maximum(maxima, err.max(axis=0))
        check_rows(
            (f["physics_delta"][sl] == 0) & (np.abs(f["time_delta"][sl]) <= 1e-10),
            f"{name} added physics time",
            "physics_delta",
            start,
            "images",
            name,
        )
        transforms = (
            source["samples/mounts"][sl] if scene["mounts"] else [()] * len(ids)
        )
        positions = source["samples/objects"][sl] if diagnostic else None
        poses = f["pose"][sl]
        for j, mount in enumerate(transforms):
            k = start + j
            expected = camera_pose(spec, dict(zip(scene["mounts"], mount)))
            p = poses[j]
            if not (
                np.isfinite(p).all()
                and np.linalg.norm(expected[:3] - p[:3]) < 0.0002
                and abs(np.linalg.norm(p[3:]) - 1) < 1e-4
                and angle_deg(expected[3:], p[3:]) < 0.05
            ):
                raise RowError(
                    f"{name} camera extrinsics mismatch at {k}",
                    "images",
                    k,
                    "pose",
                    name,
                )
            if full:
                try:
                    rgb = decode(f["jpeg"][k], tuple(spec["resolution"]))
                    require(rgb.max() > 0, "Black frame")
                except (OSError, ValueError) as exc:
                    raise RowError(
                        f"{name} sample {k}: {exc}", "images", k, "jpeg", name
                    ) from exc
                frames += 1
                if diagnostic:
                    xy = marker(rgb)
                    observed.append(xy if xy is not None else [np.nan, np.nan])
                    predicted.append(
                        project(
                            positions[j, scene["objects"].index("Calibration"), :3],
                            expected,
                            spec,
                        )
                    )
    summary = dict(
        camera=name,
        source_ids=n,
        decoded=frames,
        max_errors=maxima.tolist(),
        physics_delta=0,
    )
    if full and diagnostic:
        summary["alignment"] = alignment(observed, predicted, spec["resolution"])
    return summary


@contextmanager
def _stream(shard):
    """Open either a standalone checkpoint or a view in a verified version."""
    path, group = shard if isinstance(shard, tuple) else (shard, "/")
    with h5py.File(path, "r") as f:
        yield f[group]


def check_file(path, src, meta, spec, *, images=True):
    with _stream(path) as f, h5py.File(src / "trajectory.hdf5", "r") as source:
        return check_stream(
            f,
            source,
            meta["scene"],
            spec,
            diagnostic=meta["scene"]["diagnostic"],
            full=images,
        )


@contextmanager
def exclusive(root):
    """OS locks are released after a crash. Do not use an orphaned marker as a lock."""
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".render-lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("A writer already owns this output directory") from exc
        yield


def _merge(path, src, meta, specs, shards):
    with h5py.File(path, "x") as out:
        out.attrs["episode_id"] = meta["episode_id"]
        out.attrs["source_sha256"] = meta["trajectory_sha256"]
        for spec in specs:
            name = spec["id"]
            with _stream(shards[name]) as stream:
                group = out.create_group("streams/" + name)
                group.attrs.update(stream.attrs)
                for key, ds in stream.items():
                    if key == "jpeg":
                        # Re-encode no pixels. Copy variable byte arrays one frame at a time.
                        target = group.create_dataset(
                            key,
                            (len(ds),),
                            dtype=h5py.vlen_dtype(np.dtype("uint8")),
                            chunks=(min(64, len(ds)),),
                        )
                        for k in range(len(ds)):
                            target[k] = ds[k]
                    else:
                        stream.copy(ds, group, name=key)
                out.require_group("observations/images")[name] = group["jpeg"]
        out.flush()


def version_path(path):
    path = Path(path)
    ref = json.loads((path / "render.json").read_text(encoding="utf-8"))
    token = ref["render_id"]
    require(re.fullmatch("[0-9a-f]{64}", token) is not None, "Invalid render ID")
    version = path / "versions" / token
    require(
        version.resolve().is_relative_to(path.resolve()),
        "Render reference outside root",
    )
    return version


def _verify_version(version, profile=None, images=True):
    info = json.loads((version / "index.json").read_text(encoding="utf-8"))
    spec = info["recipe"]
    require(identity(spec) == info["render_id"], "Inconsistent render recipe")
    src = version / "episode"
    report = inspect_episode(src, profile, False)
    meta = metadata(src, verify=False)
    require(
        identity(meta) == spec["source"],
        "Episode metadata differs from rendered version",
    )
    image_path = version / "images.hdf5"
    require(digest(image_path) == info["images_sha256"], "Merged image digest mismatch")
    checks = {}
    with (
        h5py.File(image_path, "r") as f,
        h5py.File(src / "trajectory.hdf5", "r") as source,
    ):
        require(
            f.attrs["episode_id"] == meta["episode_id"]
            and f.attrs["source_sha256"] == meta["trajectory_sha256"],
            "Merged source mismatch",
        )
        require(
            set(f["observations/images"])
            == set(f["streams"])
            == {s["id"] for s in spec["cameras"]},
            "Merged camera set mismatch",
        )
        for cam in spec["cameras"]:
            name = cam["id"]
            stream = f["streams/" + name]
            require(
                stream["jpeg"].id == f["observations/images/" + name].id,
                "Wrong image mapping",
            )
            checks[name] = check_stream(
                stream,
                source,
                meta["scene"],
                cam,
                diagnostic=meta["scene"]["diagnostic"],
                full=images,
            )
    kept = spec.get("live", {})
    require(
        isinstance(kept, dict)
        and kept.keys() <= checks.keys()
        and all(
            isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v)
            for v in kept.values()
        ),
        "Invalid live camera provenance",
    )
    # Early built-in captures predate both the live digest map and recorded_live.
    # The old format only supported an unmodified, fully online camera set.
    if spec["mode"] == "online" and "live" not in spec:
        scene = meta["scene"]
        plan = meta["plan"].get("cameras")
        require(
            scene["profile"] in (VERSION, PANDA)
            and "recorded_live" not in scene
            and spec["cameras"] == scene["cameras"]
            and len(spec["cameras"]) == len(checks) > 0
            and isinstance(plan, dict)
            and plan.keys() == checks.keys()
            and all(
                isinstance(entry, dict) and entry.get("effective") == "live"
                for entry in plan.values()
            ),
            "Inconsistent legacy live camera provenance",
        )
        kept = checks.keys()
        report["notes"].append(
            "Legacy online recording. Camera origin follows the recorded capture "
            "plan. Only the merged image file has a stored digest."
        )
    modes = {"serial", "parallel", "reuse"}
    if kept:
        modes = (
            {"online"} if len(kept) == len(checks) else {"hybrid-" + m for m in modes}
        )
    elif meta["scene"]["backend"] == "mujoco" and spec["mode"] == "preview":
        size = spec["quality"].get("shadow_size")
        require(type(size) is int and 0 <= size <= 512, "Unknown preview shadow size")
        modes.add("preview")
        report["notes"].append(f"MuJoCo preview with a {size} px shadow map.")
    require(spec["mode"] in modes, "Inconsistent live camera provenance")
    report.update(
        render_id=info["render_id"],
        image_layout="merged",
        image_sources={name: "live" if name in kept else "offline" for name in checks},
        cameras=list(checks),
        checks=checks,
        decoded=sum(c["decoded"] for c in checks.values()),
    )
    report["capabilities"]["renderable"] = (
        (
            "yes: validated live views"
            if len(kept) == len(checks)
            else "yes: validated live and reconstructed views"
            if kept
            else "yes: validated state reconstruction"
        )
        if images
        else "integrity only"
    )
    if not images:
        report["notes"].append("Image contents and visual timing were not checked.")
    elif meta["scene"]["diagnostic"]:
        report["notes"].append(
            "Moving marker alignment checked on decoded calibration views."
        )
    elif meta["scene"]["profile"] in (RIGID, PORTABLE):
        report["notes"].append(
            "Custom scene. Pose readback and frame IDs passed. Independent image timing requires your own calibration."
        )
    else:
        report["notes"].append(
            "Marker-free task. Check the paired calibration run for independent visual timing evidence."
        )
    return report


def inspect_render(path, profile=None, images=True):
    version = version_path(path)
    report = _verify_version(version, profile, images)
    require(report["render_id"] == version.name, "Render directory ID mismatch")
    return report


def live_registry(source, meta):
    """Never turn a missing recorded stream silently into a new camera render."""
    scene = meta["scene"]
    path = Path(source).resolve() / "live" / "index.json"
    expected = scene.get("recorded_live")
    if not path.is_file():
        require(
            not expected,
            "Missing live camera index. Restore it or use --rerender-live.",
        )
        return None
    require(path.resolve() == path, "Live registry outside the recording")
    saved = json.loads(path.read_text(encoding="utf-8"))
    require(
        saved["source"] == identity(meta)
        and saved["quality"] == quality(scene["profile"]),
        "Live data belongs to a different episode or quality preset",
    )
    streams = saved["streams"]
    require(isinstance(streams, dict) and streams, "Empty live camera registry")
    if expected is not None:
        require(
            isinstance(expected, list)
            and len(expected) == len(streams)
            and set(expected) == set(streams),
            "Missing or unexpected live views",
        )
    registry = {spec["id"]: spec for spec in scene["cameras"]}
    Config().resolve(scene["cameras"])
    for name, item in streams.items():
        require(
            name in registry and item["spec"] == registry[name],
            "Unexpected live camera " + name,
        )
        file = path.parent / (name + ".hdf5")
        require(
            file.resolve() == file and file.is_file(),
            "Missing or external live camera " + name,
        )
    return saved


def check_live(source, meta, *, images):
    """Check the live recording against its own index, including hashes and frame IDs."""
    source = Path(source).resolve()
    saved = live_registry(source, meta)
    checks = {}
    if saved:
        for name, item in saved["streams"].items():
            path = source / "live" / (name + ".hdf5")
            require(digest(path) == item["sha256"], f"{name} online shard changed")
            checks[name] = check_file(path, source, meta, item["spec"], images=images)
    return checks


def _batches(specs, preset):
    """A reused render product keeps its resolution for its entire lifetime."""
    if preset == "parallel":
        return [specs] if specs else []
    if preset == "serial":
        return [[s] for s in specs]
    groups = {}
    for spec in specs:
        groups.setdefault(tuple(spec["resolution"]), []).append(spec)
    return list(groups.values())


def _commit_shard(temp, src, meta, cam, dst, key):
    check = check_file(temp, src, meta, cam)
    checksum = digest(temp)
    os.replace(temp, dst)
    write_json(
        dst.with_suffix(".json"),
        dict(key=key, digest=checksum, check=check),
    )
    return dict(camera=cam["id"], reused=False, sha256=checksum, check=check)


def _finish_passes(
    out, log, src, meta, todo, pending, shards, keys, *, interrupted=False
):
    """Verify closed views independently. Keep useful work if any other view fails."""
    first_error = None
    for cam in todo:
        name = cam["id"]
        temp = Path(pending[name])
        ready = temp.with_suffix(".ready")
        try:
            if interrupted and not ready.is_file():
                continue
            stage = _commit_shard(ready, src, meta, cam, shards[name], keys[name])
            log["stages"].append(stage)
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            # Never promote a damaged file or lose a different, valid camera.
            log.setdefault("invalid_views", []).append(name)
            first_error = first_error or exc
        finally:
            temp.unlink(missing_ok=True)
            ready.unlink(missing_ok=True)
    write_json(out / "last-run.json", log)
    if first_error is not None and not interrupted:
        raise first_error


def _cached_view(dst, cam, verified):
    """A compact cache references a published view, never another cache entry."""
    entry = json.loads(dst.with_suffix(".json").read_text(encoding="utf-8"))
    require(
        entry["key"] == dst.stem and re.fullmatch("[0-9a-f]{64}", entry["digest"]),
        "Invalid cache receipt",
    )
    if "version" not in entry:
        require(digest(dst) == entry["digest"], "Checkpoint digest mismatch")
        return dst, entry["digest"]
    token = entry["version"]
    require(re.fullmatch("[0-9a-f]{64}", token), "Invalid cache reference")
    if token not in verified:
        root = dst.parent.parent / "versions" / token
        images = root / "images.hdf5"
        index = root / "index.json"
        require(
            images.resolve() == images and index.resolve() == index,
            "External cache reference",
        )
        info = json.loads(index.read_text(encoding="utf-8"))
        recipe = info["recipe"]
        require(identity(recipe) == info["render_id"] == token, "Wrong cached version")
        require(digest(images) == info["images_sha256"], "Cached image digest mismatch")
        verified[token] = (images, recipe)
    images, recipe = verified[token]
    base = {k: v for k, v in recipe.items() if k not in ("revision", "cameras")}
    require(
        cam in recipe["cameras"] and identity(dict(base, camera=cam)) == dst.stem,
        "Wrong cached camera settings",
    )
    return (images, "streams/" + cam["id"]), entry["digest"]


def _compact(cache, token, shards):
    """Only discard redundant internal checkpoints after the merged file passed inspection."""
    saved = 0
    for path in shards.values():
        if not isinstance(path, Path) or path.parent != cache:
            continue
        try:
            sidecar = path.with_suffix(".json")
            entry = json.loads(sidecar.read_text(encoding="utf-8"))
            size = path.stat().st_size
            write_json(sidecar, dict(entry, version=token))
            path.unlink()
            saved += size
        except (OSError, ValueError, TypeError):
            # A busy checkpoint may stay on disk. Never roll back a valid publication.
            continue
    return saved


def _published(out, token):
    """Find a matching publication, including the latest forced revision."""
    if (out / "render.json").is_file():
        try:
            active = version_path(out)
            published = json.loads((active / "index.json").read_text(encoding="utf-8"))[
                "recipe"
            ]
            published.pop("revision", None)
            if identity(published) == token:
                return active
        except (OSError, TypeError, ValueError, KeyError, AttributeError):
            pass
    return out / "versions" / token


def render(
    source,
    out,
    *,
    cameras=None,
    names=None,
    width=None,
    serial=None,
    preset=None,
    force=False,
    online=None,
    after_camera=None,
    restorer=None,
    _run_in_session=None,
    **runtime,
):
    """Publish verified views. Default to one process per camera.

    With preset="reuse", same-size cameras take turns on a single render product.
    The legacy serial=False option selects the simultaneous "parallel" preset.
    """
    from .doctor import interpreter

    require(serial is None or preset is None, "Choose preset or serial, not both")
    if preset is None:
        preset = "serial" if serial is None or serial else "parallel"
    require(
        preset != "preview",
        "Preview shadows apply only to MuJoCo. Choose auto, reuse or serial for Isaac Sim.",
    )
    require(preset in ("serial", "parallel", "reuse", "auto"), "Unknown render preset")
    src, out = Path(source).resolve(), Path(out).resolve()
    require(out != src and not src.is_relative_to(out), "Use a separate output tree")
    report = inspect_episode(src)
    meta = metadata(src, verify=False)
    scene = meta["scene"]
    custom = scene["profile"] == RIGID
    portable = scene["profile"] == PORTABLE
    require(
        scene["backend"] == "isaac"
        and (
            custom
            or portable
            or (
                scene["profile"] in (VERSION, PANDA)
                and scene["asset"]["version"] == scene["profile"]
                and ((scene.get("variant") == "panda") == (scene["profile"] == PANDA))
            )
        ),
        "No verified scene restorer for this episode",
    )
    if custom:
        restorer = str(validate_factory(scene, restorer))
    else:
        require(restorer is None, "This recording does not need a custom scene factory")
    if portable:
        verified_files(src / "scene", scene["asset"])
    require(
        not report["missed"] and not report["missing_ticks"],
        "Incomplete command stream",
    )
    specs = select_views(
        cameras if cameras is not None else scene["cameras"], names, width
    )
    for spec in specs:
        validate_spec(spec, scene)
    graphics = (
        runtime.get("graphics")
        or os.getenv("S2H_GRAPHICS")
        or ("d3d12" if os.name == "nt" else "vulkan")
    )
    exe = interpreter(runtime.get("python"))
    version = exe.parent / "VERSION" if exe else None
    stack = (
        version.read_text().strip()
        if version and version.exists()
        else scene.get("version")
    )
    saved = live_registry(src, meta) if online is not False else None
    keep = {}
    if saved:
        for cam in specs:
            name = cam["id"]
            item = saved["streams"].get(name)
            if (
                width is not None
                and item
                and item["spec"]["resolution"] != cam["resolution"]
            ):
                raise ValueError(
                    f"{name} was recorded live at another size. Use --rerender-live to render from state."
                )
            if item and item["spec"] == cam:
                path = src / "live" / (name + ".hdf5")
                require(digest(path) == item["sha256"], f"{name} online shard changed")
                keep[name] = path
    if online is True and not keep:
        raise ValueError("No verified live streams for the requested camera settings")
    deferred = [s for s in specs if s["id"] not in keep]
    preset = resolve_preset(preset, deferred)
    method = "online" if len(keep) == len(specs) else preset
    recipe = dict(
        source=identity(meta),
        quality=quality(scene["profile"]),
        graphics=graphics,
        isaac=stack,
        mode=method if not keep or method == "online" else "hybrid-" + method,
    )
    if keep:
        recipe["live"] = {
            name: saved["streams"][name]["sha256"] for name in sorted(keep)
        }
    token = identity(dict(recipe, cameras=specs))
    start = time.perf_counter()
    with exclusive(out):
        for name in ("versions", "cache", "logs"):
            child = out / name
            require(child.resolve() == child, "Use local output folders without links")
            child.mkdir(exist_ok=True)
        version = out / "versions" / token if force else _published(out, token)
        # A compact publication is itself the durable checkpoint. A repeat
        # should not need its cache directory, Kit or a second JPEG decode.
        if preset != "serial" and version.is_dir() and not force:
            try:
                previous = inspect_render_version(version)
            except (OSError, ValueError, KeyError, RuntimeError, TypeError):
                pass
            else:
                stages = [
                    dict(camera=s["id"], reused=True, version=version.name)
                    for s in specs
                ]
                log = dict(
                    render_id=version.name,
                    stages=stages,
                    status="complete",
                    decoded=previous["decoded"],
                    duration_s=time.perf_counter() - start,
                    released_cache_bytes=0,
                )
                write_json(out / "render.json", dict(render_id=version.name))
                write_json(out / "last-run.json", log)
                return log
        batches = [[s] for s in specs if s["id"] in keep]
        batches.extend(_batches(deferred, preset))
        shards = {}
        verified = {}
        log = dict(render_id=token, stages=[], status="incomplete")
        write_json(out / "last-run.json", log)
        for batch in batches:
            todo = []
            keys = {}
            for cam in batch:
                name = cam["id"]
                key = identity(dict(recipe, camera=cam))
                keys[name] = key
                dst = out / "cache" / (key + ".hdf5")
                shards[name] = dst
                sidecar = dst.with_suffix(".json")
                if not force and sidecar.is_file():
                    try:
                        cached, checksum = _cached_view(dst, cam, verified)
                        check_file(cached, src, meta, cam)
                    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
                        pass
                    else:
                        shards[name] = cached
                        log["stages"].append(
                            dict(camera=name, reused=True, sha256=checksum)
                        )
                        continue
                todo.append(cam)
            if not todo:
                continue
            pending = {
                s["id"]: str(out / "cache" / (uuid4().hex + ".inprogress"))
                for s in todo
            }
            live = todo[0]["id"] in keep
            reused_process = not live and preset == "reuse"
            if live:
                for name, temp in pending.items():
                    shutil.copyfile(keep[name], temp)
                    log["stages"].append(dict(live=name))
            else:
                job = dict(
                    mode="render",
                    source=str(src),
                    specs=todo,
                    shards=pending,
                    variant=scene.get("variant", "desk"),
                    camera_width=scene["cameras"][0]["resolution"][0],
                    diagnostic=scene["diagnostic"],
                    seed=scene.get("seed", 1),
                    quality=QUALITY["jpeg"],
                    warmup=QUALITY["warmup"],
                    subframes=QUALITY["subframes"],
                )
                if custom:
                    job["restorer"] = restorer
                if portable:
                    job["portable"] = recipe["source"]
                if preset in ("reuse", "parallel") and not custom:
                    job["synchronous"] = True
                if reused_process:
                    job["reuse"] = True
                try:
                    if _run_in_session is None:
                        run = launch(job, out / "logs", **runtime)
                    else:
                        run = _run_in_session(job, out / "logs")
                    require(
                        run["result"]["samples"] == meta["samples"],
                        "Worker sample count differs",
                    )
                except (RuntimeError, ValueError, KeyError, OSError, KeyboardInterrupt):
                    if reused_process:
                        _finish_passes(
                            out,
                            log,
                            src,
                            meta,
                            todo,
                            pending,
                            shards,
                            keys,
                            interrupted=True,
                        )
                    raise
                log["stages"].append(dict(worker=run))
            if reused_process:
                # All passes have already returned. Commit before invoking any user callback.
                _finish_passes(out, log, src, meta, todo, pending, shards, keys)
                if after_camera:
                    for cam in todo:
                        after_camera(cam["id"])
                continue
            for cam in todo:
                name = cam["id"]
                temp = Path(pending[name])
                stage = _commit_shard(temp, src, meta, cam, shards[name], keys[name])
                log["stages"].append(stage)
                write_json(out / "last-run.json", log)
                if after_camera:
                    after_camera(name)
        if (
            version.exists()
            and not force
            and all(item.get("reused") for item in log["stages"])
        ):
            try:
                report = inspect_render_version(version)
                token = version.name
                log["render_id"] = token
            except (ValueError, KeyError, RuntimeError, OSError):
                report = None
        else:
            report = None
        if report is None:
            begin = time.perf_counter()
            with TemporaryDirectory(dir=out / "versions", suffix=".inprogress") as work:
                staging = Path(work) / "publish"
                (staging / "episode").mkdir(parents=True)
                for name in ("manifest.json", "trajectory.hdf5"):
                    shutil.copyfile(src / name, staging / "episode" / name)
                copy_scene(src, staging / "episode", scene)
                _merge(staging / "images.hdf5", src, meta, specs, shards)
                write_json(
                    staging / "index.json",
                    dict(
                        render_id=token,
                        recipe=dict(recipe, cameras=specs),
                        images_sha256=digest(staging / "images.hdf5"),
                    ),
                )
                report = _verify_version(staging)
                if version.exists():
                    # Windows cannot atomically replace a populated directory. Publish by pointer.
                    unique = dict(recipe, cameras=specs, revision=uuid4().hex)
                    token = identity(unique)
                    idx = json.loads(
                        (staging / "index.json").read_text(encoding="utf-8")
                    )
                    write_json(
                        staging / "index.json",
                        dict(idx, render_id=token, recipe=unique),
                    )
                    version = out / "versions" / token
                    report["render_id"] = token
                    log["render_id"] = token
                os.replace(staging, version)
            log["merge_s"] = time.perf_counter() - begin
        write_json(out / "render.json", dict(render_id=token))
        if preset in ("reuse", "parallel"):
            log["released_cache_bytes"] = _compact(out / "cache", token, shards)
        log.update(
            status="complete",
            duration_s=time.perf_counter() - start,
            decoded=report["decoded"],
        )
        write_json(out / "last-run.json", log)
        return log


def inspect_render_version(version):
    report = _verify_version(version)
    require(report["render_id"] == version.name, "Version name mismatch")
    return report
