"""Sidecars for native Cobot data. No mutation or relabelling as an original RGB recording."""

from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4

import h5py
import numpy as np

from .contracts import CAMERAS, COBOT_STATE, front16
from .geometry import angle_deg
from .inspect import decode, inspect_legacy, require
from .render import QUALITY, exclusive, identity, _merge
from .storage import digest, write_json


def _check(stream, f, worker):
    from .adapters.isaac.cobot import TOLERANCE, transform

    n = len(f["action"])
    cam = worker["camera"]
    visibility = worker.get("visibility_probe")
    require(
        visibility
        and visibility["changed_pixels"] > visibility["noise_pixels"] + 120
        and visibility["mean"] > visibility["background_noise"] + 0.18,
        "Missing robot visibility proof. Re-render with the current native adapter.",
    )
    require(
        stream.attrs["camera"] == cam and stream.attrs["complete"],
        "Incomplete native camera",
    )
    require(all(len(ds) == n for ds in stream.values()), "Wrong native stream length")
    require(
        np.array_equal(stream["sample_id"][:], np.arange(n))
        and np.all(stream["segment"][:] == 0)
        and np.array_equal(stream["control_id"][:], f["physics_steps"][:]),
        "Wrong source ROW or historical loop ID",
    )
    require(
        (np.diff(stream["frame_id"][:].astype(np.int64)) > 0).all(),
        "Repeated render frame",
    )
    require(
        (stream["physics_delta"][:] == 0).all()
        and (abs(stream["time_delta"][:]) <= 1e-10).all(),
        "Unexpected physics advance",
    )
    failures = stream["errors"][:]
    require(
        np.all((failures >= 0) & (failures <= TOLERANCE)), "Readback threshold failed"
    )
    local = np.asarray(worker["mount_from_camera"])
    maxima = failures.max(axis=0)
    front_diff = 0.0
    delta = []
    previous = None
    for k in range(n):
        desired = front16(f["observations/qpos"][k])
        actual = stream["front16"][k]
        gap = float(abs(desired - actual).max())
        require(gap <= 0.005, f"{cam} front DOF mismatch at {k}")
        front_diff = max(front_diff, gap)
        expected = transform(stream["mount"][k], local)
        measured = stream["pose"][k]
        require(
            np.linalg.norm(expected[:3] - measured[:3]) <= 0.0002
            and angle_deg(expected[3:], measured[3:]) <= 0.05,
            f"{cam} camera pose mismatch at {k}",
        )
        rgb = decode(stream["jpeg"][k], (320, 240))
        require(rgb.max() > 0, f"Black image at {cam} {k}")
        if previous is not None:
            delta.append(float(np.mean(abs(previous - rgb.astype(np.int16)))))
        previous = rgb.astype(np.int16)
    return dict(
        camera=cam,
        decoded=n,
        physics_delta=0,
        front16_max=front_diff,
        max_errors=maxima.tolist(),
        visibility_probe=visibility,
        max_adjacent_mae=max(delta, default=0),
        intrinsics=worker["intrinsics"],
        parent=worker["parent"],
    )


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compat_version(out):
    out = Path(out)
    key = _read(out / "compat.json")["render_id"]
    require(
        isinstance(key, str)
        and len(key) == 64
        and all(c in "0123456789abcdef" for c in key),
        "Invalid native version ID",
    )
    p = out / "versions" / key
    require(p.resolve().is_relative_to(out.resolve()), "Invalid native version path")
    return p


def inspect_compat(out, profile=None, images=True):
    version = compat_version(out)
    return _inspect(version, profile, images)


def _inspect(version, profile=None, images=True):
    info = _read(version / "index.json")
    recipe = info["recipe"]
    require(identity(recipe) == info["render_id"], "Changed Cobot recipe")
    src = version / "native.hdf5"
    require(
        recipe["source"] == digest(src)
        and info["images_sha256"] == digest(version / "images.hdf5"),
        "Native source or RGB digest changed",
    )
    report = inspect_legacy(src, profile, False)
    report.update(
        render_id=info["render_id"], cameras=list(recipe["cameras"]), checks={}
    )
    if images:
        with h5py.File(src, "r") as f, h5py.File(version / "images.hdf5", "r") as g:
            require(
                g.attrs["source_sha256"] == recipe["source"],
                "Mismatched source in native sidecar",
            )
            require(
                set(g["streams"])
                == set(recipe["cameras"])
                == set(g["observations/images"]),
                "Camera set differs",
            )
            for name in recipe["cameras"]:
                stream = g["streams/" + name]
                require(
                    g["observations/images/" + name].id == stream["jpeg"].id,
                    "Wrong native image alias",
                )
                check = _check(stream, f, info["workers"][name])
                require(name == check["camera"], "Wrong stream identity")
                report["checks"][name] = check
                report["decoded"] += check["decoded"]
    report["notes"].extend(
        [
            "Compatibility reconstruction. Only front16, robot root and cube are recorded.",
            "Other DOFs held at initialization. No independent marker evidence for historical pixels.",
            "Original inertial visual reference warning is preserved in worker results.",
        ]
    )
    report["capabilities"]["renderable"] = (
        "partial: front arms and recorded object read back, no historical full-state claim"
    )
    return report


def render_cobot(source, out, *, assets, mdl, cameras=CAMERAS, readbacks=1, **runtime):
    from .adapters.isaac.assets import verify
    from .runtime import launch
    from .doctor import interpreter

    src = Path(source).resolve()
    out = Path(out).resolve()
    assets, mdl = Path(assets).resolve(), Path(mdl).resolve()
    require(
        not out.is_relative_to(assets) and not src.is_relative_to(out),
        "Choose separate output",
    )
    require(
        cameras and len(cameras) == len(set(cameras)) and set(cameras) <= set(CAMERAS),
        "Invalid native camera selection",
    )
    report = inspect_legacy(src, "cobot", False)
    require(
        report["format"] == COBOT_STATE
        and not report["capabilities"]["renderable"].startswith("no:"),
        "Expected a complete Cobot state v2",
    )
    path, mapping = verify(assets, src, mdl=mdl)
    exe = interpreter(runtime.get("python"))
    version = exe.parent / "VERSION" if exe else None
    require(
        type(readbacks) is int and 1 <= readbacks <= 12, "Use 1–12 frozen readbacks"
    )
    quality = dict(
        QUALITY,
        warmup=5,
        implementation="cobot-front16-v6",
        readbacks=readbacks,
        renderer="RaytracedLighting",
        spp=None,
        pose_tolerance=[0.005, 0.005, 0.001, 0.5],
    )
    settings = dict(
        quality=quality,
        source=mapping["episode_sha256"],
        assets=identity(mapping),
        graphics=runtime.get("graphics")
        or os.getenv("S2H_GRAPHICS")
        or ("d3d12" if os.name == "nt" else "vulkan"),
        isaac=version.read_text().strip()
        if version and version.exists()
        else "unknown",
    )
    with exclusive(out):
        for name in ("logs", "cache", "versions"):
            (out / name).mkdir(exist_ok=True)
        shards, workers, checks = {}, {}, {}
        log = dict(status="incomplete", stages=[])
        write_json(out / "native-run.json", log)
        for name in cameras:
            key = identity(dict(settings, camera=name))
            dst = out / "cache" / (key + ".hdf5")
            meta = dst.with_suffix(".json")
            reused = False
            if dst.is_file() and meta.is_file():
                try:
                    prior = _read(meta)
                    require(
                        prior["key"] == key and prior["digest"] == digest(dst),
                        "Cache changed",
                    )
                    with h5py.File(dst, "r") as g, h5py.File(src, "r") as f:
                        checks[name] = _check(g, f, prior["result"])
                    workers[name] = prior["result"]
                    reused = True
                except (ValueError, KeyError, OSError, TypeError):
                    pass
            if not reused:
                temp = dst.with_name(uuid4().hex + ".inprogress")
                job = dict(
                    mode="cobot",
                    source=str(src),
                    assets=str(assets),
                    mdl=str(mdl),
                    readbacks=quality["readbacks"],
                    specs=[dict(id=name, resolution=[320, 240])],
                    shards={name: str(temp)},
                )
                run = launch(job, out / "logs", **runtime)
                workers[name] = run["result"]
                with h5py.File(temp, "r") as g, h5py.File(src, "r") as f:
                    checks[name] = _check(g, f, workers[name])
                os.replace(temp, dst)
                write_json(
                    meta, dict(digest=digest(dst), key=key, result=workers[name])
                )
                log["stages"].append(dict(worker=run))
            shards[name] = dst
            log["stages"].append(dict(camera=name, reused=reused, check=checks[name]))
            write_json(out / "native-run.json", log)
        recipe = dict(
            settings,
            cameras=list(cameras),
            shards={k: digest(v) for k, v in shards.items()},
        )
        key = identity(recipe)
        dst = out / "versions" / key
        report = None
        if dst.is_dir():
            try:
                report = _inspect(dst)
            except (OSError, ValueError, KeyError):
                recipe["revision"] = uuid4().hex
                key = identity(recipe)
                dst = out / "versions" / key
        if report is None:
            temp = out / "versions" / (uuid4().hex + ".inprogress")
            temp.mkdir()
            shutil.copyfile(src, temp / "native.hdf5")
            _merge(
                temp / "images.hdf5",
                src.parent,
                dict(
                    episode_id=settings["source"], trajectory_sha256=settings["source"]
                ),
                [dict(id=name) for name in cameras],
                shards,
            )
            write_json(
                temp / "index.json",
                dict(
                    recipe=recipe,
                    workers=workers,
                    render_id=key,
                    images_sha256=digest(temp / "images.hdf5"),
                ),
            )
            report = _inspect(temp)
            os.rename(temp, dst)
        write_json(out / "compat.json", dict(render_id=key))
        log.update(status="complete", render_id=key, decoded=report["decoded"])
        write_json(out / "native-run.json", log)
        return report
