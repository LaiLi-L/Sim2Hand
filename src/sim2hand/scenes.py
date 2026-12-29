"""Read a simulation scene and prepare editable camera and control files."""

from contextlib import contextmanager
from pathlib import Path
import os
import re
from tempfile import TemporaryDirectory

from .config import Config
from .controls import isaac_table, write_csv
from .inspect import require
from .storage import write_json
from .tasks import FEEDBACK, FEEDBACK_HZ, FEEDBACK_STEPS


@contextmanager
def new_folder(out):
    """Publish complete artifacts only. Never merge into an existing folder."""
    out = Path(out).absolute()
    require(not out.is_symlink() and not out.exists(), "Choose a new output directory")
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent, prefix=".s2h-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        yield stage
        require(
            not out.exists() and not out.is_symlink(),
            "Output appeared during processing",
        )
        os.rename(stage, out)


def _usd(path, roots, width):
    from .doctor import scene_check

    try:
        from pxr import Usd, UsdGeom, UsdPhysics
    except ImportError as exc:
        raise RuntimeError(
            "Inspect USD files with the optional usd-core package. Install it in the s2h environment"
        ) from exc
    path = Path(path).resolve(strict=True)
    scan = scene_check(path, roots)
    require(
        scan["status"] == "local files present",
        f"Check USD dependencies with s2h doctor --scene before opening: {scan['status']}",
    )
    stage = Usd.Stage.Open(str(path))
    require(stage, "Cannot open USD stage")
    joints, cameras, rigid, robots = [], [], [], []
    authored = []
    names = set()
    for prim in stage.Traverse():
        ident = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            robots.append(ident)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid.append(ident)
        if prim.IsA(UsdPhysics.Joint):
            kind = str(prim.GetTypeName())
            item = dict(name=ident, type=kind)
            for attr, key in (
                ("physics:lowerLimit", "lower"),
                ("physics:upperLimit", "upper"),
                ("physics:axis", "axis"),
            ):
                import math

                val = prim.GetAttribute(attr).Get()
                if val is not None and (
                    not isinstance(val, float) or math.isfinite(val)
                ):
                    item[key] = val
            if kind in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint"):
                item["unit"] = "degree" if "Revolute" in kind else "stage unit"
            joints.append(item)
        if prim.IsA(UsdGeom.Camera):
            camera = UsdGeom.Camera(prim)
            name = re.sub("[^A-Za-z0-9_-]", "_", str(prim.GetName()))[:80]
            try:
                Config().resolve([dict(id=name)])
            except ValueError:
                name = "camera"
            base = name
            while name.casefold() in names:
                name = f"{base}_{len(names)}" if name == base else name + "_"
            names.add(name.casefold())
            projection = str(camera.GetProjectionAttr().Get())
            authored.append(
                dict(
                    name=name,
                    prim=ident,
                    projection=projection,
                    focal_length=camera.GetFocalLengthAttr().Get(),
                    aperture=[
                        camera.GetHorizontalApertureAttr().Get(),
                        camera.GetVerticalApertureAttr().Get(),
                    ],
                )
            )
            if projection == "perspective":
                cameras.append(
                    dict(
                        id=name,
                        prim=ident,
                        resolution=[width, width * 3 // 4],
                        mode="deferred",
                        consumers=["training"],
                    )
                )
    return dict(
        backend="isaac",
        source="usd",
        name=path.name,
        up_axis=str(UsdGeom.GetStageUpAxis(stage)),
        meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
        time_codes_per_second=stage.GetTimeCodesPerSecond(),
        articulations=robots,
        bodies=rigid,
        joints=joints,
        native_cameras=authored,
        cameras=cameras,
    )


def _isaac(variant, width):
    from .adapters.isaac.desk import training_views

    names, units, source, count = isaac_table(variant)
    views = training_views("panda" if variant == "tower" else variant, width)
    return dict(
        backend="isaac",
        source=variant,
        control_hz=60,
        physics_dt=1 / 120,
        meters_per_unit=1,
        up_axis="Z",
        joints=[
            dict(name=n, unit=u, index=i) for i, (n, u) in enumerate(zip(names, units))
        ],
        actuators=[dict(name=n, index=i) for i, n in enumerate(names)],
        cameras=views,
        mounts=[v["parent"] for v in views if v["parent"] != "world"],
        controls=count,
    ), (source(i) for i in range(count))


def _preview(m, data, views, folder):
    from .mj.view import renderer, frame
    from .adapters.isaac.vision import encode

    from itertools import groupby

    output = {}
    for size, batch in groupby(views, key=lambda v: v["resolution"]):
        with renderer(m, size) as gl:
            for spec in batch:
                rgb, pose = frame(gl, m, data, spec)
                require(rgb.max() > 0, "Black camera view: " + spec["id"])
                name = spec["id"] + ".jpg"
                (folder / name).write_bytes(encode(rgb, 94).tobytes())
                output[spec["id"]] = dict(file=name, pose=pose.tolist())
    return output


def scene(
    backend,
    *,
    out=None,
    model=None,
    task=None,
    keyframe=None,
    variant="desk",
    stage=None,
    asset_roots=(),
    width=320,
    preview=False,
    cameras=None,
    names=None,
    control_hz=None,
):
    """Return an inventory. Pass out to also create an editable example directory."""
    from .adapters.isaac.desk import WIDTHS

    require(width in WIDTHS, f"Choose width from {WIDTHS}")
    rows = None
    if backend == "mujoco":
        from .mj.models import initial, load_model, scripted, table_xml
        from .mj.record import control_rate
        from .mj.registry import check_views, inventory

        require(
            not stage and not asset_roots and variant == "desk",
            "Use --model for MuJoCo",
        )
        require(model is None or task is None, "Select one MJCF or a built-in task")
        require(not preview or out is not None, "Use --out to save the preview")
        task = task or "push"
        feedback = model is None and task in FEEDBACK
        if feedback:
            require(
                control_hz in (None, FEEDBACK_HZ),
                f"The {task} controller runs at {FEEDBACK_HZ} Hz",
            )
            control_hz = FEEDBACK_HZ
        m = load_model(model, task=task)
        if model is None and keyframe is None:
            keyframe = "home"
        data = initial(m, keyframe)
        info = inventory(m, width=width)
        info.update(
            source=task if model is None else "mjcf",
            control_hz=control_rate(m, control_hz),
            keyframe=keyframe,
            qpos=data.qpos.tolist(),
            ctrl=data.ctrl.tolist(),
        )
        if m.nu:
            count = FEEDBACK_STEPS if feedback else 80
            rows = scripted(task, count) if model is None else [data.ctrl.copy()] * 20
            info["controls"] = count if model is None else 20
        if cameras is not None:
            info["cameras"] = cameras
    elif backend == "isaac":
        require(
            model is None
            and not (task or keyframe or preview or control_hz is not None)
            and cameras is None,
            "Use --scene for USD or --variant for the built-in Isaac hosts",
        )
        if stage is not None:
            require(variant == "desk", "Select a local scene or a built-in variant")
            info = _usd(stage, asset_roots, width)
        else:
            require(not asset_roots, "Use asset roots with --scene")
            info, rows = _isaac(variant, width)
    else:
        raise ValueError("Choose mujoco or isaac")
    if names is not None:
        require(
            names and set(names) <= {v["id"] for v in info["cameras"]},
            "Unknown requested camera",
        )
        info["cameras"] = [v for v in info["cameras"] if v["id"] in names]
    if out is not None:
        views = info["cameras"]
        if backend == "mujoco":
            check_views(views, info["mounts"])
        elif len(views) > 16:
            raise ValueError("Select up to 16 cameras with --camera")
        with new_folder(out) as folder:
            if backend == "mujoco" and model is None:
                (folder / "model.xml").write_bytes(table_xml(task).encode())
            if rows is not None:
                write_csv(
                    folder / "controls.csv",
                    [a["name"] for a in info["actuators"]],
                    rows,
                )
            write_json(folder / "cameras.json", views)
            if views or backend == "mujoco":
                write_json(
                    folder / "preflight.json",
                    {
                        k: info[k]
                        for k in (
                            "backend",
                            "cameras",
                            "mounts",
                            "control_hz",
                            "physics_dt",
                            "meters_per_unit",
                            "up_axis",
                        )
                        if k in info
                    },
                )
            if preview:
                info["preview"] = _preview(m, data, views, folder)
            write_json(folder / "scene.json", info)
    return info
