"""Native cameras, model inventory and opt-in integration state recording."""

import math

import numpy as np

from ..adapters.mujoco import actuator_names, joint_names
from ..config import Config
from ..geometry import quaternion, rotation
from ..render import validate_spec
from .models import engine, fingerprint


def _names(names, prefix, *, safe=False):
    used = {name.casefold() for name in names if name}
    taken = set()
    for i, name in enumerate(names):
        valid = bool(name) and name.casefold() not in taken
        if valid and safe:
            try:
                Config().resolve([dict(id=name)])
            except ValueError:
                valid = False
        if not valid:
            name = f"{prefix}_{i}"
            while name.casefold() in used:
                name += "_"
        taken.add(name.casefold())
        used.add(name.casefold())
        yield name


def body_names(model):
    return list(
        _names(["world"] + [model.body(i).name for i in range(1, model.nbody)], "body")
    )


def site_names(model):
    return list(_names([model.site(i).name for i in range(model.nsite)], "site"))


def _cameras(model):
    mj = engine()
    bodies = body_names(model)
    used = {name.casefold() for name in bodies}
    names = _names(
        [model.camera(i).name for i in range(model.ncam)], "camera", safe=True
    )
    for i, name in enumerate(names):
        mode = mj.mjtCamLight(model.cam_mode[i])
        item = dict(
            id=name,
            name=model.camera(i).name,
            body=bodies[model.cam_bodyid[i]],
            mode=mode.name.removeprefix("mjCAMLIGHT_").lower(),
        )
        if (hasattr(model, "cam_orthographic") and model.cam_orthographic[i]) or (
            hasattr(model, "cam_projection") and model.cam_projection[i]
        ):
            item["reason"] = "Orthographic projection"
        elif np.any(model.cam_sensorsize[i]):
            item["reason"] = "Physical lens. Supply a centered pinhole camera"
        elif not 0 < model.cam_fovy[i] < 180:
            item["reason"] = "Invalid vertical field of view"
        elif mode != mj.mjtCamLight.mjCAMLIGHT_FIXED:
            # Track and target cameras have optical poses independent of the
            # parent body orientation. Keep their frames in the regular log.
            mount = "camera_" + name
            while mount.casefold() in used:
                mount += "_"
            used.add(mount.casefold())
            item["mount"] = mount
        yield i, item


def mount_ids(model):
    """Map a recorded frame name to a body or a native tracking camera."""
    ids = {name: ("body", i) for i, name in enumerate(body_names(model)) if i}
    ids.update({c["mount"]: ("camera", i) for i, c in _cameras(model) if "mount" in c})
    return ids


def camera_specs(model, width=320):
    """Translate perspective cameras, or frame the model bounds."""
    if type(width) is not int or not 32 <= width <= 4096:
        raise ValueError("Choose a camera width between 32 and 4096")
    h = width * 3 // 4
    scale = float(model.stat.extent)
    common = dict(
        projection="pinhole",
        resolution=[width, h],
        clip_m=[float(model.vis.map.znear) * scale, float(model.vis.map.zfar) * scale],
        consumers=["training"],
        mode="deferred",
    )
    views = []
    for i, item in _cameras(model):
        if "reason" in item:
            continue
        if "mount" in item:
            r, pos = np.eye(3), np.zeros(3)
        else:
            r, pos = rotation(model.cam_quat[i]), model.cam_pos[i]
        views.append(
            dict(
                common,
                id=item["id"],
                parent=item.get("mount", item["body"]),
                offset=pos.tolist(),
                look_at=(pos - r[:, 2]).tolist(),
                up=r[:, 1].tolist(),
                fx_px=h / (2 * math.tan(math.radians(float(model.cam_fovy[i])) / 2)),
            )
        )
    if not views:
        center = model.stat.center
        views.append(
            dict(
                common,
                id="overview",
                parent="world",
                offset=(center + scale * np.array([0.85, -1.2, 0.85])).tolist(),
                look_at=center.tolist(),
                fx_px=h * 1.12,
            )
        )
    return views


def inventory(model, *, width=320):
    mj = engine()
    bodies = body_names(model)
    joints = []
    for i, name in enumerate(joint_names(model)):
        joints.append(
            dict(
                name=name,
                body=bodies[model.jnt_bodyid[i]],
                type=mj.mjtJoint(model.jnt_type[i]).name.removeprefix("mjJNT_").lower(),
                qpos_index=int(model.jnt_qposadr[i]),
                qvel_index=int(model.jnt_dofadr[i]),
                range=model.jnt_range[i].tolist() if model.jnt_limited[i] else None,
            )
        )
    controls = []
    for i, name in enumerate(actuator_names(model)):
        joint = None
        if int(model.actuator_trntype[i]) in (
            mj.mjtTrn.mjTRN_JOINT,
            mj.mjtTrn.mjTRN_JOINTINPARENT,
        ):
            joint = joints[model.actuator_trnid[i, 0]]["name"]
        controls.append(
            dict(
                name=name,
                joint=joint,
                index=i,
                range=model.actuator_ctrlrange[i].tolist()
                if model.actuator_ctrllimited[i]
                else None,
            )
        )
    return dict(
        backend="mujoco",
        version=mj.__version__,
        model_sha256=fingerprint(model),
        physics_dt=float(model.opt.timestep),
        nq=model.nq,
        nv=model.nv,
        nu=model.nu,
        bodies=bodies,
        mounts=list(mount_ids(model)),
        joints=joints,
        actuators=controls,
        sites=site_names(model),
        sensors=[
            dict(
                name=model.sensor(i).name or f"sensor_{i}",
                size=int(model.sensor_dim[i]),
            )
            for i in range(model.nsensor)
        ],
        keyframes=[model.key(i).name for i in range(model.nkey) if model.key(i).name],
        native_cameras=[item for _, item in _cameras(model)],
        cameras=camera_specs(model, width),
    )


def check_views(views, mounts):
    if not isinstance(views, (list, tuple)) or len(views) > 16:
        raise ValueError("Choose up to 16 cameras")
    plan = Config().resolve(views)
    if any(c["effective"] != "deferred" for c in plan["cameras"].values()):
        raise ValueError(
            "Keep live observations in the MuJoCo host. Register deferred views only"
        )
    for view in views:
        validate_spec(view, {"mounts": mounts})
        if max(view["resolution"]) > 4096:
            raise ValueError("MuJoCo camera dimensions must be at most 4096 pixels")


class Recorder:
    """Capture an integration vector with no GL context or changes to host data."""

    def __init__(self, model, desc, cameras, width):
        mj = engine()
        self.model = model
        self.spec = mj.mjtState.mjSTATE_INTEGRATION
        self.state = np.empty(mj.mj_stateSize(model, self.spec))
        views = camera_specs(model, width) if cameras is None else cameras
        frames = mount_ids(model)
        check_views(views, frames)
        mounts = list(
            dict.fromkeys(v["parent"] for v in views if v["parent"] != "world")
        )
        self.ids = [frames[m] for m in mounts]
        self.tracking = any(kind == "camera" for kind, _ in self.ids)
        self.scratch = mj.MjData(model) if mounts else None
        desc.update(
            cameras=views,
            mounts=mounts,
            diagnostic=False,
            integration=dict(
                model_sha256=fingerprint(model),
                size=len(self.state),
                spec=int(self.spec),
            ),
            capabilities=dict(read=True, restore=True, render=bool(views)),
        )

    def read(self, data):
        mj = engine()
        mj.mj_getState(self.model, data, self.state, self.spec)
        result = dict(visual=self.state)
        # mj_step can leave xpos from the previous substep. Use only kinematics
        # on scratch data. Do not evaluate a user's controller a second time.
        if self.ids:
            d = self.scratch
            d.qpos[:] = data.qpos
            d.mocap_pos[:] = data.mocap_pos
            d.mocap_quat[:] = data.mocap_quat
            mj.mj_kinematics(self.model, d)
            if self.tracking:
                mj.mj_comPos(self.model, d)
                mj.mj_camlight(self.model, d)
            result["mounts"] = mount_poses(d, self.ids)
        return result


def mount_pose(data, frame):
    kind, i = frame
    if kind == "camera":
        return np.r_[data.cam_xpos[i], quaternion(data.cam_xmat[i].reshape(3, 3))]
    return np.r_[data.xpos[i], quaternion(data.xmat[i].reshape(3, 3))]


def mount_poses(data, indices):
    return np.array([mount_pose(data, frame) for frame in indices])
