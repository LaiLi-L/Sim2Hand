"""Direct state recording for an existing MuJoCo MjModel and MjData."""

import math

import numpy as np

from ..session import Stamp


def _channels(names, prefix):
    """Keep authored labels, including any that resemble auto-generated labels."""
    reserved = {name for name in names if name}
    for i, name in enumerate(names):
        if not name:
            name = f"{prefix}_{i}"
            while name in reserved:
                name += "_"
        yield name


def actuator_names(model):
    return list(_channels([model.actuator(i).name for i in range(model.nu)], "ctrl"))


def joint_names(model):
    return list(_channels([model.joint(i).name for i in range(model.njnt)], "joint"))


class MuJoCoAdapter:
    """Keep native qpos order and the exact command sent by the host.

    The adapter reads arrays and simulation time. It never calls mj_step,
    mj_forward, a viewer, a renderer or any reset function.
    """

    def __init__(
        self,
        model,
        data,
        *,
        control_hz=None,
        task="",
        action_names=None,
        controller="data.ctrl",
        replay=False,
        cameras=None,
        width=320,
        _example=None,
    ):
        import mujoco as mj

        self.model, self.data = model, data
        dt = self.dt = float(model.opt.timestep)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("MuJoCo timestep must be finite and positive")
        if control_hz is None:
            control_hz = 1 / dt
        if (
            isinstance(control_hz, bool)
            or not math.isfinite(control_hz)
            or control_hz <= 0
        ):
            raise ValueError("Choose a positive control frequency")
        self.stride = round(1 / dt / control_hz)
        if self.stride < 1 or abs(self.stride * dt * control_hz - 1) > 1e-7:
            raise ValueError(
                "MuJoCo needs an integer number of physics steps per control"
            )
        if (
            len(data.qpos) != model.nq
            or len(data.qvel) != model.nv
            or len(data.ctrl) != model.nu
        ):
            raise ValueError("Data dimensions disagree with the model")
        names, units = [], []
        self.free = {}
        for j, name in enumerate(joint_names(model)):
            # Enum equality can be asymmetric with NumPy 1.x integer scalars.
            kind = int(model.jnt_type[j])
            if model.jnt_qposadr[j] != len(names):
                raise ValueError("Unexpected MuJoCo position address")
            if kind == mj.mjtJoint.mjJNT_FREE:
                self.free[name] = len(names)
                names.extend(name + "/" + k for k in ("x", "y", "z"))
                units.extend(["m"] * 3)
            if kind in (mj.mjtJoint.mjJNT_FREE, mj.mjtJoint.mjJNT_BALL):
                names.extend(name + "/" + k for k in ("qw", "qx", "qy", "qz"))
                units.extend(["unitless"] * 4)
            else:
                names.append(name)
                units.append("m" if kind == mj.mjtJoint.mjJNT_SLIDE else "rad")
        if not names or len(names) != model.nq:
            raise ValueError("Register a model with joint positions")
        if action_names is None:
            action_names = actuator_names(model)
        if (
            isinstance(action_names, str)
            or not action_names
            or not all(isinstance(x, str) and x for x in action_names)
        ):
            raise ValueError(
                "Supply ordered action_names for commands outside data.ctrl"
            )
        self.desc = dict(
            backend="mujoco",
            profile="mujoco_qpos_v1",
            version=mj.__version__,
            task=task,
            controller=controller,
            joints=names,
            units=units,
            action_names=list(action_names),
            objects=list(self.free),
            cameras=[],
            frame="MuJoCo qpos, free joints xyz (m) + wxyz",
            clock=dict(
                hz=float(control_hz),
                source="data.time",
                quality="inferred from elapsed simulation time and timestep",
            ),
            physics_dt=dt,
            capabilities=dict(read=True, restore=False, render=False),
        )
        if _example is not None:
            from ..suites._restore import describe

            self.desc["example"] = describe(task, _example, model)
        self.recorder = None
        if replay or cameras is not None:
            from ..mj.registry import Recorder

            self.recorder = Recorder(model, self.desc, cameras, width)
        self.rebase_clock()

    def describe(self):
        return self.desc

    def rebase_clock(self):
        self.origin = float(self.data.time)

    def stamp(self):
        if self.dt != self.model.opt.timestep:
            raise ValueError("MuJoCo timestep changed during recording")
        t = float(self.data.time)
        elapsed = (t - self.origin) / self.dt
        step = round(elapsed)
        if step < 0 or step % self.stride or abs(elapsed - step) > 1e-5:
            raise ValueError(
                "Record at control boundaries and call new_segment() after resets"
            )
        return Stamp(step // self.stride, t, step)

    def q(self):
        return self.data.qpos

    def snapshot(self):
        state = dict(q=self.q(), velocity=self.data.qvel)
        if self.recorder is not None:
            state.update(self.recorder.read(self.data))
        if self.free:
            state["objects"] = np.stack(
                [self.q()[k : k + 7] for k in self.free.values()]
            )
        return state
