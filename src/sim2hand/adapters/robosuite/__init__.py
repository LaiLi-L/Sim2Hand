"""Read-only hooks for robosuite. No MuJoCo import at package startup."""

from __future__ import annotations
import importlib.metadata
import json

import numpy as np

from ...contracts import PANDA_MODEL, swap_osc
from ...session import Stamp
from .episode import record_env

__all__ = ["DualPanda", "demo", "record_env"]


class DualPanda:
    """The host calls env.step(adapter.command(action)). The adapter never steps the host."""

    def __init__(self, env, *, seed=None, controller=None):
        self.env = env
        if (
            env.env_configuration != "parallel"
            or len(env.robots) != 2
            or env.action_dim != 14
        ):
            raise ValueError(
                "Expected a parallel, two-arm OSC plus gripper environment"
            )
        self.sim = env.sim
        self.seed = seed
        self.controller = controller
        self.physics_dt = float(env.sim.model.opt.timestep)
        self.hz = int(env.control_freq)
        self.ratio = round(1 / (self.hz * self.physics_dt))
        if self.hz != 20 or abs(self.ratio * self.hz * self.physics_dt - 1) > 1e-6:
            raise ValueError("Expected an integral number of physics substeps at 20 Hz")
        model = self.sim.model
        self.qindices = []
        self.names = []
        self.action_names = []
        self.free = []
        for i in (1, 0):
            arm = [f"robot{i}_joint{k}" for k in range(1, 8)]
            grip = [f"gripper{i}_right_finger_joint{k}" for k in (1, 2)]
            self.qindices.extend(
                [int(model.get_joint_qpos_addr(name)) for name in arm + grip]
            )
            self.names.extend(arm + [f"robot{i}_gripper_width"])
            self.action_names.extend(
                f"robot{i}_{x}"
                for x in (
                    "dx",
                    "dy",
                    "dz",
                    "drot_x",
                    "drot_y",
                    "drot_z",
                    "gripper_command",
                )
            )
        for j in range(model.njnt):
            if int(model.jnt_type[j]) == 0:
                self.free.append(
                    (
                        model.body_id2name(int(model.jnt_bodyid[j])),
                        int(model.jnt_qposadr[j]),
                    )
                )
        if not self.free:
            raise ValueError("No free bodies discovered")
        bases = [
            np.asarray(self.sim.data.get_body_xpos(f"robot{i}_base")) for i in (0, 1)
        ]
        if not bases[1][1] > bases[0][1] or abs(bases[1][0] - bases[0][0]) > 1e-5:
            raise ValueError("Expected robot1 left, on the positive Y side")
        self.bases = [b.tolist() for b in bases]

    def describe(self):
        return dict(
            backend="robosuite",
            profile=PANDA_MODEL,
            seed=self.seed,
            frame="world xyz (m) + wxyz",
            version=importlib.metadata.version("robosuite"),
            mujoco=importlib.metadata.version("mujoco"),
            task="Dual Panda OSC command and joint observation check",
            controller="robot1 then robot0, normalized OSC_POSE and gripper; pass through command() before env.step",
            controller_config=json.loads(json.dumps(self.controller)),
            base_xyz_0_1=self.bases,
            joints=self.names,
            action_names=self.action_names,
            units=(["rad"] * 7 + ["m"]) * 2,
            objects=[x for x, _ in self.free],
            cameras=[],
            physics_dt=self.physics_dt,
            clock=dict(
                hz=self.hz,
                source="control",
                quality="MuJoCo time divided by dt, checked at control boundaries",
            ),
            capabilities=dict(
                read=True,
                restore=False,
                render=False,
                physical_clock=True,
                substep_callback=False,
            ),
        )

    def stamp(self):
        t = float(self.sim.data.time)
        step = round(t / self.physics_dt)
        if abs(step * self.physics_dt - t) > 1e-6:
            raise ValueError("Invalid MuJoCo physics tick")
        return Stamp(round(t * self.hz), t, step)

    def q(self):
        measured = self.sim.data.qpos[self.qindices].reshape(2, 9)
        return np.column_stack(
            (measured[:, :7], measured[:, 7] - measured[:, 8])
        ).reshape(16)

    def snapshot(self):
        return dict(
            q=self.q(),
            root=np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            objects=np.stack([self.sim.data.qpos[ix : ix + 7] for _, ix in self.free]),
            velocity=self.sim.data.qvel.copy(),
            native_qpos=self.sim.data.qpos.copy(),
        )

    @staticmethod
    def command(action):
        raw = swap_osc(action)
        if raw.shape != (14,) or np.max(np.abs(raw)) > 1:
            raise ValueError("Expected one bounded 14D OSC command")
        return raw


def demo(out, *, steps=120, seed=1, attach_session=True, trace_native=False):
    """Create and close an example host owned by this example only."""
    from contextlib import nullcontext
    from ...suites import ROBOSUITE, requirements

    deps = requirements(ROBOSUITE, images=False)
    if deps["missing"]:
        raise RuntimeError(
            "Use a separate Python 3.11 environment with Sim2Hand for the Panda demo. "
            + deps["install"]
        )
    import robosuite as suite
    from robosuite.controllers import load_composite_controller_config
    from ...config import Config
    from ...session import attach

    if steps < 1:
        raise ValueError("Use a positive control count")
    ctrl = load_composite_controller_config(robot="Panda")
    arms = ctrl["body_parts"]
    right = arms.get("arms", arms)["right"]
    if right["type"] != "OSC_POSE":
        raise ValueError("Expected OSC_POSE")
    right["input_ref_frame"] = "world"
    # 1.5.1 uses the global RNG. Newer placement samplers bind the generator
    # during construction, before reset() can receive a replacement.
    legacy = suite.__version__ == "1.5.1"
    rng = np.random.get_state()
    env = None
    try:
        np.random.seed(seed)
        env = suite.make(
            "TwoArmTransport",
            robots=["Panda", "Panda"],
            env_configuration="parallel",
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            ignore_done=True,
            lite_physics=False,
            control_freq=20,
            controller_configs=ctrl,
            horizon=max(1000, steps),
            **({} if legacy else {"seed": seed}),
        )
        if legacy:
            env.rng = np.random.default_rng(seed)
        env.reset()
        adapter = DualPanda(env, seed=seed, controller=right)
        context = (
            attach(adapter, output=out, config=Config(preset="minimal", record_hz=20))
            if attach_session
            else nullcontext()
        )
        start = adapter.stamp()
        trace = []
        with context as session:
            for k in range(steps):
                u = np.zeros(14, dtype=np.float32)
                u[0] = 0.08 * np.sin(k * np.pi / 30)
                u[8] = -0.045 * np.sin(k * np.pi / 25)
                u[6] = 1 if 20 <= k % 80 < 40 else -1
                u[13] = -1
                if session:
                    session.before_step(adapter.q(), u, control_id=k)
                native = adapter.command(u)
                if trace_native:
                    sent = native.copy()
                env.step(native)
                if session:
                    session.after_step(control_id=k)
                state = np.r_[adapter.q(), adapter.snapshot()["objects"].ravel()]
                if trace_native:
                    tick = adapter.stamp()
                    state = np.r_[k, tick.physics_step, tick.sim_time, sent, state]
                trace.append(state)
        end = adapter.stamp()
        if end.physics_step - start.physics_step != steps * adapter.ratio:
            raise RuntimeError("Unexpected robosuite substep count")
        return np.stack(trace)
    finally:
        np.random.set_state(rng)
        if env is not None:
            env.close()
