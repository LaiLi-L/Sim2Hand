"""Record a Gymnasium MuJoCo environment without taking over its loop."""

from contextlib import ExitStack, contextmanager

import numpy as np

from ..config import Config
from ..session import attach
from .mujoco import MuJoCoAdapter


@contextmanager
def record_env(
    env,
    output,
    *,
    record_hz=None,
    cameras=None,
    width=320,
    task=None,
    action_names=None,
    _example=None,
):
    """Yield a Gymnasium wrapper for one MuJoCo environment, leaving it open.

    Reset inside the context. The first step after each reset starts a segment.
    By default wrap gym.make() inside any action transformation. Each step
    must apply the action directly to data.ctrl for frame_skip physics ticks.

    For Cartesian or normalized actions, pass one action name per input to
    record the exact vector sent to env.step instead. Replay those inputs
    through the same Gymnasium environment. State replay, rendering and
    traces use the saved MuJoCo integration state in both modes.
    """
    from gymnasium import Wrapper
    from mujoco import MjData, MjModel

    base = env.unwrapped
    model, data = getattr(base, "model", None), getattr(base, "data", None)
    direct = action_names is None
    stride_key = "frame_skip" if hasattr(base, "frame_skip") else "n_substeps"
    skip = getattr(base, stride_key, None)
    if not (
        isinstance(model, MjModel)
        and isinstance(data, MjData)
        and isinstance(skip, int)
        and skip > 0
        and not isinstance(skip, bool)
    ):
        raise ValueError(
            "Use a single MuJoCo environment with a fixed frame_skip or n_substeps"
        )
    if direct:
        if not model.nu or env.action_space.shape != (model.nu,):
            raise ValueError(
                "Supply one action per actuator or set action_names for env.step inputs"
            )
        size = model.nu
    else:
        if (
            not isinstance(action_names, (list, tuple))
            or not action_names
            or not all(isinstance(s, str) and s.strip() for s in action_names)
            or len(set(action_names)) != len(action_names)
            or env.action_space.shape != (len(action_names),)
        ):
            raise ValueError(
                "Supply one unique name per component of the action vector"
            )
        action_names = tuple(action_names)
        size = len(action_names)
    hz = 1.0 / (float(model.opt.timestep) * skip)
    rate = hz if record_hz is None else record_hz
    if not 0 < rate <= hz:
        raise ValueError(f"Choose a recording rate up to {hz:g} Hz")
    config = Config(record_hz=rate, preset="minimal")
    label = task or getattr(env.spec, "id", None) or type(base).__name__

    class Recording(Wrapper):
        closed = False
        needs_reset = True
        segment_start = True
        log = None

        def reset(self, **kwargs):
            if self.closed:
                raise RuntimeError("Recording has ended")
            self.needs_reset = True
            result = super().reset(**kwargs)
            self.needs_reset = False
            self.segment_start = True
            return result

        def step(self, action):
            if self.closed or self.needs_reset:
                raise RuntimeError("Call reset() inside the recording before stepping")
            if (
                base.model is not model
                or base.data is not data
                or getattr(base, stride_key, None) != skip
            ):
                raise ValueError(
                    f"Model, data or {stride_key} changed. Start a new recording"
                )
            command = np.array(action, dtype=float, copy=True)
            if command.shape != (size,) or not np.isfinite(command).all():
                raise ValueError(f"Supply {size} finite action components")
            if self.log is None:
                self.adapter = MuJoCoAdapter(
                    model,
                    data,
                    control_hz=hz,
                    task=label,
                    _example=_example,
                    action_names=action_names,
                    controller="data.ctrl" if direct else "gymnasium.step",
                    replay=True,
                    cameras=cameras,
                    width=width,
                )
                self.log = stack.enter_context(
                    attach(self.adapter, output=output, config=config)
                )
            elif self.segment_start:
                self.log.new_segment()
            self.segment_start = False
            k = self.log.segment_controls
            self.log.before_step(self.adapter.q(), command, control_id=k)
            result = super().step(action)
            if direct and not np.array_equal(data.ctrl, command):
                raise ValueError(
                    "Action changed inside step(). Place record_env inside action wrappers"
                )
            if self.adapter.stamp().tick != k + 1:
                raise ValueError(
                    f"Expected one {stride_key} per step. Disable automatic resets"
                )
            self.log.after_step(control_id=k)
            self.needs_reset = bool(result[2] or result[3])
            return result

    with ExitStack() as stack:
        wrapped = Recording(env)
        try:
            yield wrapped
        finally:
            wrapped.closed = True
