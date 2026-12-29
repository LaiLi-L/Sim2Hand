"""Record dm_control episodes without changing the environment or its TimeSteps."""

from contextlib import ExitStack, contextmanager
import math

import numpy as np

from ..config import Config
from ..mj.models import fingerprint
from ..session import attach
from .mujoco import MuJoCoAdapter


def _physics(env):
    from mujoco import MjData, MjModel

    physics = getattr(env, "physics", None)
    model = getattr(getattr(physics, "model", None), "ptr", None)
    data = getattr(getattr(physics, "data", None), "ptr", None)
    if not isinstance(model, MjModel) or not isinstance(data, MjData):
        raise ValueError("Use a single dm_control environment with MuJoCo physics")
    dt = float(env.control_timestep())
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("Expected a positive control timestep")
    return model, data, dt


@contextmanager
def record_env(
    env, output, *, record_hz=None, cameras=None, width=320, task=None, _example=None
):
    """Wrap a direct-actuator Control Suite environment for one episode.

    Call reset() once inside the context. The task can randomize its model
    during reset. The recorder then binds that model for the entire episode.
    Use a new output for each reset. The caller still owns the environment.
    """
    from dm_env import Environment

    class Recording(Environment):
        closed = False
        ready = False
        started = False
        log = None

        def __getattr__(self, name):
            return getattr(env, name)

        def action_spec(self):
            return env.action_spec()

        def observation_spec(self):
            return env.observation_spec()

        def reward_spec(self):
            return env.reward_spec()

        def discount_spec(self):
            return env.discount_spec()

        def close(self):
            self.closed = True

        def reset(self):
            if self.closed or self.started:
                raise RuntimeError("Start a new recording for each reset()")
            first = env.reset()
            self.started = True
            if not first.first():
                raise ValueError("Expected a FIRST TimeStep from reset()")
            model, data, dt = self.binding = _physics(env)
            self.spec = env.action_spec()
            if not model.nu or self.spec.shape != (model.nu,):
                raise ValueError("Supply one direct action per MuJoCo actuator")
            hz = 1.0 / dt
            rate = hz if record_hz is None else record_hz
            if isinstance(rate, bool) or not 0 < rate <= hz:
                raise ValueError(f"Choose a recording rate up to {hz:g} Hz")
            self.config = Config(record_hz=rate, preset="minimal")
            self.adapter = MuJoCoAdapter(
                model,
                data,
                control_hz=hz,
                task=task or type(env.task).__name__,
                _example=_example,
                replay=True,
                cameras=cameras,
                width=width,
            )
            self.ready = True
            return first

        def check(self, *, final=False):
            model, data, dt = _physics(env)
            m, d, period = self.binding
            if m is not model or d is not data or dt != period:
                raise ValueError("Physics or control timestep changed during recording")
            if final:
                saved = self.adapter.describe()["integration"]["model_sha256"]
                if fingerprint(model) != saved:
                    raise ValueError("The compiled model changed during the episode")

        def step(self, action):
            if self.closed or not self.ready:
                raise RuntimeError(
                    "Step only after reset() and before the LAST TimeStep"
                )
            self.check()
            command = np.array(action, dtype=float, copy=True)
            if command.shape != self.spec.shape or not np.isfinite(command).all():
                raise ValueError(
                    f"Supply {self.spec.shape[0]} finite action components"
                )
            if np.any(command < self.spec.minimum) or np.any(
                command > self.spec.maximum
            ):
                raise ValueError("Action outside the environment's actuator limits")
            if self.log is None:
                self.log = stack.enter_context(
                    attach(self.adapter, output=output, config=self.config)
                )
            k = self.log.segment_controls
            self.log.before_step(self.adapter.q(), command, control_id=k)
            self.ready = False
            step = env.step(action)
            self.check()
            if step.first() or self.adapter.stamp().tick != k + 1:
                raise ValueError(
                    "Expected one control period without an automatic reset"
                )
            if not np.array_equal(self.adapter.data.ctrl, command):
                raise ValueError("Step must apply the action directly to data.ctrl")
            self.log.after_step(control_id=k)
            self.ready = not step.last()
            return step

    with ExitStack() as stack:
        recorded = Recording()
        try:
            yield recorded
            if recorded.log is not None:
                recorded.check(final=True)
        finally:
            recorded.closed = True
