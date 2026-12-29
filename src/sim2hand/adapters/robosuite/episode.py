"""Record a host-owned robosuite trial without changing its controllers or viewer."""

from contextlib import contextmanager
import math

import numpy as np

from ...config import Config
from ...mj.models import fingerprint
from ...session import attach
from ..mujoco import MuJoCoAdapter


def _physics(env):
    from mujoco import MjData, MjModel

    sim = getattr(env, "sim", None)
    model = getattr(getattr(sim, "model", None), "_model", None)
    data = getattr(getattr(sim, "data", None), "_data", None)
    if not isinstance(model, MjModel) or not isinstance(data, MjData):
        raise ValueError(
            "Use a single robosuite environment with native MuJoCo physics"
        )
    return model, data


@contextmanager
def record_env(
    env,
    output,
    *,
    record_hz=None,
    cameras=None,
    width=320,
    action_names=None,
    task=None,
    _example=None,
):
    """Wrap step() for a single episode after the host's reset().

    Use the original env.step action order. The input goes to the host controller,
    so state replay uses MuJoCo integration vectors, not actuator commands.
    Start a new context after every reset. The caller owns reset and close.
    """
    m, d = _physics(env)
    hz = float(env.control_freq)
    rate = hz if record_hz is None else record_hz
    if not math.isfinite(hz) or type(rate) not in (int, float) or not 0 < rate <= hz:
        raise ValueError(f"Choose a recording rate up to {hz:g} Hz")
    lo, hi = (np.array(x, dtype=float, copy=True) for x in env.action_spec)
    size = env.action_dim
    if not (size > 0 and lo.shape == hi.shape == (size,) and np.all(lo <= hi)):
        raise ValueError("Expected one pair of bounds per environment action")
    if action_names is None:
        action_names = [f"action_{i}" for i in range(size)]
    if not (
        isinstance(action_names, (tuple, list))
        and len(action_names) == size
        and all(isinstance(k, str) and k.strip() for k in action_names)
        and len(set(action_names)) == size
    ):
        raise ValueError("Supply one unique name per action in env.step order")
    adapter = MuJoCoAdapter(
        m,
        d,
        control_hz=hz,
        task=task or type(env).__name__,
        action_names=action_names,
        controller="robosuite.step",
        _example=_example,
        replay=True,
        cameras=cameras,
        width=width,
    )

    class Recording:
        count = 0
        closed = False

        def check(self):
            model, data = _physics(env)
            if model is not m or data is not d or env.control_freq != hz:
                raise ValueError("Physics changed. Use a new recording after reset()")
            if adapter.stamp().physics_step != self.count * adapter.stride:
                raise ValueError(
                    "Record every step and start a new trial after reset()"
                )

        def step(self, action):
            if self.closed:
                raise RuntimeError("Open a new trial before stepping again")
            self.check()
            values = np.asarray(action)
            if (
                values.dtype.kind not in "iuf"
                or values.shape != lo.shape
                or not np.isfinite(values).all()
            ):
                raise ValueError(f"Supply {size} finite action components")
            command = values.astype(float, copy=True)
            if np.any(command < lo) or np.any(command > hi):
                raise ValueError("Action outside the environment's control limits")
            k = self.count
            log.before_step(adapter.q(), command, control_id=k)
            result = env.step(action)
            if not isinstance(result, tuple) or len(result) != 4:
                raise ValueError(
                    "Expected the robosuite observation, reward, done and info tuple"
                )
            self.count += 1
            self.check()
            log.after_step(control_id=k)
            self.closed = bool(result[2])
            return result

    trial = Recording()
    with attach(
        adapter, output=output, config=Config(preset="minimal", record_hz=rate)
    ) as log:
        try:
            yield trial
            trial.check()
            if fingerprint(m) != adapter.describe()["integration"]["model_sha256"]:
                raise ValueError("The compiled model changed during the episode")
        finally:
            trial.closed = True
