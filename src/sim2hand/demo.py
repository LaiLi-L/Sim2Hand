"""Deterministic CPU reference host. It deliberately needs no simulator or image library."""

import json
from pathlib import Path
import shutil

import h5py
import numpy as np

from .config import Config
from .session import Stamp, attach
from .storage import digest, write_json


class CpuHost:
    def __init__(self):
        self.k = 0
        self.q = np.array([-0.22, 0.14, 0.032, 0.29, -0.12, 0.024])
        self.cube = np.array([-0.12, 0.03, 0.025, 1.0, 0.0, 0.0, 0.0])

    def describe(self):
        names = ["left_x", "left_y", "left_grip", "right_x", "right_y", "right_grip"]
        return dict(
            backend="cpu",
            profile="synthetic_cartesian",
            synthetic=True,
            seed=1,
            task="Timing and alignment example",
            version=1,
            joints=names,
            action_names=names,
            objects=["cube"],
            units=["m"] * 6,
            frame="world xyz + wxyz",
            clock=dict(hz=60, source="control"),
            physics_dt=1 / 120,
            controller="first-order discrete example",
            cameras=[],
        )

    def stamp(self):
        return Stamp(self.k, self.k / 60, 2 * self.k)

    def snapshot(self):
        return dict(
            q=self.q,
            root=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            objects=self.cube[None, :],
        )

    def step(self, action):
        self.q += 0.3 * (action - self.q)
        self.k += 1
        self.cube[:2] = self.q[:2] if 50 <= self.k <= 129 else self.cube[:2]


def cpu_demo(out, config=None, steps=180):
    out = Path(out)
    rate = (config or Config(record_hz=20)).record_hz
    if type(steps) is not int or steps < 2 or rate > 60 or steps * rate < 120:
        raise ValueError(
            "CPU demo needs at least two scheduled samples at <=60 Hz for its misalignment test"
        )
    host = CpuHost()
    with attach(host, output=out, config=config or Config(record_hz=20)) as rec:
        for k in range(steps):
            action = np.array(
                [
                    -0.22 + 0.16 * np.sin(k / 46),
                    0.14 - 0.13 * np.cos(k / 29),
                    0.012 if 45 <= k < 130 else 0.032,
                    0.29 + 0.06 * np.sin(k / 25),
                    -0.12,
                    0.024,
                ]
            )
            rec.before_step(host.q, action, control_id=k)
            host.step(action)
            rec.after_step(control_id=k)
    # A separate, intentionally invalid copy with a fresh digest exercises semantic checks.
    bad = out / "counterexample"
    bad.mkdir()
    target = bad / "trajectory.hdf5"
    shutil.copyfile(out / "trajectory.hdf5", target)
    with h5py.File(target, "r+") as f:
        q = f["samples/q"]
        q[:] = np.roll(q[:], 1, axis=0)
    meta = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    meta.update(
        counterexample="post-step state delayed by one sample",
        trajectory_sha256=digest(target),
    )
    write_json(bad / "manifest.json", meta)
    from .episode import inspect_episode

    try:
        inspect_episode(bad)
    except ValueError as exc:
        if "phase mismatch" not in str(exc):
            raise
        write_json(bad / "expected.json", dict(rejected=True, reason=str(exc)))
    else:
        raise AssertionError("Delayed state was not detected")
    return out
