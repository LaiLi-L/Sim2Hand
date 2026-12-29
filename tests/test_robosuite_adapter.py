"""Native MuJoCo contract tests for a single host-owned control loop."""

import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from sim2hand.adapters.robosuite import record_env
from sim2hand.mj import replay

mj = pytest.importorskip("mujoco")


class Host:
    control_freq = 20
    action_dim = 2
    action_spec = ([-1, -1], [1, 1])

    def __init__(self):
        self.m = mj.MjModel.from_xml_string("""
        <mujoco>
          <option timestep=".002"/>
          <worldbody><body><joint type="slide" axis="1 0 0"/><geom type="box" size=".1 .1 .1"/></body></worldbody>
        </mujoco>
        """)
        self.d = mj.MjData(self.m)
        self.sim = SimpleNamespace(
            model=SimpleNamespace(_model=self.m), data=SimpleNamespace(_data=self.d)
        )
        self.calls = []

    def step(self, u):
        self.calls.append(u)
        self.d.qfrc_applied[0] = u[0] - u[1]
        mj.mj_step(self.m, self.d, nstep=25)
        return {"x": self.d.qpos.copy()}, 1.0, len(self.calls) == 4, {"extra": self}


def test_step_forwards_action_once_and_does_not_own_reset_or_close(tmp_path):
    env = Host()
    dest = tmp_path / "trial"
    twist = np.array([0.2, -0.4])
    with record_env(
        env, dest, cameras=[], record_hz=10, action_names=["right", "left"]
    ) as log:
        for k in range(4):
            obs, r, done, info = log.step(twist)
            assert env.calls[-1] is twist and info["extra"] is env
            np.testing.assert_equal(obs["x"], env.d.qpos)
            assert done == (k == 3) and r == 1.0
        with pytest.raises(RuntimeError):
            log.step(twist)
    with pytest.raises(RuntimeError):
        log.step(twist)
    assert len(env.calls) == 4 and log.count == 4
    twist[:] = 0
    scene = json.loads((dest / "manifest.json").read_bytes())["scene"]
    assert scene["action_names"] == ["right", "left"]
    assert scene["controller"] == "robosuite.step"
    with h5py.File(dest / "trajectory.hdf5") as f:
        np.testing.assert_equal(f["commands/action"][:], [[0.2, -0.4]] * 4)
        np.testing.assert_equal(f["samples/control_id"][:], [1, 3])
    result = replay(dest, tmp_path / "checked", mode="state", model=env.m)["result"]
    assert result["passed"] and result["samples"] == 2


def test_reject_invalid_settings_and_commands_before_stepping(tmp_path):
    env = Host()
    dest = tmp_path / "trial"
    for kwargs in (
        dict(record_hz=True),
        dict(record_hz="5"),
        dict(record_hz=21),
        dict(action_names=["a"]),
        dict(action_names=["a", "a"]),
    ):
        with pytest.raises(ValueError), record_env(env, dest, **kwargs):
            pytest.fail("Invalid settings opened a recording")
    assert not dest.exists()
    with record_env(env, dest, cameras=[]) as log:
        for action in ([1.5, 0], ["1", "0"], [np.nan, 0], [0], [0j, 0], [[0, 0]]):
            with pytest.raises(ValueError):
                log.step(action)
        log.step([0, 0])
    assert len(env.calls) == 1


@pytest.mark.parametrize("change", ["reset", "model", "skip", "hz", "replace"])
def test_catch_changed_host_before_accepting_a_second_command(tmp_path, change):
    host = Host()
    with (
        pytest.raises(ValueError),
        record_env(host, tmp_path / "run", cameras=[]) as log,
    ):
        log.step([0, 0])
        if change == "reset":
            mj.mj_resetData(host.m, host.d)
        if change == "model":
            host.m.opt.gravity[2] = -1
        if change == "skip":
            host.step([0, 0])
        if change == "hz":
            host.control_freq = 10
        if change == "replace":
            host.sim.data._data = mj.MjData(host.m)
    assert len(host.calls) == (2 if change == "skip" else 1)
