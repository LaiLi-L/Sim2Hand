"""Optional real-engine comparison. The default CPU wheel does not install MuJoCo."""

from pathlib import Path
import runpy

import h5py
import numpy as np
import pytest

from sim2hand.adapters.mujoco import MuJoCoAdapter
from sim2hand.episode import inspect_episode, metadata
from sim2hand.export import _source

mj = pytest.importorskip("mujoco")
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/mujoco/native.py"


def test_native_reproduces_uninstrumented_commands_and_state(tmp_path):
    example = runpy.run_path(str(EXAMPLE))
    model = mj.MjModel.from_xml_string(example["MODEL"])
    data = mj.MjData(model)
    expected = []
    for sign in (1, -1):
        mj.mj_resetData(model, data)
        for k in range(40):
            data.ctrl[0] = sign * 0.15 * np.sin(k * np.pi / 20)
            mj.mj_step(model, data, nstep=25)
            expected.append(np.r_[data.qpos, data.qvel, data.ctrl])
    expected = np.stack(expected)
    path = tmp_path / "two trials"
    example["run"](model, mj.MjData(model), path)
    report = inspect_episode(path)
    assert report["frames"] == report["controls"] == 80
    assert (
        metadata(path)["scene"]["units"]
        == ["m"] + ["unitless"] * 4 + ["m"] * 3 + ["unitless"] * 4
    )
    with h5py.File(path / "trajectory.hdf5", "r") as f:
        actual = np.column_stack(
            [f["samples/q"][:], f["samples/velocity"][:], f["commands/action"][:]]
        )
        np.testing.assert_array_equal(expected, actual)
        np.testing.assert_array_equal(f["samples/objects"][:, 0], expected[:, 5:12])
        np.testing.assert_array_equal(
            f["commands/physics_step"][:], np.tile(np.arange(1, 41) * 25, 2)
        )
    with _source(path, False, state_only=True) as (info, _, u, _, _, _):
        assert info["kind"] == "mujoco_qpos" and info["episode_lengths"] == [39, 39]
        assert info["omitted_terminal"] == 2 and info["command_sources"][39] == 41
        np.testing.assert_array_equal(
            u[:, 0], expected[info["command_sources"], -1].astype(np.float32)
        )


def test_native_rejects_misdeclared_clock_and_unobserved_reset():
    model = mj.MjModel.from_xml_string(runpy.run_path(str(EXAMPLE))["MODEL"])
    data = mj.MjData(model)
    with pytest.raises(ValueError, match="integer"):
        MuJoCoAdapter(model, data, control_hz=19)
    host = MuJoCoAdapter(model, data, control_hz=20)
    mj.mj_step(model, data)
    with pytest.raises(ValueError, match="control boundaries"):
        host.stamp()
    mj.mj_step(model, data, nstep=24)
    assert host.stamp().physics_step == 25
    host.rebase_clock()
    mj.mj_resetData(model, data)
    with pytest.raises(ValueError, match="new_segment"):
        host.stamp()
