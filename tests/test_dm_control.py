"""Real Control Suite time steps, model randomization and recorder ownership."""

from contextlib import closing
import json
import os
from pathlib import Path
import runpy

import h5py
import numpy as np
import pytest

from sim2hand.adapters.dm_control import record_env
from sim2hand.episode import metadata
from sim2hand.mj import replay

suite = pytest.importorskip("dm_control.suite")
dm_env = pytest.importorskip("dm_env")
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/mujoco/control.py"


def _load():
    return suite.load(
        "ball_in_cup", "catch", task_kwargs={"random": 1, "time_limit": 0.08}
    )


def test_controls_timing_and_original_time_steps(tmp_path):
    source = tmp_path / "state"
    with closing(_load()) as env, closing(_load()) as truth:
        with record_env(env, source, record_hz=25, task="cup") as trial:
            assert isinstance(trial, dm_env.Environment)
            assert trial.action_spec() == env.action_spec()
            assert trial.observation_spec() == env.observation_spec()
            assert trial.discount_spec() == env.discount_spec()
            assert trial.reward_spec() == env.reward_spec()
            assert trial.physics is env.physics
            with pytest.raises(RuntimeError, match="reset"):
                trial.step(np.zeros(2))
            np.testing.assert_equal(
                trial.reset().observation, truth.reset().observation
            )
            for invalid in ([1, 2], [1], [0, np.inf], [np.nan, 0], [[0, 0]]):
                with pytest.raises(ValueError):
                    trial.step(invalid)
            assert env.physics.data.time == 0 and not source.exists()
            u = np.array([0.25, -0.5])
            for i in range(4):
                actual = trial.step(u)
                expected = truth.step(u)
                assert actual[:3] == expected[:3]
                np.testing.assert_equal(actual.observation, expected.observation)
                np.testing.assert_equal(
                    trial.physics.data.qpos, truth.physics.data.qpos
                )
            assert actual.last()
            u[:] = 0
            with pytest.raises(RuntimeError, match="LAST"):
                trial.step(u)
            with pytest.raises(RuntimeError, match="new recording"):
                trial.reset()
        with pytest.raises(RuntimeError):
            trial.step(u)
        meta = metadata(source)
        assert meta["samples"] == 2 and meta["controls"] == 4
        assert meta["scene"]["task"] == "cup"
        with h5py.File(source / "trajectory.hdf5") as f:
            np.testing.assert_equal(
                f["commands/action"][:], np.tile([0.25, -0.5], (4, 1))
            )
            np.testing.assert_allclose(f["samples/time"][:], [0.04, 0.08])
        for mode in ("action", "state"):
            result = replay(
                source,
                tmp_path / mode.replace("state", "restored"),
                model=env.physics.model.ptr,
                mode=mode,
            )["result"]
            assert result["passed"] and result["max_abs_qpos_error"] == 0
        assert env.reset().first()


def test_model_is_bound_after_randomization(tmp_path):
    with closing(suite.load("reacher", "hard", task_kwargs={"random": 1})) as env:
        with record_env(env, tmp_path / "state") as trial:
            trial.reset()
            for _ in range(3):
                trial.step(np.zeros(2))
        kw = dict(model=env.physics.model.ptr, mode="state")
        assert replay(tmp_path / "state", tmp_path / "ok", **kw)["result"]["passed"]
        env.reset()
        with pytest.raises(ValueError, match="Compiled model"):
            replay(tmp_path / "state", tmp_path / "invalid", **kw)


@pytest.mark.parametrize("rate", [True, 0, 51, np.nan, np.inf])
def test_invalid_rate_before_recording(tmp_path, rate):
    path = tmp_path / "out"
    with closing(_load()) as env, record_env(env, path, record_hz=rate) as trial:
        with pytest.raises(ValueError, match="rate"):
            trial.reset()
    assert not path.exists()


@pytest.mark.parametrize("change", ["model", "action", "clock"])
def test_inconsistent_physics_is_not_published(tmp_path, change, monkeypatch):
    out = tmp_path / "episode"
    with closing(_load()) as env:
        original = env.step

        def altered(action):
            result = original(-action if change == "action" else action)
            if change == "model":
                env.physics.model.ptr.geom("ball").size[0] *= 1.1
            if change == "clock":
                original(action)
            return result

        monkeypatch.setattr(env, "step", altered)
        with pytest.raises(ValueError), record_env(env, out) as trial:
            trial.reset()
            trial.step(np.array([0.1, 0.1]))
        assert json.loads((out / "manifest.json").read_bytes())["status"] != "complete"


def test_cup_round_trip_and_transition_alignment(tmp_path):
    example = runpy.run_path(str(EXAMPLE))
    out = tmp_path / "cup"
    images = os.environ.get("S2H_TEST_GL") == "1"
    result = example["run"](example["CUP"], out, images=images, width=80)
    assert result["samples"] == result["controls"] == 100
    assert result["images"] == (200 if images else 0)
    assert result["max_abs_qpos_error"] <= 1e-7 and result["peak_reward"] == 1
    assert (out / "path/index.html").is_file()
    with np.load(out / "transitions.npz", allow_pickle=False) as rows:
        assert rows["obs_position"].shape == (101, 4)
        np.testing.assert_equal(rows["step_type"][[0, 1, -1]], [0, 1, 2])
        assert rows["discount"].shape == rows["reward"].shape == (100,)
        assert rows["action"].shape == (100, 2)
    with pytest.raises(FileExistsError):
        example["run"](example["CUP"], out, images=False)


@pytest.mark.parametrize(
    "task, controls, samples",
    [("finger-spin", 120, 120), ("cheetah-run", 300, 150), ("fish-swim", 240, 240)],
)
def test_control_suite_examples_keep_sampling_and_actions_separate(
    tmp_path, task, controls, samples
):
    example = runpy.run_path(str(EXAMPLE))
    out = tmp_path / task
    result = example["run"](task, out, images=False, seed=2)
    restored = replay(out / "state", tmp_path / "restored", mode="state")["result"]
    assert restored["passed"] and restored["samples"] == samples
    assert result["images"] == 0 and result["max_abs_qpos_error"] <= 1e-7
    assert (result["controls"], result["samples"]) == (controls, samples)
    with (
        h5py.File(out / "state/trajectory.hdf5") as f,
        np.load(out / "transitions.npz", allow_pickle=False) as rows,
    ):
        assert rows["action"].shape[0] == controls
        assert rows["obs_velocity"].shape[0] == controls + 1
        stride = controls // samples
        np.testing.assert_equal(
            f["samples/source"][:], np.arange(stride - 1, controls, stride)
        )
        if task == "cheetah-run":
            q = f["samples/q"][:]
            assert q[-1, 0] - q[0, 0] > 3 and abs(q[:, 2]).max() < 0.7
        elif task == "finger-spin":
            np.testing.assert_equal(rows["reward"], rows["obs_velocity"][1:, 2] <= -15)
            assert rows["reward"].sum() > 0
        else:
            assert np.linalg.norm(rows["obs_target"], axis=1).min() < 0.065
