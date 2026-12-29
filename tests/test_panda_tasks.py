"""Replay the Panda gallery in a separate robosuite environment."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from sim2hand import suites, workbench
from sim2hand.cli import main
from sim2hand.mj import replay


def test_existing_environments_get_version_specific_install_hints(monkeypatch):
    versions = {"numpy": "2.1", "robosuite": "1.5.0", "mujoco": "3.3.0"}
    monkeypatch.setattr(suites, "find_spec", lambda key: True)
    monkeypatch.setattr(suites, "version", versions.get)
    deps = suites.requirements(suites.ROBOSUITE)
    assert set(deps["missing"]) == {"numpy<2", "robosuite==1.5.2", "mujoco==3.3.7"}
    assert all(arg in deps["install"] for arg in deps["missing"])


def test_studio_previews_panda_dependencies_without_starting_the_simulator(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(suites, "find_spec", lambda name: None)
    recipe = dict(
        schema=workbench.SCHEMA, operation="collect", backend="robosuite", out="dual"
    )
    preview = workbench.plan(recipe, tmp_path)["plan"]
    assert preview["requirements"] == suites.requirements(
        suites.ROBOSUITE, images=False
    )
    assert "robosuite==1.5.2" in preview["requirements"]["install"]
    assert "PIL" not in preview["requirements"]["missing"]
    assert not list(tmp_path.iterdir())


def test_windows_panda_uses_installed_binding_and_preserves_old_replay(
    tmp_path, monkeypatch
):
    versions = {"numpy": "1.26.4", "robosuite": "1.5.1", "mujoco": "3.2.3"}
    stub = SimpleNamespace(origin=str(tmp_path / "__init__.py"))
    monkeypatch.setattr(suites, "find_spec", lambda key: stub)
    monkeypatch.setattr(suites, "version", versions.get)
    monkeypatch.setattr(suites, "sys", SimpleNamespace(platform="win32", modules={}))
    deps = suites.requirements(suites.ROBOSUITE)
    assert set(deps["missing"]) == {"robosuite==1.5.2", "mujoco==3.3.7"}
    old = suites.requirements(suites.ROBOSUITE, engine_version="3.2.3")
    assert old["missing"] and "robosuite==1.5.1" in old["install"]
    assert not list(tmp_path.iterdir())
    (tmp_path / "utils").mkdir()
    (tmp_path / "utils" / "mujoco.dll").touch()
    for target in (None, "3.2.3"):
        deps = suites.requirements(suites.ROBOSUITE, engine_version=target)
        assert not deps["missing"] and "robosuite==1.5.1" in deps["install"]
    new = suites.requirements(suites.ROBOSUITE, engine_version="3.3.7")
    assert set(new["missing"]) == {"robosuite==1.5.2", "mujoco==3.3.7"}
    with pytest.raises(ValueError, match="Panda recording"):
        suites.requirements(suites.ROBOSUITE, engine_version="4.2.0")


@pytest.mark.parametrize("task", ["Stack", "TwoArmLift", "PickPlaceCan"])
@pytest.mark.parametrize("seed", [1, 2])
def test_panda_replays_command_and_state_and_retains_reset_observations(
    task, seed, tmp_path, capsys
):
    gl = os.getenv("S2H_TEST_GL") == "1" and seed == 1
    if suites.requirements(suites.ROBOSUITE, images=gl)["missing"]:
        if os.getenv("S2H_REQUIRE_PANDA") == "1":
            pytest.fail("The required Panda environment is incomplete")
        pytest.skip("Needs the robosuite task environment")

    path = tmp_path / task
    args = ["example", task, "--seed", str(seed), "--out", str(path), "--json"]
    args.extend(["--width", "320", "--camera", "wrist"] if gl else ["--no-images"])
    before = np.random.get_state()
    assert main(args) == 0
    info = json.loads(capsys.readouterr().out)
    np.testing.assert_equal(np.random.get_state(), before)
    row = next(
        data
        for data in json.loads(
            (Path(__file__).resolve().parents[1] / "docs/media/tasks.json").read_bytes()
        )
        if data["task"] == task
    )
    steps = row["controls"]
    assert info["passed"] and info["reached"]
    assert info["samples"] == info["controls"] == steps
    assert info["physics_steps"] == row["physics_steps"]
    assert info["controller_replay"]["max_abs_qpos_error"] < 1e-7
    assert info["controller_replay"]["max_abs_observation_error"] < 1e-6
    assert info["max_abs_qpos_error"] == 0
    checked = replay(path / "state", tmp_path / "restored", mode="state")["result"]
    assert checked["passed"] and checked["samples"] == steps
    assert info["images"] == (steps if gl else 0)
    assert info["views"] == (["wrist"] if gl else [])
    assert (info["episodes"][0]["shift_m"] == 0) == (seed == 1)
    assert info["trace"]["distance_m"] > 0.1
    assert (path / "path/index.html").is_file() and (path / "report.html").is_file()
    with (
        np.load(path / "transitions.npz", allow_pickle=False) as data,
        h5py.File(path / "state/trajectory.hdf5", "r") as f,
    ):
        assert data["obs_robot0_eef_pos"].shape == (steps + 1, 3)
        assert data["action"].shape == (steps, 14 if task == "TwoArmLift" else 7)
        assert data["success"][-10:].all() and not data["done"].any()
        np.testing.assert_equal(f["commands/action"][:], data["action"])
        np.testing.assert_equal(f["samples/q"][:], f["commands/post_q"][:])
        assert data["reward"].sum() == info["episode_return"]
        if task == "PickPlaceCan":
            # Relative sensors occur before the source object in robosuite.
            # The first observation must describe the placed can, not its random reset.
            pos = data["obs_Can_pos"][0]
            assert pos[0] == pytest.approx(0.051 + info["episodes"][0]["shift_m"])
            np.testing.assert_allclose(
                np.linalg.norm(data["obs_Can_to_robot0_eef_pos"][0]),
                np.linalg.norm(pos - data["obs_robot0_eef_pos"][0]),
                atol=1e-6,
            )
