"""Test the actual files copied from package resources, outside the checkout."""

from itertools import product
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import h5py
import numpy as np
import pytest

import sim2hand
from sim2hand.cli import main
from sim2hand.episode import inspect_episode
from sim2hand.geometry import camera_pose, project
from sim2hand.starter import create
from sim2hand.workbench import command_line


def test_cli_starter_preflight_and_edits(tmp_path, capsys):
    folder = tmp_path / "初次 使用" / "student's project"
    assert main(["init", "--out", str(folder)]) == 0
    output = capsys.readouterr().out
    assert {f.name for f in folder.iterdir()} == {
        "README.md",
        "cameras.json",
        "isaac.py",
        "mujoco.py",
    }
    assert "推块" in (folder / "README.md").read_text(encoding="utf-8")
    for script in ("isaac.py", "mujoco.py"):
        assert callable(runpy.run_path(str(folder / script))["record"])

    args = ["preflight", str(folder / "cameras.json"), "--mount", "pusher"]
    assert command_line(args) in output
    assert command_line(["ui", "--host", folder / "isaac.py"]) in output
    assert main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] and not report["live"]
    assert report["deferred"] == ["overview", "tool"]
    assert main([*args[:-1], "other_link", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["errors"]

    (folder / "isaac.py").write_text("# my controller", encoding="utf-8")
    saved = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert main(["init", "--out", str(folder)]) == 1
    assert "Choose a new directory" in capsys.readouterr().err
    assert saved == {p.name: p.read_bytes() for p in folder.iterdir()}


def test_starter_rejects_existing_destination(tmp_path):
    file = tmp_path / "project"
    file.write_bytes(b"prior work")
    with pytest.raises(FileExistsError):
        create(file)
    assert file.read_bytes() == b"prior work"
    alias = tmp_path / "link"
    try:
        alias.symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        return  # Creating symlinks may be restricted on Windows.
    with pytest.raises(FileExistsError):
        create(alias)
    assert not (tmp_path / "isaac.py").exists()


def test_training_views_frame_block_before_and_after_contact(tmp_path):
    folder = create(tmp_path / "cell")
    cameras = json.loads((folder / "cameras.json").read_text(encoding="utf-8"))
    # Geometric coverage only. Physical contact and occlusions require Kit.
    for x in (-0.18, -0.129, 0.12):
        mounts = {"pusher": np.array([x, 0.04, 0.03, 1, 0, 0, 0])}
        center = np.array([max(-0.09, x + 0.014 + 0.025), 0, 0.025])
        for view in cameras:
            pose = camera_pose(view, mounts)
            for offset in product((-0.025, 0.025), repeat=3):
                pixel = project(center + offset, pose, view)
                assert (pixel > 0).all() and (pixel < view["resolution"]).all()


def test_generated_mujoco_script_reaches_target(tmp_path):
    mj = pytest.importorskip("mujoco")
    folder = create(tmp_path / "平面臂 demo")
    # Use the documented invocation to catch shadowing by the local mujoco.py.
    subprocess.run(
        [sys.executable, "mujoco.py", "--out", "runs/arm"],
        cwd=folder,
        # The subprocess changes cwd. Keep both the toolkit and engine identical
        # even when running a version matrix from separate import directories.
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                str(Path(module.__file__).resolve().parents[1])
                for module in (sim2hand, mj)
            ),
        },
        check=True,
        timeout=60,
    )
    path = folder / "runs/arm"
    report = inspect_episode(path)
    assert report["controls"] == report["frames"] == 60
    assert report["joints"] == ["shoulder", "elbow"]
    assert not report["anomalies"] and not report["missed"]
    model = mj.MjModel.from_xml_string(
        runpy.run_path(str(folder / "mujoco.py"))["MODEL"]
    )
    data = mj.MjData(model)
    with h5py.File(path / "trajectory.hdf5", "r") as f:
        for k, cmd in enumerate(f["commands/action"]):
            data.ctrl[:] = cmd
            mj.mj_step(model, data, nstep=25)
            np.testing.assert_array_equal(data.qpos, f["samples/q"][k])
    mj.mj_forward(model, data)
    np.testing.assert_allclose(
        data.site("tip").xpos, data.site("target").xpos, atol=1e-5
    )
