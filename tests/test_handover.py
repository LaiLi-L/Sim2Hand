"""CPU checks for the Panda model, script, clocks, replay and task criteria."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy
import numpy as np
import pytest

from sim2hand.adapters.isaac import handover as task
from sim2hand.adapters.isaac import panda_model
from sim2hand.bench import protocol
from sim2hand.evidence import panda_differences
from sim2hand.export import _features
from sim2hand.geometry import camera_pose, project, rotation
from sim2hand.replay import _object_drift
from sim2hand.workbench import SCHEMA, catalog, plan, terminal_command


def _fk(arm, q):
    # Independent forward chain in metres from the Panda joint frames.
    origin = [
        (0, 0, 0.333),
        (0, 0, 0),
        (0, -0.316, 0),
        (0.0825, 0, 0),
        (-0.0825, 0.384, 0),
        (0, 0, 0),
        (0.088, 0, 0),
    ]
    quarter_turns = [0, -1, 1, 1, -1, 1, 1]
    p = task.BASE[arm].copy()
    r = np.diag([1.0, 1.0, 1.0] if arm == 0 else [-1.0, -1.0, 1.0])
    for pos, turns, angle in zip(origin, quarter_turns, q[:7], strict=True):
        p += r @ pos
        c, s = (1, 0) if turns == 0 else (0, turns)
        r = r @ [[1, 0, 0], [0, c, -s], [0, s, c]]
        c, s = np.cos(angle), np.sin(angle)
        r = r @ [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    a = np.sqrt(0.5)
    return p + r @ [0, 0, 0.107 + 0.103], r @ [[a, a, 0], [-a, a, 0], [0, 0, 1]]


def test_four_pass_script_fk_and_speed_limits():
    lower = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973, 0, 0]
    upper = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973, 0.04, 0.04]
    speed = [2.175] * 4 + [2.61] * 3 + [0.2, 0.2]
    q = np.stack([task.scripted(k) for k in range(2401)]).reshape(-1, 2, 9)
    assert (q > lower).all() and (q < upper).all()
    assert (abs(np.diff(q, axis=0)) * 60 < speed).all()
    np.testing.assert_array_equal(q[0], q[-1])
    for k in range(0, len(q), 13):
        for arm, (target, gap) in enumerate(task.motion(k)):
            centre, frame = _fk(arm, q[k, arm])
            np.testing.assert_allclose(centre, target, atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                frame, np.diag([1, -1, -1] if arm == 0 else [-1, 1, -1]), atol=1e-12
            )
            np.testing.assert_allclose(q[k, arm, 7:], gap, atol=1e-12)


def _trace():
    """A synthetic contact sequence. It is not a physics replay or a performance result."""
    t = np.zeros((600, 70))
    poses = t[:, 36:50].reshape(600, 2, 7)
    poses[:, :, :2] = task.SOURCE
    poses[:, :, 2] = task.Z
    poses[:, :, 3] = 1
    poses[100:480, 0, 2] = task.LIFT
    poses[480:, 0, :2] = task.TARGET[0]
    touches = t[:, 50:].reshape(600, 2, 2, 5)
    touches[:, :, :, 4] = 1
    touches[100:480, :, 0, 4] = 0
    touches[100:310, :, 0, 0:2] = 1
    touches[300:480, :, 0, 2:4] = 1
    return t


def test_contact_grading_preserves_each_substep():
    trace = _trace()
    stats = task.evaluate(trace)
    assert stats["success"] and stats["transfers"][0]["overlap_steps"] == 20
    assert not task.evaluate(trace[:-1])["success"]
    changed = trace.copy()
    changed[120, 50] = 0  # Last substep is still supported.
    result = task.evaluate(changed)
    assert not result["success"] and result["transfers"][0]["unsupported_steps"] == 1
    result = panda_differences(trace, changed)
    assert not result["pass"] and result["events_differ_at"] == [120]
    changed[120, 50] = 2
    with pytest.raises(ValueError, match="contact"):
        task.evaluate(changed)


def test_compact_evidence_ties_grasp_and_motion_to_each_trial():
    check = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "tools/compact_study.py")
    )["verify_motion"]
    trace = _trace()
    trial = dict(
        controls=len(trace), trace_sha256=hashlib.sha256(trace.tobytes()).hexdigest()
    )
    check(trial, trace)
    trace[120, 50] = 0
    with pytest.raises(ValueError, match="Different"):
        check(trial, trace)
    trial["trace_sha256"] = hashlib.sha256(trace.tobytes()).hexdigest()
    with pytest.raises(ValueError, match="Incomplete"):
        check(trial, trace)


def test_bare_recorder_comparison_requires_identical_scene_and_preview(tmp_path):
    compare = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "tools/verify_host.py")
    )["compare"]
    a, b = tmp_path / "attached", tmp_path / "bare"
    scene = dict(profile=task.PROFILE, seed=1)
    job = dict(mode="capture", variant="panda", config={}, steps=600, visible=True)
    result = dict(controls=600, physical_steps=1200)
    for folder in (a, b):
        log = folder / "logs" / "task"
        log.mkdir(parents=True)
        np.save(log / "trace.npy", _trace(), allow_pickle=False)
        (log / "request.json").write_text(json.dumps(dict(job, bare=folder == b)))
        record = dict(result, bare_scene=scene) if folder == b else result
        (folder / "capture.json").write_text(
            json.dumps(dict(ok=True, jobdir="task", result=record))
        )
    manifest = a / "manifest.json"
    manifest.write_text(json.dumps(dict(scene=scene)))
    assert compare(a, b)["pass"]
    manifest.write_text(json.dumps(dict(scene=dict(scene, seed=2))))
    with pytest.raises(ValueError, match="scenes"):
        compare(a, b)
    (b / "logs/task/request.json").write_text(
        json.dumps(dict(job, bare=True, visible=False))
    )
    with pytest.raises(ValueError, match="Mismatched host"):
        compare(a, b)


@pytest.mark.parametrize(
    "bad",
    [
        "split",
        "brief",
        "early",
        "late",
        "touchdown",
        "second_part",
        "target",
        "release",
        "bounce",
    ],
)
def test_reject_invalid_handover(bad):
    data = _trace()
    contact = data[:, 50:].reshape(600, 2, 2, 5)[:, :, 0, :]
    if bad == "split":
        contact[305, 0, 0] = 0
    elif bad == "brief":
        contact[300:308, :, 2:4] = 0
    elif bad in ("early", "late"):
        i = 250 if bad == "early" else 375
        contact[i, :, 0:4] = [0, 0, 1, 1] if bad == "early" else [1, 1, 0, 0]
    elif bad == "touchdown":
        contact[185, 1, 4] = 1
    elif bad == "second_part":
        data[450, 43] += 0.01
    elif bad == "target":
        data[480:, 36] += 0.02
    elif bad == "release":
        contact[-14, 0, 2] = 1
    elif bad == "bounce":
        data[-10, 38] += 0.003
    assert not task.evaluate(data)["success"]


def test_motion_preserves_types_bodies_and_quaternion_sign():
    t = _trace()
    for column, amount in (
        (0, 1e-9),
        (18, 0.0051),
        (25, 0.0011),
        (36, 0.002),
        (43, 0.002),
    ):
        changed = t.copy()
        changed[:, column] += amount
        assert not panda_differences(t, changed)["pass"]
    changed = t.copy()
    changed[:, 46] *= -1
    assert panda_differences(t, changed)["pass"]
    changed[:, 46] = 0.5
    with pytest.raises(ValueError, match="quaternion"):
        panda_differences(t, changed)
    a, b = (x.copy() for x in [t[0, 36:50].reshape(2, 7)] * 2)
    b[1, :3] += [0.002, 0, 0]
    b[0, 3:] = [0, 0, 0, 1]
    assert _object_drift(a, b) == pytest.approx((0.002, 180))


def test_camera_basis_and_projection():
    for cam in task.training_views(1280):
        mount = np.array([0.25, 0.1, 0.3, 1, 0, 0, 0])
        world = cam["parent"] == "world"
        pose = camera_pose(cam, {} if world else {cam["parent"]: mount})
        aim = np.asarray(cam["look_at"]) + (0 if world else mount[:3])
        assert np.linalg.det(rotation(pose[3:])) == pytest.approx(1)
        np.testing.assert_allclose(project(aim, pose, cam), [640, 480], atol=1e-6)
        if not world:
            assert rotation(pose[3:])[2, 1] < 0
    with pytest.raises(ValueError, match="parallel"):
        camera_pose(
            dict(cam, parent="world", up=np.subtract(cam["look_at"], cam["offset"])), {}
        )


def test_local_model_override_and_fingerprint(tmp_path, monkeypatch):
    folder = tmp_path / "测试 机械臂"
    monkeypatch.setenv("S2H_FRANKA_DESCRIPTION", str(folder))
    with pytest.raises(FileNotFoundError, match="S2H_FRANKA_DESCRIPTION"):
        panda_model.locate()
    for entry in (
        [panda_model.MODEL]
        + [f"meshes/visual/{s}.dae" for s in panda_model.STEMS]
        + [f"meshes/collision/{s}.stl" for s in panda_model.STEMS if s != "finger"]
    ):
        path = folder / entry
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"fixture")
    assert panda_model.locate() == folder
    original = panda_model.fingerprint(folder)
    (folder / "meshes/visual/finger.dae").write_bytes(b"other")
    assert original != panda_model.fingerprint(folder)
    assert not any(x.suffix == ".usd" for x in folder.rglob("*"))


def test_workbench_and_cli_agree(tmp_path):
    capture = dict(
        schema=SCHEMA,
        operation="collect",
        backend="isaac",
        variant="panda",
        out="handover",
        width=640,
    )
    data = plan(capture, tmp_path)
    assert data["plan"]["samples"] == 100 and data["recipe"]["steps"] == 1200
    command = terminal_command(data, tmp_path, powershell=False)["command"]
    assert (
        "--variant panda" in command
        and "--width 640" in command
        and "--steps" not in command
    )
    for n in [420, 600]:
        assert (
            f"--steps {n}"
            in terminal_command(
                plan(dict(capture, steps=n), tmp_path), tmp_path, powershell=False
            )["command"]
        )
    assert plan(dict(capture, variant="desk"), tmp_path)["recipe"]["steps"] == 420
    with pytest.raises(ValueError):
        plan(dict(capture, variant="custom"), tmp_path)
    with pytest.raises(ValueError):
        plan(dict(capture, backend="cpu"), tmp_path)
    probe = dict(
        schema=SCHEMA, operation="doctor", variant="panda", probe=True, out="probe"
    )
    assert (
        "--probe-scene --variant panda"
        in terminal_command(plan(probe, tmp_path), tmp_path, powershell=False)[
            "command"
        ]
    )
    episode = tmp_path / "recording"
    episode.mkdir()
    manifest = dict(
        status="complete",
        schema="s2h.episode.v1",
        samples=100,
        scene=dict(
            backend="isaac", profile=task.PROFILE, cameras=task.training_views(640)
        ),
    )
    (episode / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    assert catalog(tmp_path)[0]["kind"] == "isaac"
    render = plan(
        dict(schema=SCHEMA, operation="render", source=episode.name, out="images"),
        tmp_path,
    )
    assert render["plan"]["images"] == 300


def test_render_resolutions_and_protocol():
    p = protocol(3, 3600, width=1280, suite="panda")
    assert p["scene"] == task.PROFILE and p["comparison"]["joint_rad"] == 0.005
    assert p["cameras"] == task.training_views(1280)
    with pytest.raises(ValueError):
        protocol(3, 420, suite="panda")
    names = [arm + "/" + joint for arm in ("left", "right") for joint in task.JOINTS]
    f = _features(names, names, {"left": [640, 480], "right": [320, 240]})
    assert f["action"]["shape"] == (18,)
    assert f["observation.images.left"]["shape"] == (3, 480, 640)
    assert f["observation.images.right"]["shape"] == (3, 240, 320)
