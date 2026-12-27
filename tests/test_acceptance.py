"""Public, synthetic counterexamples. These tests do not measure simulator performance."""

from __future__ import annotations

import io
import json
import shlex
import subprocess
import sys

import h5py
import numpy as np
from PIL import Image
import pytest

from sim2hand import Config, attach
from sim2hand.adapters.isaac import IsaacAdapter
from sim2hand.adapters.isaac.controls import CartesianTargets
from sim2hand.adapters.isaac.rigid import validate_factory, PROFILE
from sim2hand.cli import main
from sim2hand.contracts import CAMERAS, COBOT_RGB, PANDA_RAW, PANDA_CAMERAS, swap_osc
from sim2hand.demo import cpu_demo
from sim2hand.devices import MotionIntent
from sim2hand.export import model_arrays, native_actions, letterbox
from sim2hand.inspect import inspect
from sim2hand.results import aggregate, continuous, reduction, PARTS
from sim2hand.storage import digest, write_json
from sim2hand.workbench import plan, execute, SCHEMA, terminal_command


def jpg(value):
    out = io.BytesIO()
    Image.new("RGB", (320, 240), (value, value, value)).save(out, "JPEG")
    return np.frombuffer(out.getvalue(), dtype=np.uint8)


def pictures(f, n):
    for i, cam in enumerate(CAMERAS):
        ds = f.create_dataset(
            "observations/images/" + cam, (n,), dtype=h5py.vlen_dtype(np.dtype("u1"))
        )
        for k in range(n):
            ds[k] = jpg(50 * i + 42)


def cobot(path):
    with h5py.File(path, "w") as f:
        n = 4
        f.attrs.update(format=COBOT_RGB[-1], nominal_fps=5, prompt="synthetic")
        f["observations/qpos"] = np.zeros((n, 14))
        f["action"] = np.zeros((n, 14))
        f["sim_time"] = np.arange(n) / 5
        f["physics_steps"] = np.arange(1, n + 1) * 12
        f["timestamps"] = np.arange(n)
        f["collect"] = np.ones(n)
        f["observations/object_valid"] = np.ones(n)
        for field in ("object_pose", "robot_root_pose"):
            f["observations/" + field] = np.tile(
                [0.0, 1.0, 2.0, 1.0, 0.0, 0.0, 0.0], (n, 1)
            )
        pictures(f, n)


@pytest.mark.parametrize("flag", ["False", "0", np.nan, 2, [1], False])
def test_cobot_v3_needs_explicit_state_sync(tmp_path, flag):
    from sim2hand.export import check_export

    path = tmp_path / "cobot.h5"
    cobot(path)
    with h5py.File(path, "r+") as f:
        f["observations/qpos"][1, 0] = 0.1
        f.attrs["replay_state_sync_verified"] = flag
    with pytest.raises(ValueError, match="sync evidence"):
        check_export(path, legacy_post_update=True)
    with h5py.File(path, "r+") as f:
        f.attrs["replay_state_sync_verified"] = True
    plan = check_export(path, legacy_post_update=True)["export_check"]
    assert plan["frames"] == 4 and plan["rgb_images"] == 12


def test_workbench_cobot_needs_explicit_acknowledgement(tmp_path):
    from sim2hand.workbench import catalog

    path = tmp_path / "cobot.h5"
    cobot(path)
    with h5py.File(path, "r+") as f:
        f["observations/qpos"][1, 0] = 0.1
        f.attrs["replay_state_sync_verified"] = np.uint8(1)
    recipe = dict(
        schema=SCHEMA, operation="inspect", source=path.name, export_check=True
    )
    with pytest.raises(ValueError, match="legacy-post-update"):
        execute(recipe, tmp_path)
    for invalid in ("yes", 1, None):
        with pytest.raises(ValueError):
            plan(recipe | dict(legacy_post_update=invalid), tmp_path)
    recipe["legacy_post_update"] = True
    command = terminal_command(plan(recipe, tmp_path), tmp_path, powershell=False)
    assert "--legacy-post-update" in shlex.split(command["command"])
    result = execute(recipe, tmp_path)
    assert result["summary"]["export_check"]["rgb_images"] == 12
    compat = tmp_path / "compat"
    compat.mkdir()
    write_json(compat / "compat.json", {})
    assert (
        next(x["kind"] for x in catalog(tmp_path) if x["name"] == "compat") == "compat"
    )
    with pytest.raises(ValueError, match="RGB"):
        plan(recipe | dict(source=compat.name), tmp_path)


def test_legacy_context_with_failed_jpeg_and_timing_gap(tmp_path):
    from sim2hand.inspect import RowError, inspect
    from sim2hand.report import invalid_report

    p = tmp_path / "synthetic.h5"
    cobot(p)
    with h5py.File(p, "r+") as f:
        f["sim_time"][2:] = [0.8, 1.0]
    valid = inspect(p)
    assert valid["anomaly_count"] == 1 and valid["anomalies"][0]["id"] == 2
    with h5py.File(p, "r+") as f:
        name = next(iter(f["observations/images"]))
        f["observations/images/" + name][2] = np.array([5, 6, 7], dtype=np.uint8)
    with pytest.raises(RowError) as exc:
        inspect(p)
    html = tmp_path / "error.html"
    info = invalid_report(p, exc.value, html)
    assert info["location"]["camera"] == name and [
        r["row"] for r in info["context"]
    ] == [1, 2, 3]
    payload = json.loads(
        html.read_text(encoding="utf-8").split('id="data">')[1].split("</script>")[0]
    )
    assert name not in payload["thumbnails"]["2"]
    assert len(payload["thumbnails"]["2"]) == 2
    assert len(payload["thumbnails"]["1"]) == len(payload["thumbnails"]["3"]) == 3


def panda(path):
    with h5py.File(path, "w") as f:
        n = 4
        f.attrs.update(
            format=PANDA_RAW,
            nominal_fps=20,
            robot_type="dual_panda",
            rgb_recording_status="online_capture_complete",
            camera_mapping=json.dumps(PANDA_CAMERAS),
        )
        g = f.create_group("data/demo_0")
        names = []
        for r in (0, 1):
            names.extend(f"robot{r}_joint{i}" for i in range(1, 8))
            names.extend(f"gripper{r}_right_finger_joint{i}" for i in (1, 2))
        g.attrs["model_file"] = (
            "<mujoco><worldbody><body>"
            + "".join(f'<joint name="{name}"/>' for name in names)
            + "</body></worldbody></mujoco>"
        )
        f["data"].attrs["task_prompt"] = "synthetic"
        states = np.zeros((n, 37))
        states[:, 0] = np.arange(n) / 20
        states[:, 1:8] = 0.23
        states[:, 10:17] = -0.43
        states[:, 8] = 0.02
        states[:, 17] = 0.035
        g["states"] = states
        u = np.tile(np.linspace(-0.9, 0.9, 14), (n, 1))
        g["actions"] = u
        measured = np.c_[states[:, 1:8], states[:, 10:17]]
        g["joint_qpos"] = measured
        f["action"] = measured
        f["observations/qpos"] = measured
        pictures(f, n)
    return u, measured


def test_actual_keys_and_sentinel(tmp_path):
    a, b = tmp_path / "a.h5", tmp_path / "b.h5"
    cobot(a)
    u, bad = panda(b)
    r = inspect(b)
    assert r["action_key"] == "/data/demo_0/actions" and r["state_dim"] == 16
    np.testing.assert_allclose(
        r["samples"][0]["q"], [-0.43] * 7 + [0.035] + [0.23] * 7 + [0.02]
    )
    np.testing.assert_allclose(r["samples"][0]["action"], swap_osc(u)[0])
    assert not np.array_equal(r["samples"][0]["action"], bad[0])
    assert inspect(a)["capabilities"]["renderable"].startswith("no:")
    for src, kind in ((a, "panda"), (b, "cobot")):
        with pytest.raises(ValueError, match="conflicts"):
            inspect(src, kind)
    with h5py.File(b, "r+") as f:
        f.attrs["camera_mapping"] = json.dumps(
            dict(zip(CAMERAS, reversed(list(PANDA_CAMERAS.values()))))
        )
    with pytest.raises(ValueError, match="mapping"):
        inspect(b)


@pytest.mark.parametrize(
    "case,match",
    [
        ("unit", "half-width"),
        ("nan", "Non-finite"),
        ("gap", "loop steps"),
        ("truncated", "Incomplete JPEG"),
        ("black", "black frame"),
        ("pose", "object pose"),
    ],
)
def test_invalid_native(tmp_path, case, match):
    path = tmp_path / "example.hdf5"
    cobot(path)
    assert inspect(path)["decoded"] == 12  # repeated stationary pixels are legal
    with h5py.File(path, "r+") as f:
        if case == "unit":
            f["action"][0, 6] = 20
        if case == "nan":
            f["observations/qpos"][0, 2] = np.nan
        if case == "gap":
            f["physics_steps"][1] = 12
        if case == "pose":
            f["observations/object_valid"][1] = 0
        if case in ("truncated", "black"):
            f["observations/images/cam_right_wrist"][1] = (
                jpg(127)[:-16] if case == "truncated" else jpg(0)
            )
    before = digest(path)
    with pytest.raises(ValueError, match=match):
        inspect(path)
    html = tmp_path / "why.html"
    js = tmp_path / "why.json"
    assert main(["validate", str(path), "--html", str(html), "--json", str(js)]) == 1
    assert json.loads(js.read_text(encoding="utf-8"))["valid"] is False
    assert "检查未通过" in html.read_text(encoding="utf-8")
    assert digest(path) == before


def test_preserve_manifest_and_units(tmp_path):
    path = tmp_path / "demo"
    cpu_demo(path)
    m = path / "manifest.json"
    sha = digest(m)
    assert main(["inspect", str(path), "--json", str(m)]) != 0 and digest(m) == sha
    data = json.loads(m.read_text(encoding="utf-8"))
    data["scene"]["units"][1] = "mm"
    write_json(m, data)
    with pytest.raises(ValueError, match="metres"):
        inspect(path)


def test_minimum_import():
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys,sim2hand;assert not {'omni','torch','isaacsim','mujoco','PIL','psutil','lerobot','robosuite','carb'}&set(sys.modules)",
        ],
        check=True,
    )


def test_real_time_required_even_if_overridden():
    cfg = Config(consumers={"a": ["training"]}, cameras={"a": "deferred"})
    p = cfg.resolve([dict(id="a", consumers=["safety"])])
    assert p["conflicts"] == ["a"] and p["cameras"]["a"]["effective"] == "live"


def test_model_inverse_nonzero():
    u = np.arange(16 * 14, dtype=np.float32).reshape(16, 14) / 100
    state = np.arange(14, dtype=np.float32) / 30 + 0.1
    u[:, [6, 13]] = 0.02
    q, a = model_arrays("cobot", state, u)
    np.testing.assert_array_equal(a[:, [6, 13]], u[:, [6, 13]])
    np.testing.assert_allclose(a[:, 0], u[:, 0] - state[0])
    np.testing.assert_allclose(native_actions("cobot", q, a), u, atol=2e-7)
    q, a = model_arrays("panda", np.arange(16), swap_osc(u))
    np.testing.assert_allclose(native_actions("panda", q, a), u)
    assert not a[:, 14:].any() and not q[16:].any()
    a[0, 4] = np.nan
    with pytest.raises(ValueError):
        native_actions("panda", q, a)
    im = letterbox(np.ones((240, 320, 3), dtype=np.uint8) * 224)
    assert (
        im.shape == (224, 224, 3)
        and not im[:28].any()
        and im[28:196].min() == 224
        and not im[196:].any()
    )


def test_workbench_untrusted_paths_and_claims(tmp_path):
    recipe = dict(
        schema=SCHEMA,
        operation="collect",
        backend="cpu",
        out="含 空格",
        steps=45,
        config=dict(record_hz=20),
    )
    assert plan(recipe, tmp_path)["plan"]["samples"] == 15
    result = execute(recipe, tmp_path)
    assert result["summary"]["frames"] == 15
    assert (tmp_path / ".s2h-reports" / (result["report"] + ".html")).is_file()
    for bad in (
        dict(out="../escape"),
        dict(out="other", restorer="unknown.py"),
        dict(out="other", steps=1),
        dict(out="other", steps=True),
    ):
        with pytest.raises(ValueError):
            plan(dict(recipe, **bad), tmp_path)
    with pytest.raises(ValueError):
        plan(dict(recipe, operation="render", source="含 空格", out="target"), tmp_path)


def test_editor_commands(tmp_path):
    from sim2hand.cli import parser

    root = tmp_path / "user's data"
    root.mkdir()
    raw = dict(
        schema=SCHEMA,
        operation="collect",
        backend="cpu",
        out="测试 01",
        steps=90,
        config={"preset": "minimal", "record_hz": 24, "preview_fps": 0},
    )
    info = plan(raw, root)
    cmd = terminal_command(info, root, powershell=False)
    assert not cmd["needs_file"]
    assert "user''s data" in terminal_command(info, root, powershell=True)["command"]
    assert main(shlex.split(cmd["command"])[1:]) == 0
    assert inspect(root / raw["out"])["frames"] == 36
    raw.update(
        backend="isaac",
        out="trial",
        width=1280,
        variant="bench",
        config=dict(cameras={"high": "live"}),
    )
    data = plan(raw, root)
    args = terminal_command(
        data, root, dict(reserve=2048, python="path with spaces/kit"), powershell=False
    )
    actual = parser().parse_args(shlex.split(args["command"])[1:])
    assert (
        actual.live == ["high"] and actual.width == 1280 and actual.variant == "bench"
    )
    assert actual.reserve_mib == 2048 and actual.isaac_python == "path with spaces/kit"
    assert args["runtime"] == dict(reserve=2048, python="path with spaces/kit")
    for cfg in [dict(queue_frames=3), dict(consumers={"high": ["policy", "training"]})]:
        advanced = plan(dict(raw, config=cfg), root)
        cmd = terminal_command(advanced, root, powershell=False)
        assert cmd["needs_file"] and shlex.split(cmd["command"])[1] == "launch"
    with pytest.raises(ValueError):
        plan(dict(raw, width=479), root)
    with pytest.raises(ValueError):
        plan(dict(raw, backend="cpu", config={}), root)


def test_rigid_factory_is_not_inferred(tmp_path):
    p = tmp_path / "reviewed.py"
    p.write_text("raise RuntimeError('never run during inspection')")
    scene = dict(profile=PROFILE, asset=dict(sha256=digest(p), path=str(p)))
    with pytest.raises(ValueError, match="restorer"):
        validate_factory(scene, None)
    assert validate_factory(scene, p) == p
    p.write_text("raise RuntimeError('changed')")
    with pytest.raises(ValueError, match="differs"):
        validate_factory(scene, p)


def test_never_add_host_ticks_and_rebase(tmp_path):
    class World:
        current_time_step_index = 3
        current_time = 0.025

        def get_physics_dt(self):
            return 1 / 120

    class Robot:
        dof_names = ["slider"]

        def get_joint_positions(self):
            return np.array([0.02])

        def get_world_pose(self):
            return np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])

    world = World()
    adapter = IsaacAdapter.from_scene(
        world, Robot(), {}, [], control_hz=60, units=["m"]
    )
    with attach(adapter, output=tmp_path, config=Config(record_hz=60)) as rec:
        for k in (0, 1):
            rec.before_step([0.02], [0.03], control_id=k)
            world.current_time_step_index += 2
            world.current_time += 1 / 60
            rec.after_step(control_id=k)
            if k == 0:
                world.current_time_step_index = 0
                world.current_time = 0.0
                rec.new_segment()
    assert world.current_time_step_index == 2 and inspect(tmp_path)["frames"] == 2


def test_cost_includes_failures():
    a = dict(group="A", qualified=True, pair=1, wall_s=10)
    b = dict(group="C-E", qualified=True, pair=1, wall_s=8)
    fail = dict(group="A", qualified=False, pair=1, wall_s=3)
    assert aggregate([a, b, fail])["A"]["seconds_per_eligible"] == 13
    assert aggregate([fail])["A"]["seconds_per_eligible"] is None
    assert reduction([a, b, fail], "A", "C-E", "wall_s")["median"] == pytest.approx(20)
    chain = dict(status="complete", start_ns=0, wall_s=10)
    part = dict(
        status="complete",
        start_ns=1,
        wall_s=3,
        merge_s=0,
        decoded=3,
        disk_bytes=10,
        parts_s=dict.fromkeys(PARTS, 0),
    )
    assert continuous(chain, part, dict(part, start_ns=5 * 10**9))["handoff_s"] == 4
    with pytest.raises(ValueError):
        continuous(chain, part, dict(part, start_ns=12 * 10**9))


def test_desk_input_limits():
    ctrl = CartesianTargets()
    motion = MotionIntent("keys", 0, 2, "left", (1, 0, 0), (0, 0, 0), True)
    for _ in range(200):
        u = ctrl(motion)
    assert u[0] == 0.285 and not np.any(u[5:])
    offline = MotionIntent(
        "keys", 1, 5, "left", (0, 0, 0), (0, 0, 0), False, connected=False
    )
    np.testing.assert_array_equal(ctrl(offline), u)
