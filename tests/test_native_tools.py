"""Native MuJoCo tasks, playback, camera geometry and data round trips."""

import csv
import json
import os
from pathlib import Path
import runpy

import h5py
import numpy as np
import pytest

import sim2hand as s2h
from sim2hand.adapters.mujoco import MuJoCoAdapter
from sim2hand.cli import main
from sim2hand.episode import inspect_episode, metadata
from sim2hand.export import check_export
from sim2hand.extract import extract
from sim2hand.mj import record, render, replay, load_model
from sim2hand.mj.models import initial, scripted, table_xml
from sim2hand.mj.registry import camera_specs, inventory
from sim2hand.mj.view import frame, renderer
from sim2hand.preflight import preflight
from sim2hand.render import version_path
from sim2hand.scenes import scene
from sim2hand.storage import digest, write_json
from sim2hand.transfer import pack
from sim2hand import workbench as wb
from sim2hand.toolbox import binding

mj = pytest.importorskip("mujoco")
gl = pytest.mark.skipif(
    os.getenv("S2H_TEST_GL") != "1",
    reason="Set S2H_TEST_GL=1 with an offscreen context",
)

CUSTOM = """<mujoco>
<option timestep=".002"/>
<worldbody>
  <geom type="plane" size="0 0 .02"/>
  <body name="cart" pos="0 0 .1">
    <joint name="slider" type="slide" axis="1 0 0" range="-.3 .3"/>
    <geom type="box" size=".04 .05 .06" mass=".12"/>
    <site name="tip" pos=".04 0 0" size=".009"/>
  </body>
</worldbody>
<actuator><position name="drive" joint="slider" kp="9" kv="1.4" ctrlrange="-.28 .28"/></actuator>
<sensor><jointpos name="x" joint="slider"/></sensor>
</mujoco>"""


def test_native_joint_widths_and_transmission_names():
    model = mj.MjModel.from_xml_string(
        """<mujoco><worldbody>
          <body><freejoint name="box"/><geom size=".02"/></body>
          <body><joint name="ball" type="ball"/><geom size=".04"/></body>
          <body><joint name="slider" type="slide"/><geom size=".06"/></body>
        </worldbody><actuator><motor joint="slider"/></actuator></mujoco>"""
    )
    host = MuJoCoAdapter(model, mj.MjData(model))
    assert host.desc["joints"] == [
        "box/x",
        "box/y",
        "box/z",
        "box/qw",
        "box/qx",
        "box/qy",
        "box/qz",
        "ball/qw",
        "ball/qx",
        "ball/qy",
        "ball/qz",
        "slider",
    ]
    assert host.desc["units"] == ["m"] * 3 + ["unitless"] * 8 + ["m"]
    assert inventory(model)["actuators"][0]["joint"] == "slider"


def test_examples_agree_with_native_inventory():
    from sim2hand.examples import catalog

    for name, task in catalog().items():
        model = load_model(task=name)
        assert task["cameras"] == [v["id"] for v in inventory(model)["cameras"]]
        assert set(task["defaults"]) <= set(task["cameras"])


def test_example_end_to_end_without_a_graphics_context(tmp_path, monkeypatch, capsys):
    def no_context(*args, **kwargs):
        raise RuntimeError("no context")

    monkeypatch.setattr(s2h.mj, "render", no_context)
    monkeypatch.chdir(tmp_path)
    assert main(["example", "flight", "--no-images", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    out = tmp_path / "runs/flight"
    assert result == json.loads((out / "result.json").read_bytes())
    assert result["passed"] and result["images"] == 0 and not (out / "rgb").exists()
    assert result["capture"]["hoops_passed"] == 2 and result["capture"]["settled"]
    assert result["replay"]["action"]["commands"] == 250
    assert result["replay"]["state"]["samples"] == 125
    assert result["trace"]["target"] == {"kind": "body", "name": "quadrotor"}
    assert 2.8 < result["trace"]["distance_m"] < 3.1
    assert (out / result["trace"]["viewer"]).is_file()
    assert len((out / "path/path.csv").read_text().splitlines()) == 126
    for name in ("action", "state"):
        assert (out / f"replay/{name}-replay.json").is_file()
    assert (out / "report.html").is_file()
    assert main(["example", "flight"]) == 1
    assert "already exists" in capsys.readouterr().err
    assert main(["example", "push"]) == 1
    assert "--no-images" in capsys.readouterr().err
    assert (tmp_path / "runs/push/report.html").is_file()
    assert not json.loads((tmp_path / "runs/push/result.json").read_bytes())["passed"]


@gl
def test_example_camera_subset(tmp_path):
    from sim2hand.examples import run_example

    out = tmp_path / "车载 视角"
    result = run_example("slalom", out, cameras=["bumper"])
    assert result["passed"] and result["views"] == ["bumper"]
    assert result["images"] == inspect_episode(out / "rgb")["decoded"] == 125
    assert (out / "report.html").stat().st_size > 10000


@pytest.mark.parametrize(
    "task", ["reach", "push", "dial", "tilt", "relay", "insert", "catch"]
)
def test_native_task_meets_target_and_replays_without_correction(tmp_path, task):
    src = tmp_path / "trial"
    result = record(src, task=task, record_hz=5)
    assert result["reached"]
    if task == "relay":
        assert result["tipped"] == result["pieces"] == 23
    elif task == "catch":
        assert result["caught"] == 3
    elif task == "insert":
        assert result["goal_distance_m"] < 0.004
        assert result["angle_error_rad"] < 0.035 and result["released"]
    elif task == "dial":
        assert result["angle_error_rad"] < 0.01
    else:
        assert result["goal_distance_m"] < 0.01
    assert result["controls"] == 80 and result["samples"] == 20
    last = {"relay": "finish", "tilt": "board", "catch": "basket"}.get(task, "wrist")
    assert result["cameras"] == ["overview", "top", last]
    m = load_model(task=task)
    d = initial(m, "home")
    with h5py.File(src / "trajectory.hdf5", "r") as f:
        for i, u in enumerate(scripted(task, 80)):
            d.ctrl[:] = u
            mj.mj_step(m, d, nstep=25)
            np.testing.assert_array_equal(f["commands/post_q"][i], d.qpos)
        if task != "relay":
            assert "mounts" in f["samples"]
    for mode in ("state", "action"):
        checked = replay(src, tmp_path / mode, mode=mode)["result"]
        assert checked["passed"] and checked["max_abs_qpos_error"] == 0
    assert check_export(src, state_only=True)["export_check"]["frames"] == 19
    clone = tmp_path / "copy"
    assert pack(src, clone)["files"] == 2
    assert replay(clone, tmp_path / "again")["result"]["commands"] == 80


@pytest.mark.parametrize("name", ["flywheel", "orbit", "slalom", "flight", "crane"])
def test_closed_loop_experiment_needs_feedback_and_replays(tmp_path, name):
    example = Path(__file__).resolve().parents[1] / "examples/mujoco/feedback.py"
    run = runpy.run_path(str(example))["run"]
    success = run(name, tmp_path / "controlled")
    assert success["reached"] and success["max_abs_qpos_error"] == 0
    assert success["controls"] == 250 and success["samples"] == 125
    if name == "orbit":
        assert success["max_tracking_error_m"] < 0.005
    elif name == "flywheel":
        assert success["final_second_peak_deg"] < 1
    else:
        assert not success["obstacle_contact"]
        from sim2hand.mj import models

        model = Path(models.__file__).parent / "assets" / (name + ".xml")
        assert model.read_bytes() == (tmp_path / "controlled/model.xml").read_bytes()
        restored = replay(
            tmp_path / "controlled/state", tmp_path / "check", mode="state", model=model
        )
        assert restored["result"]["passed"]
        if name == "slalom":
            assert success["posts_passed"] == 3 and success["parking_error_m"] < 0.02
        elif name == "flight":
            assert success["hoops_passed"] == 2 and success["settled"]
        else:
            assert success["placement_error_m"] < 0.01 and success["final_sway_deg"] < 1
    idle = run(name, tmp_path / "idle", policy=lambda q, v, t: 0.0)
    assert not idle["reached"] and idle["max_abs_qpos_error"] == 0


@pytest.mark.parametrize("name", ["flywheel", "orbit", "slalom", "flight", "crane"])
def test_feedback_controller_builtin_matches_editable_table(tmp_path, name):
    config = dict(
        schema=wb.SCHEMA, operation="collect", backend="mujoco", task=name, out="trial"
    )
    plan = wb.plan(config, tmp_path)
    assert plan["recipe"]["steps"] == 250 and plan["recipe"]["record_hz"] == 25
    assert plan["plan"]["control_hz"] == 50
    assert wb.execute(config, tmp_path)["task_success"]
    info = scene("mujoco", task=name, out=tmp_path / "plan")
    assert info["control_hz"] == 50 and info["controls"] == 250
    assert main(["preflight", str(tmp_path / "plan/preflight.json")]) == 0
    result = record(
        tmp_path / "table", task=name, controls=tmp_path / "plan/controls.csv"
    )
    assert result["samples"] == 125
    with (
        h5py.File(tmp_path / "trial/trajectory.hdf5") as ref,
        h5py.File(tmp_path / "table/trajectory.hdf5") as other,
    ):
        for key in ("commands/action", "commands/post_q", "samples/q"):
            np.testing.assert_allclose(ref[key][:], other[key][:], atol=1e-10, rtol=0)
    assert (
        replay(tmp_path / "trial", tmp_path / "again")["result"]["max_abs_qpos_error"]
        == 0
    )
    with pytest.raises(ValueError, match="50 Hz"):
        record(tmp_path / "bad", task=name, control_hz=20)


def test_no_output_for_impossible_sampling_request(tmp_path):
    out = tmp_path / "short"
    for hz in (0, -1, True, np.nan, np.inf, 1):
        with pytest.raises(ValueError, match="recording rate"):
            record(out, task="tilt", steps=2, record_hz=hz)
        assert not out.exists()


def test_edited_model_csv_and_legacy_state(tmp_path):
    folder = tmp_path / "my robot"
    info = scene("mujoco", out=folder, task="reach", width=640)
    assert info["ctrl"] == pytest.approx(info["qpos"])
    assert info["actuators"][0]["range"] == pytest.approx([-2.8, 2.8])
    assert info["keyframes"] == ["home"]
    assert main(["preflight", str(folder / "preflight.json")]) == 0
    with (folder / "controls.csv").open(encoding="utf-8") as file:
        rows = list(csv.reader(file))
    with (folder / "custom.csv").open("w", encoding="utf-8-sig", newline="") as file:
        csv.writer(file).writerows(row[::-1] for row in rows)
    src = tmp_path / "trial"
    model = folder / "model.xml"
    record(src, model=model, keyframe="home", controls=folder / "custom.csv")
    with pytest.raises(ValueError, match="trusted MJCF"):
        replay(src, tmp_path / "no")
    assert replay(src, tmp_path / "ok", model=model)["result"]["passed"]
    model.write_text(table_xml("reach").replace('kp="95"', 'kp="99"'), encoding="utf-8")
    with pytest.raises(ValueError, match="differs"):
        replay(src, tmp_path / "no", model=model)
    with pytest.raises(ValueError, match="differs"):
        render(src, tmp_path / "no", model=model)
    legacy = tmp_path / "state"
    record(legacy, state_only=True, steps=5)
    assert inspect_episode(legacy)["frames"] == 5
    with h5py.File(legacy / "trajectory.hdf5", "r") as f:
        assert "visual" not in f["samples"]
    with pytest.raises(ValueError, match="replay=True"):
        replay(legacy, tmp_path / "no")


def test_inventory_fallback_ramps_and_invalid_inputs(tmp_path):
    path = tmp_path / "滑轨.xml"
    path.write_text(CUSTOM, encoding="utf-8")
    model = load_model(path)
    info = inventory(model)
    assert info["joints"][0]["type"] == "slide"
    assert info["sites"] == ["tip"] and info["sensors"] == [dict(name="x", size=1)]
    assert info["cameras"][0]["id"] == "overview" and not info["native_cameras"]
    assert main(["doctor", "--backend", "mujoco", "--model", str(path)]) == 0
    assert (
        main(
            [
                "run",
                "--backend",
                "mujoco",
                "--model",
                str(path),
                "--target",
                "drive=.2",
                "--steps",
                "40",
                "--out",
                str(tmp_path / "one"),
            ]
        )
        == 0
    )
    with h5py.File(tmp_path / "one" / "trajectory.hdf5", "r") as f:
        assert f["final/q"][0, 0] > 0.16
        assert f["commands/action"][-1, 0] == 0.2
    for kw in [
        dict(targets={"drive": 1}),
        dict(targets={"wrong": 0}),
        dict(control_hz=19),
        dict(steps=0),
        dict(record_hz=40),
        dict(keyframe="bad"),
        dict(cameras=[dict(info["cameras"][0], mode="live")]),
    ]:
        with pytest.raises(ValueError):
            record(tmp_path / "bad", model=path, **kw)
    for body in (
        "wrong\n0\n",
        "drive\n",
        "drive\nnan\n",
        "drive\n0\n1\n",
        "drive\n.1,0\n",
        "drive\nno\n",
    ):
        (tmp_path / "bad.csv").write_text(body, encoding="utf-8")
        with pytest.raises(ValueError):
            record(tmp_path / "bad", model=path, controls=tmp_path / "bad.csv")
    assert not (tmp_path / "bad").exists()
    assert not preflight(
        [dict(info["cameras"][0], resolution=[8192, 8192])], backend="mujoco"
    )["ok"]


def test_opt_in_does_not_touch_host_callbacks_or_reset_boundaries(tmp_path):
    m = load_model()
    d = initial(m, "home")
    host = MuJoCoAdapter(m, d, control_hz=20, replay=True, task="push")
    before = d.qpos.copy()
    hits = []
    old = mj.get_mjcb_control()
    try:
        mj.set_mjcb_control(lambda *args: hits.append(1))
        host.snapshot()
        assert not hits and d.time == 0
        np.testing.assert_array_equal(d.qpos, before)
        src = tmp_path / "host"
        with s2h.attach(host, output=src, config=s2h.Config(record_hz=10)) as rec:
            for j in range(2):
                if j:
                    mj.mj_resetDataKeyframe(m, d, 0)
                    rec.new_segment()
                for k, u in enumerate(scripted("push", 10)):
                    rec.before_step(host.q(), u, control_id=k)
                    d.ctrl[:] = u
                    mj.mj_step(m, d, nstep=25)
                    rec.after_step(control_id=k)
        assert len(hits) == 2 * 10 * 25
    finally:
        mj.set_mjcb_control(old)
    result = replay(src, tmp_path / "actions", model=m)
    assert result["segments"] == 2 and result["result"]["passed"]
    assert (
        replay(src, tmp_path / "restore", mode="state", model=m)["result"]["restored"]
        == 14
    )
    assert check_export(src, state_only=True)["export_check"]["frames"] == 8
    # Change an action in an otherwise valid table. Open-loop replay must
    # diverge, even when the recorded positions are left untouched.
    with h5py.File(src / "trajectory.hdf5", "r+") as f:
        f["commands/action"][5, 0] += 0.05
    _rehash(src)
    drift = replay(src, tmp_path / "drift", model=m)["result"]
    assert not drift["passed"] and drift["first_divergent_row"] == 5
    with h5py.File(src / "trajectory.hdf5", "r+") as f:
        f["samples/visual"][2, 0] += 0.01
    _rehash(src)
    with pytest.raises(ValueError, match="disagrees"):
        replay(src, tmp_path / "drift", mode="state", model=m)


def _rehash(src):
    meta = metadata(src, verify=False)
    meta["trajectory_sha256"] = digest(src / "trajectory.hdf5")
    write_json(src / "manifest.json", meta)


def test_unnamed_channels_reserve_existing_model_labels(tmp_path):
    model = tmp_path / "mixed.xml"
    model.write_text(
        """<mujoco>
        <worldbody><body>
          <joint type="slide" axis="1 0 0"/>
          <joint type="slide" name="joint_0" axis="0 1 0"/>
          <geom type="sphere" size=".04"/>
        </body></worldbody>
        <actuator>
          <motor joint="joint_0"/>
          <motor joint="joint_0" name="ctrl_0"/>
        </actuator></mujoco>""",
        encoding="utf-8",
    )
    root = tmp_path / "workspace"
    root.mkdir()
    folder = root / "inventory"
    info = scene("mujoco", out=folder, model=model)
    assert [a["name"] for a in info["actuators"]] == ["ctrl_0_", "ctrl_0"]
    assert [j["name"] for j in info["joints"]] == ["joint_0_", "joint_0"]
    env = {"model": binding(model)}
    assert wb.catalog(root, env)[0]["controls"]
    assert not wb.catalog(root)[0]["controls"]
    different = tmp_path / "other.xml"
    different.write_text(CUSTOM, encoding="utf-8")
    assert not wb.catalog(root, {"model": binding(different)})[0]["controls"]
    dest = root / "run"
    record(dest, model=model, controls=folder / "controls.csv")
    scene_info = metadata(dest)["scene"]
    assert scene_info["action_names"] == ["ctrl_0_", "ctrl_0"]
    assert scene_info["joints"] == ["joint_0_", "joint_0"]
    assert replay(dest, root / "checked", model=model, mode="action")["result"][
        "passed"
    ]


def test_model_binding_recipe_cannot_load_other_files(tmp_path):
    model = tmp_path / "external.xml"
    model.write_text(CUSTOM, encoding="utf-8")
    env = {"model": binding(model)}
    root = tmp_path / "workspace"
    root.mkdir()
    recipe = dict(
        schema=wb.SCHEMA,
        operation="controls",
        out="drive",
        backend="mujoco",
        targets={"drive": 0.15},
        steps=40,
        model_sha256=env["model"]["sha256"],
    )
    for bad in (
        dict(path=str(model)),
        dict(model_sha256="f" * 64),
        dict(source="../malicious.csv"),
        dict(out="../outside"),
        dict(targets={"drive": True}),
        dict(targets={"other": 0.2}),
        dict(targets={"drive": 0.29}),
        dict(keyframe="missing"),
    ):
        with pytest.raises(ValueError):
            wb.plan(dict(recipe, **bad), root, runtime=env)
    with pytest.raises(ValueError):
        wb.plan(recipe, root)
    plan = wb.plan(recipe, root, runtime=env)
    assert plan["plan"]["control_hz"] == 20
    assert env["model"]["inputs"]["actuators"] == [
        {"name": "drive", "limits": [-0.28, 0.28]}
    ]
    assert str(model) not in json.dumps(plan["recipe"])
    assert "--target=drive=0.15" in wb.terminal_command(plan, root, env)["command"]
    assert wb.execute(recipe, root, runtime=env)["summary"]["frames"] == 40
    assert not wb.catalog(root)[0].get("cameras")
    assert wb.catalog(root, env)[0]["cameras"][0]["id"] == "overview"
    media = dict(
        schema=wb.SCHEMA,
        operation="extract",
        source="drive",
        out="stills",
        cameras=["overview"],
        images=True,
    )
    bound = wb.plan(media, root, runtime=env)
    assert bound["recipe"]["model_sha256"] == env["model"]["sha256"]
    assert str(model) not in json.dumps(bound["recipe"])
    assert "--model" in wb.terminal_command(bound, root, env)["command"]
    for changes in (
        dict(ffmpeg=str(model)),
        dict(model=str(model)),
        dict(model_sha256="0" * 64),
    ):
        with pytest.raises(ValueError):
            wb.plan(dict(media, **changes), root, runtime=env)
    with pytest.raises(ValueError):
        wb.plan(media, root)
    if os.getenv("S2H_TEST_GL") == "1":
        assert wb.execute(media, root, runtime=env)["tool"]["samples"] == 40
        assert len(list((root / "stills/images/overview").glob("*.jpg"))) == 40
    r = dict(schema=wb.SCHEMA, operation="replay", source="drive", out="results")
    assert wb.execute(r, root, runtime=env)["tool"]["passed"]
    model.write_text(CUSTOM.replace('kp="9"', 'kp="8"'), encoding="utf-8")
    with pytest.raises(ValueError, match="变化"):
        wb.execute(dict(recipe, out="changed"), root, runtime=env)


TRACKING = """<mujoco>
<option timestep=".002"/>
<worldbody>
  <light directional="true" pos="0 -1 1" dir="0 1 -1" diffuse=".8 .8 .8"/>
  <geom type="plane" size="0 0 .02" rgba=".2 .26 .3 1"/>
  <geom type="box" pos="0 .12 .01" size=".4 .024 .01" rgba=".3 .8 .85 1"/>
  <camera name="aim" mode="targetbody" target="camera_chase" pos=".3 -.63 .42"/>
  <camera name="center" mode="targetbodycom" target="camera_chase" pos=".3 -.63 .42"/>
  <body name="camera_chase" pos="0 0 .12">
    <joint name="slide" type="slide" axis="1 0 0" damping="1"/>
    <joint name="yaw" axis="0 0 1" damping=".04"/>
    <geom type="box" pos=".09 0 0" size=".1 .04 .04" mass=".15" rgba=".8 .24 .12 1"/>
    <camera name="chase" mode="track" pos="0 -.7 .36" xyaxes="1 0 0 0 .46 .89"/>
    <camera name="mass" mode="trackcom" pos="0 -.7 .36" xyaxes="1 0 0 0 .46 .89"/>
  </body>
</worldbody>
<actuator>
  <position name="drive" joint="slide" kp="12" kv="1.4" ctrlrange="-.3 .3"/>
  <position name="turn" joint="yaw" kp=".6" kv=".04" ctrlrange="-2 2"/>
</actuator>
</mujoco>"""


def test_tracking_camera_poses_match_native_kinematics(tmp_path):
    model = mj.MjModel.from_xml_string(TRACKING)
    data = initial(model)
    info = inventory(model)
    assert [c["mode"] for c in info["native_cameras"]] == [
        "targetbody",
        "targetbodycom",
        "track",
        "trackcom",
    ]
    assert info["bodies"] == ["world", "camera_chase"]
    assert len(info["mounts"]) == 5
    assert info["cameras"][2]["parent"] == "camera_chase_"
    host = MuJoCoAdapter(model, data, control_hz=20, replay=True)
    previous = mj.get_mjcb_control()
    calls = []
    try:
        mj.set_mjcb_control(lambda *args: calls.append(1))
        data.ctrl[:] = [0.2, 1.1]
        mj.mj_step(model, data, nstep=130)
        before = data.cam_xpos.copy()
        sample = host.snapshot()
        np.testing.assert_array_equal(before, data.cam_xpos)
        assert len(calls) == 130
    finally:
        mj.set_mjcb_control(previous)
    mj.mj_forward(model, data)
    np.testing.assert_allclose(sample["mounts"][:, :3], data.cam_xpos, atol=1e-10)
    from sim2hand.geometry import rotation

    for pose, axes in zip(sample["mounts"], data.cam_xmat):
        np.testing.assert_allclose(rotation(pose[3:]), axes.reshape(3, 3), atol=1e-10)
    assert np.linalg.norm(data.cam_xpos[2] - data.cam_xpos[3]) > 0.01
    src = tmp_path / "tracking"
    record(src, model=model, targets={"drive": 0.2, "turn": 1.1}, steps=10)
    assert replay(src, tmp_path / "restored", model=model, mode="state")["result"][
        "passed"
    ]


def test_ground_and_headlight_follow_current_view_without_opengl():
    model = mj.MjModel.from_xml_string(CUSTOM)
    data = initial(model)

    class SceneProbe:
        scene = mj.MjvScene(model, maxgeom=64)

        def update_scene(self, data, camera=None):
            mj.mjv_updateScene(
                model,
                data,
                mj.MjvOption(),
                None,
                camera,
                mj.mjtCatBit.mjCAT_ALL,
                self.scene,
            )

        def render(self):
            return np.stack([self.scene.geoms[0].pos, self.scene.lights[0].pos]).copy()

    probe = SceneProbe()
    spec = dict(
        id="high",
        parent="world",
        offset=[8, 5, 3],
        look_at=[0, 0, 0],
        up=[0, 0, 1],
        resolution=[160, 120],
        fx_px=110,
    )
    first, pose = frame(probe, model, data, spec)
    other, _ = frame(probe, model, data, dict(spec, offset=[-7, 2, 4]))
    repeated, _ = frame(probe, model, data, spec)
    np.testing.assert_array_equal(first, repeated)
    np.testing.assert_array_equal(first[1], pose[:3])
    assert not np.array_equal(first[0], other[0])


@gl
def test_tracking_pixels_and_rendered_pose_streams(tmp_path):
    model = mj.MjModel.from_xml_string(TRACKING)
    data = initial(model)
    data.ctrl[:] = (0.22, 1.5)
    specs = camera_specs(model)
    with renderer(model, [320, 240]) as gl_context:
        for _ in range(6):
            mj.mj_step(model, data, nstep=45)
            mj.mj_forward(model, data)
            for spec in specs:
                gl_context.update_scene(data, camera=spec["id"])
                expected = gl_context.render().copy()
                actual, _ = frame(gl_context, model, data, spec)
                assert np.std(expected) > 8
                assert np.mean(np.abs(actual.astype(float) - expected)) < 0.1
    src = tmp_path / "state"
    record(src, model=model, targets={"drive": 0.2, "turn": 1.1}, steps=10)
    result = render(src, tmp_path / "rgb", model=model, preset="reuse")
    assert result["decoded"] == 40


@gl
def test_offscreen_matches_native_pixels_and_does_not_resize_host(tmp_path):
    m = load_model()
    d = initial(m, "home")
    old = (m.vis.global_.offwidth, m.vis.global_.offheight)
    with renderer(m, [320, 240]) as gl_context:
        for spec in camera_specs(m):
            gl_context.update_scene(d, camera=spec["id"])
            expected = gl_context.render().copy()
            actual, _ = frame(gl_context, m, d, spec)
            assert np.mean(np.abs(actual.astype(float) - expected)) < 0.1
            assert np.std(actual) > 10
    assert old == (m.vis.global_.offwidth, m.vis.global_.offheight)
    info = scene("mujoco", out=tmp_path / "view", preview=True)
    assert len(info["preview"]) == 3
    tiny = load_model(tmp_path / "view" / "model.xml")
    with renderer(tiny, [960, 720]) as r:
        assert frame(r, tiny, initial(tiny, "home"), camera_specs(tiny, 960)[1])[
            0
        ].shape == (720, 960, 3)
    assert tiny.vis.global_.offwidth == 640


@gl
def test_resumable_moving_camera_export_and_tamper(tmp_path, monkeypatch):
    src, out = tmp_path / "episode", tmp_path / "render"
    record(src, record_hz=5)

    def interrupt(name):
        if name == "overview":
            raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        render(src, out, after_camera=interrupt, preset="reuse")
    assert not (out / "render.json").exists()
    log = render(src, out, preset="reuse")
    assert log["stages"][0]["reused"] and log["decoded"] == 60
    assert not list((out / "cache").glob("*.hdf5"))
    assert all(s["reused"] for s in render(src, out, preset="reuse")["stages"])
    active = version_path(out)
    with h5py.File(active / "images.hdf5", "r") as f:
        assert np.ptp(f["streams/wrist/pose"][:, 0]) > 0.1
        assert np.ptp(f["streams/top/pose"][:, 0]) == 0
        rgb = f["streams/wrist/jpeg"][2].tobytes()
    assert check_export(out)["export_check"]["rgb_images"] == 57
    extract(out, tmp_path / "tables", images=True)
    assert (tmp_path / "tables" / "images" / "wrist" / "000002.jpg").read_bytes() == rgb
    with monkeypatch.context() as patch:

        def forbidden(*args, **kwargs):
            raise AssertionError("A rendered subset must reuse the original JPEG")

        patch.setattr("sim2hand.mj.view.renderer", forbidden)
        subset = tmp_path / "one"
        extract(out, subset, cameras=["wrist"], images=True)
        assert (subset / "images/wrist/000002.jpg").read_bytes() == rgb
        assert sorted(p.name for p in (subset / "images").iterdir()) == ["wrist"]
        with pytest.raises(ValueError, match="camera"):
            extract(out, tmp_path / "unknown", images=True, cameras=["missing"])
        assert not (tmp_path / "unknown").exists()
    with monkeypatch.context() as patch:
        patch.setenv("PATH", "")
        patch.setattr("sim2hand.extract._packaged_encoder", lambda: None)
        recipe = dict(
            schema=wb.SCHEMA,
            operation="extract",
            source="render",
            out="checkfilm",
            video=True,
        )
        checked = wb.plan(recipe, tmp_path)
        assert checked["plan"]["encoder_missing"]
        assert checked["plan"]["record_hz"] == 5 and checked["plan"]["segments"] == 1
        assert (
            "encoder_missing"
            not in wb.plan(dict(recipe, video=False, images=True), tmp_path)["plan"]
        )
        with pytest.raises(ValueError, match="FFmpeg"):
            extract(out, tmp_path / "movies", video=True)
        assert not (tmp_path / "movies").exists()
    info = metadata(src)["scene"]
    edited = info["cameras"]
    edited[0]["offset"][0] += 0.2
    second = render(src, out, cameras=edited, preset="reuse")
    assert sum(s["reused"] for s in second["stages"]) == 2
    assert active != version_path(out)
    with h5py.File(version_path(out) / "images.hdf5", "r+") as f:
        f["streams/top/pose"][3, 0] += 0.2
    with pytest.raises(ValueError, match="digest"):
        inspect_episode(out)
    with pytest.raises(ValueError, match="digest"):
        extract(out, tmp_path / "bad", images=True)
    assert not (tmp_path / "bad").exists()


@gl
def test_direct_export_cli_and_failure_cleanup(tmp_path, monkeypatch):
    src, out = tmp_path / "src", tmp_path / "out"
    record(src, record_hz=2, width=160)
    checksum = digest(src / "trajectory.hdf5")
    assert (
        main(
            [
                "extract",
                str(src),
                "--images",
                "--camera=wrist",
                "--camera",
                "top",
                "--out",
                str(out),
                "--format",
                "csv",
            ]
        )
        == 0
    )
    row = json.loads((out / "columns.json").read_bytes())
    assert row["cameras"] == [v["id"] for v in row["views"]] == ["wrist", "top"]
    assert row["samples"] == 8 and len(list(out.glob("images/*/*.jpg"))) == 16
    assert (out / "commands.csv").is_file() and (out / "samples.csv").is_file()
    assert not list(out.rglob("*.hdf5"))
    with pytest.raises(ValueError, match="camera"):
        extract(src, tmp_path / "no-media", cameras=["wrist"])
    with pytest.raises(ValueError, match="camera"):
        extract(src, tmp_path / "bad", images=True, cameras=["wrist", "wrist"])

    def fail(encoder, frames, fps, file):
        file.write_bytes(next(frames).tobytes())
        raise RuntimeError("test encoder stopped")

    old = set(tmp_path.iterdir())
    monkeypatch.setattr("sim2hand.extract._encoder", lambda: "test")
    monkeypatch.setattr("sim2hand.extract._video", fail)
    with pytest.raises(RuntimeError, match="encoder stopped"):
        extract(src, tmp_path / "partial", images=True, video=True)
    assert old == set(tmp_path.iterdir())
    assert digest(src / "trajectory.hdf5") == checksum


@gl
def test_workbench_offline_camera_edits(tmp_path):
    root = tmp_path

    def invoke(op, **kw):
        r = dict(schema=wb.SCHEMA, operation=op, **kw)
        data = wb.plan(r, root)
        assert data == wb.plan(data["recipe"], root)
        assert wb.terminal_command(data, root)["command"].startswith("s2h ")
        return wb.execute(r, root)

    info = invoke("scene", backend="mujoco", task="push", out="table", preview=True)
    assert set(info["tool"]["previews"]) == {"wrist", "top", "overview"}
    assert (
        invoke("controls", backend="mujoco", source="table", out="motion")["summary"][
            "frames"
        ]
        == 80
    )
    result = invoke(
        "render",
        source="motion",
        out="rgb",
        cameras=["wrist"],
        view_changes={"wrist": {"fx_px": 120}},
    )
    assert result["summary"]["decoded"] == 80
    assert next(x for x in wb.catalog(root) if x["name"] == "rgb")["streams"] == [
        "wrist"
    ]
    req = dict(
        schema=wb.SCHEMA,
        operation="extract",
        source="motion",
        out="partial",
        cameras=["top"],
        images=True,
    )
    plan = wb.plan(req, root)
    assert plan["plan"]["direct"] and plan["plan"]["media_views"] == ["top"]
    assert "--camera=top" in wb.terminal_command(plan, root)["command"]
    assert wb.execute(req, root)["tool"]["cameras"] == ["top"]
    for names in ([], "top", ["missing"], ["wrist", "wrist"]):
        with pytest.raises(ValueError):
            wb.plan(dict(req, cameras=names, out="reject"), root)
    with pytest.raises(ValueError):
        wb.plan(dict(req, source="rgb", out="reject"), root)
    assert invoke("extract", source="rgb", out="array", images=True)["tool"][
        "cameras"
    ] == ["wrist"]
    assert invoke("replay", source="motion", out="verify")["tool"]["passed"]
