"""Simulator-independent tools, Studio plans and optional USD scene inventory."""

import csv
import json
from pathlib import Path, PureWindowsPath
import shlex
import subprocess
import sys

import h5py
import numpy as np
import pytest

from sim2hand import workbench as wb
from sim2hand.cli import main
from sim2hand.controls import read_csv
from sim2hand.demo import cpu_demo
from sim2hand.config import Config
from sim2hand.extract import extract
from sim2hand.scenes import scene
from sim2hand.toolbox import binding


def test_importing_studio_and_native_commands_keeps_core_light():
    code = """
import sys
from sim2hand.cli import parser
from sim2hand.ui import Workbench
from sim2hand import mj
from sim2hand.examples import catalog
from sim2hand.adapters.gymnasium import record_env
from sim2hand.adapters.dm_control import record_env as record_control
parser()
assert catalog()["crane"]["record_hz"] == 25
assert catalog(include_suites=True)["fish-swim"]["record_hz"] == 25
assert not set(sys.modules) & {'mujoco', 'PIL', 'psutil','torch','pxr','isaacsim','glfw','robosuite','gymnasium','dm_control','dm_env','scipy'}
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_example_catalog_is_available_without_a_simulator(capsys, tmp_path):
    from sim2hand.tasks import TASKS

    assert main(["example", "--json"]) == 0
    items = json.loads(capsys.readouterr().out)
    assert items.keys() == TASKS.keys()
    assert items["flight"]["defaults"] == ["chase", "pilot"]
    assert main(["example"]) == 0
    assert "s2h example flight" in capsys.readouterr().out
    out = tmp_path / "no"
    assert main(["example", "--out", str(out)]) == 1
    assert main(["example", "flight", "--camera", "typo", "--out", str(out)]) == 1
    assert not out.exists()


@pytest.mark.parametrize(
    "variant,cols,rows", [("panda", 18, 1200), ("desk", 10, 420), ("bench", 10, 420)]
)
def test_isaac_controls_match_the_actual_builtin_drives(tmp_path, variant, cols, rows):
    from sim2hand.adapters.isaac import desk, handover

    folder = tmp_path / "scene"
    result = scene("isaac", variant=variant, out=folder)
    assert len(result["actuators"]) == cols
    assert result["control_hz"] == 60 and result["physics_dt"] == 1 / 120
    assert main(["preflight", str(folder / "preflight.json")]) == 0
    targets = list(
        read_csv(folder / "controls.csv", [a["name"] for a in result["actuators"]])
    )
    assert np.shape(targets) == (rows, cols)
    scripted = handover.scripted if variant == "panda" else desk.scripted
    for index in (0, rows // 3, rows - 1):
        np.testing.assert_array_equal(targets[index], scripted(index))
    recipe = dict(
        schema=wb.SCHEMA,
        operation="controls",
        backend="isaac",
        source="scene",
        out="capture",
        variant=variant,
    )
    data = wb.plan(recipe, tmp_path)
    assert wb.plan(data["recipe"], tmp_path) == data
    args = shlex.split(wb.terminal_command(data, tmp_path, powershell=False)["command"])
    assert args[:4] == ["s2h", "run", "--backend", "isaac"]
    assert Path(args[args.index("--controls") + 1]) == folder / "controls.csv"
    with pytest.raises(ValueError, match="new output"):
        scene("isaac", variant=variant, out=folder)


def test_tower_demo_and_studio_share_the_checked_table(tmp_path, monkeypatch):
    from sim2hand.hosts import tower
    from sim2hand import workflow

    source = tmp_path / "tower-plan"
    scene("isaac", variant="tower", out=source)
    table = (source / "controls.csv").read_bytes()
    base = tmp_path / "panda-plan"
    scene("isaac", variant="panda", out=base)
    original = (base / "controls.csv").read_bytes().splitlines()
    rows = table.splitlines()
    assert len(original) == len(rows) == 1201
    assert original[:990] == rows[:990]
    assert original[1111] != rows[1111]
    assert original[1111].split(b",")[:9] == rows[1111].split(b",")[:9]
    calls = []

    def capture(host, out, *, args, **options):
        assert host.name == "trajectory.py"
        assert Path(args[0]).read_bytes() == table
        assert args[2] == "panda" and float(args[4]) == 5
        calls.append(str(out))
        return dict(result={"controls": 1200}, device_peak_mib=950)

    monkeypatch.setattr(workflow, "capture_host", capture)
    monkeypatch.setattr(tower, "check", lambda folder: dict(passed=True))
    recipe = dict(
        schema=wb.SCHEMA,
        operation="controls",
        backend="isaac",
        variant="tower",
        out="stack",
    )
    plan = wb.plan(recipe, tmp_path)
    assert plan["plan"]["controls"] == 1200 and plan["plan"]["samples"] == 100
    args = shlex.split(wb.terminal_command(plan, tmp_path, powershell=False)["command"])
    assert args[:4] == ["s2h", "run", "--backend", "isaac"] and "--controls" not in args
    assert main(args[1:]) == 0
    assert (
        main(
            [
                "demo",
                "--backend",
                "isaac",
                "--variant",
                "tower",
                "--out",
                str(tmp_path / "demo"),
            ]
        )
        == 0
    )
    assert len(calls) == 2
    with pytest.raises(ValueError, match="2 Hz"):
        wb.plan(dict(recipe, record_hz=1), tmp_path)


def test_reopen_render_matches_the_recording_and_checks_the_player(
    tmp_path, monkeypatch
):
    from sim2hand import report, showcase

    rgb = tmp_path / "camera set"
    render_id = "c" * 64
    episode = rgb / "versions" / render_id / "episode"
    episode.mkdir(parents=True)
    (rgb / "render.json").write_text(json.dumps(dict(render_id=render_id)))
    manifest = b'{"episode_id":"1234"}'
    (episode / "manifest.json").write_bytes(manifest)
    recording = tmp_path / "renamed"
    (recording / "preview").mkdir(parents=True)
    for name in ("trajectory.hdf5", "preview/index.json", "capture.json"):
        (recording / name).touch()
    (recording / "manifest.json").write_bytes(b'{"episode_id":"3124"}')
    calls = []
    info = dict(
        backend="isaac",
        profile=wb.PANDA,
        render_id=render_id,
        cameras=["right", "high", "left"],
        frames=100,
    )

    def build(source, images):
        calls.append((source, images))
        return "<html>validated data</html>"

    monkeypatch.setattr(wb, "inspect", lambda path: info)
    monkeypatch.setattr(report, "write_report", lambda *args: None)
    monkeypatch.setattr(showcase, "showcase_html", build)
    recipe = dict(schema=wb.SCHEMA, operation="inspect", source=rgb.name)
    assert "playback" not in wb.execute(recipe, tmp_path)
    assert not calls
    (recording / "manifest.json").write_bytes(manifest)
    token = wb.execute(recipe, tmp_path)["playback"]
    assert calls == [(recording, rgb)]
    assert wb.execute(recipe, tmp_path)["playback"] == token
    reports = tmp_path / ".s2h-reports"
    previous = reports / (token + ".html")
    assert list(reports.glob("*.html")) == [previous]
    previous.write_bytes(b"<html>untrusted data</html>")
    fresh = wb.execute(recipe, tmp_path)["playback"]
    assert fresh != token
    assert previous.read_bytes() == b"<html>untrusted data</html>"
    assert (reports / (fresh + ".html")).read_bytes() == b"<html>validated data</html>"
    assert len(calls) == 3
    info["frames"] = 181
    assert "180" in wb.execute(recipe, tmp_path)["playback_error"]
    (recording / "preview/index.json").unlink()
    assert "playback_error" not in wb.execute(recipe, tmp_path)
    assert len(calls) == 3


def test_player_uses_only_local_telemetry_after_moving_between_systems(tmp_path):
    from sim2hand.showcase import _telemetry_file

    telemetry = tmp_path / "logs/capture-123/telemetry.csv"
    telemetry.parent.mkdir(parents=True)
    telemetry.touch()
    for job in (str(PureWindowsPath(telemetry.parent)), "/runs/logs/capture-123"):
        assert _telemetry_file(tmp_path, job) == telemetry
    with pytest.raises(ValueError, match="Invalid capture job"):
        _telemetry_file(tmp_path, "../recording")


def test_reopen_render_ignores_linked_captures(tmp_path):
    workspace = tmp_path / "runs"
    rgb = workspace / "views"
    token = "a" * 64
    version = rgb / "versions" / token / "episode"
    version.mkdir(parents=True)
    (rgb / "render.json").write_text(json.dumps(dict(render_id=token)))
    (version / "manifest.json").write_bytes(b"{}")
    external = tmp_path / "other"
    (external / "preview").mkdir(parents=True)
    for name in ("trajectory.hdf5", "preview/index.json", "capture.json"):
        (external / name).touch()
    (external / "manifest.json").write_bytes(b"{}")
    try:
        (workspace / "original").symlink_to(external, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation is unavailable")
    assert wb._matching_preview(workspace, rgb) is None


def test_numpy_and_csv_extract_preserve_full_rate_and_sources(tmp_path):
    source = tmp_path / "sample"
    cpu_demo(source, Config(record_hz=10), steps=60)
    result = extract(source, tmp_path / "numeric")
    assert result["controls"] == 60 and result["samples"] == 10
    with (
        h5py.File(source / "trajectory.hdf5", "r") as h5,
        np.load(tmp_path / "numeric" / "trajectory.npz", allow_pickle=False) as tables,
    ):
        for table in ("commands", "samples"):
            for name in (
                ("action", "pre_q", "post_q", "time", "control_id")
                if table == "commands"
                else ("q", "source", "time", "sample_id")
            ):
                actual = tables[table + "_" + name]
                expected = h5[table + "/" + name][:]
                assert actual.dtype == expected.dtype
                np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(
            tables["samples_q"], tables["commands_post_q"][tables["samples_source"]]
        )
    assert (
        main(
            ["extract", str(source), "--out", str(tmp_path / "flat"), "--format", "csv"]
        )
        == 0
    )
    for name, length in (("commands", 60), ("samples", 10)):
        with (tmp_path / "flat" / (name + ".csv")).open(
            encoding="utf-8", newline=""
        ) as stream:
            data = list(csv.DictReader(stream))
            assert len(data) == length and all("source" in row for row in data)
            assert ("action[0]" if name == "commands" else "q[0]") in data[0]
    with pytest.raises(ValueError, match="rendered"):
        extract(source, tmp_path / "bad", images=True)
    with pytest.raises(ValueError, match="outside"):
        extract(source, source / "not allowed")
    with pytest.raises(ValueError, match="new output"):
        extract(source, tmp_path / "flat")
    assert main(["launch", str(_recipe(tmp_path)), "--root", str(tmp_path)]) == 0
    info = json.loads((tmp_path / "from-recipe" / "columns.json").read_bytes())
    assert info["columns"]["commands_action"]["shape"][0] == 60
    assert len([x for x in wb.catalog(tmp_path) if x["kind"] == "tables"]) == 3


def _recipe(tmp_path):
    r = dict(operation="extract", schema=wb.SCHEMA, source="sample", out="from-recipe")
    file = tmp_path / "extract.json"
    file.write_text(json.dumps(r), encoding="utf-8")
    return file


def test_studio_rejects_unbound_files_and_unknown_fields(tmp_path):
    r = dict(
        schema=wb.SCHEMA, operation="scene", backend="isaac", variant="desk", out="desk"
    )
    for malformed in (
        dict(model="../robot.xml"),
        dict(stage_sha256="abc"),
        dict(out="../scene"),
        dict(override=True),
        dict(preview=True),
        dict(width=32),
    ):
        with pytest.raises(ValueError):
            wb.plan(dict(r, **malformed), tmp_path)
    for malformed in (
        dict(steps=-1),
        dict(model_sha256="a" * 64),
        dict(state_only=1),
        dict(steps=1, record_hz=1),
        dict(record_hz=21),
        dict(task="other"),
    ):
        with pytest.raises(ValueError):
            wb.plan(
                dict(
                    schema=wb.SCHEMA,
                    operation="collect",
                    backend="mujoco",
                    out="table",
                    **malformed,
                ),
                tmp_path,
            )
    data = wb.execute(r, tmp_path)
    assert data["tool"]["counts"]["actuators"] == 10
    assert data["tool"]["counts"]["cameras"] == 3
    assert wb.catalog(tmp_path)[0]["controls"]
    with pytest.raises(ValueError):
        wb.plan(r, tmp_path)


def test_openusd_authored_scene_and_camera_plan(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    path = tmp_path / "lab.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    arm = UsdGeom.Xform.Define(stage, "/Lab/Arm").GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(arm)
    UsdPhysics.RigidBodyAPI.Apply(UsdGeom.Cube.Define(stage, "/Lab/Arm/Tool").GetPrim())
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/Lab/Arm/Hinge")
    joint.CreateLowerLimitAttr(-30.0)
    joint.CreateUpperLimitAttr(70.0)
    UsdPhysics.FixedJoint.Define(stage, "/Lab/Base")
    for name in ("/Lab/L/Cam", "/Lab/R/Cam"):
        UsdGeom.Camera.Define(stage, name)
    stage.GetRootLayer().Save()
    before = path.read_bytes()
    info = scene("isaac", stage=path, out=tmp_path / "catalog")
    assert info["meters_per_unit"] == 1 and info["up_axis"] == "Z"
    assert info["bodies"] == ["/Lab/Arm/Tool"] and info["articulations"] == ["/Lab/Arm"]
    assert info["joints"][0]["unit"] == "degree" and info["joints"][0]["lower"] == -30
    assert [v["id"] for v in info["cameras"]] == ["Cam", "Cam_1"]
    assert main(["preflight", str(tmp_path / "catalog" / "preflight.json")]) == 0
    env = dict(stage=binding(path, "stage"))
    recipe = dict(
        schema=wb.SCHEMA,
        operation="scene",
        backend="isaac",
        stage_sha256=env["stage"]["sha256"],
        out="bound",
    )
    assert wb.execute(recipe, tmp_path, runtime=env)["tool"]["counts"]["cameras"] == 2
    assert path.read_bytes() == before
    missing = tmp_path / "missing.usda"
    missing.write_text(
        "#usda 1.0\n( subLayers = [@missing_asset.usda@] )\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="dependencies"):
        scene("isaac", stage=missing)
