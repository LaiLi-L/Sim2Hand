"""CPU declaration checks. No Kit, simulator bindings, GPU or generated episode."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import sim2hand
from sim2hand import Config
from sim2hand.adapters.isaac import pinhole
from sim2hand.adapters.isaac.desk import training_views
from sim2hand.cli import main as cli
from sim2hand.preflight import main, preflight


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "isaac"


def view(**changes):
    return dict(pinhole("hand", [0, -1, 0], [0, 0, 0]), **changes)


def test_host_inputs_and_training_views_follow_config_without_mutating_it():
    specs = training_views("panda")
    specs[1]["consumers"] = ["policy"]
    config = Config(
        cameras={"high": "live", "left": "deferred"},
        consumers={"left": ["offline"]},
    )
    original = deepcopy((specs, config))
    report = preflight(specs, config=config, mounts={"left_tool": 1, "right_tool": 2})
    assert report["ok"] and report["cameras"] == config.resolve(specs)["cameras"]
    assert report["live"] == ["high", "left"]
    assert report["host_inputs"] == report["conflicts"] == ["left"]
    assert report["live_training"] == ["high"]
    assert report["deferred"] == ["right"]
    assert (specs, config) == original
    report = preflight(specs, config=config, inputs=["right"])
    assert report["host_inputs"] == ["left", "right"]
    assert (specs, config) == original


def test_mount_omission_and_empty_are_different():
    specs = [view(parent="left/hand")]
    report = preflight(specs)
    assert report["ok"] and "unchecked" in report["warnings"][0]
    assert not preflight(specs, mounts=[])["ok"]
    assert preflight(specs, mounts=["left/hand"])["ok"]


def test_prim_is_never_resolved_from_metadata():
    declaration = dict(id="tool", prim="/Robot/Hand/Eye", resolution=[320, 240])
    report = preflight([declaration])
    assert report["ok"] and "Kit" in report["warnings"][0]
    assert not preflight([dict(declaration, fx_px=200)])["ok"]
    assert not preflight([dict(declaration, prim="file.usd")])["ok"]
    assert not preflight([dict(declaration, resolution=[320, 0])])["ok"]


@pytest.mark.parametrize(
    ("change", "hint"),
    [
        ({"projection": "fisheye"}, "pinhole"),
        ({"resolution": [10, 20]}, "16..8192"),
        ({"offset": [0, 0, 0]}, "direction"),
        ({"fx_px": float("inf")}, "focal"),
        ({"look_at": [0, 0, None]}, "look_at"),
        ({"up": [0, 1, 0]}, "parallel"),
        ({"clip_m": [2, 2]}, "clipping"),
        ({"consumer": ["policy"]}, "consumer"),
        ({"axes": "opencv"}, "USD"),
    ],
)
def test_camera_errors_identify_affected_view(change, hint):
    report = preflight([view(**change), view(id="side", fx_px=-5)])
    assert not report["ok"] and len(report["errors"]) == 2
    assert "hand" in report["errors"][0] and hint in report["errors"][0]
    assert "side" in report["errors"][1]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    ("specs", "options"),
    [
        ([], {}),
        ([view(id=f"cam{i}") for i in range(17)], {}),
        ([view(), view(id="HAND")], {}),
        ([view(id="CON")], {}),
        ([view(mode="never")], {"config": Config(cameras={"hand": "live"})}),
        ([view()], {"inputs": ["tool"]}),
        ([view()], {"config": {"consumers": {"hand": "policy"}}}),
        ([view()], {"mounts": ["world"]}),
        ([view()], {"control_hz": 4}),
        ([view()], {"physics_dt": 1 / 100, "control_hz": 60}),
        ([view(mode="live")], {"backend": "mujoco"}),
        ([view()], {"up_axis": "Y"}),
        ([view()], {"meters_per_unit": 0.01}),
        ([view()], {"features": ["cloth"]}),
    ],
)
def test_invalid_declarations(specs, options):
    report = preflight(specs, **options)
    assert not report["ok"] and report["errors"]


def test_state_only_mujoco_needs_no_simulator():
    assert preflight([view()], backend="mujoco")["ok"]
    assert preflight([], backend="mujoco", physics_dt=0.002, control_hz=50)["ok"]
    assert not preflight([], backend="mujoco", physics_dt=0.002, control_hz=60)["ok"]


@pytest.mark.parametrize("name", ["alternate", "one-live", "desk-cameras"])
def test_existing_files_use_both_entry_points(name, capsys):
    args = [str(EXAMPLES / f"{name}.json"), "--json"]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] and report["scope"] == "declarations"
    if name == "one-live":
        assert report["live"] == ["high"] and report["deferred"] == ["left", "right"]
    assert cli(["preflight", *args]) == 0
    assert json.loads(capsys.readouterr().out) == report


def test_declaration_and_bad_json_are_read_only(tmp_path, capsys):
    path = tmp_path / "camera plan.json"
    original = json.dumps(
        dict(cameras=[view(parent="wrist")], control_hz=60, physics_dt=1 / 120)
    )
    path.write_text(original, encoding="utf-8-sig")
    assert main([str(path), "--mount", "wrist", "--input", "hand", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["host_inputs"] == ["hand"]
    assert path.read_text(encoding="utf-8-sig") == original
    assert list(tmp_path.iterdir()) == [path]
    for text in (
        '{"cameras":[],"cameras":[]}',
        "{}",
        "invalid",
        '{"cameras":[],"script":"ignore.py"}',
    ):
        path.write_text(text, encoding="utf-8")
        assert main([str(path), "--json"]) == 2
        assert json.loads(capsys.readouterr().out)["errors"]


def test_module_runs_without_optional_imports_or_writes(tmp_path):
    code = """
import runpy, sys
class Guard:
    def find_spec(self, name, *args):
        if name.split('.')[0] in {'omni', 'mujoco', 'pxr', 'isaacsim', 'torch', 'PIL', 'psutil'}:
            raise AssertionError(name)
sys.meta_path.insert(0, Guard())
runpy.run_module('sim2hand.preflight', run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(EXAMPLES / "desk-cameras.json")],
        cwd=tmp_path,
        env=dict(
            os.environ, PYTHONPATH=str(Path(sim2hand.__file__).resolve().parents[1])
        ),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Deferred: high, left, right" in result.stdout
    assert not list(tmp_path.iterdir())
