"""Open runs made by the CLI in Studio without moving or modifying them."""

import os
import shlex

import pytest

from sim2hand import workbench as wb
from sim2hand.cli import main
from sim2hand.demo import cpu_demo
from sim2hand.storage import digest


def recipe(op, **kw):
    return dict(schema=wb.SCHEMA, operation=op, **kw)


def test_discover_example_and_reuse_its_name_from_cli(tmp_path):
    nested = tmp_path / "实验 1" / "state"
    cpu_demo(nested)
    checksum = digest(nested / "trajectory.hdf5")
    (entry,) = wb.catalog(tmp_path)
    assert entry["name"] == "实验 1/state" and entry["kind"] == "cpu"
    source = entry["name"]
    check = recipe("inspect", source=source)
    plan = wb.plan(check, tmp_path)
    assert plan["recipe"] == check
    result = wb.execute(check, tmp_path)
    assert result["episode"] == source and result["summary"]["frames"] == 60
    terminal = wb.terminal_command(plan, tmp_path, powershell=False)
    args = shlex.split(terminal["command"])
    assert args[2] == str(nested) and main(args[1:]) == 0
    assert (tmp_path / ".s2h-reports/实验 1-state.html").is_file()
    trace = recipe("trace", source=source, out="path", object="cube")
    assert wb.execute(trace, tmp_path)["tool"]["samples"] == 60
    extract = recipe("extract", source=source, out="data", format="csv")
    assert wb.execute(extract, tmp_path)["tool"]["samples"] == 60
    assert digest(nested / "trajectory.hdf5") == checksum


def test_readable_example_folders_do_not_expand_output_scope(tmp_path):
    p = tmp_path / "example"
    cpu_demo(p / "state")
    (p / "csv").mkdir()
    (p / "csv/controls.csv").write_text("a,b\n0,1\n")
    for name in (
        "example/csv",
        "example/other/state",
        "example/../state",
        "example//state",
        "/state",
        "example/rgb",
        "example\\state",
    ):
        with pytest.raises(ValueError):
            wb.plan(recipe("inspect", source=name), tmp_path)
    for name in ("example/state", "example/rgb", "example/output"):
        with pytest.raises(ValueError):
            wb.plan(recipe("extract", source="example/state", out=name), tmp_path)
    assert not (p / "rgb").exists() and not (p / "output").exists()


@pytest.mark.skipif(os.name == "nt", reason="Requires unprivileged directory symlinks")
def test_no_symlink_following_inside_examples(tmp_path):
    root = tmp_path / "runs"
    run = root / "example"
    run.mkdir(parents=True)
    other = tmp_path / "other"
    cpu_demo(other)
    (run / "state").symlink_to(other, target_is_directory=True)
    assert not wb.catalog(root)
    with pytest.raises(ValueError):
        wb.plan(recipe("inspect", source="example/state"), root)


@pytest.mark.skipif(os.getenv("S2H_TEST_GL") != "1", reason="Requires offscreen OpenGL")
def test_recordings_and_rgb_in_one_example_stay_distinct(tmp_path):
    pytest.importorskip("mujoco")
    from sim2hand.examples import run_example

    run_example("tilt", tmp_path / "tilt", width=160, cameras=["board"])
    files = {x["name"]: x for x in wb.catalog(tmp_path)}
    assert files.keys() == {"tilt/rgb", "tilt/state"}
    assert (
        files["tilt/rgb"]["kind"] == "rgb" and files["tilt/state"]["kind"] == "mujoco"
    )
    assert files["tilt/rgb"]["targets"] == files["tilt/state"]["targets"]
    assert (
        wb.execute(recipe("inspect", source="tilt/rgb"), tmp_path)["summary"]["decoded"]
        == 80
    )
    replay = recipe("replay", source="tilt/state", out="check")
    assert wb.execute(replay, tmp_path)["tool"]["passed"]
    for k in ["state", "rgb"]:
        trace = recipe("trace", source="tilt/" + k, out=k + "-path", object="ball")
        wb.execute(trace, tmp_path)
    assert (tmp_path / "state-path/path.csv").read_bytes() == (
        tmp_path / "rgb-path/path.csv"
    ).read_bytes()
    render = recipe("render", source="tilt/state", out="extra", cameras=["overview"])
    assert wb.execute(render, tmp_path)["summary"]["decoded"] == 80
