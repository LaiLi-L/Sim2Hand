"""List, validate and run optional MuJoCo environments from the installed package."""

import json
import os
from pathlib import Path
import shlex

import pytest

from sim2hand import suites, workbench as wb
from sim2hand.cli import main
from sim2hand.examples import catalog
from sim2hand.pages import page_template

MEDIA = Path(__file__).resolve().parents[1] / "docs/media/tasks"


def recipe(**overrides):
    fields = dict(
        schema=wb.SCHEMA,
        operation="example",
        backend="mujoco",
        out="trial",
        task="Reacher-v5",
        seed=0,
        width=320,
        images=True,
    )
    return fields | overrides


def test_suite_catalog_is_optional_and_matches_the_public_recordings(capsys):
    assert main(["example", "--all", "--json"]) == 0
    items = json.loads(capsys.readouterr().out)
    assert items == catalog(include_suites=True)
    html = page_template("studio")
    recordings = {}
    for name in ("gym", "robotics", "control"):
        recordings.update(json.loads((MEDIA / (name + ".json")).read_bytes()))
    for row in json.loads((MEDIA.parent / "tasks.json").read_bytes()):
        recordings[row["task"]] = dict(
            cameras=["overview", "wrist"], record_hz=row["hz"]
        )
    assert set(recordings) == suites.TASKS.keys() == items.keys() - catalog().keys()
    assert not set(catalog()) & set(recordings)
    for key, data in recordings.items():
        spec = items[key]
        assert spec["cameras"] == data["cameras"]
        assert spec["record_hz"] == data["record_hz"]
        assert spec["episodes"] == len(data.get("episodes", [data]))
        assert html.count(f'data-task="{key}"') == 1
    assert main(["example", "--all"]) == 0
    text = capsys.readouterr().out
    assert "Control Suite" in text and "HandReach-v3" in text


@pytest.mark.parametrize("task", suites.TASKS)
def test_settings_and_cli_carry_one_valid_camera_without_importing_a_task(
    tmp_path, task
):
    camera = suites.TASKS[task].cameras[1]
    r = recipe(task=task, camera=camera, out="a b", seed=4294967295)
    prepared = wb.plan(r, tmp_path)
    assert r == prepared["recipe"]
    cli = wb.terminal_command(prepared, tmp_path, powershell=False)
    assert shlex.split(cli["command"]) == [
        "s2h",
        "example",
        task,
        "--seed",
        "4294967295",
        "--width",
        "320",
        "--camera",
        camera,
        "--out",
        str(tmp_path / "a b"),
    ]
    headless = wb.plan(recipe(task=task, images=False), tmp_path)
    assert "--no-images" in wb.terminal_command(headless, tmp_path)["command"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "bad",
    [
        dict(task="module.package"),
        dict(task="push"),
        dict(task=[]),
        dict(backend="isaac"),
        dict(seed=1.25),
        dict(seed=True),
        dict(seed=-1),
        dict(seed=2**32),
        dict(width=4096),
        dict(width=320.0),
        dict(images=1),
        dict(out="../run"),
        dict(camera="front"),
        dict(camera=None),
        dict(images=False, camera="top"),
        dict(source="run"),
        dict(model_sha256="a" * 64),
        dict(script="run.py"),
    ],
)
def test_suite_recipe_rejects_invalid_or_external_inputs_before_writing(tmp_path, bad):
    with pytest.raises(ValueError):
        wb.execute(recipe(**bad), tmp_path)
    assert not list(tmp_path.iterdir())


def test_missing_optional_packages_and_invalid_options_do_not_create_runs(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.setattr(suites, "find_spec", lambda key: None)
    out = tmp_path / "out"
    for task, hint in (
        ("FetchPush-v4", "gymnasium-robotics"),
        ("fish-swim", "dm-control"),
        ("Stack", "robosuite"),
        ("Reacher-v5", "gymnasium"),
    ):
        assert main(["example", task, "--out", str(out)]) == 1
        reason = capsys.readouterr().err
        assert hint in reason and "pip install" in reason
        plan = wb.plan(recipe(task=task, images=False), tmp_path)
        deps = plan["plan"]["requirements"]
        assert hint in deps["install"] and "PIL" not in deps["missing"]
    for args in (
        ["--seed", "1"],
        ["--all", "flight"],
        ["flight", "--seed", "1"],
        ["Reacher-v5", "--camera", "bad"],
        ["fish-swim", "--seed", "-2"],
    ):
        assert main(["example", *args, "--out", str(out)]) == 1
    assert not list(tmp_path.iterdir())


def test_example_plan_executes_in_cli_and_studio_and_returns_both_viewers(
    tmp_path, capsys
):
    pytest.importorskip("gymnasium")
    pytest.importorskip("mujoco")
    pytest.importorskip("imageio")
    r = recipe(task="Swimmer-v5", images=False, seed=3)
    plan = wb.plan(r, tmp_path)
    args = shlex.split(wb.terminal_command(plan, tmp_path, powershell=False)["command"])
    assert main([*args[1:], "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == json.loads((tmp_path / "trial/result.json").read_bytes())
    assert result["seed"] == 3 and result["max_abs_qpos_error"] <= 1e-7
    assert not result["images"] and not (tmp_path / "trial/rgb").exists()
    with pytest.raises(ValueError):
        wb.execute(r, tmp_path)
    r["out"] = "second"
    job = wb.execute(r, tmp_path)
    assert job["tool"] == result
    for key, page in [("report", "report.html"), ("path_view", "path/index.html")]:
        served = tmp_path / ".s2h-reports" / (job[key] + ".html")
        assert served.read_bytes() == (tmp_path / "second" / page).read_bytes()
    assert (tmp_path / "trial/path/path.csv").read_bytes() == (
        tmp_path / "second/path/path.csv"
    ).read_bytes()
    assert {"trial/state", "second/state"} <= {
        row["name"] for row in wb.catalog(tmp_path)
    }
    with pytest.raises(FileExistsError):
        suites.run("Swimmer-v5", tmp_path / "trial", images=False)


def test_reopen_without_the_policy_and_plan_camera_tools(tmp_path, monkeypatch):
    pytest.importorskip("gymnasium")
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("imageio")
    from sim2hand.motion import list_targets
    from sim2hand.storage import digest
    from sim2hand.suites import gym_tasks
    from sim2hand.suites import _restore

    out = tmp_path / "trial"
    state = out / "state"
    result = suites.run("Reacher-v5", out, images=False, seed=3, width=96)
    before = digest(state / "trajectory.hdf5")
    monkeypatch.setattr(
        gym_tasks, "rollout", lambda *args: pytest.fail("Reran the policy")
    )
    source = "trial/state"

    def job(op, **changes):
        return dict(schema=wb.SCHEMA, operation=op, source=source, out=op, **changes)

    with monkeypatch.context() as probe:
        probe.setattr(
            _restore,
            "rebuild",
            lambda *args: pytest.fail("Started a simulator for a preview"),
        )
        (entry,) = wb.catalog(tmp_path)
        assert entry["replayable"] and entry["action_replay"]
        assert entry["targets"] == list_targets(state)["targets"]
        assert "fingertip" in entry["targets"]["body"]
        assert [c["id"] for c in entry["cameras"]] == ["top", "detail"]
        for recipe in (
            job("replay", mode="state"),
            job("trace", body="fingertip"),
            job("snapshot", camera="detail", frame=15),
            job("render", cameras=["detail"]),
        ):
            prepared = wb.plan(recipe, tmp_path)
            deps = prepared["plan"]["requirements"]
            assert not deps["missing"] and mj.__version__ in deps["install"]
        probe.setattr(suites, "find_spec", lambda name: None)
        deps = wb.plan(job("render", cameras=["top"]), tmp_path)["plan"]["requirements"]
        assert {"gymnasium", "mujoco", "PIL"} <= set(deps["missing"])
        assert "requirements" not in wb.plan(job("extract"), tmp_path)["plan"]
        plan = wb.plan(job("extract", images=True, cameras=["top"]), tmp_path)["plan"]
        assert {"gymnasium", "mujoco", "PIL"} <= set(plan["requirements"]["missing"])
    assert wb.execute(job("replay", mode="state"), tmp_path)["tool"]["passed"]
    assert (
        wb.execute(job("trace", body="fingertip"), tmp_path)["tool"]["samples"]
        == result["samples"]
    )
    if os.getenv("S2H_TEST_GL") == "1":
        wb.execute(job("render", cameras=["detail"]), tmp_path)
        wb.execute(job("snapshot", camera="top", frame=10), tmp_path)
        assert (tmp_path / "snapshot/frame.npz").is_file()
        assert (tmp_path / "render/render.json").is_file()
    assert digest(state / "trajectory.hdf5") == before
    # A different registered task still has to match the recorded model.
    manifest = state / "manifest.json"
    altered = json.loads(manifest.read_bytes())
    altered["scene"]["task"] = "Swimmer-v5"
    manifest.write_text(json.dumps(altered), encoding="utf-8")
    with pytest.raises(ValueError, match="Compiled model differs"):
        wb.execute(job("replay", mode="state") | {"out": "different"}, tmp_path)
    assert not (tmp_path / "different").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", True),
        ("seed", -1),
        ("width", "128"),
        ("width", 65536),
        ("task", "Other-v0"),
        ("task", "file.py"),
        ("task", ["Stack"]),
        ("builtin", "reach"),
        ("targets", {"body": ["a", "a"]}),
        ("targets", {"actor": ["a"]}),
        ("targets", {"site": [None]}),
        ("file", "path.xml"),
        ("schema", "other"),
    ],
)
def test_task_recordings_accept_only_packaged_identifiers(field, value):
    from sim2hand.suites._restore import settings

    example = dict(schema="s2h.suite.v1", seed=1, width=320, targets={})
    scene = dict(
        backend="mujoco", profile="mujoco_qpos_v1", task="Stack", example=example
    )
    assert settings(scene) == ("Stack", 1, 320)
    (scene if field in ("task", "builtin") else example)[field] = value
    with pytest.raises(ValueError):
        settings(scene)


def test_recording_version_cannot_change_the_package_or_command():
    for invalid in ("", "unknown", "3.2.3 extra", "3.3.1\n", True, ["3.2.3"]):
        with pytest.raises(ValueError):
            suites.requirements(suites.GYM, engine_version=invalid)
    deps = suites.requirements(suites.GYM, engine_version="4.2.0")
    assert '"mujoco-core[rendering]==4.2.0"' in deps["install"]
