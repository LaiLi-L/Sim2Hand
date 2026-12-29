"""Static launch checks use fake device readings and never execute a candidate."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from sim2hand import doctor
from sim2hand.cli import main
from sim2hand.workbench import command_line


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in ("S2H_ISAAC_PYTHON", "ISAAC_PATH", "S2H_IDLE_DESKTOP_CLIENTS"):
        monkeypatch.delenv(key, raising=False)
    gpu = dict(index=0, total_mib=24576, available_mib=6000, clients=[], utilization=2)
    monkeypatch.setattr(doctor, "gpu_info", lambda: ([gpu], None))
    folder = tmp_path / "设备 工具"
    folder.mkdir()
    launcher = folder / ("python.bat" if os.name == "nt" else "python.sh")
    launcher.write_text("not a real interpreter")
    launcher.chmod(0o755)
    (folder / "VERSION").write_text("5.1.0\n")
    return launcher, gpu


@pytest.mark.parametrize("version", ["5.0.0", "5.1.0", "6.3.0"])
def test_small_gpu_guidance_is_localized_in_studio(setup, version):
    from sim2hand.pages import asset

    launcher, gpu = setup
    gpu["total_mib"] = 8192
    (launcher.parent / "VERSION").write_text(version)
    issues = doctor.doctor(python=str(launcher))["issues"]
    assert len(issues) == 1 and "--probe-scene" in issues[0]
    translations = json.loads(asset("studio.en.json"))
    labels = [zh for zh, en in translations.items() if en == issues[0]]
    assert len(labels) == 1 and "--probe-scene" in labels[0]
    assert "相机" in labels[0]
    assert ("5.1" in labels[0]) == version.startswith("5.1.")


def test_no_implicit_discovery_or_fallback(setup, monkeypatch, capsys):
    launcher, _ = setup
    monkeypatch.chdir(launcher.parent)
    monkeypatch.setenv(
        "PATH", str(launcher.parent) + os.pathsep + os.getenv("PATH", "")
    )
    assert doctor.interpreter() is None
    assert main(["doctor"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert (
        result["isaac_error"] == "not_configured"
        and "--probe-scene" not in result["next"]
    )
    assert result["blocked_by"] == "interpreter"
    monkeypatch.setenv("ISAAC_PATH", str(launcher.parent))
    assert doctor.interpreter() == launcher
    monkeypatch.setenv("S2H_ISAAC_PYTHON", "bad-setting")
    assert main(["doctor"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["isaac_source"] == "S2H_ISAAC_PYTHON"
    assert (
        result["isaac_requested"] == "bad-setting"
        and result["isaac_error"] == "missing"
    )
    assert doctor.interpreter(launcher.name) == launcher
    assert doctor.interpreter("") is None
    monkeypatch.setenv("S2H_ISAAC_PYTHON", str(launcher.parent))
    assert doctor.interpreter() == launcher
    assert doctor.interpreter("missing-file") is None
    with pytest.raises(RuntimeError, match="--isaac-python .*missing-file"):
        doctor.budget(".", "missing-file")


def test_launchers_and_virtual_environments(setup, tmp_path):
    launcher, _ = setup
    assert doctor.interpreter(launcher.parent) == launcher
    assert doctor.interpreter(sys.executable) == Path(sys.executable)
    assert doctor.doctor(python=tmp_path)["isaac_error"] == "launcher_missing"
    gui = launcher.with_name("isaac-sim" + launcher.suffix)
    gui.touch()
    gui.chmod(0o755)
    assert doctor.doctor(python=gui)["isaac_error"] == "invalid"
    other = launcher.with_name("python.sh" if os.name == "nt" else "python.bat")
    other.touch()
    assert doctor.doctor(python=other)["isaac_error"] == "wrong_platform"
    if os.name != "nt":
        venv = tmp_path / "custom environment" / "bin" / "python"
        venv.parent.mkdir(parents=True)
        venv.symlink_to(sys.executable)
        assert doctor.interpreter(venv) == venv
        assert doctor.budget(tmp_path, venv)["isaac_python"] == str(venv)
        launcher.chmod(0o644)
        assert doctor.doctor(python=launcher.parent)["isaac_error"] == "not_executable"


def test_windows_batch_path_check_matches_actual_command(setup, tmp_path, monkeypatch):
    from sim2hand.runtime import _command

    launcher, _ = setup
    out = tmp_path / "inputs & outputs"
    if os.name == "nt":
        monkeypatch.setenv("S2H_ISAAC_PYTHON", f'"{launcher.parent}"')
        assert doctor.interpreter() == launcher
        with pytest.raises(ValueError, match="cmd metacharacters"):
            doctor.doctor(out=out)
        with pytest.raises(ValueError, match="cmd metacharacters"):
            _command(launcher, "worker.py", out / "request.json")
        monkeypatch.setenv("S2H_ISAAC_PYTHON", '""')
        assert doctor.interpreter() is None
    else:
        assert doctor.interpreter(launcher) == launcher
        assert _command(launcher, "worker.py", out)[-1] == str(out)
    assert (
        doctor.doctor(python=sys.executable, out=out)["isaac_python"] == sys.executable
    )
    assert not out.exists()


def test_static_command_carries_options_and_uses_one_snapshot(
    setup, monkeypatch, capsys
):
    launcher, gpu = setup
    calls = []

    def observe():
        calls.append(1)
        return [gpu], None

    monkeypatch.setattr(doctor, "gpu_info", observe)
    monkeypatch.setattr(doctor, "find_spec", lambda name: None)
    dest = Path("路径 空格") / "probe"
    flags = [
        "--isaac-python",
        str(launcher.parent),
        "--reserve-mib",
        "4000",
        "--timeout",
        "700",
    ]
    assert main(["doctor", "--out", str(dest), *flags]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == "checked" and len(calls) == 1 and not dest.parent.exists()
    assert data["isaac_source"] == "--isaac-python" and data["isaac_error"] is None
    assert data["isaac_python"] == str(launcher) and data["isaac_version"] == "5.1.0"
    assert "Pillow" in data["optional_installs"]["jpeg_checks"]
    assert "psutil" in data["optional_installs"]["host_ram_sampling"]
    assert data["next"] == command_line(
        ["doctor", "--probe-scene", "--out", dest, *flags[:-1], "700.0"]
    )


def test_static_limits_match_launch_checks(setup, monkeypatch, capsys):
    launcher, gpu = setup
    monkeypatch.setenv("S2H_ISAAC_PYTHON", str(launcher))
    monkeypatch.setattr(doctor, "_disk_space", lambda out: 3500)
    for flag, value in [("--reserve-mib", "6001"), ("--disk-mib", "3501")]:
        assert main(["doctor", flag, value]) == 1
        blocked = json.loads(capsys.readouterr().out)
        assert (
            blocked["blocked_by"] == "budget" and "--probe-scene" not in blocked["next"]
        )
        with pytest.raises(RuntimeError) as exc:
            doctor.budget(
                ".",
                None,
                reserve_mib=blocked["reserve_mib"],
                disk_mib=blocked["disk_mib"],
            )
        assert str(exc.value) == blocked["block_reason"]
    gpu["clients"] = [dict(name="Desktop.exe", pid=23)]
    assert main(["doctor"]) == 1
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["blocked_by"] == "busy" and "PID 23" in blocked["block_reason"]
    monkeypatch.setenv("S2H_IDLE_DESKTOP_CLIENTS", "Desktop.exe")
    assert main(["doctor"]) == 0
    capsys.readouterr()
    monkeypatch.setattr(doctor, "gpu_info", lambda: ([], "no driver"))
    assert main(["doctor"]) == 1
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["blocked_by"] == "monitor" and blocked["next"] == "nvidia-smi"


def test_episode_checks_space_where_it_suggests_rendering(setup, monkeypatch, capsys):
    launcher, _ = setup
    seen = []
    monkeypatch.setenv("S2H_ISAAC_PYTHON", str(launcher))
    monkeypatch.setattr(doctor, "_disk_space", lambda out: seen.append(out) or 2000)
    monkeypatch.setattr("sim2hand.workflow.episode_plan", lambda *a, **kw: ({}, {}))
    for flags, dest in [([], "session-rgb"), (["--out", "views"], "views")]:
        assert main(["doctor", "--episode", "session", *flags]) == 0
        data = json.loads(capsys.readouterr().out)
        assert seen[-1] == Path(dest).resolve()
        assert data["next"] == command_line(["render", "session", "--out", dest])


def test_studio_and_cli_apply_the_same_reserves(setup, tmp_path, capsys):
    from sim2hand.workbench import execute, SCHEMA

    launcher, _ = setup
    recipe = dict(schema=SCHEMA, operation="doctor", probe=False)
    settings = dict(python=str(launcher), reserve=6001, disk=0)
    studio = execute(recipe, tmp_path, runtime=settings)["doctor"]
    assert (
        main(
            [
                "doctor",
                "--isaac-python",
                str(launcher),
                "--reserve-mib",
                "6001",
                "--disk-mib",
                "0",
            ]
        )
        == 1
    )
    cli = json.loads(capsys.readouterr().out)
    for key in ("reserve_mib", "disk_mib", "blocked_by", "isaac_python"):
        assert cli[key] == studio[key]
    assert studio["blocked_by"] == "budget"
    settings["reserve"] = 6000
    assert execute(recipe, tmp_path, runtime=settings)["doctor"]["status"] == "checked"


def test_launch_recipe_reports_static_failure_and_recovery(setup, tmp_path, capsys):
    from sim2hand.workbench import SCHEMA

    launcher, gpu = setup
    recipe = tmp_path / "静态检查.json"
    recipe.write_text(json.dumps(dict(schema=SCHEMA, operation="doctor", probe=False)))
    args = [
        "launch",
        str(recipe),
        "--root",
        str(tmp_path),
        "--isaac-python",
        str(launcher),
    ]
    gpu["utilization"] = 50
    assert main(args) == 1
    assert "blocked" in capsys.readouterr().out
    gpu["utilization"] = 0
    assert main(args) == 0
    assert "checked" in capsys.readouterr().out


def test_cpu_ignores_isaac_settings_and_keeps_user_files(setup, monkeypatch, capsys):
    monkeypatch.setenv("ISAAC_PATH", "missing")
    monkeypatch.setattr(doctor, "gpu_info", lambda: pytest.fail("queried NVIDIA"))
    monkeypatch.setattr(doctor, "_selection", lambda *a: pytest.fail("resolved Isaac"))
    first = Path("runs/check")
    first.mkdir(parents=True)
    assert main(["doctor", "--backend", "cpu"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert not data["issues"] and data["isaac_python"] is None
    assert data["next"] == command_line(
        ["demo", "--backend", "cpu", "--out", Path("runs/check-2")]
    )
    assert list(first.parent.iterdir()) == [first]
    invalid = Path("file")
    invalid.touch()
    with pytest.raises(NotADirectoryError):
        doctor.doctor("cpu", out=invalid / "trial")


def test_missing_drive_stops_at_the_root(monkeypatch):
    visited = set()

    def missing(path):
        assert path not in visited, "retried the same missing drive"
        visited.add(path)
        return False

    with monkeypatch.context() as m:
        m.setattr(Path, "exists", missing)
        with pytest.raises(FileNotFoundError, match="drive or mount"):
            doctor.doctor("cpu", out="output/trial")


def test_device_order_and_quoted_client_names(monkeypatch):
    records = iter(
        [
            '1,id1,"Spare GPU",550,24000,10000,14000,2\n0, id0, Main, 550, 12000, 8000, 4000, 1\n',
            'id0, 32, "Build, CUDA", [N/A]\n',
        ]
    )
    monkeypatch.setattr(
        doctor.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=next(records))
    )
    cards, error = doctor.gpu_info()
    assert not error and [card["index"] for card in cards] == [0, 1]
    assert cards[0]["clients"] == [dict(name="Build, CUDA", pid=32, process_mib=None)]


@pytest.mark.parametrize("kind", ["host", "isaac", "probe"])
def test_only_preflight_failures_can_retry_in_place(kind, tmp_path, monkeypatch):
    from sim2hand import runtime, ui, workflow, workbench
    from sim2hand.config import Config

    script = tmp_path / "host.py"
    script.write_text("raise AssertionError('must not run')")
    binding = workflow.host_binding(script)
    options = dict(binding=binding)
    out = tmp_path / kind
    recipe = dict(schema=workbench.SCHEMA, operation="collect", out=kind)
    if kind == "host":
        recipe.update(backend=kind, host_sha256=binding["host_sha256"])

        def run():
            workflow.capture_host(script, out)
    elif kind == "isaac":
        recipe.update(backend=kind)

        def run():
            workflow.collect(out, config=Config(cameras={"high": "live"}))
    else:
        recipe.update(operation="doctor", probe=True)

        def run():
            workflow.probe(out)

    def busy(*args, **kwargs):
        # Re-entry while the first launch is active must be refused.
        assert not runtime.preflight_only(out)
        with pytest.raises(FileExistsError):
            run()
        raise RuntimeError("GPU busy")

    monkeypatch.setattr(runtime, "budget", busy)
    for count in (1, 2):
        with pytest.raises(RuntimeError, match="GPU busy"):
            run()
        assert runtime.preflight_only(out)
        assert len(list(out.glob("logs/*/run.json"))) == count
        assert ui._retry_out(tmp_path, recipe) is None
        assert (
            workbench.plan(recipe, tmp_path, runtime=options)["recipe"]["out"] == kind
        )
    assert (out / "live").exists() == (kind == "isaac")
    # Even a small side file or a partial image must protect the entire folder.
    item = out / ("live/high.inprogress" if kind == "isaac" else "notes.txt")
    item.write_bytes(b"keep this")
    assert not runtime.preflight_only(out)
    with pytest.raises(FileExistsError):
        run()
    with pytest.raises(ValueError):
        workbench.plan(recipe, tmp_path, runtime=options)
    assert ui._retry_out(tmp_path, recipe) == kind + "-02"
    assert item.read_bytes() == b"keep this"


def test_damaged_and_started_receipts_never_enable_a_retry(tmp_path):
    from sim2hand.runtime import launch, preflight_only

    out = tmp_path / "run"
    for invalid in (dict(timeout=-1), dict(graphics="unknown")):
        with pytest.raises(ValueError):
            launch(dict(mode="host"), out / "logs", **invalid)
        assert preflight_only(out)
    receipt = next(out.glob("logs/*/run.json"))
    raw = receipt.read_bytes()
    for change in (
        b"broken",
        b"null",
        b'{"stage":"preflight","ok":true}',
        b'{"stage":"startup","ok":false}',
        raw + b" " * 17000,
    ):
        receipt.write_bytes(change)
        assert not preflight_only(out)
    receipt.write_bytes(raw)
    assert preflight_only(out)
    (receipt.parent / "request.json").touch()
    assert not preflight_only(out)


def test_preflight_symlink_is_never_a_recording_directory(tmp_path):
    from sim2hand.runtime import preflight_only

    log = tmp_path / "run/logs/host-1"
    log.mkdir(parents=True)
    elsewhere = tmp_path / "other.json"
    elsewhere.write_text('{"stage":"preflight","ok":false}')
    try:
        (log / "run.json").symlink_to(elsewhere)
    except OSError:
        pytest.skip("Creating symlinks is unavailable on this account")
    assert not preflight_only(tmp_path / "run")


def test_copyable_editor_commands_keep_relative_launcher_after_chdir(
    setup, tmp_path, monkeypatch
):
    from sim2hand.workbench import SCHEMA, plan, terminal_command

    launcher, _ = setup
    recipe = dict(
        schema=SCHEMA,
        operation="collect",
        backend="isaac",
        out="test",
        config={"queue_frames": 8},
    )
    exported = terminal_command(
        plan(recipe, tmp_path), tmp_path, {"python": launcher.parent.name}
    )
    assert exported["needs_file"]
    elsewhere = tmp_path / "Downloads"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert str(launcher) in exported["command"]
    assert doctor.interpreter(exported["runtime"]["python"]) == launcher
    assert str(launcher) not in json.dumps(recipe)


def test_cpu_follow_up_is_copyable_from_a_nontrivial_path(tmp_path, capsys):
    import shlex

    output = tmp_path / "抓取 $trial's run"
    assert main(["demo", "--backend", "cpu", "--out", str(output)]) == 0
    line = capsys.readouterr().out.splitlines()[-1]
    args = ["inspect", str(output), "--html", str(output / "report.html")]
    if os.name == "nt":
        recording = str(output).replace("'", "''")
        report = str(output / "report.html").replace("'", "''")
        assert line == f"s2h inspect '{recording}' --html '{report}'"
    else:
        assert shlex.split(line) == ["s2h", *args]
    assert main(args) == 0
    assert (output / "report.html").is_file()
