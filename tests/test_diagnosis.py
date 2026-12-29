"""CPU-only orchestration checks. No synthetic readings are used as device results."""

from hashlib import sha256
import base64
import json
import re
import shlex
from types import SimpleNamespace

import pytest

from sim2hand.adapters.isaac import jobs, probe
from sim2hand.adapters.isaac.desk import training_views
from sim2hand.cli import main
from sim2hand.diagnosis import open_report, payload, write_probe
from sim2hand.storage import write_json
from sim2hand.workbench import plan, SCHEMA, effective_runtime, terminal_command
from sim2hand.workflow import probe as measure


def synthetic_stages(tmp_path, monkeypatch, reserve, count=3):
    created, closed, events = [], [], []
    specs = training_views()[:count]
    specs[0]["consumers"] = ["policy", "training"]
    spec_scene = dict(
        profile="test", cameras=specs, mounts=[s["parent"] for s in specs]
    )

    def memory(_, ptr):
        used = [400, 700, 820, 950][len(created)]
        ptr._obj.used = used * 2**20
        ptr._obj.free = (1024 - used) * 2**20
        return 0

    fake = SimpleNamespace(
        nvmlInit_v2=lambda: 0,
        nvmlShutdown=lambda: 0,
        nvmlDeviceGetMemoryInfo=memory,
        nvmlDeviceGetHandleByUUID=lambda *_: 0,
    )
    monkeypatch.setattr(probe, "nvml_library", lambda: fake)
    meter = SimpleNamespace(counts={}, close=lambda: None)
    monkeypatch.setattr(probe, "FrameMeter", lambda: meter)
    monkeypatch.setattr(probe, "_viewport_product", lambda: "viewport")

    def render():
        meter.counts["viewport"] = meter.counts.get("viewport", 0) + 1

    monkeypatch.setattr(jobs, "_render_products", lambda host: ["viewport", *created])

    class Cameras:
        def __init__(self, host, cameras):
            self.products = self.devices = created
            self.add(cameras)

        def add(self, cameras):
            assert len(cameras) == 1
            created.append(cameras[0]["id"])

        def warm(self, *_):
            pass

        def close(self):
            closed.append(len(created))

        def read(self, state):
            return {k: {"rgb": b"test"} for k in created}

    monkeypatch.setattr(probe, "CameraGroup", Cameras)
    monkeypatch.setattr(
        probe, "encode", lambda _: SimpleNamespace(tobytes=lambda: b"synthetic")
    )
    host = SimpleNamespace(
        describe=lambda: spec_scene,
        snapshot=lambda: {},
        world=SimpleNamespace(render=render, current_time_step_index=22),
        compare=lambda *_: None,
    )
    job = dict(
        gpu_uuid="synthetic", reserve_mib=reserve, disk_mib=0, restorer="example.py"
    )
    result = probe.diagnose(
        SimpleNamespace(reset_render_settings=lambda: None),
        host,
        job,
        lambda stage, **data: events.append((stage, data)),
        tmp_path,
    )
    return result, created, closed, events


def test_viewport_waits_for_its_own_late_frames(monkeypatch):
    monkeypatch.setattr(probe, "_viewport_product", lambda: "visible")
    counts = {"other": 100}

    def render():
        counts["other"] += 1
        if counts["other"] > 122:
            counts["visible"] = counts["other"] - 122

    world = SimpleNamespace(render=render, current_time_step_index=22)
    data = probe._warm_viewport(world, SimpleNamespace(counts=counts))
    assert data == dict(
        viewport_product="visible", viewport_calls=27, viewport_events=5
    )


def test_budget_explains_preflight_without_weakening_checks(monkeypatch, tmp_path):
    import importlib

    doctor = importlib.import_module("sim2hand.doctor")
    gpu = dict(
        index=0,
        clients=[dict(name="Desktop.exe", pid=13)],
        utilization=0,
        available_mib=7500,
    )
    info = dict(isaac_python="python", gpu=[gpu], free_disk_mib=2500)
    monkeypatch.setattr(doctor, "doctor", lambda *_: info)
    with pytest.raises(RuntimeError, match="0% .*Desktop.exe .*PID 13"):
        doctor.budget(tmp_path, None)
    kwargs = dict(allow_clients=("desktop.exe",))
    assert doctor.budget(tmp_path, None, **kwargs) is info
    gpu["utilization"] = 16
    with pytest.raises(RuntimeError, match="16% .*15%"):
        doctor.budget(tmp_path, None, **kwargs)
    with pytest.raises(RuntimeError, match="7500 MiB .*7600 MiB.*2500 MiB .*1024 MiB"):
        doctor.budget(tmp_path, None, reserve_mib=7600, **kwargs)
    with pytest.raises(RuntimeError, match="2500 MiB .*2600 MiB"):
        doctor.budget(tmp_path, None, disk_mib=2600, **kwargs)


def test_probe_rejects_missing_preview_and_physics_drift(monkeypatch):
    monkeypatch.setattr(probe, "_viewport_product", lambda: "visible")
    monkeypatch.setattr(probe.time, "sleep", lambda seconds: None)
    world = SimpleNamespace(render=lambda: None, current_time_step_index=22)
    meter = SimpleNamespace(counts={"other": 50})
    with pytest.raises(RuntimeError, match="Insufficient preview frames"):
        probe._warm_viewport(world, meter)
    world.render = lambda: setattr(world, "current_time_step_index", 23)
    with pytest.raises(RuntimeError, match="advanced physics"):
        probe._warm_viewport(world, meter)


def test_cold_preview_waits_for_the_first_real_frame(monkeypatch):
    monkeypatch.setattr(probe, "_viewport_product", lambda: "visible")
    now = 0

    def sleep(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(
        probe, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep)
    )
    meter = SimpleNamespace(counts={"other": 100})

    def render():
        if now >= 4.5:
            meter.counts["visible"] = meter.counts.get("visible", 0) + 1

    world = SimpleNamespace(render=render, current_time_step_index=32)
    data = probe._warm_viewport(world, meter)
    assert 4.5 <= now < 4.7 and data["viewport_events"] == 5
    assert 30 < data["viewport_calls"] < 240
    meter.counts.clear()
    world.render = lambda: sleep(1)
    with pytest.raises(RuntimeError, match="Insufficient preview frames"):
        probe._warm_viewport(world, meter)
    assert 49.5 <= now < 50.7 and not meter.counts


def test_probe_stops_before_next_camera(tmp_path, monkeypatch):
    result, created, closed, events = synthetic_stages(tmp_path, monkeypatch, 100)
    assert created == ["high"] and closed == [1]
    assert result["status"] == "budget_stop" and not result["oom_observed"]
    assert result["stopped_before"] == "two"
    assert result["gate"]["margin_mib"] == 300
    assert events[-1][0] == "budget_stop"
    assert not list(tmp_path.glob("*.jpg"))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_probe_incremental_views_and_offline_report(tmp_path, monkeypatch, n):
    result, created, closed, _ = synthetic_stages(tmp_path, monkeypatch, 0, n)
    assert result["status"] == "complete" and closed == [n]
    assert [len(v["camera_ids"]) for v in result["levels"]] == [
        0,
        0,
        *range(1, n + 1),
        n,
    ]
    assert result["plan"]["high"]["effective"] == "live"
    assert len(created) == n == len(list(tmp_path.glob("*.jpg")))
    run = dict(
        result=result,
        ok=True,
        jobdir="not-to-be-opened",
        phases=[],
        device={"uuid": "private-device-id", "name": "</script><script>bad()</script>"},
    )
    d = payload(run)
    assert d["cameras"][0]["live"]
    doc = tmp_path / "diagnosis.html"
    write_probe(run, doc)
    html = doc.read_text(encoding="utf-8")
    assert "not-to-be-opened" not in html and "private-device-id" not in html
    assert "<script>bad()" not in html and "\\u003cscript" in html
    js = re.search(r"<script>(.*?)</script>", html, re.S).group(1)
    assert "sha256-" + base64.b64encode(sha256(js.encode()).digest()).decode() in html
    folder = tmp_path / "原 始"
    folder.mkdir()
    write_json(folder / "diagnosis.json", run)
    (folder / "diagnosis.html").write_text("ignore this input", encoding="utf-8")
    token = open_report(folder)
    assert (
        tmp_path / ".s2h-reports" / (token + ".html")
    ).read_bytes() == doc.read_bytes()


def test_explicit_factory_only_and_no_output_replacement(tmp_path):
    path = tmp_path / "builder.py"
    path.write_text(
        "raise AssertionError('must never import in the parent')", encoding="utf-8"
    )
    assert main(["doctor", "--restorer", str(path)]) == 1
    assert (
        main(["doctor", "--probe-scene", "--restorer", str(path), "--width", "1280"])
        == 1
    )
    with pytest.raises(ValueError):
        plan(
            dict(
                operation="doctor",
                schema=SCHEMA,
                probe=True,
                restorer=str(path),
                out="probe",
            ),
            tmp_path,
        )
    target = tmp_path / "probe"
    target.mkdir()
    write_json(target / "diagnosis.json", {"tag": "retain"})
    with pytest.raises(FileExistsError):
        measure(target, restorer=path)
    assert json.loads((target / "diagnosis.json").read_text(encoding="utf-8")) == {
        "tag": "retain"
    }


def test_probe_keeps_camera_roles_and_target_rate(tmp_path, monkeypatch):
    config = {
        "cameras": {"high": "live", "left": "deferred"},
        "consumers": {"left": ["training", "policy"]},
    }
    recipe = dict(
        schema=SCHEMA,
        operation="doctor",
        out="probe",
        variant="panda",
        probe=True,
        target_hz=20,
        config=config,
    )
    result = plan(recipe, tmp_path)
    assert result["plan"]["target_hz"] == 20
    assert set(result["plan"]["live"]) == {"high", "left"}
    assert terminal_command(result, tmp_path)["needs_file"]
    line = terminal_command(
        plan(dict(recipe, config={"cameras": {"high": "live"}}), tmp_path), tmp_path
    )
    assert (
        not line["needs_file"]
        and "--live high" in line["command"]
        and "--target-hz 20" in line["command"]
    )
    for bad in (
        dict(config={"queue_frames": 12}),
        dict(config={"cameras": {"unknown": "live"}}),
        dict(config=["left"]),
        dict(probe=False),
    ):
        with pytest.raises(ValueError):
            plan(dict(recipe, **bad), tmp_path)

    def capture(job, folder, **kwargs):
        assert job["target_hz"] == 20 and job["capture_config"] == config
        from sim2hand import Config

        resolved = Config(**job["capture_config"]).resolve(job["specs"])
        assert resolved["cameras"]["left"]["effective"] == "live"
        raise RuntimeError("probe job checked")

    monkeypatch.setattr("sim2hand.workflow.launch", capture)
    with pytest.raises(RuntimeError, match="probe job checked"):
        measure(tmp_path / "probe", variant="panda", target_hz=20, camera_config=config)
    with pytest.raises(ValueError, match="built-in"):
        measure(tmp_path / "other", episode=tmp_path, camera_config=config)
    assert main(["doctor", "--live", "high"]) == 1


def test_playback_limit_visible_before_recording(tmp_path, monkeypatch):
    from sim2hand import Config, workflow
    from sim2hand.showcase import PREVIEW_LIMIT

    cfg = {"record_hz": 10}
    recipe = dict(
        schema=SCHEMA,
        operation="collect",
        backend="isaac",
        variant="panda",
        config=cfg,
        out="long",
        save_preview=True,
    )
    selected = plan(recipe, tmp_path)["plan"]
    assert selected["samples"] == 200 > selected["preview_limit"] == PREVIEW_LIMIT

    def no_sim(*args, **kwargs):
        raise RuntimeError("intercepted before Kit")

    monkeypatch.setattr(workflow, "launch", no_sim)
    with (
        pytest.warns(UserWarning, match="180 samples"),
        pytest.raises(RuntimeError, match="intercepted"),
    ):
        workflow.collect(
            tmp_path / "long", variant="panda", config=Config(**cfg), save_preview=True
        )


def test_long_benchmark_retains_an_explicit_timeout():
    from sim2hand.cli import parser

    p = parser()
    argv = ["benchmark", "--out", "trial", "--width", "1280"]
    assert p.parse_args(argv).timeout == 5400
    assert p.parse_args(argv + ["--timeout", "4200"]).timeout == 4200
    assert p.parse_args(["doctor", "--probe-scene"]).timeout == 600


def test_studio_budget_respects_launcher_and_command(tmp_path):
    limits = {"reserve_mib": 2200, "disk_mib": 4096}
    recipe = dict(
        schema=SCHEMA, operation="doctor", probe=True, out="probe", budget=limits
    )
    prepared = plan(recipe, tmp_path)
    runtime = {"reserve": 2400, "disk": 1024}
    assert effective_runtime(prepared["recipe"], runtime) == {
        "reserve": 2400,
        "disk": 4096,
    }
    cli = terminal_command(prepared, tmp_path, runtime, powershell=False)
    assert (
        "--reserve-mib 2400" in cli["command"] and "--disk-mib 4096" in cli["command"]
    )
    assert cli["runtime"] == {"reserve": 2400, "disk": 4096}
    assert effective_runtime(
        dict(recipe, budget=dict(reserve_mib=0, disk_mib=0)), {}
    ) == {"reserve": 1200, "disk": 1024}
    assert runtime == {"reserve": 2400, "disk": 1024}
    for invalid in [
        None,
        {},
        dict(limits, disk_mib=-1),
        dict(limits, reserve_mib=True),
        dict(limits, extra=5),
    ]:
        with pytest.raises(ValueError):
            plan(dict(recipe, budget=invalid), tmp_path)
    with pytest.raises(ValueError):
        plan(dict(recipe, probe=False), tmp_path)


def test_cli_follows_budget_stop_through_capture_and_render(
    monkeypatch, capsys, tmp_path
):
    """Follow the suggested commands without starting a simulator or a subprocess."""
    from sim2hand.cli import parser

    gate = {"disk_mib": 24000}
    first = {
        "stage": "one",
        "free_mib": 5300,
        "device_mib": 2888,
        "training_products": ["one"],
    }
    stop = dict(
        status="budget_stop",
        levels=[first],
        gate=gate,
        stopped_before="two",
        disk_mib=8192,
        reserve_mib=4608,
    )
    monkeypatch.setattr("sim2hand.doctor.doctor", lambda *args: {})
    monkeypatch.setattr(
        "sim2hand.workflow.probe",
        lambda *a, **kw: {"result": stop, "advice": "Test gate"},
    )
    seen = {}

    def collect(out, **kw):
        seen.update(kw)
        return {"ok": True}

    monkeypatch.setattr("sim2hand.workflow.collect", collect)
    probe_args = [
        "doctor",
        "--probe-scene",
        "--variant",
        "panda",
        "--width",
        "1280",
        "--out",
        "test probe",
        "--reserve-mib",
        "4608",
        "--disk-mib",
        "8192",
        "--timeout",
        "923",
        "--graphics",
        "vulkan",
        "--isaac-python",
        "Kit folder/python.sh",
    ]
    assert main(probe_args) == 2
    demo = shlex.split(capsys.readouterr().out.splitlines()[-1])
    assert demo[:2] == ["s2h", "demo"]
    assert main(demo[1:]) == 0
    assert seen["width"] == 1280 and seen["variant"] == "panda"
    assert seen["reserve"] == 4608 and seen["disk"] == 8192
    command = shlex.split(capsys.readouterr().out.splitlines()[-1])
    assert command[:2] == ["s2h", "render"]
    render_args = parser().parse_args(command[1:])
    assert render_args.path.name == "test probe-state"
    assert render_args.out.name == "test probe-state-rgb"
    assert render_args.reserve_mib == 4608 and render_args.disk_mib == 8192
    assert render_args.timeout == 923 and render_args.graphics == "vulkan"
    assert render_args.isaac_python == "Kit folder/python.sh"
    for free, disk in [(4100, 24000), (5300, 100)]:
        first["free_mib"] = free
        gate["disk_mib"] = disk
        assert main(probe_args) == 2
        assert "s2h demo" not in capsys.readouterr().out
    monkeypatch.setattr("sim2hand.workbench.execute", lambda *a, **kw: {"doctor": stop})
    path = tmp_path / "probe.json"
    write_json(
        path, dict(schema=SCHEMA, operation="doctor", probe=True, out="test probe")
    )
    assert main(["launch", str(path)]) == 2


@pytest.mark.parametrize(
    "option", [["--live", "high"], ["--save-preview"], ["--diagnostic"]]
)
def test_cpu_demo_rejects_isaac_camera_requests(tmp_path, option):
    out = tmp_path / "data"
    assert main(["demo", "--backend", "cpu", "--out", str(out), *option]) == 1
    assert not out.exists()
