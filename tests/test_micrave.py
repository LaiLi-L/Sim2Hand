"""Exercise the monitor without a display, NVML driver, CUDA or simulator."""

from collections import deque
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from sim2hand import cli, micrave as monitor
from sim2hand.micrave_window import SPAN, Window, _segments


class Driver:
    """Only the NVML calls used by the sampler."""

    shutdown = 0

    def nvmlInit_v2(self):
        return 0

    def nvmlShutdown(self):
        self.shutdown += 1
        return 0

    def nvmlDeviceGetCount_v2(self, count):
        count._obj.value = 2
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, index, handle):
        handle._obj.value = 100 + index
        return 0

    def nvmlDeviceGetName(self, handle, name, size):
        name.value = f"Device {handle.value}".encode()
        return 0

    def nvmlDeviceGetMemoryInfo(self, handle, info):
        info._obj.total = 8 * 2**30
        info._obj.used = 2 * 2**30
        return 0

    def nvmlDeviceGetUtilizationRates(self, handle, info):
        info._obj.gpu = 80 if handle.value == 100 else 45
        return 0


@pytest.fixture
def driver(monkeypatch):
    fake = Driver()
    monkeypatch.setattr(monitor, "_nvml", lambda: fake)
    ticks = iter([(10, 100), (12, 110), (14, 130)])
    monkeypatch.setattr(monitor, "_cpu_times", lambda: next(ticks))
    monkeypatch.setattr(monitor, "time", SimpleNamespace(sleep=lambda duration: None))
    return fake


def test_cpu_counter_delta_and_resets():
    assert monitor._percent(None, (0, 10)) is None
    assert monitor._percent((5, 10), (5, 20)) == 0
    assert monitor._percent((5, 10), (15, 20)) == 100
    for current in (None, (5, 10), (1, 11), (18, 20)):
        assert monitor._percent((5, 10), current) is None


def test_linux_excludes_guest_and_wait(monkeypatch):
    monkeypatch.setattr(monitor, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(
        monitor,
        "open",
        lambda *a, **kw: StringIO("cpu  20 10 5 100 30 2 1 1 9 8\ncpu0 10 5 6 99\n"),
        raising=False,
    )
    assert monitor._cpu_times() == (39, 169)


def test_live_switch_and_unavailable_utilization(driver):
    with monitor.Sampler() as sampler:
        sampler.select()
        first = sampler.read()
        assert first["cpu_percent"] is None and first["gpu_percent"] == 80
        sampler.select(1)
        reading = sampler.read()
        assert reading["gpu_name"] == "Device 101"
        assert reading["device_index"] == 1 and reading["device_count"] == 2
        assert reading["gpu_percent"] == 45 and reading["vram_percent"] == 25
        assert reading["vram_used_mib"] == 2048 and reading["vram_total_mib"] == 8192
        assert reading["cpu_percent"] == 20
        driver.nvmlDeviceGetUtilizationRates = lambda *a: 3
        unavailable = sampler.read()
        assert unavailable["gpu_percent"] is None and unavailable["notes"]
        assert unavailable["vram_percent"] == 25
    assert driver.shutdown == 1


def test_memory_failure_does_not_hide_gpu(driver):
    with monitor.Sampler() as sampler:
        sampler.select()
        driver.nvmlDeviceGetMemoryInfo = lambda *a: 3
        reading = sampler.read()
        assert reading["gpu_percent"] == 80
        assert (
            reading["vram_percent"]
            is reading["vram_total_mib"]
            is reading["vram_used_mib"]
            is None
        )


def test_unavailable_index_cleans_up(driver, capsys):
    assert monitor.main(["--json", "--device", "2"]) == 2
    assert "GPU 2" in json.loads(capsys.readouterr().out)["error"]
    assert driver.shutdown == 1


def test_cli_json_implies_once(driver, capsys):
    assert cli.main(["micrave", "--json", "--device", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["gpu_percent"] == 45
    assert driver.shutdown == 1


def test_missing_driver_returns_cpu_and_nulls(driver, monkeypatch, capsys):
    def unavailable():
        raise OSError("NVML absent")

    monkeypatch.setattr(monitor, "_nvml", unavailable)
    assert monitor.main(["--json"]) == 0
    reading = json.loads(capsys.readouterr().out)
    assert reading["cpu_percent"] == 20 and reading["device_count"] == 0
    assert reading["gpu_percent"] is reading["vram_used_mib"] is None
    assert "NVML absent" in reading["notes"][0]


def test_missing_tk_suggests_terminal(driver, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "tkinter", None)
    assert monitor.main([]) == 2
    assert "--once" in capsys.readouterr().err
    assert driver.shutdown == 1


def test_no_gpu_skips_driver_and_cpu_failure_is_not_zero(monkeypatch, capsys):
    def unavailable():
        raise OSError("missing ticks")

    monkeypatch.setattr(monitor, "_cpu_times", unavailable)
    monkeypatch.setattr(monitor, "_nvml", lambda: pytest.fail("Unexpected NVML load"))
    assert monitor.main(["--no-gpu", "--once"]) == 0
    output = capsys.readouterr().out
    assert "CPU n/a" in output and "missing ticks" in output


@pytest.mark.parametrize(
    "args",
    [
        ["--no-gpu", "--device", "0"],
        ["--interval", "0"],
        ["--interval", "nan"],
        ["--interval", "11"],
        ["--scale", "inf"],
        ["--scale", "0.1"],
    ],
)
def test_bad_options(args):
    with pytest.raises(SystemExit) as exc:
        monitor.main(args)
    assert exc.value.code == 2


def test_plot_gaps_and_history_boundary():
    history = [
        (stamp, {"load": v})
        for stamp, v in [
            (-1, 100),
            (0, 10),
            (1, 30),
            (2, None),
            (3, 0),
            (SPAN, 80),
        ]
    ]
    segments = list(_segments(history, "load", SPAN, 1.0))
    assert [len(line) for line in segments] == [2, 1, 1]
    assert segments[0][0] == (0, 0.1)
    assert segments[-1][-1] == (1, 0.8)


def test_device_switch_does_not_mix_history(driver):
    with monitor.Sampler() as sampler:
        sampler.select()
        obj = SimpleNamespace(
            sampler=sampler,
            history=deque([sampler.read()]),
            timer=1,
            root=SimpleNamespace(after_cancel=lambda t: None),
        )
        obj.sample = lambda: obj.history.append(sampler.read())
        Window.select(obj, "device", 1)
        assert [p["gpu_percent"] for p in obj.history] == [45]


def test_no_site_packages_or_file_output(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "sim2hand.micrave", "--json", "--no-gpu"],
        env=dict(
            os.environ, PYTHONPATH=str(Path(monitor.__file__).resolve().parents[1])
        ),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["gpu_percent"] is None
    assert not list(tmp_path.iterdir())


def test_driver_search_uses_the_platform_library(monkeypatch):
    from sim2hand import telemetry

    def load(name, **kwargs):
        return name, kwargs

    monkeypatch.setattr(telemetry, "ct", SimpleNamespace(CDLL=load))
    for platform, expected in [
        ("win32", ("nvml.dll", {"winmode": 0x800})),
        ("linux", ("libnvidia-ml.so.1", {})),
    ]:
        monkeypatch.setattr(telemetry, "sys", SimpleNamespace(platform=platform))
        assert telemetry.nvml_library() == expected
    monkeypatch.setattr(telemetry, "sys", SimpleNamespace(platform="darwin"))
    with pytest.raises(OSError):
        telemetry.nvml_library()


def test_monitor_matches_studio_install_and_is_single_instance(monkeypatch, tmp_path):
    from sim2hand import ui

    opened = []

    class Process:
        code = None

        def __init__(self, args, **opts):
            assert args == [sys.executable, "-E", "-S", "-B", "-m", "sim2hand.micrave"]
            assert opts["cwd"] == Path(ui.__file__).resolve().parents[1]
            assert (
                opts["stdin"] == opts["stdout"] == opts["stderr"] == subprocess.DEVNULL
            )
            assert "shell" not in opts
            opened.append(self)

        def poll(self):
            return self.code

        def wait(self, *, timeout):
            if self.code is None:
                raise subprocess.TimeoutExpired("micrave", timeout)
            return self.code

    monkeypatch.setattr(subprocess, "Popen", Process)
    state = ui.Workbench(tmp_path)
    assert not opened
    assert state.open_monitor() == {"started": True}
    assert state.open_monitor() == {"started": False}
    assert len(opened) == 1
    opened[0].code = 0
    assert state.open_monitor() == {"started": True}
    opened[1].code = 0
    Process.code = 1
    with pytest.raises(RuntimeError, match="micrave --once"):
        state.open_monitor()
    assert len(opened) == 3
    state.closing = True
    with pytest.raises(RuntimeError, match="工作台已关闭"):
        state.open_monitor()
    assert len(opened) == 3
