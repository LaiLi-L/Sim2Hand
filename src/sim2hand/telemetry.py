"""External sampling. Device readings include desktop load and are lower bounds on peaks."""

import csv
import json
import ctypes as ct
from pathlib import Path
import sys
from threading import Thread, Event
import time


class Memory(ct.Structure):
    _fields_ = [
        ("total", ct.c_ulonglong),
        ("free", ct.c_ulonglong),
        ("used", ct.c_ulonglong),
    ]


def nvml_library():
    """Open the driver library shared by the probe, monitor and desktop widget."""
    if sys.platform == "win32":
        # LOAD_LIBRARY_SEARCH_SYSTEM32 excludes local project and plugin folders.
        return ct.CDLL("nvml.dll", winmode=0x800)
    if sys.platform.startswith("linux"):
        return ct.CDLL("libnvidia-ml.so.1")
    raise OSError("No NVIDIA backend on this platform")


def check(status):
    if status != 0:
        raise RuntimeError(f"NVML status {status}")


class Monitor:
    def __init__(self, path, uuid, interval=0.075):
        self.path, self.uuid, self.interval = Path(path), uuid, interval
        self.stop = Event()
        self.problem = None
        self.readings = 0
        self.peak = 0
        self.late = 0
        self.minimum = 1e30
        self.max_gap = 0
        self.thread = None
        self.gpu = None

    def __enter__(self):
        try:
            self.lib = nvml_library()
            check(self.lib.nvmlInit_v2())
            self.gpu = ct.c_void_p()
            check(
                self.lib.nvmlDeviceGetHandleByUUID(
                    self.uuid.encode("ascii"), ct.byref(self.gpu)
                )
            )
            self.thread = Thread(target=self._sample, daemon=True, name="s2h-telemetry")
            self.thread.start()
        except (RuntimeError, OSError, AttributeError) as exc:
            self.problem = str(exc)
        return self

    def _sample(self):
        try:
            try:
                import psutil
            except ImportError:
                psutil = None
            mem = Memory()
            with self.path.open("w", newline="", encoding="utf-8") as out:
                writer = csv.writer(out)
                writer.writerow(
                    [
                        "monotonic_ns",
                        "unix_s",
                        "gpu_uuid",
                        "device_mib",
                        "free_mib",
                        "system_ram_mib",
                        "interval_ms",
                    ]
                )
                prev = None
                while True:
                    now = time.perf_counter_ns()
                    gap = (now - prev) / 1e6 if prev is not None else 0
                    prev = now
                    check(self.lib.nvmlDeviceGetMemoryInfo(self.gpu, ct.byref(mem)))
                    self.minimum = min(self.minimum, mem.free / 2**20)
                    self.peak = max(self.peak, mem.used / 2**20)
                    self.readings += 1
                    self.max_gap = max(gap, self.max_gap)
                    self.late += max(0, round(gap / 1000 / self.interval) - 1)
                    ram = psutil.virtual_memory() if psutil else None
                    writer.writerow(
                        [
                            now,
                            time.time(),
                            self.uuid,
                            mem.used / 2**20,
                            mem.free / 2**20,
                            (ram.total - ram.available) / 2**20 if ram else "",
                            gap,
                        ]
                    )
                    out.flush()
                    if self.stop.wait(
                        max(0.001, self.interval - (time.perf_counter_ns() - now) / 1e9)
                    ):
                        break
        except Exception as exc:
            self.problem = str(exc)

    def __exit__(self, *args):
        self.stop.set()
        if self.thread and self.thread.ident:
            self.thread.join()
        if self.gpu is not None:
            self.lib.nvmlShutdown()

    def summary(self):
        return dict(
            device_peak_mib=self.peak if self.readings else None,
            readings=self.readings,
            max_gap_ms=self.max_gap,
            estimated_missed=self.late,
            target_ms=self.interval * 1000,
            observation="device total, sampled lower bound",
            error=self.problem,
        )


def phase_costs(root):
    """Event boundaries and NVML use the same host monotonic clock in nanoseconds."""
    root = Path(root)
    summary = json.loads((root / "run.json").read_text(encoding="utf-8"))
    start = summary["start_ns"]
    end = start + round(summary["duration_s"] * 1e9)
    events = [("process", start)]
    if (root / "events.jsonl").is_file():
        for line in (root / "events.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["stage"] != events[-1][0] and record["stage"] != "settled":
                events.append((record["stage"], record["monotonic_ns"]))
    events.append(("end", end))
    result = []
    with (root / "telemetry.csv").open(encoding="utf-8") as f:
        readings = iter(csv.DictReader(f))
        row = next(readings, None)
        for (name, a), (_, b) in zip(events, events[1:]):
            values = []
            while row and int(row["monotonic_ns"]) < b:
                if int(row["monotonic_ns"]) >= a:
                    values.append(float(row["device_mib"]))
                row = next(readings, None)
            result.append(
                dict(
                    stage=name,
                    offset_s=(a - start) / 1e9,
                    wall_s=(b - a) / 1e9,
                    n=len(values),
                    first_mib=values[0] if values else None,
                    peak_mib=max(values, default=None),
                    tail_mib=sum(values[-5:]) / min(5, len(values)) if values else None,
                )
            )
    return result
