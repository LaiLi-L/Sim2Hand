"""Micrave · read-only host CPU and NVIDIA device monitor."""

import argparse
import ctypes as ct
from functools import cache
import json
import sys
import time

from .telemetry import Memory, check, nvml_library as _nvml


@cache
def _mac_host():
    lib = ct.CDLL("/usr/lib/libSystem.B.dylib")
    return lib, lib.mach_host_self()


def _cpu_times():
    """Return busy and elapsed counter ticks, without waking a helper process."""
    if sys.platform == "win32":
        idle, kernel, user = ct.c_uint64(), ct.c_uint64(), ct.c_uint64()
        if not ct.windll.kernel32.GetSystemTimes(
            ct.byref(idle), ct.byref(kernel), ct.byref(user)
        ):
            raise OSError("GetSystemTimes failed")
        # Windows includes idle time in kernel time.
        total = kernel.value + user.value
        return total - idle.value, total
    if sys.platform.startswith("linux"):
        with open("/proc/stat", encoding="ascii") as f:
            fields = f.readline().split()
        if len(fields) < 5 or fields[0] != "cpu":
            raise ValueError("Missing /proc/stat CPU counters")
        # Guest ticks are already included in user and nice.
        ticks = list(map(int, fields[1:9]))
        total = sum(ticks)
        return total - sum(ticks[3:5]), total
    if sys.platform == "darwin":
        lib, host = _mac_host()
        ticks, count = (ct.c_uint * 4)(), ct.c_uint(4)
        # HOST_CPU_LOAD_INFO: user, system, idle, nice.
        if lib.host_statistics(host, 3, ticks, ct.byref(count)):
            raise OSError("host_statistics failed")
        return sum(ticks) - ticks[2], sum(ticks)
    raise OSError("CPU counters unavailable on this platform")


def _percent(previous, current):
    if previous is None or current is None:
        return None
    busy, elapsed = current[0] - previous[0], current[1] - previous[1]
    if elapsed > 0 and 0 <= busy <= elapsed:
        return round(100 * busy / elapsed, 1)
    return None


class _Utilization(ct.Structure):
    _fields_ = [("gpu", ct.c_uint), ("memory", ct.c_uint)]


_UNAVAILABLE = (OSError, AttributeError, RuntimeError)


class Sampler:
    """Keep one NVML session for the life of the window. No files or workers."""

    def __init__(self, *, gpu=True):
        self.previous = None
        self.lib = self.handle = self.index = self.name = None
        self.count = 0
        self.problem = None
        if not gpu:
            self.problem = "GPU monitoring disabled"
            return
        try:
            lib = _nvml()
            check(lib.nvmlInit_v2())
            self.lib = lib
            count = ct.c_uint()
            check(lib.nvmlDeviceGetCount_v2(ct.byref(count)))
            self.count = count.value
            if not self.count:
                self.problem = "No NVIDIA devices visible to NVML"
        except _UNAVAILABLE as exc:
            self.problem = f"NVIDIA monitoring unavailable ({exc})"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.lib is not None:
            self.lib.nvmlShutdown()
            self.lib = self.handle = None

    def select(self, index=None):
        if not self.count and index is None:
            return
        index = 0 if index is None else index
        if not 0 <= index < self.count:
            raise ValueError(
                f"GPU {index} unavailable. NVML reports {self.count} devices"
            )
        self.index, self.handle, self.name = index, None, None
        handle = ct.c_void_p()
        try:
            check(self.lib.nvmlDeviceGetHandleByIndex_v2(index, ct.byref(handle)))
            self.handle = handle
        except _UNAVAILABLE as exc:
            self.problem = f"GPU {index} unavailable ({exc})"
            return
        self.problem = None
        name = ct.create_string_buffer(128)
        try:
            check(self.lib.nvmlDeviceGetName(handle, name, len(name)))
            self.name = name.value.decode("utf-8", errors="replace")
        except _UNAVAILABLE:
            pass  # A device index still identifies a GPU without a model string.

    def read(self):
        notes = [self.problem] if self.problem else []
        try:
            current = _cpu_times()
        except (OSError, AttributeError, ValueError) as exc:
            notes.append(f"CPU unavailable ({exc})")
            current = None
        cpu = _percent(self.previous, current)
        self.previous = current
        gpu = used = total = vram = None
        if self.handle:
            rates, memory = _Utilization(), Memory()
            try:
                check(
                    self.lib.nvmlDeviceGetUtilizationRates(self.handle, ct.byref(rates))
                )
                if rates.gpu > 100:
                    raise RuntimeError("invalid reading")
                gpu = rates.gpu
            except _UNAVAILABLE as exc:
                notes.append(f"GPU activity unavailable ({exc})")
            try:
                check(self.lib.nvmlDeviceGetMemoryInfo(self.handle, ct.byref(memory)))
                if not 0 <= memory.used <= memory.total or memory.total in (
                    0,
                    2**64 - 1,
                ):
                    raise RuntimeError("invalid reading")
                used = round(memory.used / 2**20, 1)
                total = round(memory.total / 2**20, 1)
                vram = round(100 * memory.used / memory.total, 1)
            except _UNAVAILABLE as exc:
                notes.append(f"VRAM unavailable ({exc})")
        return dict(
            cpu_percent=cpu,
            gpu_percent=gpu,
            vram_percent=vram,
            vram_used_mib=used,
            vram_total_mib=total,
            device_count=self.count,
            device_index=self.index,
            gpu_name=self.name,
            notes=notes,
        )


def _number(low, high):
    def parse(text):
        value = float(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"use a value from {low} to {high}")
        return value

    return parse


def add_arguments(parser):
    parser.add_argument(
        "--once", action="store_true", help="Print one snapshot without a desktop"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print a single JSON snapshot (implies --once)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--device", type=int, help="NVML GPU index, starting at 0")
    group.add_argument(
        "--no-gpu",
        action="store_true",
        help="Use CPU counters only, without loading NVML",
    )
    parser.add_argument(
        "--interval",
        type=_number(0.25, 10),
        default=1.0,
        metavar="SECONDS",
        help="Window refresh interval, 0.25 to 10 seconds (default 1)",
    )
    parser.add_argument(
        "--scale",
        type=_number(0.8, 2.5),
        default=1.0,
        metavar="FACTOR",
        help="Initial window scale, 0.8 to 2.5",
    )
    parser.add_argument(
        "--no-pin", action="store_true", help="Allow other windows to cover Micrave"
    )


def _summary(data):
    def percent(key):
        value = data[key]
        return "n/a" if value is None else f"{value:g}%"

    gpu = data["gpu_name"] or "GPU"
    vram = percent("vram_percent")
    if data["vram_used_mib"] is not None:
        vram += f" ({data['vram_used_mib']:g} / {data['vram_total_mib']:g} MiB)"
    line = (
        f"CPU {percent('cpu_percent')}   {gpu} {percent('gpu_percent')}   VRAM {vram}"
    )
    return "\n".join([line, *data["notes"]])


def run(args):
    try:
        with Sampler(gpu=not args.no_gpu) as sampler:
            sampler.select(args.device)
            if args.once or args.json:
                sampler.read()
                time.sleep(0.2)
                data = sampler.read()
                print(json.dumps(data) if args.json else _summary(data))
                return 0
            from .micrave_window import show

            show(sampler, interval=args.interval, scale=args.scale, pin=not args.no_pin)
        return 0
    except (ValueError, RuntimeError) as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"Micrave: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


def main(argv=None):
    parser = argparse.ArgumentParser(prog="micrave", description=__doc__)
    add_arguments(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
