"""Measure a live Micrave window in a fresh Python process using the standard library."""

import argparse
import json
import os
import sys
from time import perf_counter, process_time

from sim2hand.micrave import Sampler, _number


def memory():
    """Report process memory at the end. macOS provides a high-water mark."""
    if sys.platform == "win32":
        import ctypes as ct

        class Counters(ct.Structure):
            _fields_ = [
                ("size", ct.c_ulong),
                ("fault_count", ct.c_ulong),
                ("pages", ct.c_size_t * 9),
            ]

        counters = Counters()
        counters.size = ct.sizeof(counters)
        if not ct.windll.psapi.GetProcessMemoryInfo(
            ct.c_void_p(-1), ct.byref(counters), counters.size
        ):
            raise OSError("GetProcessMemoryInfo failed")
        return {
            "rss_mib": round(counters.pages[1] / 2**20, 1),
            "private_mib": round(counters.pages[8] / 2**20, 1),
        }
    if sys.platform.startswith("linux"):
        with open("/proc/self/statm", encoding="ascii") as f:
            pages = int(f.readline().split()[1])
        return {"rss_mib": round(os.sysconf("SC_PAGE_SIZE") * pages / 2**20, 1)}
    if sys.platform == "darwin":
        import resource

        return {
            "peak_rss_mib": round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1
            )
        }
    return {}


def profile(seconds, interval, gpu):
    import tkinter as tk
    from sim2hand.micrave_window import Window, _dark_caption

    stats, errors = {}, []

    class Counter(Sampler):
        samples = 0

        def read(self):
            result = super().read()
            self.samples += 1
            return result

    with Counter(gpu=gpu) as sampler:
        sampler.select()
        if gpu and sampler.handle is None:
            raise RuntimeError("For CPU-only measurements pass --no-gpu")
        root = tk.Tk()

        def fail(_exc, value, _tb):
            errors.append(value)
            root.destroy()

        root.report_callback_exception = fail
        app = Window(tk, root, sampler, interval=interval, scale=1.0, pin=False)
        root.update_idletasks()
        _dark_caption(root)
        root.lower()

        def begin():
            count = sampler.samples
            cpu, start = process_time(), perf_counter()

            def finish():
                elapsed, busy = perf_counter() - start, process_time() - cpu
                if not app.history or not app.canvas.winfo_ismapped():
                    raise RuntimeError("Keep the window open and unminimized")
                if gpu and app.history[-1][1].get("gpu_percent") is None:
                    raise RuntimeError(
                        "The driver did not return a utilization reading"
                    )
                stats.update(
                    gpu=gpu,
                    interval_s=interval,
                    elapsed_s=round(elapsed, 3),
                    cpu_seconds=round(busy, 4),
                    one_core_percent=round(busy * 100 / elapsed, 3),
                    samples=sampler.samples - count,
                    **memory(),
                )
                root.destroy()

            root.after(seconds * 1000, finish)

        root.after(2000, begin)
        root.mainloop()
    if errors:
        raise errors[0]
    if not stats or stats["samples"] < 1:
        raise RuntimeError("Incomplete measurement")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--interval", type=_number(0.25, 10), default=1.0)
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.seconds <= 3600 or args.seconds < 2 * args.interval:
        parser.error("Choose 1–3600 seconds and at least two sample intervals")
    print(json.dumps(profile(args.seconds, args.interval, not args.no_gpu), indent=2))


if __name__ == "__main__":
    main()
