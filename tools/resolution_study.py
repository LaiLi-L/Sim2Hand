"""Isolate offline camera concurrency on ONE fixed public recording. Separate from A–F."""

from pathlib import Path
import argparse
import os
import time
from statistics import median

from sim2hand.bench import directory_size, read, wait_for_idle
from sim2hand.doctor import budget
from sim2hand.episode import metadata
from sim2hand.evidence import compare_images
from sim2hand.inspect import require
from sim2hand.render import QUALITY, render, inspect_render, exclusive
from sim2hand.storage import write_json
from sim2hand.telemetry import Monitor


def study(source, out, width, repeat, reserve):
    source = source.resolve()
    out = out.resolve()
    require(
        1 <= repeat <= 10 and width in (320, 640, 960, 1280),
        "Use 1–10 trials and 4:3 resolution up to 1280 × 960",
    )
    require(not source.is_relative_to(out), "Use a dedicated output folder")
    m = metadata(source)
    require(
        m["scene"]["profile"] == "cartesian_desk_1" and not m["scene"]["diagnostic"],
        "Public task only",
    )
    cams = [
        dict(c, resolution=[width, 3 * width // 4], fx_px=c["fx_px"] * width / 320)
        for c in m["scene"]["cameras"]
    ]
    require(
        all(c["resolution"] == [320, 240] for c in m["scene"]["cameras"])
        and len(cams) == 3,
        "Expected three standard desk mounts",
    )

    def gpu():
        wait_for_idle()
        return budget(
            out,
            None,
            reserve_mib=reserve,
            disk_mib=3072,
            allow_clients=os.getenv("S2H_IDLE_DESKTOP_CLIENTS", "").split(","),
        )["gpu"][0]

    with exclusive(out):
        card = gpu()
        settings = dict(
            schema="s2h.offline_study.v1",
            camera_specs=cams,
            quality=QUALITY,
            source=m["trajectory_sha256"],
            repeats=repeat,
            samples=m["samples"],
            order=[("EF" if k % 2 == 0 else "FE") for k in range(repeat)],
            device=card["name"],
            driver=card["driver"],
            uuid=card["uuid"],
            reserve_mib=reserve,
            scope="Fixed state, standalone offline reconstruction and merge only. Image differences are descriptive.",
        )
        if (out / "protocol.json").is_file():
            require(read(out / "protocol.json") == settings, "Changed protocol")
        else:
            write_json(out / "protocol.json", settings)
        attempts = []
        for idx, order in enumerate(settings["order"], 1):
            pair = out / f"pair-{idx:02d}"
            for group in order:
                dst = pair / group
                record = dst / "result.json"
                if record.is_file():
                    result = read(record)
                    require(
                        result["ok"]
                        and inspect_render(dst)["render_id"] == result["render_id"],
                        "Corrupt completed run",
                    )
                else:
                    require(
                        not dst.exists(),
                        "Retain failed attempts and run again in a new folder",
                    )
                    current = gpu()
                    require(current["uuid"] == card["uuid"], "Device changed")
                    if group == "F":
                        observed = max(
                            item["device_peak_mib"]
                            for item in attempts
                            if item["group"] == "E"
                        )
                        require(
                            card["total_mib"] - observed > reserve + 800,
                            "Budget stop before concurrent cameras",
                        )
                    dst.mkdir(parents=True)
                    print(idx, group, "start", flush=True)
                    monitor = Monitor(dst / "telemetry.csv", current["uuid"], 0.075)
                    start = time.perf_counter_ns()
                    result = dict(pair=idx, group=group, ok=False)
                    try:
                        with monitor:
                            run = render(
                                source,
                                dst,
                                cameras=cams,
                                serial=group == "E",
                                online=False,
                                force=True,
                                reserve=reserve,
                                disk=3072,
                            )
                        result.update(
                            wall_s=(time.perf_counter_ns() - start) / 1e9,
                            **monitor.summary(),
                        )
                        workers = [s["worker"] for s in run["stages"] if "worker" in s]
                        require(
                            len(workers) == (3 if group == "E" else 1),
                            "Wrong number of fresh processes",
                        )
                        require(
                            all(
                                len(w["result"]["training_products"])
                                == (1 if group == "E" else 3)
                                for w in workers
                            ),
                            "Wrong product count",
                        )
                        validation = inspect_render(dst)
                        require(
                            validation["decoded"] == 3 * m["samples"]
                            and validation["render_id"] == run["render_id"]
                            and not monitor.problem
                            and monitor.readings
                            and monitor.minimum >= reserve,
                            "Quality or budget boundary",
                        )
                        result.update(
                            ok=True,
                            render_id=run["render_id"],
                            disk_bytes=directory_size(dst),
                            merge_s=run["merge_s"],
                            checks=validation["checks"],
                            decoded=validation["decoded"],
                            worker_s=[x["duration_s"] for x in workers],
                            free_min_mib=monitor.minimum,
                        )
                    finally:
                        write_json(record, result)
                    print(
                        idx,
                        group,
                        round(result["wall_s"], 2),
                        round(result["device_peak_mib"], 2),
                        "MiB",
                        flush=True,
                    )
                attempts.append(result)
            check = compare_images(pair / "E", pair / "F", pair / "pixels.csv")
            write_json(pair / "differences.json", check)
        data = dict(settings, attempts=attempts, medians={})
        for g in "EF":
            data["medians"][g] = {
                k: median(a[k] for a in attempts if a["group"] == g)
                for k in ("wall_s", "device_peak_mib", "disk_bytes")
            }
        lookup = {(a["pair"], a["group"]): a for a in attempts}
        data["paired_reduction_percent"] = {
            k: [
                100 * (1 - lookup[i, "E"][k] / lookup[i, "F"][k])
                for i in range(1, repeat + 1)
            ]
            for k in ("wall_s", "device_peak_mib")
        }
        require(
            metadata(source)["trajectory_sha256"] == settings["source"],
            "Source changed",
        )
        write_json(out / "summary.json", data)
        print(data["medians"], data["paired_reduction_percent"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--reserve", type=int, default=2048)
    study(**vars(p.parse_args()))
