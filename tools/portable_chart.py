"""Small, deterministic memory trace figure for the portable-host study."""

from __future__ import annotations

import csv
from html import escape
from io import TextIOWrapper
from math import ceil, floor, isclose, log10
from statistics import median


def trace(archive, path, capture_s, x, y, duration, scale, width=502, height=125):
    """Keep the largest device sample in each horizontal pixel, in time order."""
    bins = {}
    with archive.open(path) as data:
        for item in csv.DictReader(TextIOWrapper(data, encoding="utf-8")):
            t = max(0, int(item["offset_ns"]) / 1e9)
            column = round(t / duration * width)
            bins[column] = max(bins.get(column, 0), float(item["device_mib"]))
    split = round(capture_s / duration * width)
    for section, color in ((False, "#334155"), (True, "#3264df")):
        points = [
            f"{x + px},{y + height - height * value / scale:.1f}"
            for px, value in bins.items()
            if (px >= split) == section
        ]
        if points:
            yield (
                f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" '
                'stroke-width="1.8" stroke-linejoin="round" opacity=".65"/>'
            )


def simulator(summary):
    version = summary["environment"]["version"].split("-", 1)[0].split(".")
    return "Isaac Sim " + escape(".".join(version[:2]))


def figure(archive, summary):
    arms = (("live", "Three live views"), ("deferred", "State, then serial RGB"))
    if summary["schema"] == "s2h.portable-results.v2":
        arms = (
            arms[0],
            ("deferred", "Three workers in sequence"),
            ("reuse", "One worker, three passes"),
        )
    height = 186 + 210 * len(arms)
    group = "Both" if len(arms) == 2 else "All"
    panels = sorted(summary["sizes"].items(), key=lambda row: -int(row[0]))
    tags = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 {height}" width="1280" height="{height}" role="img">',
        "<title>Portable dual Panda capture and rendering, device memory over elapsed time</title>",
        f"<desc>Each curve is one run. {group} charts in each column share a time axis. All panels share a memory axis.</desc>",
        f'<rect width="1280" height="{height}" rx="10" fill="white"/>',
        '<g font-family="Inter,Segoe UI,Arial,sans-serif" font-variant-numeric="tabular-nums">',
    ]

    def label(x, y, value, size=16, fill="#475467", weight=400, align="start"):
        tags.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'font-weight="{weight}" text-anchor="{align}">{value}</text>'
        )

    label(32, 39, "Device memory over time", 25, "#101828", 650)
    label(
        32,
        67,
        f"{simulator(summary)}  /  Dual Panda  /  Headless  /  20 simulated seconds  /  300 RGB frames",
        16,
    )
    for left, color, title in [
        (823, "#334155", "Capture"),
        (968, "#3264df", "Render and assemble"),
    ]:
        tags.append(f'<rect x="{left}" y="32" width="28" height="4" fill="{color}"/>')
        label(left + 37, 40, title, 17, color, 550)
    scale = 1000 * ceil(
        max(
            p[m]["full_peak_mib"]
            for _, d in panels
            for p in d["pairs"]
            for m, _ in arms
        )
        / 1000
    )
    for col, (width, data) in enumerate(panels):
        x = 94 + 622 * col
        length = max(p[m]["total_s"] for p in data["pairs"] for m, _ in arms)
        step = max(10, 10 * ceil(length / 40))
        duration = step * 4
        label(x, 111, f"{width} × {int(width) * 3 // 4}", 22, "#101828", 650)
        label(x + 502, 110, "Cap. peak   /   Full peak   /   Elapsed", 15, align="end")
        for row, (mode, title) in enumerate(arms):
            med = data["medians"]
            y = 164 + 210 * row
            label(x, y - 17, title, 17, "#202939", 550)
            values = (
                f"{med['capture_peak_mib'][mode]:,.0f}   /   "
                f"{med['full_peak_mib'][mode]:,.0f} MiB   /   {med['total_s'][mode]:.1f} s"
            )
            label(x + 502, y - 17, values, 17, "#101828", 550, "end")
            for k in range(3):
                pos = y + 125 * (1 - k / 2)
                tags.append(f'<path d="M{x} {pos}h502" stroke="#dce1e8"/>')
                label(x - 12, pos + 5, f"{scale * k // 2:,}", 14, align="end")
            for i in range(5):
                pos = x + 502 * i / 4
                tags.append(f'<path d="M{pos} {y}v125" stroke="#eef1f5"/>')
                label(pos, y + 149, f"{i * step} s", 14, align="middle")
            for i, pair in enumerate(data["pairs"], 1):
                tags.extend(
                    trace(
                        archive,
                        f"{width}/pair-{i:02d}/{mode}.csv",
                        pair[mode]["capture_s"],
                        x,
                        y,
                        duration,
                        scale,
                    )
                )
    label(
        32,
        height - 38,
        "Whole-device VRAM (MiB)   ·   Each trace shows one run. Labels show medians of three runs per condition.",
        16,
    )
    label(
        32,
        height - 15,
        "Peaks use all device samples. Lines show the maximum per horizontal pixel. Time scales differ by resolution.",
        15,
    )
    tags.append("</g></svg>")
    return "\n".join(tags) + "\n"


def _canvas(title, caption, height):
    tags = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="{height}" viewBox="0 0 1280 {height}" role="img">',
        f"<title>{title}</title><desc>{caption}</desc>",
        f'<rect width="1280" height="{height}" rx="10" fill="#fff"/>',
        '<g font-family="Inter,Segoe UI,Arial,Microsoft YaHei,sans-serif" font-variant-numeric="tabular-nums">',
    ]

    def label(x, y, value, size=16, weight=400, align="start", color="#475467"):
        tags.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{align}" fill="{color}">{value}</text>'
        )

    def line(spec, color="#e4e8ed", thickness=1):
        tags.append(
            f'<path d="{spec}" stroke="{color}" stroke-width="{thickness}" fill="none"/>'
        )

    return tags, label, line


def comparison(summary, zh=False):
    """Draw three separate metrics from trial values, using one common VRAM scale."""
    if summary["schema"] != "s2h.portable-results.v2":
        raise ValueError("A three-mode study is required")

    def lang(en, cn):
        return cn if zh else en

    sizes = sorted(summary["sizes"].items(), key=lambda pair: -int(pair[0]))
    arms = (
        ("live", "#c5cfdb", lang("Live RGB", "三路在线")),
        ("deferred", "#64748b", lang("Serial workers", "逐路独立启动")),
        ("reuse", "#3064dc", lang("Reused worker", "复用渲染进程")),
    )
    title = lang(
        "Device memory and time to 300 images", "整卡显存与产出 300 张图像的总时间"
    )
    caption = lang(
        "Bars show medians. Dots mark the three trials for each configuration.",
        "条形为中位数，圆点为每种配置的三次实测。",
    )
    tags, label, line = _canvas(title, caption, 484)

    device = summary["environment"]["gpu"]
    model = (
        device["name"]
        .removeprefix("NVIDIA ")
        .removeprefix("GeForce ")
        .removesuffix(" GPU")
    )
    if len(model) > 36:
        model = model[:35] + "…"
    memory_gib = device["total_mib"] / 1024
    label(
        28,
        37,
        f"{simulator(summary)}   /   Dual Panda   /   {escape(model)} {memory_gib:.3g} GiB",
        17 if len(model) < 28 else 15,
        550,
    )
    for x, (_, color, name) in zip((702, 864, 1060), arms):
        tags.append(
            f'<rect x="{x}" y="22" width="16" height="16" rx="2" fill="{color}"/>'
        )
        label(x + 26, 36, name, 17, 500)
    line("M28 58H1252 M430 84V410 M850 84V410 M28 433H1252")

    def scale(key, step):
        high = max(
            p[mode][key] for _, s in sizes for p in s["pairs"] for mode, _, _ in arms
        )
        return step * ceil(high / step)

    memory = scale("full_peak_mib", 1000)
    for col, (key, heading, unit, limit) in enumerate(
        (
            ("capture_peak_mib", lang("Capture peak", "采集阶段峰值"), "MiB", memory),
            ("full_peak_mib", lang("Workflow peak", "全流程峰值"), "MiB", memory),
            (
                "total_s",
                lang("Time to 300 images", "产出 300 张图像"),
                "s",
                scale("total_s", 100),
            ),
        )
    ):
        x = 28 + col * 420
        span = 302
        label(x, 99, heading, 23, 600, color="#101828")
        label(x + 370, 99, unit, 17, 500, "end")
        for group, (width, data) in enumerate(sizes):
            y = 132 + 132 * group
            label(x, y, f"{width} × {int(width) * 3 // 4}", 16, 550)
            for row, (mode, color, _) in enumerate(arms):
                values = [p[mode][key] for p in data["pairs"]]
                middle = median(values)
                if len(values) != 3 or middle != data["medians"][key][mode]:
                    raise ValueError("Mismatched sample count or median")
                pos = y + 12 + row * 31
                tags.append(
                    f'<rect x="{x}" y="{pos}" width="{span * middle / limit:.2f}" height="21" rx="2" fill="{color}"/>'
                )
                points = sorted(round(x + span * value / limit, 2) for value in values)
                line(f"M{points[0]} {pos + 10.5}H{points[-1]}", "#1f2937", 1.4)
                for point in points:
                    tags.append(
                        f'<circle cx="{point}" cy="{pos + 10.5}" r="3" fill="#fff" stroke="#253041" stroke-width="1.3"/>'
                    )
                label(
                    x + 370,
                    pos + 16,
                    f"{middle:,.1f}" if col == 2 else f"{middle:,.0f}",
                    16,
                    550,
                    "end",
                    "#172131",
                )
        line(f"M{x} 377h{span}", "#c8cdd5")
        for index in range(5):
            at = x + span * index / 4
            line(f"M{at} 377v5", "#c8cdd5")
            label(
                at,
                402,
                f"{index * limit // 4:,}",
                14,
                400,
                "middle" if index else "start",
                "#64748b",
            )
    label(
        28,
        463,
        lang(
            "Headless  ·  3 views  ·  20 sim seconds",
            "无窗口  ·  3 路相机  ·  20 仿真秒",
        ),
    )
    label(1252, 463, caption, align="end")
    return "\n".join(tags + ["</g></svg>", ""])


def timing_figure(summary, zh=False):
    """Average additive costs and median control interval quantiles on a log axis."""
    if summary["schema"] != "s2h.portable-results.v2":
        raise ValueError("A three-mode study is required")

    def lang(en, cn):
        return cn if zh else en

    modes = (
        ("live", lang("Live RGB", "三路在线")),
        ("deferred", lang("Serial workers", "逐路独立启动")),
        ("reuse", lang("Reused worker", "复用渲染进程")),
    )
    phases = (
        ("capture", "#334155", lang("Capture", "采集")),
        ("passes", "#3264df", lang("Offline passes", "离线逐路补图")),
        ("other", "#bfcbdc", lang("Other post-processing", "启动、预热与合并等")),
    )
    colors = ("#93add2", "#2459c9", "#1f2937")
    deadline = 1000 / 60 + 1
    sizes = sorted(summary["sizes"].items(), key=lambda row: -int(row[0]))
    keys = ("p50_interval_ms", "p95_interval_ms", "p99_interval_ms")
    cap = max(
        row["mean_seconds_per_run"][m]["total"] for _, row in sizes for m, _ in modes
    )
    limit = 100 * ceil(cap / 100)
    points = [
        row["medians"][k][m] for _, row in sizes for m, _ in modes for k in keys
    ] + [deadline]
    low, high = floor(log10(min(points))), ceil(log10(max(points)))

    def x_ms(ms):
        return 720 + 406 * (log10(ms) - low) / (high - low)

    def point(x, y, c):
        tags.append(
            f'<circle cx="{x:.2f}" cy="{y}" r="5" fill="{c}" stroke="#fff" stroke-width="1"/>'
        )

    height = 209 + 166 * len(sizes)
    title = lang("Time per run and control intervals", "每次运行成本与控制间隔")
    caption = lang(
        "Mean seconds per completed run. Control percentiles and late fractions are medians of three runs.",
        "耗时取每次完整运行的平均值。控制间隔分位数和超期率取三次运行的中位数。",
    )
    tags, label, line = _canvas(title, caption, height)
    label(28, 40, lang("Time per run", "每次运行耗时"), 23, 600, color="#101828")
    label(637, 40, lang("seconds", "秒"), 16, 500, "end")
    label(698, 40, lang("Control intervals", "控制间隔"), 23, 600, color="#101828")
    label(1252, 40, lang("ms · log scale", "毫秒 · 对数坐标"), 16, 500, "end")
    for x, (_, color, name) in zip((28, 177, 381), phases):
        tags.append(
            f'<rect x="{x}" y="64" width="16" height="16" rx="2" fill="{color}"/>'
        )
        label(x + 26, 78, name)
    for x, color, pct in zip((720, 797, 874), colors, (50, 95, 99)):
        point(x, 72, color)
        label(x + 13, 78, f"P{pct}")
    alert = "#aa4c1a"
    rule = lang("Deadline 17.67 ms", "超期阈值 17.67 ms")
    label(1252, 78, rule, 16, 500, "end", alert)
    bottom = height - 100
    line(f"M28 101H1252 M667 22V{bottom + 35} M28 {height - 56}H1252")
    for i in range(5):
        x = 168 + 99 * i
        label(x, bottom + 30, str(i * limit // 4), 15, 400, "middle")
    for k in range(low, high + 1):
        label(x_ms(10**k), bottom + 30, f"{10**k:,g}", 15, 400, "middle")
    for i, (width, row) in enumerate(sizes):
        y = 130 + 166 * i
        label(28, y, f"{width} × {int(width) * 3 // 4}", 17, 600)
        label(637, y, lang("Total", "总耗时"), align="end")
        label(1252, y, lang("Late", "超期率"), align="end")
        for x in [168 + 99 * n for n in range(5)] + [
            x_ms(10**n) for n in range(low, high + 1)
        ]:
            line(f"M{x:.2f} {y + 12}v112")
        tags.append(
            f'<path d="M{x_ms(deadline):.2f} {y + 12}v112" stroke="{alert}" stroke-width="1.6" stroke-dasharray="4 4"/>'
        )
        for j, (mode, name) in enumerate(modes):
            center = y + 30 + j * 38
            label(28, center + 6, name, 16, 500, color="#1f2937")
            cost = row["mean_seconds_per_run"][mode]
            values = [cost[key] for key, _, _ in phases]
            if min(values) < 0 or not isclose(sum(values), cost["total"]):
                raise ValueError("Phase costs must add up to the mean total")
            start = 168.0
            for seconds, (_, color, _) in zip(values, phases):
                dx = seconds * 396 / limit
                tags.append(
                    f'<rect x="{start:.2f}" y="{center - 10}" width="{dx:.2f}" height="20" fill="{color}"/>'
                )
                start += dx
            label(637, center + 6, f"{cost['total']:.1f}", 17, 550, "end", "#1f2937")
            stats = row["medians"]
            a, b, c = (x_ms(stats[key][mode]) for key in keys)
            late = stats["deadline_miss_fraction"][mode]
            if not (a <= b <= c and 0 <= late <= 1):
                raise ValueError("Invalid control interval quantiles or late fraction")
            line(f"M{a:.2f} {center}H{c:.2f}", "#697588", 1.5)
            for x, color in zip((a, b, c), colors):
                point(x, center, color)
            label(1252, center + 6, f"{late:.1%}", 17, 550, "end", "#1f2937")
    label(28, height - 22, caption)
    return "\n".join(tags + ["</g></svg>", ""])
