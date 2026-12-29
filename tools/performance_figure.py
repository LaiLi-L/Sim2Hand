"""Draw the two Isaac figures from individual paired observations."""

from pathlib import Path
from statistics import median
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs/media"


def paired(headless=False):
    """Each resolution is a separate study. Keep observations paired by run."""
    results = ROOT / "docs/results"
    if headless:
        pairs = json.loads((results / "reuse/summary.json").read_bytes())["sizes"][
            "1280"
        ]["pairs"]
        high = [
            [
                (r[m]["full_peak_mib"], r[m]["total_s"], r[m]["p95_interval_ms"])
                for m in ("live", "reuse")
            ]
            for r in pairs
        ]
    else:
        with (results / "panda/hires/attempts.csv").open(
            encoding="utf8", newline=""
        ) as f:
            records = [
                r
                for r in csv.DictReader(f)
                if r["qualified"] == "True" and r["group"] in ("B", "C", "C-E")
            ]
        by_run = {(r["group"], int(r["pair"])): r for r in records}
        if len(records) != 9 or len(by_run) != 9:
            raise ValueError("Expected three matched preview pairs")

        def metrics(mode, i):
            # C-E spans capture and rendering. Only C runs the control loop.
            result = by_run[mode, i]
            capture = by_run["C" if mode == "C-E" else mode, i]
            if int(result["decoded"]) != 900 or int(capture["samples"]) != 300:
                raise ValueError("Expected 300 samples and three camera views")
            return (
                float(result["device_peak_mib"]),
                float(result["wall_s"]),
                float(capture["p95_ms"]),
            )

        high = [[metrics(m, i) for m in ("B", "C-E")] for i in range(1, 4)]
    yield "1280 × 960", high
    source = results / ("headless" if headless else "compact") / "trials.json"
    rows = json.loads(source.read_bytes())["trials"]
    if not all(r.get("headless", False) == headless for r in rows):
        raise ValueError("Inconsistent collection protocol")
    indexed = {
        (r["seed"], r["mode"]): (r["peak_mib"], r["total_s"], r["p95_ms"]) for r in rows
    }
    if len(indexed) != len(rows) or len(rows) != 8:
        raise ValueError("Expected four compact pairs")
    yield "320 × 240", [[indexed[i, m] for m in ("live", "reuse")] for i in range(1, 5)]


def chart(zh=False, *, headless=False):
    def en(a, b):
        return b if zh else a

    tags = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="448" viewBox="0 0 1280 448" role="img">',
        "<title>"
        + en(
            "Peak device memory and elapsed time for two camera resolutions",
            "两种相机分辨率下的整卡峰值显存和总耗时",
        )
        + "</title>",
        '<rect width="1280" height="448" rx="10" fill="#fff"/>',
        '<g font-family="Inter, Segoe UI, Arial, Microsoft YaHei, sans-serif">',
    ]

    def label(x, y, t, size=16, color="#26303d", weight=400, anchor="start"):
        tags.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{t}</text>'
        )

    def line(a, b, c, d, color="#e4e8ed", thick=1):
        tags.append(
            f'<path d="M{a} {b} L{c} {d}" stroke="{color}" stroke-width="{thick}"/>'
        )

    blue = "#3365dd"
    label(
        28,
        37,
        "Isaac Sim 5.1   /   Dual Panda   /   RTX 4060 Laptop 8 GB",
        18,
        "#414855",
        550,
    )
    for x, col, s in [
        (797, "#c0c9d5", en("Live cameras", "三路在线")),
        (1003, blue, en("Deferred views", "逐路补图")),
    ]:
        tags.append(
            f'<rect x="{x}" y="22" width="16" height="16" rx="2" fill="{col}"/>'
        )
        label(x + 26, 36, s, 17)
    line(28, 58, 1252, 58)
    line(640, 82, 640, 371)
    studies = list(paired(headless))
    count = 300 if headless else 900
    for j, (heading, limit, unit) in enumerate(
        [
            (en("Peak device memory", "整卡峰值显存"), 4400, "MiB"),
            (
                en(f"Time to {count} images", f"产出 {count} 张图的总耗时"),
                420 if headless else 1400,
                "s",
            ),
        ]
    ):
        x = 28 + 640 * j
        label(x, 101, heading, 24, "#10161d", 600)
        label(x + 574, 101, unit, 18, "#707b8a", 400, "end")
        span = 490
        for k, (size, rows) in enumerate(studies):
            y = 141 + 121 * k

            base = [a[j] for a, _ in rows]
            test = [b[j] for _, b in rows]
            delta = median(100 * (b / a - 1) for a, b in zip(base, test))
            protocol = (
                en("Serial", "分进程")
                if not headless and k == 0
                else en("In session", "同进程")
                if headless and k == 1
                else en("One worker", "单工作进程")
            )
            label(
                x,
                y,
                f"{size}    ·    {protocol}    ·    n = {len(rows)}",
                17,
                "#475467",
                500,
            )
            label(
                x + 574,
                y,
                ("−" if delta < 0 else "+") + f"{abs(delta):.2f}%",
                21,
                blue if delta < 0 else "#ad500f",
                600,
                "end",
            )
            for a, vals in enumerate([base, test]):
                v = median(vals)
                sy = y + 13 + a * 31

                def px(t):
                    return round(x + span * t / limit, 3)

                tags.append(
                    f'<rect x="{x}" y="{sy}" width="{px(v) - x:.3f}" height="23" rx="2" fill="{["#c0c9d5", blue][a]}"/>'
                )
                lo, hi = px(min(vals)), px(max(vals))
                line(lo, sy + 11.5, hi, sy + 11.5, "#253041", 1.5)
                for dx in (lo, hi):
                    line(dx, sy + 6, dx, sy + 17, "#253041", 1.5)
                for val in vals:
                    tags.append(
                        f'<circle cx="{px(val)}" cy="{sy + 11.5}" r="3.0" fill="white" stroke="#263447" stroke-width="1.3"/>'
                    )
                label(
                    hi + 12,
                    sy + 17,
                    f"{v:,.1f}" if j else f"{v:,.0f}",
                    17,
                    "#172131",
                    550,
                )
        for k in range(5):
            xx = x + span * k / 4
            line(xx, 351, xx, 356, "#c8cdd5")
            label(
                xx,
                376,
                f"{int(limit * k / 4):,}",
                14,
                "#6a7480",
                400,
                "middle" if k else "start",
            )
        line(x, 351, x + span, 351, "#c8cdd5")
    line(28, 397, 1252, 397)
    label(
        28,
        429,
        en(
            "Headless  ·  3 cameras  ·  20 sim seconds",
            "无窗口  ·  3 路相机  ·  20 仿真秒",
        )
        if headless
        else en(
            "15 Hz preview  ·  3 cameras  ·  60 sim seconds",
            "15 Hz 预览  ·  3 路相机  ·  60 仿真秒",
        ),
        16,
        "#586371",
    )
    label(
        1252,
        429,
        en(
            "Bars show medians. Dots show runs. Percentages use paired changes.",
            "条形为中位数，圆点为各次结果。百分比取配对变化的中位数。",
        ),
        16,
        "#586371",
        400,
        "end",
    )
    return "\n".join(tags + ["</g></svg>", ""])


def web_data():
    """Summaries for the dashboard, using the same observations as the charts."""
    payload = {}
    for protocol in ("preview", "headless"):
        payload[protocol] = {}
        for title, pairs in paired(protocol == "headless"):
            row = {"pairs": len(pairs)}
            for idx, metric in enumerate(("memory", "time", "control")):
                live, deferred = zip(*((a[idx], b[idx]) for a, b in pairs))
                change = median(100 * (y / x - 1) for x, y in zip(live, deferred))
                row[metric] = [
                    round(median(live), idx),
                    round(median(deferred), idx),
                    round(change, 2),
                ]
            payload[protocol][title.split()[0]] = row
    return payload


def write_charts(media):
    page = media.parent / "index.html"
    key = '<script id="benchData" type="application/json">'
    prefix, content = page.read_text(encoding="utf8").split(key)
    _, suffix = content.split("</script>", 1)
    data = json.dumps(web_data(), separators=(",", ":"), allow_nan=False)
    page.write_text(
        prefix + key + data + "</script>" + suffix, encoding="utf8", newline="\n"
    )
    for headless in (False, True):
        for zh in (False, True):
            name = (
                "performance"
                + ("-headless" if headless else "")
                + (".zh-CN" if zh else "")
            )
            (media / (name + ".svg")).write_text(
                chart(zh, headless=headless), encoding="utf8", newline="\n"
            )


if __name__ == "__main__":
    write_charts(MEDIA)
