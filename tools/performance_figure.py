"""Read both paired Isaac studies and draw the release figure from per-run CSV data."""

from pathlib import Path
from statistics import median
import csv

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs/media"


def paired():
    for resolution, sub in (("1280 × 960", "hires"), ("320 × 240", "")):
        with (ROOT / "docs/results/panda" / sub / "attempts.csv").open(
            encoding="utf8", newline=""
        ) as f:
            rows = [
                r
                for r in csv.DictReader(f)
                if r["qualified"] == "True" and r["group"] in ("B", "C-E")
            ]
        samples = {(r["group"], int(r["pair"])): r for r in rows}
        if (
            len(rows) != 6
            or len(samples) != 6
            or any(int(r["decoded"]) != 900 for r in rows)
        ):
            raise ValueError("Need three verified pairs of 900 images")
        yield resolution, samples


def chart(zh=False):
    def en(a, b):
        return b if zh else a

    tags = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="448" viewBox="0 0 1280 448" role="img">',
        "<title>"
        + en(
            "Device peak and total time for three paired runs",
            "三轮配对实验的整卡峰值显存和总耗时",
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
        (1003, blue, en("Sim2Hand · serial", "Sim2Hand 逐路补图")),
    ]:
        tags.append(
            f'<rect x="{x}" y="22" width="16" height="16" rx="2" fill="{col}"/>'
        )
        label(x + 26, 36, s, 17)
    line(28, 58, 1252, 58)
    line(640, 82, 640, 371)
    for j, (field, heading, limit, unit) in enumerate(
        [
            ("device_peak_mib", en("Peak device memory", "整卡峰值显存"), 4400, "MiB"),
            ("wall_s", en("Time to 900 images", "产出 900 张图的总耗时"), 1400, "s"),
        ]
    ):
        x = 28 + 640 * j
        label(x, 101, heading, 24, "#10161d", 600)
        label(x + 574, 101, unit, 18, "#707b8a", 400, "end")
        span = 490
        for k, (size, rows) in enumerate(paired()):
            y = 141 + 121 * k

            def values(group):
                return [float(rows[group, i][field]) for i in range(1, 4)]

            base, test = values("B"), values("C-E")
            delta = median(100 * (b / a - 1) for a, b in zip(base, test))
            label(x, y, size, 17, "#475467", 500)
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
            "Bars show medians. Dots show runs. Percentages use paired changes (n = 3).",
            "条形为中位数，圆点为各次结果。百分比取三轮配对变化的中位数。",
        ),
        16,
        "#586371",
        400,
        "end",
    )
    return "\n".join(tags + ["</g></svg>", ""])


if __name__ == "__main__":
    for zh in (False, True):
        (MEDIA / ("performance.zh-CN.svg" if zh else "performance.svg")).write_text(
            chart(zh), encoding="utf8", newline="\n"
        )
