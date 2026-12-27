"""Small, static SVGs and a self-contained experiment page. Requires no plotting stack."""

from __future__ import annotations

import base64
from html import escape
import math

import h5py
import numpy as np

from .render import version_path

COLORS = ("#136f66", "#dc643a", "#455bb1", "#aa4086", "#976b0e", "#147ea4")
BLUE = "#173856"
GRAY = "#567081"
FONT = "system-ui,Segoe UI,Microsoft YaHei,sans-serif"


def fmt(x, n=1):
    return "—" if x is None else f"{x:,.{n}f}"


def label(x, y, s, *, size=14, color=GRAY, anchor="start", bold=False):
    return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>'


def rect(x, y, w, h, fill):
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(0, w):.2f}" height="{h:.2f}" fill="{fill}"/>'


def line(series, color, width=1.6, alpha=1):
    points = " ".join(f"{x:.2f},{y:.2f}" for x, y in series)
    return f'<polyline points="{points}" fill="none" stroke="{color}" stroke-opacity="{alpha}" stroke-width="{width}" stroke-linejoin="round"/>'


def svg(title, description, h, parts):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 1040 {h}" font-family="{FONT}"><title>{escape(title)}</title><desc>{escape(description)}</desc>'
        + rect(0, 0, 1040, h, "#fff")
        + label(28, 40, title, color=BLUE, size=22, bold=True)
        + label(28, 68, description)
        + "".join(parts)
        + "</svg>"
    )


def memory(curves):
    keys = [
        g
        for g in ("A", "B", "C", "D", "E", "F", "C-E")
        if any(k == g for _, k in curves)
    ]
    high = max((v for series in curves.values() for t, v in series), default=0)
    ylimit = max(500, math.ceil(high / 500) * 500)
    runs = sorted({i for i, g in curves})
    parts = []
    for j, i in enumerate(runs[:6]):
        parts.extend(
            [
                rect(745 + j * 46, 30, 13, 4, COLORS[(i - 1) % 6]),
                label(762 + j * 46, 36, i),
            ]
        )
    for j, g in enumerate(keys):
        y = 98 + j * 105
        series = [(i, s) for (i, k), s in curves.items() if k == g]
        xmax = max(s[-1][0] for _, s in series)
        parts.extend(
            [
                rect(115, y, 829, 76, "#f3f7f9"),
                label(27, y + 34, g.replace("-", "→"), bold=True, size=18, color=BLUE),
                label(27, y + 56, f"{max(v for _, s in series for t, v in s):.0f} MiB"),
                label(956, y + 75, f"{xmax:.0f} s"),
                label(956, y + 14, ylimit),
                label(115, y + 93, "0 s", size=12),
            ]
        )
        for n in range(1, 5):
            parts.append(
                label(
                    115 + 829 * n / 5,
                    y + 93,
                    f"{xmax * n / 5:.0f}",
                    size=12,
                    anchor="middle",
                )
            )
        for i, s in series:
            parts.append(
                line(
                    ((115 + t * 829 / xmax, y + 76 - v * 76 / ylimit) for t, v in s),
                    COLORS[(i - 1) % 6],
                    1.35,
                    0.78,
                )
            )
    return svg(
        "01   GPU · 启动至退出",
        "整卡显存使用同一纵轴，单位 MiB。横轴为每次运行的墙钟秒，折线按时间分箱取峰，编号为重复次序。",
        105 + 105 * len(keys),
        parts,
    )


def timing(periods, threshold):
    parts = []
    hi = max(1000, max((max(p) for p in periods.values()), default=1))
    lo = min(0.1, min((min(p) for p in periods.values()), default=0.1))

    def x(v):
        return 95 + 892 * (math.log10(v / lo) / math.log10(hi / lo))

    def y(q):
        return 414 - q * 3.0

    for q in (0, 25, 50, 75, 95, 100):
        parts.extend(
            [
                line([(95, y(q)), (987, y(q))], "#d5e2e7", 1),
                label(84, y(q) + 4, f"{q}%", anchor="end", size=12),
            ]
        )
    for v in (0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000):
        if lo <= v <= hi:
            parts.append(label(x(v), 437, v, anchor="middle", size=13))
    parts.extend(
        [
            rect(x(threshold) - 1, 106, 2, 308, "#8f3a2b"),
            label(
                x(threshold) + 8,
                102,
                f"Δt > {threshold:.2f} ms",
                color="#8f3a2b",
                bold=True,
            ),
        ]
    )
    for j, k in enumerate("ABCD"):
        parts.extend(
            [
                rect(97 + 65 * j, 92, 22, 4, COLORS[j]),
                label(124 + 65 * j, 100, k, color=COLORS[j], bold=True),
            ]
        )
        for (i, g), p in periods.items():
            if g != k:
                continue
            q = np.linspace(0, 100, 501)
            parts.append(
                line(
                    ((x(max(lo, v)), y(a)) for v, a in zip(np.percentile(p, q), q)),
                    COLORS[j],
                    1.65,
                    0.8,
                )
            )
    return svg(
        "02   控制周期 · 经验累计分布",
        "横轴为相邻控制起点墙钟间隔（ms，对数轴），纵轴为不超过该间隔的占比。每次运行单独绘线。无真人输入。",
        465,
        parts,
    )


def cost(rows):
    selected = sorted(
        [r for r in rows if r["group"] in ("A", "C-E") and r["qualified"]],
        key=lambda r: (r["pair"], r["group"]),
    )
    colors = (
        "#9ac9cd",
        "#177f77",
        "#204e63",
        "#d99d3b",
        "#f2b697",
        "#d66037",
        "#934321",
        "#6572b7",
        "#99a7b5",
    )
    names = (
        "在线准备",
        "采集循环",
        "排空退出",
        "交接",
        "离线准备",
        "逐路渲染",
        "排空退出",
        "合并",
        "其他检查",
    )
    parts = []
    for j, (name, color) in enumerate(zip(names, colors)):
        parts.extend(
            [
                rect(29 + j * 111, 96, 13, 13, color),
                label(47 + j * 111, 108, name, size=13),
            ]
        )
    longest = max((r["wall_s"] for r in selected), default=1)
    for j, r in enumerate(selected):
        y = 136 + j * 48 + (j // 2) * 13
        x = 115
        parts.append(
            label(
                26,
                y + 20,
                f"#{r['pair']}   " + r["group"].replace("-", "→"),
                size=15,
                bold=True,
                color=BLUE,
            )
        )
        for k, color in zip(
            (
                "capture_setup",
                "capture",
                "capture_exit",
                "handoff",
                "render_setup",
                "render",
                "render_exit",
                "merge",
                "other",
            ),
            colors,
        ):
            w = 821 * r["parts_s"][k] / longest
            parts.append(rect(x, y, w, 30, color))
            if w > 58:
                parts.append(
                    label(
                        x + w / 2,
                        y + 20,
                        fmt(r["parts_s"][k]),
                        anchor="middle",
                        color="white" if color in (colors[1], colors[5]) else BLUE,
                        bold=True,
                    )
                )
            x += w
        parts.append(
            label(x + 8, y + 20, fmt(r["wall_s"]) + " s", bold=True, color=BLUE)
        )
    if not selected:
        parts.append(label(29, 161, "暂无合格的完整配对"))
    return svg(
        "03   每次合格示范的完整耗时",
        "A 同步三路，C→E 先录状态再逐路补图。每行一条脚本示范，单位秒。准备含进程启动、场景加载及预热。",
        181 + 55 * len(selected),
        parts,
    )


def table(headers, rows):
    def row(values, tag):
        return (
            "<tr>"
            + "".join(f"<{tag}>{escape(str(s))}</{tag}>" for s in values)
            + "</tr>"
        )

    return (
        '<div class="scroll"><table><thead>'
        + row(headers, "th")
        + "</thead><tbody>"
        + "".join(row(r, "td") for r in rows)
        + "</tbody></table></div>"
    )


def worst_pair(root, evidence, baseline):
    candidates = [
        (m["worst_mae"], q["pair"], k, m["worst_sample"])
        for q in evidence
        for k, m in q["pixels"][baseline + "-E"].items()
        if q["matched"]
    ]
    if not candidates:
        return ""
    mae, i, k, j = max(candidates)
    pics = []
    for name in (baseline, "E"):
        path = version_path(root / f"pair-{i:02d}" / name / "rgb") / "images.hdf5"
        with h5py.File(path, "r") as f:
            data = f["streams/" + k]
            jpg = base64.b64encode(data["jpeg"][j].tobytes()).decode("ascii")
            sample = int(data["sample_id"][j])
        pics.append(
            f'<figure><img alt="{name}" src="data:image/jpeg;base64,{jpg}"><figcaption>{name} · {escape(k)} · sample_id {sample}</figcaption></figure>'
        )
    return f'<h3>{baseline} 与 E 差异最大的同帧图像</h3><p>#{i} · RGB MAE {mae:.4f} / 255 · <span>原始 JPEG</span></p><div class="pics">{"".join(pics)}</div>'


def report(root, data, curves, periods):
    from .pages import page_template

    p = data["protocol"]
    m = p["machine"]
    w, h = map(int, p["cameras"][0]["resolution"])
    rows = data["attempts"]
    agg = data["aggregates"]
    charts = {
        "memory": memory(curves),
        "control": timing(periods, p["deadline_ms"] + p["tolerance_ms"]),
        "cost": cost(rows),
    }
    for key, chart in charts.items():
        (root / (key + ".svg")).write_text(chart, encoding="utf-8")

    def span(s, n=1):
        return (
            "—"
            if not s
            else f"{fmt(s['median'], n)} [{fmt(s['min'], n)}, {fmt(s['max'], n)}]"
        )

    def show(key):
        return '<div class="scroll">' + charts[key] + "</div>"

    machine = escape(
        " · ".join(str(m[x]) for x in ("card", "driver", "os", "graphics", "isaac"))
    )
    title = (
        "三路同步采集与逐路补图"
        if data["comparable"]
        else "试运行或有效配对不足，暂不估计收益"
    )
    panda = p.get("scene") == "panda_handover_1"
    label = "DUAL PANDA" if panda else "DESK"
    body = f"""<header><small>ISAAC SIM / {label} · 3 × {w} × {h} RGB</small>
    <h1>{title}</h1><p>{machine}</p>
    <p>{p["sim_seconds"]:g} <span>仿真秒</span> · {float(p["physics_hz"]):g} <span>Hz 物理</span> · {float(p["control_hz"]):g} <span>Hz 控制</span> · {float(p["sample_hz"]):g} <span>Hz 采样</span> · <span>固定脚本</span></p>"""
    ratios = data["paired_reduction_percent"]
    if ratios:
        body += """<div class="baseline"><span>逐路补图 C→E 的对照组</span>
            <div role="group" aria-label="在线同步预览频率">
            <button data-base="a" aria-pressed="true">A · 60 Hz</button>
            <button data-base="b" aria-pressed="false">B · 15 Hz</button></div></div>"""
        body += f'<div class="metrics" aria-live="polite"><div>有效连续配对<b>{int(agg["C-E"]["eligible"])}</b></div>'
        for label, field in [
            ("整卡峰值降幅", "device_peak_mib"),
            ("完整耗时降幅", "wall_s"),
        ]:
            a, b = (fmt(ratios[g + "→C-E"][field]["median"], 2) + "%" for g in "AB")
            body += f'<div>{label}<b data-a="{a}" data-b="{b}">{a}</b></div>'
        body += "</div><p class='note'>先逐对计算降幅，再取中位数。负数表示增加。B 和 C 的预览请求频率相同。</p>"
    body += "</header>"
    if data["issues"]:
        body += (
            '<div class="warn">'
            + "<br>".join(escape(s) for s in data["issues"])
            + "</div>"
        )
    body += "<section><h2>从空进程到可读取的数据</h2><p>数值为中位数 [最小值, 最大值]。C、D 只产状态。E、F 都读取同次 C 的状态。C→E 按连续外部计时，含交接和合并。</p>"
    body += table(
        [
            "组别",
            "合格 / 尝试",
            "整卡峰值 MiB",
            "墙钟 s",
            "每条合格成本 s",
            "张 / s",
            "磁盘 MiB",
        ],
        [
            (
                k.replace("-", "→"),
                f"{v['eligible']} / {v['attempts']}",
                span(v["metrics"]["device_peak_mib"]),
                span(v["metrics"]["wall_s"]),
                fmt(v["seconds_per_eligible"]),
                span(v["metrics"]["images_per_wall_s"], 2),
                fmt(
                    v["metrics"]["disk_bytes"]["median"] / 2**20
                    if v["metrics"]["disk_bytes"]
                    else None
                ),
            )
            for k, v in agg.items()
        ],
    )
    body += "<small>合格成本含同组失败尝试耗时。C、D 按状态轨迹计，E、F 按补图作业计。磁盘为完成时目录快照，含中间分片和日志。三路一组的频率见 CSV。</small>"
    if any(r["status"] == "incomplete" for r in rows):
        body += "<p>中断也计入尝试次数。缺少结束时间的组不报告每条合格成本，配对统计只使用完整通过的记录。</p>"
    body += "<h3>相同配对内的变化</h3>"
    desc = (
        "减少预览调用，保留三路",
        "相同预览计划，移除训练渲染",
        "同时取消窗口与预览",
        "同源三路并存改为逐路进程",
        "完整生产，含预览降频与延迟补图",
        "完整生产，保持相同预览频率",
    )
    if ratios:
        body += table(
            ["比较", "条件", "峰值降幅 %", "墙钟降幅 %"],
            [
                (
                    k.replace("C-E", "(C→E)"),
                    d,
                    span(v["device_peak_mib"]),
                    span(v["wall_s"]),
                )
                for (k, v), d in zip(ratios.items(), desc)
            ],
        )
    body += (
        "<p>A 每仿真秒请求 60 次预览，B、C 请求 15 次。B 路径也会因图像读回触发额外渲染。D 不开窗口。E 每相机一个进程，F 在同一进程保留三路。</p>"
        + show("memory")
    )
    body += "<small>按 GPU UUID 观测整卡，包含桌面和驱动。采样峰值是下界。背景值取各次首个样本。进程占用及真人操作延迟未测。</small></section>"
    body += (
        "<section>"
        + show("control")
        + table(
            [
                "运行",
                "RTF",
                "物理步 / s",
                "P50 ms",
                "P95 ms",
                "P99 ms",
                "超期 %",
                "预览调用 / s",
                "视口事件",
                "训练事件",
                "队列阻塞 ms",
            ],
            [
                (
                    f"{r['group']} · {r['pair']}",
                    fmt(r["capture_rtf"], 3),
                    fmt(r["steps_per_s"]),
                    fmt(r["p50_ms"], 2),
                    fmt(r["p95_ms"], 2),
                    fmt(r["p99_ms"], 2),
                    fmt(100 * r["deadline_miss_fraction"]),
                    fmt(r["preview_calls_per_wall_s"]),
                    r["viewport_events"],
                    r["training_events"],
                    fmt(1000 * r["writer_blocked_s"], 2),
                )
                for r in rows
                if r.get("writer_blocked_s") is not None
            ],
        )
    )
    body += (
        "<p>RTF 与每秒调用数只计采集循环。超期为控制起点间隔超过 1/60 秒加 1 ms。事件按 NEW_FRAME 通知计数，含预热等额外渲染，不能当作屏幕显示帧数。</p></section><section>"
        + show("cost")
    )
    body += table(
        [
            "运行",
            "合格",
            "总计 s",
            "峰值 MiB",
            "首样 MiB",
            "系统 RAM 峰值 MiB",
            "中位间隔 ms",
            "最大间隔 ms",
            "估计漏采",
            "有效图像",
            "合并 s",
        ],
        [
            (
                f"{r['group']} · {r['pair']}",
                "通过"
                if r["qualified"]
                else {"incomplete": "已中断", "unpaired": "未配对"}.get(
                    r["status"], r["status"]
                ),
                *[
                    fmt(r.get(k), 2)
                    for k in (
                        "wall_s",
                        "device_peak_mib",
                        "background_mib",
                        "system_ram_peak_mib",
                        "median_gap_ms",
                        "max_gap_ms",
                    )
                ],
                r.get("estimated_missed", "—"),
                r.get("decoded", "—"),
                fmt(r.get("merge_s"), 2),
            )
            for r in rows
        ],
    )
    body += (
        "<details><summary>展开每个进程和阶段的观测峰值</summary>"
        + table(
            ["组 / 次 / 进程", "阶段", "起点 s", "墙钟 s", "峰值 MiB", "采样数"],
            [
                (
                    f"{r['group']} / {r['pair']} / {i}",
                    ph["stage"],
                    fmt(ph["offset_s"], 3),
                    fmt(ph["wall_s"], 3),
                    fmt(ph["peak_mib"]),
                    ph["n"],
                )
                for r in rows
                for i, w in enumerate(r.get("workers", []), 1)
                for ph in w["phases"]
            ],
        )
        + "</details></section>"
    )
    body += "<section><h2>命令、状态与图像对齐</h2>"
    body += table(
        [
            "比较 / 次",
            "物理步数差",
            "命令",
            "接触事件",
            *(["手臂最大差 rad", "夹爪最大差 m"] if panda else ["关节最大差 m"]),
            "物体最大差 m",
            "旋转最大差 °",
            "末态漂移 m",
        ],
        [
            (
                f"{k} · {q['pair']}",
                v["physical_steps_delta"],
                "一致" if v["commands_exact"] else "不同",
                "一致" if v["events_exact"] else "不同",
                *[
                    f"{v[a]:.4g}"
                    for a in (
                        *(
                            [
                                "joints_max_rad",
                                "joints_max_m",
                                "objects_max_m",
                                "objects_max_deg",
                            ]
                            if panda
                            else ["joints_max_m", "cube_max_m", "cube_max_deg"]
                        ),
                        "final_position_drift_m",
                    )
                ],
            )
            for q in data["evidence"]
            for k, v in q["motion"].items()
        ],
    )
    if data["evidence"]:
        body += """<div class="baseline"><span>同步采集与离线补图的像素对照</span>
            <div role="group" aria-label="在线同步预览频率">
            <button data-base="a" aria-pressed="true">A · 60 Hz</button>
            <button data-base="b" aria-pressed="false">B · 15 Hz</button></div></div>"""
    for baseline in "AB":
        body += f'<div data-comparison="{baseline.lower()}">'
        body += table(
            [
                baseline + " / E",
                "相机",
                "张数",
                "RGB MAE",
                "P95",
                "最差 MAE",
                "最大通道差",
                "当前帧最近 / 可分辨",
            ],
            [
                (
                    q["pair"],
                    k,
                    v["n"],
                    fmt(v["mae"], 4),
                    fmt(v["p95_mae"], 4),
                    fmt(v["worst_mae"], 4),
                    v["peak_channel"],
                    f"{v['zero_lag_nearest']} / {v['distinguishable']}",
                )
                for q in data["evidence"]
                for k, v in q["pixels"][baseline + "-E"].items()
            ],
        )
        body += worst_pair(root, data["evidence"], baseline) + "</div>"
    body += "<small>同一像素的 RGB 通道按 0–255 比较。若 E 前后两张相对当前帧的 MAE 都大于 0.5，才计入邻帧判别。该统计仅描述画面差异，几何时移由专用标定轨迹验证。</small>"
    body += "</section><section><h2>适用范围</h2><p>同机、共享已有 Kit 和驱动缓存，独立进程与新结果目录。命令按控制编号执行。预览计划按仿真时间固定，未测操作员到屏幕延迟。不可据此推断另一场景或显卡会发生或避免 OOM。</p>"
    body += f"<p>3 × {w} × {h} · PathTracing · 8 spp · 2 subframes · JPEG 90 · <span>单帧降噪</span></p><p><span>配置与逐次数据</span> · summary.json · attempts.csv</p></section>"
    template = page_template("results")
    (root / "report.html").write_text(
        template.replace("__BODY__", body), encoding="utf-8"
    )
