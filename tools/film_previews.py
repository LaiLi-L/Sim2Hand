"""Make the two instrument previews from the same samples as the offline viewers."""

import json
from math import dist
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs/media/tasks"
BLUE, PINK = "#65ddcb", "#e5a7fa"


def recording(root, kind, name):
    text = (root / (kind + ".html")).read_text(encoding="utf8")
    data = json.loads(text.split('id="data">', 1)[1].split("</script>", 1)[0])
    return data[kind][name]["segments"]


def svg(elements):
    return "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 400" fill="none" font-family="Arial,sans-serif" font-size="24">',
            '<rect width="640" height="400" fill="#141c27"/>',
            *elements,
            "</svg>",
            "",
        ]
    )


def reaches(root):
    a, b = [p["rows"] for p in recording(root, "paths", "Reacher-v5")[:2]]
    gaps = [dist(u[4:7], v[4:7]) for u, v in zip(a, b, strict=True)]
    peak = gaps.index(max(gaps))
    if peak != 18 or any(
        abs(u[3] - a[0][3] - v[3] + b[0][3]) > 1e-7 for u, v in zip(a, b)
    ):
        raise ValueError("Update the Reacher comparison bookmark")

    # Orthographic projection, shared by both episodes.
    def point(row):
        x, y = row[4] - 0.065, row[5] + 0.032
        return f"{320 + 1340 * (0.8 * x + 0.6 * y):.2f},{200 + 950 * (0.6 * x - 0.8 * y):.2f}"

    grid = "".join(f"M{n} 0v400" for n in range(20, 640, 50))
    grid += "".join(f"M0 {n}h640" for n in range(0, 400, 50))
    result = [
        f'<path d="{grid}" stroke="#293746"/>',
        f'<path d="M{point(a[peak])}L{point(b[peak])}" stroke="#ebedf5" stroke-width="2.5" stroke-dasharray="4 6"/>',
    ]
    for seq, color, dash in ((a, BLUE, "none"), (b, PINK, "11 7")):
        path = "M" + "L".join(point(r) for r in seq)
        result.append(
            f'<path d="{path}" stroke="{color}" stroke-width="5" stroke-linecap="round" stroke-dasharray="{dash}"/>'
        )
        result.append(
            f'<g transform="translate({point(seq[-1])})"><rect x="-7" y="-7" width="14" height="14" fill="#141c27" stroke="{color}" stroke-width="3"/></g>'
        )
        result.append(
            f'<g transform="translate({point(seq[peak])})"><circle r="21" fill="{color}" opacity=".18"/><circle r="9" fill="{color}" stroke="#fbfcff" stroke-width="2"/></g>'
        )
    result += [
        '<rect x="237" y="176" width="166" height="48" rx="10" fill="#242f40" stroke="#455267"/>',
        f'<text x="320" y="208" text-anchor="middle" fill="white">{max(gaps) * 1000:.2f} mm</text>',
    ]
    return svg(result)


def handover(root):
    seg = recording(root, "contacts", "tower")[0]
    k = dict(seg["frames"])[80]
    bins = seg["bins"]
    instant = bins[k][0]
    scale = 51

    def x(i):
        return 60 + scale * bins[i][0]

    grid = "".join(f"M{60 + scale * t} 64V327" for t in range(1, 11))
    lines = [f'<path d="{grid}" stroke="#303b4c" stroke-width="2"/>']
    for t in range(2, 11, 2):
        lines.append(
            f'<text x="{60 + scale * t}" y="364" text-anchor="middle" fill="#afbdcf">{t} s</text>'
        )
    for n, key in enumerate(("L1", "L2", "R1", "R2")):
        lane = next(item for item in seg["lanes"] if item["pair"] == ["Amber", key])
        data = lane["values"]
        if not data[k]:
            raise ValueError("Choose a frame with both grippers in contact")
        y = 105 + 60 * n
        lines.append(f'<text x="37" y="{y + 8}" fill="#dae3ea">{key}</text>')
        lines.append(
            f'<path d="M93 {y}H600" stroke="#243042" stroke-width="26" stroke-linecap="round"/>'
        )
        start = next(i for i, v in enumerate(data) if v)
        stop = next(i for i in range(start + 1, len(data)) if not data[i])
        if any(data[stop:]):
            raise ValueError("Update the preview to show multiple contact windows")
        color = BLUE if n < 2 else PINK
        lines.append(
            f'<rect x="{x(start):.2f}" y="{y - 13}" width="{x(stop) - x(start):.2f}" height="26" rx="5" fill="{color}"/>'
        )
    lines += [
        f'<path d="M{x(k):.2f} 62V323" stroke="white" stroke-width="3"/>',
        f'<text x="{x(k):.2f}" y="46" text-anchor="middle" fill="white">{instant:.3f} s</text>',
    ]
    return svg(lines)


def previews(root=ROOT):
    return {"reach-gap.svg": reaches(root), "handover-contacts.svg": handover(root)}


if __name__ == "__main__":
    for name, body in previews().items():
        (ROOT / name).write_bytes(body.encode("utf8"))
