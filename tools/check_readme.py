"""Render the two local READMEs and check local documentation links offline.

Developer tools only: markdown-it-py and Playwright with Chromium. This is a
layout smoke test for common Markdown and HTML, not GitHub's server renderer.
"""

from __future__ import annotations
import csv
from html import escape
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
from statistics import median
from urllib.parse import urlsplit, unquote

from markdown_it import MarkdownIt
from playwright.sync_api import sync_playwright
from release import package_version, sources

ROOT = Path(__file__).resolve().parents[1]
MD = MarkdownIt("commonmark", {"html": True}).enable("table")
STYLE = """
:root{color-scheme:light dark;--page:#fff;--ink:#1f2328;--line:#d1d9e0;--link:#0969da;--shade:#f6f8fa}
@media(prefers-color-scheme:dark){:root{--page:#0d1117;--ink:#f0f6fc;--line:#3d444d;--link:#4493f8;--shade:#151b23}}
*{box-sizing:border-box}
body{margin:0;font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif;color:var(--ink);background:var(--page)}
article{max-width:960px;margin:22px auto;padding:clamp(16px,3.4vw,36px);border:1px solid var(--line);border-radius:8px;overflow-wrap:anywhere}
a{color:var(--link);text-decoration:none}a:hover{text-decoration:underline}
h1,h2{line-height:1.25;font-weight:600;border-bottom:1px solid var(--line);padding-bottom:.3em;margin:24px 0 16px}h1{font-size:2em;margin-top:0}h2{font-size:1.5em}
p,ul,pre,table,details{margin:0 0 16px}
img{max-width:100%;height:auto;vertical-align:middle}
summary{cursor:pointer}details[open] summary{margin-bottom:16px}
code,pre{background:var(--shade);border-radius:6px;font:85%/1.45 ui-monospace,Consolas,monospace}
code{padding:.2em .4em}pre{overflow:auto;padding:16px}pre code{font:inherit;padding:0}
table{border-spacing:0;border-collapse:collapse;display:block;max-width:100%;overflow:auto}
th,td{border:1px solid var(--line);padding:6px 13px;white-space:nowrap}tr:nth-child(even){background:var(--shade)}
@media(max-width:640px){article{border:none;margin:0}}
"""


class References(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if value and key in ("href", "src", "srcset"):
                self.links.append(value)
            if value and key == "id":
                self.ids.add(value)


def markdown(path):
    tokens = MD.parse(path.read_text(encoding="utf-8"))
    existing = set()
    for i, token in enumerate(tokens):
        if token.type != "heading_open":
            continue
        name = tokens[i + 1].content.lower().strip()
        base = re.sub(r"[^\w \-]", "", name).replace(" ", "-")
        slug = base
        count = 1
        while slug in existing:
            slug = f"{base}-{count}"
            count += 1
        existing.add(slug)
        token.attrSet("id", slug)
    return MD.renderer.render(tokens, MD.options, {})


def local_links():
    releases = "https://github.com/LaiLi-L/Sim2Hand/releases"
    version = package_version()
    data = releases + f"/download/v{version}/Sim2Hand-{version}"
    assets = {releases, data + ".zip", data + "-study.zip", data + "-samples.zip"}
    included = set(sources(ROOT, evidence=False))
    files = [
        ROOT / name
        for name in (
            "README.md",
            "README.zh-CN.md",
            "PROJECT_STATUS.md",
            "CONTRIBUTING.md",
        )
    ]
    files += [*(ROOT / "docs").glob("*.md"), *(ROOT / "examples").rglob("*.md")]
    refs = {}
    for file in files:
        refs[file] = References()
        refs[file].feed(markdown(file))
    count = 0
    for path, doc in refs.items():
        advertised = set()
        for link in doc.links:
            url = urlsplit(link)
            if link.startswith(releases):
                assert link in assets, (path, link)
                advertised.add(link)
            if url.scheme in ("https", "http", "mailto"):
                continue
            assert not url.netloc and not url.scheme and "\\" not in url.path, link
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            assert target.is_relative_to(ROOT) and target.exists(), (path, link)
            assert target in included or (
                target.is_dir()
                and any(target in candidate.parents for candidate in included)
            ), (path, "Missing from Git checkout", link)
            if target in refs and url.fragment:
                assert unquote(url.fragment) in refs[target].ids, (path, link)
            count += 1
        if path in (ROOT / "README.md", ROOT / "README.zh-CN.md"):
            assert advertised == {
                releases,
                data + "-study.zip",
                data + "-samples.zip",
            }, (path, advertised)
            assert "docs/index.html" in doc.links
            assert any(link.startswith("docs/toolkit") for link in doc.links)
    print("Checked", count, "local links and anchors across", len(files), "documents")


def compact_numbers(folder):
    data = json.loads((ROOT / "docs/results" / folder / "trials.json").read_bytes())
    trials = data["trials"]
    assert len(trials) == 8
    groups = {}
    rows, changes = [], []
    for name in ("live", "reuse"):
        group = {row["seed"]: row for row in trials if row["mode"] == name}
        assert set(group) == {1, 2, 3, 4}
        groups[name] = group
        peak = median(r["peak_mib"] for r in group.values())
        wall = median(r["total_s"] for r in group.values())
        rows.append(["320×240", "15 Hz", f"{peak:.0f}", f"{wall:.1f} s"])
    for key in ("peak_mib", "total_s"):
        change = median(
            100 * (1 - groups["reuse"][i][key] / b[key])
            for i, b in groups["live"].items()
        )
        changes.append((f"{abs(change):.2f}%", change > 0))
    return rows, changes


def check_numbers(page):
    """Recompute the medians and changes directly from the per-run data."""
    actual = page.locator("table tbody tr").evaluate_all(
        "rows=>rows.map(row=>[...row.cells].map(c=>c.textContent.trim()))"
    )
    expected, changes = [], []
    for size, directory in (("1280×960", "hires"),):
        with (ROOT / "docs/results/panda" / directory / "attempts.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            trials = list(csv.DictReader(stream))
        groups = {}
        for group, preview_hz in (("B", 15), ("C-E", 15)):
            rows = [
                r for r in trials if r["group"] == group and r["qualified"] == "True"
            ]
            assert len(rows) == 3 and all(int(r["decoded"]) == 900 for r in rows)
            groups[group] = {int(r["pair"]): r for r in rows}
            assert groups[group].keys() == {1, 2, 3}
            peak = median(float(r["device_peak_mib"]) for r in rows)
            wall = median(float(r["wall_s"]) for r in rows)
            expected.append([size, f"{preview_hz} Hz", f"{peak:.0f}", f"{wall:.1f} s"])
        for key in ("device_peak_mib", "wall_s"):
            change = median(
                100 * (1 - float(groups["C-E"][i][key]) / float(b[key]))
                for i, b in groups["B"].items()
            )
            changes.append((f"{abs(change):.2f}%", change > 0))
    compact, delta = compact_numbers("compact")
    expected.extend(compact)
    changes.extend(delta)
    assert [row[:2] + row[-2:] for row in actual] == expected, actual
    caption = page.locator("table + p").first.inner_text()
    numbers = re.findall(r"\d+\.\d+%", caption)
    directions = re.findall(r"less|sooner|longer|more|降低|缩短|增加", caption)
    assert len(numbers) == len(directions) == len(changes), caption
    assert [
        (value, word in {"less", "sooner", "降低", "缩短"})
        for value, word in zip(numbers, directions)
    ] == changes, caption


def check_study_tables():
    """Compute both translations of the camera tables from individual runs."""
    study = json.loads((ROOT / "docs/results/reuse/summary.json").read_bytes())
    capture, overall = "capture_peak_mib", "full_peak_mib"
    modes = {
        "live": ("Live", "三路在线"),
        "deferred": ("Serial", "逐路独立启动"),
        "reuse": ("Reuse", "复用进程"),
    }
    changes = {
        "live": ("Reuse vs live", "复用相对在线"),
        "deferred": ("Reuse vs serial", "复用相对逐路启动"),
    }

    def signed(value):
        return f"{value:+.2f}%".replace("-", "−")

    for lang, name in enumerate(("portable.md", "research.md")):
        doc = (ROOT / "docs" / name).read_text(encoding="utf-8")
        # The earlier two-mode study below has a different protocol.
        section = doc.split("results/reuse/comparison", 1)[1].split("\n### ", 1)[0]
        rows = [line for line in section.splitlines() if re.match(r"\| \d+×", line)]
        expected = []
        for table in (modes, changes):
            for width in (1280, 320):
                size = f"{width}×{width * 3 // 4}"
                pairs = study["sizes"][str(width)]["pairs"]
                assert len(pairs) == 3
                for mode, names in table.items():
                    row = [size, names[lang]]
                    if table is modes:
                        for key, digits in (
                            (capture, 0),
                            (overall, 0),
                            ("capture_s", 1),
                            ("total_s", 1),
                            ("end_to_end_rgb_hz", 2),
                            ("bytes", 1),
                        ):
                            value = median(p[mode][key] for p in pairs)
                            if key == "bytes":
                                value /= 2**20
                            row.append(f"{value:.{digits}f}")
                    else:
                        for key in (capture, overall, "total_s", "bytes"):
                            values = sorted(
                                100 * (p["reuse"][key] / p[mode][key] - 1)
                                for p in pairs
                            )
                            a, b, c = map(signed, values)
                            row.append(f"{b} ({a} … {c})")
                    expected.append("| " + " | ".join(row) + " |")
        assert len(rows) == len(expected), (name, len(rows))
        for actual, target in zip(rows, expected):
            assert actual == target, (name, actual, target)
    print("Verified 20 study rows against individual trials")


def check_headless_numbers(page):
    """Use matching trials rather than dividing the two displayed medians."""
    summary = json.loads((ROOT / "docs/results/reuse/summary.json").read_bytes())
    expected = []
    for width, metric, baseline in [
        ("1280", "capture_peak_mib", "live"),
        ("1280", "full_peak_mib", "live"),
        ("1280", "total_s", "live"),
        ("1280", "total_s", "deferred"),
    ]:
        pairs = summary["sizes"][width]["pairs"]
        assert len(pairs) == 3
        delta = median(
            100 * (p["reuse"][metric] / p[baseline][metric] - 1) for p in pairs
        )
        expected.append((f"{abs(delta):.2f}%", delta < 0))
    expected.extend(compact_numbers("headless")[1])
    caption = page.locator('p:has(img[src*="performance-headless"]) + p').inner_text()
    numbers = re.findall(r"\d+\.\d+%", caption)
    zh = page.locator("html").get_attribute("lang").startswith("zh")
    labels = re.findall(
        r"降低|缩短|增加" if zh else "shorter|longer|lower|higher", caption
    )
    if not zh:
        assert "reduced" in caption
        labels = ["reduced", "reduced", *labels]
    assert len(numbers) == len(labels) == len(expected), caption
    assert [
        (value, word in {"reduced", "shorter", "lower", "降低", "缩短"})
        for value, word in zip(numbers, labels)
    ] == expected, caption


def preview(browser, source, label, output):
    path = output / (label + ".html")
    base = escape(os.path.relpath(ROOT, output).replace("\\", "/") + "/", quote=True)
    page_html = markdown(source)
    path.write_text(
        f'<!doctype html><html lang="{label}"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>Sim2Hand · {label}</title><base href="{base}"><style>{STYLE}</style><article>{page_html}</article></html>',
        encoding="utf-8",
    )
    page = browser.new_page(offline=True)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    for theme, width, motion in [
        ("light", 1152, "no-preference"),
        ("dark", 768, "reduce"),
        ("light", 375, "no-preference"),
        ("dark", 320, "reduce"),
    ]:
        page.set_viewport_size(dict(width=width, height=1010))
        page.emulate_media(color_scheme=theme, reduced_motion=motion)
        page.goto(path.as_uri())
        page.locator("details").first.evaluate("el=>{el.open=true}")
        page.evaluate("Promise.all([...document.images].map(x=>x.decode()))")
        assert page.locator("table").count() == 1
        if width == 1152:
            check_numbers(page)
            check_headless_numbers(page)
        suffix = ".zh-CN" if label == "zh-CN" else ""
        assert page.locator("img").evaluate_all(
            "images => images.map(x => x.getAttribute('src'))"
        ) == [
            "docs/media/logo.svg",
            "docs/media/preview.gif",
            f"docs/media/studio{suffix}.png",
            f"docs/media/performance{suffix}.svg",
            f"docs/media/performance-headless{suffix}.svg",
        ]
        logo = page.locator("h1 picture img")
        assert logo.get_attribute("alt") == "Sim2Hand"
        assert logo.evaluate("x=>x.currentSrc").endswith(
            "logo-dark.svg" if theme == "dark" else "logo.svg"
        )
        assert logo.evaluate(
            "x=>x.naturalWidth===325&&x.naturalHeight===64&&x.width<=248"
        )
        assert page.locator('img[src*="performance"]').count() == 2
        assert page.evaluate("document.documentElement.scrollWidth===innerWidth")
        assert page.evaluate(
            "[...document.images].every(x=>x.getBoundingClientRect().right<=innerWidth&&(x.closest('h1')||x.naturalWidth>1000&&x.alt.length>12))"
        )
        pic = page.locator('picture img[src$="preview.gif"]')
        assert pic.evaluate("x=>x.currentSrc").endswith(
            "png" if motion == "reduce" else "gif"
        )
        assert pic.evaluate("x=>x.naturalWidth===1280&&x.naturalHeight===480")
        assert (
            page.locator("a[href='examples/isaac/attach.diff']").first.bounding_box()[
                "y"
            ]
            < 550
        )
        page.locator("details").first.evaluate("el=>{el.open=false}")
        assert page.locator("pre").first.bounding_box()["y"] < 1150
        page.screenshot(path=output / f"{label}-{width}.png")
    assert not errors, errors
    page.close()
    print(label, "light, dark, reduced motion and small screens passed")


def study_figures(browser, source, output):
    """Check the bilingual data labels at the figures' native scale."""
    page = browser.new_page(viewport=dict(width=1280, height=850), offline=True)
    for name in ("comparison", "timing"):
        for locale in ("", ".zh-CN"):
            asset = source / f"{name}{locale}.svg"
            page.goto(asset.resolve().as_uri())
            boxes = page.evaluate(
                """async () => {
                    await document.fonts.ready;
                    return Array.from(document.querySelectorAll('text'), t => {
                        const {x,y,width,height} = t.getBBox();
                        return [t.textContent,x,y,x+width,y+height];
                    });
                }"""
            )
            assert boxes, asset.name
            bounds = page.locator("svg").first.bounding_box()
            for idx, (text, x, y, right, bottom) in enumerate(boxes):
                assert (
                    x >= 0
                    and y >= 0
                    and right <= bounds["width"]
                    and bottom <= bounds["height"]
                ), (asset, text)
                for other, a, b, c, d in boxes[:idx]:
                    assert (
                        min(right, c) - max(x, a) <= 1
                        or min(bottom, d) - max(y, b) <= 2
                    ), (asset, text, other)
            page.screenshot(path=output / (asset.stem + ".png"), clip=bounds)
    page.close()
    print("Bilingual study figure labels passed")


if __name__ == "__main__":
    local_links()
    check_study_tables()
    destination = ROOT / ".work/readme"
    destination.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=os.getenv("S2H_BROWSER"),
            headless=True,
            args=["--disable-gpu"],
        )
        try:
            study_figures(browser, ROOT / "docs/results/reuse", destination)
            for source, language in [("README.md", "en"), ("README.zh-CN.md", "zh-CN")]:
                preview(browser, ROOT / source, language, destination)
        finally:
            browser.close()
