"""Exercise a trusted host, its probe, a modified view and another serial render through Studio."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from playwright.sync_api import sync_playwright

from check_studio import wait_between_kit_jobs


def framing(page, views):
    el = page.locator
    el("#framing").wait_for()
    assert el("#frameLegend span").count()
    el("#scrub").press("Home")
    start = el("#pointId").inner_text()
    el("#playPoints").click()
    page.wait_for_function(
        "label => document.getElementById('pointId').innerText !== label", arg=start
    )
    el("#playPoints").click()
    assert el("#playPoints").get_attribute("aria-pressed") == "false"
    el("#scrub").press("End")
    assert el("#pointId").inner_text() != start
    el("#viewSelect").select_option(views[1]["id"])
    assert el("#lens").input_value() == views[1]["id"]
    el("#viewSelect").select_option(views[0]["id"])
    el("#scrub").press("Home")
    el("#clipSettings summary").click()
    original_near = el("#clipNear").input_value()
    el("#clipNear").fill("-1")
    el("#error:visible").wait_for()
    assert el("#start").is_disabled()
    el("#clipFar").fill("100")
    el("#clipNear").fill("12")
    el("#error").wait_for(state="hidden")
    page.wait_for_function(
        r"""() => {
            const [a, b] = document.getElementById("nextOutside").innerText.match(/\d+/g) || [];
            return !!a && a === b;
        }"""
    )
    el("#scrub").press("End")
    el("#nextOutside").click()
    assert el("#pointId").inner_text() == start
    el("#clipNear").fill("0.012")
    el("#resetLens").click()
    assert el("#clipNear").input_value() == original_near
    el("#clipSettings summary").click()
    original = el("#frameSpecs").inner_text().split("·")[-1]
    el('[data-scale="2"]').click()
    el('#frameSpecs:has-text("640")').wait_for()
    assert el("#frameSpecs").inner_text().split("·")[-1] == original
    assert "640" in el("#desc-" + views[0]["id"]).inner_text()
    el("#resetLens").click()
    el('#frameSpecs:has-text("320")').wait_for()


def preview_only(page, addr, root, episode, screenshots):
    failures = []
    page.on("pageerror", lambda exc: failures.append(str(exc)))
    views = json.loads((root / episode / "manifest.json").read_text(encoding="utf-8"))[
        "scene"
    ]["cameras"]
    for language in ("en", "zh"):
        page.goto(addr + "#" + language)
        page.reload()
        page.wait_for_selector("#homeTitle:visible")
        page.locator('[data-op="render"]').click()
        page.locator("#source").select_option(episode)
        page.locator("#optics > summary").click()
        page.locator("#out").fill("framing-test")
        framing(page, views)
        page.locator("#scrub").press("End")
        for w, h in [(1400, 980), (975, 875), (390, 850)]:
            page.set_viewport_size(dict(width=w, height=h))
            page.wait_for_function("document.documentElement.scrollWidth <= innerWidth")
            page.locator("#framing").wait_for()
            if screenshots:
                screenshots.mkdir(exist_ok=True, parents=True)
                page.screenshot(
                    path=str(screenshots / f"framing-{language}-{w}.png"),
                    full_page=w <= 975,
                )
        page.set_viewport_size(dict(width=1400, height=980))
        if language == "en":
            assert not re.search(r"[一-龥]", page.locator(".stage").inner_text())
    assert not failures, failures
    page.locator("#exit").click()
    print("Offline framing passed", flush=True)


def check(page, addr, root):
    failures = []
    page.on("pageerror", lambda exc: failures.append(str(exc)))
    page.goto(addr + "#en")
    page.set_default_timeout(15000)
    page.wait_for_selector("#boundHost:visible")
    el = page.locator

    def submit():
        wait_between_kit_jobs(page)
        el("#start:enabled").click()
        page.wait_for_selector('#job[data-kind="running"]')
        page.wait_for_selector(
            '#job[data-kind="complete"],#job[data-kind="failed"],#error:visible',
            timeout=1200000,
        )
        job = el("#job").inner_text()
        print(job, flush=True)
        assert el("#job").get_attribute("data-kind") == "complete", (
            job,
            el("#error").inner_text(),
            failures,
        )

    el('[data-op="doctor"]').click()
    el("#probe").check()
    el("#probeSource").select_option(":host")
    el("#setupHint").wait_for()
    el("#out").fill("Setup")
    page.wait_for_selector('#code:has-text("--host")')
    submit()
    setup = root / "Setup"
    report = json.loads((setup / "diagnosis.json").read_text(encoding="utf-8"))
    assert report["setup"]["duration_s"] > 0 and not (setup / "manifest.json").exists()
    assert not list(setup.glob(".s2h-setup-*"))
    el("#follow button").last.click()
    el("#out").fill("My host")
    page.wait_for_selector('#code:has-text("s2h capture")')
    el('[data-tab="json"]').click()
    recipe = json.loads(el("#code").inner_text())
    assert "host_sha256" in recipe and ".py" not in str(recipe)
    el('[data-tab="cli"]').click()
    submit()
    meta = json.loads((root / "My host" / "manifest.json").read_text(encoding="utf-8"))
    assert meta["scene"]["profile"] == "isaac_portable_v1"
    assert meta["scene"]["joint_edges"]
    views = meta["scene"]["cameras"]
    assert len(views) >= 2
    el('[data-op="doctor"]').click()
    el("#probe").check()
    el("#probeSource").select_option("My host")
    el("#watchOptions summary").click()
    el("#watchFrames").fill("32")
    el("#targetHz").fill("20")
    page.wait_for_selector('#code:has-text("--episode")')
    assert (
        "--watch-frames 32" in el("#code").inner_text()
        and "--target-hz 20" in el("#code").inner_text()
    )
    el("#out").fill("Pressure")
    submit()
    el("#follow button").first.click()
    frame = page.frame_locator("#report")
    frame.locator("#pressure:visible").wait_for()
    assert frame.locator("#series polyline").count() == 1
    assert "20 Hz" in frame.locator("#pace").inner_text()
    frame.locator("#pressure").screenshot(path=str(root / "pressure.png"))
    el("#hideViewer").click()
    el("#follow button").last.click()
    el("#optics > summary").click()
    framing(page, views)
    assert el("#lens option").count() == len(views)
    assert el("#mount option").count() == len(meta["scene"]["mounts"]) + 1
    for view in views[1:]:
        el("#cam-" + view["id"]).uncheck()
    el("#lensWidth").fill("640")
    el("#lensHeight").fill("480")
    el("#focal").fill(str(views[0]["fx_px"] * 2))
    el("#out").fill("One camera")
    page.wait_for_selector('#code:has-text("s2h launch")')
    el('[data-tab="json"]').click()
    page.wait_for_selector('#code:has-text("640")')
    plan = json.loads(el("#code").inner_text())
    assert plan["cameras"] == [views[0]["id"]]
    assert plan["view_changes"][views[0]["id"]]["resolution"] == [640, 480]
    page.screenshot(path=str(root / "optics.png"))
    submit()
    first = root / "One camera"
    render = json.loads((first / "render.json").read_text())
    version = first / "versions" / render["render_id"]
    index = json.loads((version / "index.json").read_text(encoding="utf-8"))
    assert index["recipe"]["cameras"][0]["resolution"] == [640, 480]
    el("#resetLens").click()
    for view in views[1:]:
        el("#cam-" + view["id"]).check()
    el("#out").fill("All cameras")
    page.wait_for_selector('#code:has-text("All cameras")')
    assert "view_changes" not in json.loads(el("#code").inner_text())
    submit()
    el("#follow button").first.click()
    frame.locator("#frames img").first.wait_for()
    assert frame.locator("#frames img").count() == len(views)
    assert not failures, failures
    print("Trusted host and captured camera controls passed", flush=True)
    el("#exit").click()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--host", type=Path, default=Path("examples/isaac/portable.py"))
    parser.add_argument(
        "--preview-only",
        metavar="EPISODE",
        help="Existing 320 px source in ROOT, no Kit launch",
    )
    parser.add_argument("--screenshots", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=bool(args.preview_only))
    exe = os.environ.get("S2H_TEST_PYTHON", sys.executable)
    binding = [] if args.preview_only else ["--host", args.host.resolve()]
    proc = subprocess.Popen(
        [exe, "-u", "-m", "sim2hand", "ui", *binding, "--root", root, "--no-open"],
        stdout=subprocess.PIPE,
        encoding="utf-8",
    )
    try:
        addr = re.search(r"http://127[.]0[.]0[.]1:[0-9]+/", proc.stdout.readline())[0]
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=os.getenv("S2H_BROWSER"),
                headless=True,
                args=["--disable-gpu"],
            )
            page = browser.new_page(
                viewport=dict(width=1400, height=1000), locale="en-US"
            )
            try:
                if args.preview_only:
                    preview_only(page, addr, root, args.preview_only, args.screenshots)
                else:
                    check(page, addr, root)
            except Exception:
                if not args.preview_only or args.screenshots:
                    target = args.screenshots or root
                    target.mkdir(exist_ok=True, parents=True)
                    page.screenshot(path=str(target / "error.png"))
                print(page.locator("body").inner_text()[:1800], flush=True)
                raise
            finally:
                browser.close()
        assert proc.wait(timeout=15) == 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    main()
