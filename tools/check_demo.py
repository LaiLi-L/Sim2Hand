"""Exercise the gallery, the downloaded HTML and a checkout without raw episodes."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from playwright.sync_api import sync_playwright

from release import ROOT, package_version


def wait_for_clips(page, condition):
    # Poll through the browser API. The offline page intentionally disallows eval().
    until = time.monotonic() + 13
    while not page.evaluate(condition):
        if time.monotonic() >= until:
            raise AssertionError(
                page.locator("video").evaluate_all(
                    "els=>els.map(v=>[v.paused,v.currentTime,v.readyState,v.error?.message])"
                )
            )
        page.wait_for_timeout(75)


def check(browser, source, shots, *, standalone=False, missing=False):
    page = browser.new_page(
        offline=True, locale="en-US", viewport=dict(width=1300, height=1136)
    )
    page.set_default_timeout(13000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(source.resolve().as_uri())
    assert page.locator('link[rel="icon"][href^="data:image/svg+xml"]').count() == 1
    assert page.locator('.brand svg[aria-label="Sim2Hand"]').count() == 1
    assert page.locator(".tile video").count() == 5
    wait_for_clips(
        page,
        "[...document.querySelectorAll('video')].every(v=>v.videoWidth && v.currentTime>0)",
    )
    page.click("#toggle")
    clips = page.locator(".tile video").evaluate_all(
        "els=>els.map(v=>[v.muted && v.paused && v.loop,v.duration,v.currentSrc.startsWith('data:')])"
    )
    tasks = json.loads((ROOT / "docs/media/tasks.json").read_text(encoding="utf8"))
    assert all(r["final_success"] and r["native_qpos_exact"] for r in tasks)
    durations = [20, *(r["seconds"] for r in tasks), 20]
    assert len(durations) == 5
    for (paused, seconds, embedded), expected in zip(clips, durations):
        assert paused and abs(seconds - expected) < 0.02 and embedded == standalone
    page.locator(".tile").nth(2).click()
    page.locator("#host video[controls]").wait_for()
    page.keyboard.press("Escape")
    page.locator("#media").wait_for(state="hidden")
    page.click("#language")
    assert page.locator("html").get_attribute("lang") == "zh-CN"
    assert page.locator("[data-plot=zh] [data-trial=preview] .large").is_visible()
    assert page.locator("[data-plot=en]").is_hidden()
    page.click("#inspect")
    if missing:
        page.locator("#download a").wait_for()
        assert (
            page.locator("#download a")
            .get_attribute("href")
            .endswith(f"/v{package_version()}/Sim2Hand-{package_version()}-demo.html")
        )
    else:
        page.locator("#pending").wait_for(state="hidden")
        frame = page.frame_locator("#host iframe")
        frame.locator('#contact:has-text("双臂共持")').wait_for()
        assert frame.locator("#id").inner_text() == "26"
        frame.locator("#phase").select_option("1")
        assert frame.locator("#id").inner_text() == "76"
    page.click("#close")
    page.locator("#host > *").wait_for(state="detached")
    page.emulate_media(reduced_motion="reduce")
    page.reload()
    wait_for_clips(
        page,
        "[...document.querySelectorAll('video')].every(v=>v.paused && !v.seeking && Math.abs(v.currentTime-Number(v.dataset.poster))<0.01)",
    )
    for width in (1300, 768, 390, 320):
        page.set_viewport_size(dict(width=width, height=1136))
        for lang in ("en", "zh"):
            for mode in ("preview", "headless"):
                button = page.locator(f"[data-mode={mode}]")
                button.click()
                assert button.get_attribute("aria-pressed") == "true"
                plot = page.locator(
                    f"[data-plot={lang}] [data-trial={mode}] "
                    + (".large" if width > 850 else ".small")
                )
                assert plot.is_visible()
                assert page.locator("#plots [data-trial]:visible").count() == 1
                if lang == "zh":
                    section = "research.md#" + (
                        "自有宿主对照" if mode == "headless" else "双-panda-交接"
                    )
                else:
                    section = (
                        "portable.md#portable-capture-benchmarks"
                        if mode == "headless"
                        else "handover.md#measured-results"
                    )
                assert page.locator("#methods").get_attribute("href").endswith(section)
                if width <= 850:
                    assert plot.locator("use").count() == (
                        4 if mode == "headless" else 3
                    )
                    assert plot.locator("use").evaluate_all(
                        "nodes => nodes.every(e => e.getBBox().width > 1000)"
                    )
                else:
                    assert plot.locator("circle").count() == (
                        54 if mode == "headless" else 24
                    )
                assert page.evaluate(
                    "document.documentElement.scrollWidth===innerWidth"
                )
                if standalone and width in (1300, 390):
                    suffix = "" if mode == "preview" else "-headless"
                    page.screenshot(
                        path=shots / f"demo-{lang}-{width}{suffix}.png", full_page=True
                    )
            page.click("#language")
            assert (
                page.locator('[data-mode="headless"]').get_attribute("aria-pressed")
                == "true"
            )
    page.click("#toggle")
    wait_for_clips(page, "[...document.querySelectorAll('video')].every(v=>!v.paused)")
    assert not errors, errors
    page.close()
    print(
        source.name,
        "offline gallery passed",
        "without optional episode" if missing else "with synchronized player",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo",
        type=Path,
        default=ROOT / f"dist/Sim2Hand-{package_version()}-demo.html",
    )
    args = parser.parse_args()
    shots = ROOT / ".work" / "gallery"
    shots.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=os.getenv("S2H_BROWSER"),
            headless=True,
            args=["--disable-gpu"],
        )
        check(browser, args.demo, shots, standalone=True)
        check(browser, ROOT / "docs/demo.html", shots)
        with tempfile.TemporaryDirectory(dir=shots) as temp:
            folder = Path(temp)
            (folder / "media").mkdir()
            for clip in (ROOT / "docs/media").glob("*.mp4"):
                shutil.copyfile(clip, folder / "media" / clip.name)
            shutil.copyfile(ROOT / "docs/demo.html", folder / "demo.html")
            check(browser, folder / "demo.html", shots, missing=True)
        browser.close()


if __name__ == "__main__":
    main()
