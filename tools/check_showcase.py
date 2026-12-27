"""Developer-only UI verification. Uses an installed Edge or Chromium."""

from pathlib import Path
import json
import os
import sys

from playwright.sync_api import sync_playwright


def inspect(browser, file, hero):
    page = browser.new_page(
        viewport={"width": 1280, "height": 1000}, offline=True, locale="zh-CN"
    )
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(file.resolve().as_uri())
    page.evaluate("Promise.all(Array.from(document.images).map(i=>i.decode()))")
    if hero:
        assert page.locator("img").count() == 4
        origins = page.evaluate("D.origins")
        if origins["captured"] or origins["mode"] != "serial":
            for name in ("high", "left", "right"):
                caption = page.locator(f"#{name} + figcaption").inner_text()
                assert caption.endswith(
                    " · 在线" if name in origins["live"] else " · 补图"
                )
        panda = page.locator("#phase").is_visible()
        if panda:
            assert page.locator("#id").inner_text() == "26"
            assert page.locator("#contact").inner_text() == "双臂共持"
            page.select_option("#phase", "1")
            assert page.locator("#id").inner_text() == "76"
            assert page.locator("#z").inner_text() == "159.0 mm"
            page.locator("#handover").click()
            assert page.locator("#contact").inner_text() == "双臂共持"
            page.locator("#slider").fill("78")
            assert page.locator("#contact").inner_text() == "右臂夹持"
        page.locator("#grasp").click()
        assert page.locator("#contact").text_content() == (
            "左臂夹持" if panda else "双指"
        )
        page.locator("#release").click()
        assert page.locator("#contact").text_content() == "桌面"
        page.keyboard.press("ArrowLeft")
        i = int(page.locator("#id").text_content())
        page.locator("#play").click()
        page.wait_for_function(
            "pos=>Number(document.getElementById('id').textContent)>pos",
            arg=i,
            timeout=4000,
        )
        page.locator("#play").click()
        page.locator("#slider").fill("16")
        page.evaluate("Promise.all(Array.from(document.images).map(i=>i.decode()))")
        assert page.locator("#id").text_content() == "16"
        page.locator("#language").click()
        page.wait_for_selector('html[lang="en"] #grasp:has-text("Grasp")')
        if origins["captured"] or origins["mode"] != "serial":
            n = len(origins["live"])
            assert (
                page.locator("#viewsInfo").inner_text() == f"Live {n} · Offline {3 - n}"
            )
            for name in ("high", "left", "right"):
                caption = page.locator(f"#{name} + figcaption").inner_text()
                assert caption.endswith(
                    " · Live" if name in origins["live"] else " · Offline"
                )
        assert page.locator("#id").text_content() == "16"
        page.locator("#grasp").click()
        assert page.locator("#contact").text_content() == (
            "Left grip" if panda else "Both fingers"
        )
        if panda:
            page.locator("#handover").click()
            assert page.locator("#contact").inner_text() == "Both arms"
            assert page.locator("#id").inner_text() == "26"
            assert (
                page.locator("#phase option:checked").inner_text() == "1 · Amber part"
            )
        page.screenshot(path=".work/showcase-en.png", full_page=True)
        page.locator("#language").click()
        page.wait_for_selector('html[lang="zh-CN"] #grasp:has-text("夹持")')
    else:
        assert page.locator(".scroll svg").count() == 3
        assert page.locator("img:visible").count() == 2
        data = json.loads(file.with_name("summary.json").read_text(encoding="utf-8"))
        label = (
            "DUAL PANDA" if data["protocol"]["scene"] == "panda_handover_1" else "DESK"
        )
        assert f"ISAAC SIM / {label} ·" in page.locator("header").inner_text()
        ratios = data["paired_reduction_percent"]
        for baseline in ("A", "B"):
            page.locator(f'header button[data-base="{baseline.lower()}"]').click()
            bloc = page.locator(f'[data-comparison="{baseline.lower()}"]')
            assert bloc.is_visible() and bloc.locator("img").count() == 2
            assert bloc.locator("img").first.get_attribute("alt") == baseline
            assert bloc.locator("tbody tr").count() == 3 * len(data["evidence"])
            assert page.locator("img:visible").count() == 2
            expected = [
                f"{ratios[baseline + '→C-E'][field]['median']:.2f}%"
                for field in ("device_peak_mib", "wall_s")
            ]
            assert page.locator(".metrics b[data-a]").all_text_contents() == expected
        page.locator("#language").click()
        page.wait_for_selector(
            'html[lang="en"] h1:has-text("Live capture")', timeout=6500
        )
        assert (
            page.locator('section button[data-base="b"]').get_attribute("aria-pressed")
            == "true"
        )
        assert page.locator(".metrics b[data-a]").all_text_contents() == expected
        labels = page.locator("header, section").evaluate_all(
            "els=>els.map(e=>e.innerText).join('\\n')"
        )
        untranslated = [
            line
            for line in labels.splitlines()
            if any("\u4e00" <= ch <= "\u9fff" for ch in line)
        ]
        assert not untranslated, untranslated
        interrupted = sum(row["status"] == "incomplete" for row in data["attempts"])
        unpaired = sum(row["status"] == "unpaired" for row in data["attempts"])
        cells = page.locator("td").all_text_contents()
        assert cells.count("Interrupted") == interrupted
        assert cells.count("Unpaired") == unpaired
        assert page.evaluate(
            "[...document.querySelectorAll('.scroll svg text')].every(t=>t.getBBox().x+t.getBBox().width<=1042)"
        )
        page.screenshot(path=".work/benchmark-en.png")
        page.locator("#language").click()
        page.wait_for_selector('html[lang="zh-CN"] #language')
        page.locator('section button[data-base="a"]').click()
        assert (
            page.locator('header button[data-base="a"]').get_attribute("aria-pressed")
            == "true"
        )
    for width in (1280, 768, 390, 320):
        page.set_viewport_size({"width": width, "height": 1000})
        page.wait_for_timeout(90)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), (
            file,
            width,
        )
        if width in (390, 1280):
            page.screenshot(path=f".work/{file.stem}-{width}.png", full_page=hero)
    assert not errors, errors
    print(file, "offline pass")
    page.close()


def check_probe(browser, file):
    page = browser.new_page(
        viewport={"width": 1180, "height": 1060}, locale="zh-CN", offline=True
    )
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on(
        "console", lambda msg: errors.append(msg.text) if msg.type == "error" else None
    )
    page.goto(file.resolve().as_uri())
    data = json.loads(page.locator("#data").text_content())
    assert page.locator(".entry").count() == len(data["stages"]) > 0, errors
    assert page.locator(".view").count() == len(data["cameras"])
    assert page.locator("#gate").is_visible() == bool(data.get("gate"))
    assert page.locator("#history tr").count() == len(data["phases"])
    page.screenshot(path=".work/probe-zh.png", full_page=True)
    for i, stage in reversed(list(enumerate(data["stages"]))):
        button = page.locator(".entry").nth(i)
        button.focus()
        page.keyboard.press("Enter")
        assert button.get_attribute("aria-pressed") == "true"
        assert page.locator("#products").inner_text() == str(stage["products"])
        assert page.locator("#tick").inner_text() == str(stage["tick"])
    page.locator(".entry").nth(-2 if len(data["stages"]) >= 2 else 0).click()
    label = page.locator("#products").inner_text()
    page.locator("#language").click()
    page.wait_for_selector('html[lang="en"] .entry[aria-pressed="true"]', timeout=5000)
    assert page.locator("#products").inner_text() == label
    assert page.locator("h1").inner_text() == "GPU memory probe"
    page.locator("summary").click()
    for width in (1180, 780, 375, 320):
        page.set_viewport_size({"width": width, "height": 1050})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
        if width in (1180, 375):
            page.screenshot(path=f".work/probe-en-{width}.png", full_page=True)
    assert not errors, errors
    print(file, "offline probe pass")
    page.close()


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("S2H_BROWSER"),
            headless=True,
            args=["--disable-gpu"],
        )
        inspect(browser, Path(sys.argv[1]), True)
        inspect(browser, Path(sys.argv[2]), False)
        for extra in sys.argv[3:]:
            check_probe(browser, Path(extra))
        browser.close()
