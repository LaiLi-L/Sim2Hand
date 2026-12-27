"""Optional development check. Requires Playwright and a local Chromium browser."""

import os
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright


def check(path, browser):
    errors = []
    page = browser.new_page(viewport={"width": 1180, "height": 920}, offline=True)
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(path.resolve().as_uri() + "#zh")
    if page.locator("#context").count():
        if page.locator("#context").is_hidden():
            page.locator("#errors:not(:empty)").wait_for()
            assert page.locator("#advice").inner_text()
            return check_layout(page, path, errors)
        page.locator("#rows article[data-focus=true]").wait_for(timeout=5000)
        focused = page.locator("#position").inner_text()
        assert "#" in focused
        page.locator("#language").click()
        page.wait_for_selector('html[lang="en"] #position:not(:empty)')
        assert page.locator("#position").inner_text() == focused
        assert page.locator("#rows article").count() <= 3
        return check_layout(page, path, errors)
    page.wait_for_selector("#sample:not(:empty)", timeout=5000)
    if page.locator("#exportPlan:visible").count():
        data = page.locator("#data").evaluate(
            "e=>JSON.parse(e.textContent).export_check"
        )
        page.locator("#exportNumbers").click()
        details = page.locator("#training").inner_text()
        assert data["task"] in details
        if data["phase"].startswith("post-step"):
            assert "下一条全频控制命令" in details and "保留在原始轨迹中" in details
        for width in (390, 768, 1180):
            page.set_viewport_size({"width": width, "height": 920})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.locator("#exportNumbers").click()
    check_sources(page, {"live": "在线采集", "offline": "离线补图"})
    page.locator("#next").click()
    assert page.locator("#sample").text_content() != "sample #0"
    current = page.locator("#sample").text_content()
    page.locator("#language").click()
    page.wait_for_selector('html[lang="en"] #sample:not(:empty)')
    assert page.locator("#sample").text_content() == current
    assert page.locator("#play").text_content() == "Play"
    if page.locator("#exportPlan:visible").count():
        check = page.locator("#data").evaluate(
            "e=>JSON.parse(e.textContent).export_check"
        )
        numbers = page.locator("#exportNumbers").inner_text().split(" · ")
        for key, noun in (
            ("episodes", "episode"),
            ("frames", "exportable row"),
            ("rgb_images", "paired image"),
        ):
            n = check[key]
            assert f"{n} {noun}{'' if n == 1 else 's'}" in numbers, numbers
    check_sources(page, {"live": "Live capture", "offline": "Offline render"})
    check_camera_focus(page)
    page.locator("#axis").select_option(index=1)
    page.keyboard.press("Tab")
    page.locator("#back").click()
    assert page.locator("#sample").text_content() == "sample #0"
    for item in page.locator("#jump button:enabled").all():
        item.click()
        assert item.get_attribute("aria-pressed") == "true"
        assert (
            page.locator("#sample").inner_text().split()[-1]
            == item.inner_text().split()[0]
        )
    check_layout(page, path, errors)


def check_sources(page, titles):
    expected = page.evaluate(
        """() => {
          const d = JSON.parse(document.querySelector("#data").textContent);
          if (!d.image_sources || !Object.keys(d.thumbnails).length) return [];
          return d.cameras.map(name => [name, d.image_sources[name]]);
        }"""
    )
    if not expected:
        return
    figures = page.locator("#frames figure")
    assert figures.count() == len(expected)
    for figure, (camera, source) in zip(figures.all(), expected, strict=True):
        assert figure.locator("img").get_attribute("alt") == camera
        tag = figure.locator("figcaption [data-source]")
        assert tag.get_attribute("data-source") == source
        assert tag.inner_text() == titles[source]


def check_camera_focus(page):
    images = page.locator("#frames img")
    select = page.locator("#camera")
    if not images.count() or not select.count():
        return
    if images.count() == 1:
        assert select.is_hidden()
        assert images.first.bounding_box()["width"] <= 640
        return
    assert select.is_visible()
    active = page.locator("#frames figure:visible img")
    position = page.locator("#sample").inner_text()
    images.last.click()
    assert active.count() == 1
    assert active.get_attribute("alt") == images.last.get_attribute("alt")
    assert page.locator("#sample").inner_text() == position
    for i in range(images.count()):
        select.select_option(index=i + 1)
        assert active.count() == 1
        assert active.get_attribute("alt") == images.nth(i).get_attribute("alt")
        assert active.evaluate("img => img.decode().then(() => img.naturalWidth)") > 0
    page.locator("#back").click()
    assert page.locator("#sample").inner_text() != position
    page.keyboard.press("Escape")
    assert active.count() == images.count()
    assert page.evaluate(
        """() => {
          const d = JSON.parse(document.querySelector('#data').textContent);
          const id = document.querySelector('#sample').textContent.split('#')[1];
          return [...document.querySelectorAll('#frames img')].every(
            (img, k) => img.src === 'data:image/jpeg;base64,' + d.thumbnails[id][k]
          );
        }"""
    )
    page.locator("#next").click()
    assert page.locator("#sample").inner_text() == position


def check_layout(page, path, errors):
    page.evaluate("Promise.all(Array.from(document.images).map(i=>i.decode()))")
    page.evaluate("window.scrollTo(0, 0)")
    page.screenshot(path=f".work/report-{path.stem}.png")
    for width in [390, 320, 768, 1280]:
        page.set_viewport_size({"width": width, "height": 820})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), (
            path,
            width,
        )
    assert not errors, errors
    print(
        path,
        len(page.locator("img").all()),
        "images visible, offline interactions passed",
    )
    page.close()


if __name__ == "__main__":
    with sync_playwright() as p:
        exe = os.getenv("S2H_BROWSER")
        browser = p.chromium.launch(
            executable_path=exe, headless=True, args=["--disable-gpu"]
        )
        for filename in sys.argv[1:]:
            check(Path(filename), browser)
        browser.close()
