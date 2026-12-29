"""Transfer the public task recipes into a clean local Studio with a real browser."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

from check_studio import studio_server

ROOT = Path(__file__).resolve().parents[1]


def check(browser, addr, work):
    demos = browser.new_page(locale="en-US", reduced_motion="reduce", offline=True)
    studio = browser.new_page(locale="en-US")
    errors = []
    for page in (demos, studio):
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(24000)
    demos.goto((ROOT / "docs/index.html").as_uri())
    demos.click("#more")
    studio.goto(addr)
    studio.locator("#openRecipe:visible").wait_for()
    count = 0
    for tile in demos.locator(".tile:visible").all():
        tile.click()
        assert demos.locator("#recipe").is_visible()
        with demos.expect_download() as pending:
            demos.click("#recipe")
        saved = pending.value
        recipe = json.loads(saved.path().read_bytes())
        demos.keyboard.press("Escape")
        with studio.expect_file_chooser() as picker:
            studio.click("#openRecipe")
        with studio.expect_response(addr + "api/plan") as plan:
            picker.value.set_files(
                dict(
                    name=saved.suggested_filename,
                    mimeType="application/json",
                    buffer=saved.path().read_bytes(),
                )
            )
        assert plan.value.ok, (recipe, plan.value.text())
        saved.delete()
        studio.wait_for_function(
            "name => document.getElementById('out').value === name && document.getElementById('code').innerText.includes(name)",
            arg=recipe["out"],
        )
        if recipe["operation"] == "example":
            assert studio.is_visible("#suiteViews")
            assert studio.input_value("#toolTask") == recipe["task"]
            assert studio.input_value("#suiteSeed") == str(recipe["seed"])
            assert "example " + recipe["task"] in studio.inner_text("#code")
            if studio.is_visible("#suiteInstall"):
                assert studio.is_disabled("#start")
                assert "pip install" in studio.inner_text("#suitePip")
            else:
                studio.locator("#start:enabled").wait_for()
        else:
            studio.locator("#start:enabled").wait_for()
        if "steps" in recipe and "task" in recipe:
            assert studio.input_value("#toolTask") == recipe["task"]
            assert int(studio.input_value("#motionHz")) == recipe["record_hz"]
            assert int(studio.input_value("#motionSteps")) == recipe["steps"]
        elif recipe.get("variant") == "desk":
            assert studio.input_value("#variant") == "desk"
            assert int(studio.input_value("#steps")) == 420
            assert "--backend isaac" in studio.inner_text("#code")
        elif "variant" in recipe:
            assert "--variant " + recipe["variant"] in studio.inner_text("#code")
        assert not (work / recipe["out"]).exists(), "Import started a job"
        if recipe.get("task") == "flight":
            with studio.expect_response(addr + "api/run") as req:
                studio.click("#start")
            assert req.value.ok, req.value.text()
            studio.locator(
                '#job[data-kind="complete"],#job[data-kind="failed"]'
            ).wait_for(timeout=180000)
            assert studio.get_attribute("#job", "data-kind") == "complete", (
                studio.inner_text("#job")
            )
            assert "Rings passed 2/2" in studio.inner_text("#job")
            assert (work / "flight/trajectory.hdf5").is_file()
        studio.click("#homeBtn")
        count += 1
        print("Imported", recipe["out"], flush=True)
    assert not errors, errors
    assert count == 30 and (work / "flight/manifest.json").is_file()
    studio.click("#exit")
    studio.close()
    demos.close()


def main():
    exe = os.getenv("S2H_TEST_PYTHON", sys.executable)
    work = ROOT / ".work"
    work.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=work) as tmp, sync_playwright() as p:
        folder = Path(tmp) / "recipes"
        browser = p.chromium.launch(
            executable_path=os.getenv("S2H_BROWSER"),
            headless=True,
            args=["--disable-gpu"],
        )
        with studio_server(exe, folder) as addr:
            check(browser, addr, folder)
        browser.close()


if __name__ == "__main__":
    main()
