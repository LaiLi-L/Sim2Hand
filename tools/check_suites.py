"""Exercise Studio's optional task picker, camera choices and paired reports."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

from check_studio import studio_server


def check(browser, addr, folder, media, strict, robosuite):
    page = browser.new_page(locale="en-US", viewport={"width": 1360, "height": 882})
    page.set_default_timeout(18000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(addr)
    el = page.locator

    def snapshot(name):
        if media:
            page.mouse.move(0, 0)
            page.screenshot(path=media / (name + ".png"))

    def screen(width):
        page.set_viewport_size(dict(width=width, height=882))
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")

    def submit(operation):
        el("#start:enabled").wait_for()
        with page.expect_response(addr + "api/run") as response:
            page.click("#start")
        assert response.value.ok, response.value.text()
        recipe = response.value.request.post_data_json
        assert recipe["operation"] == operation
        el('#job[data-kind="complete"],#job[data-kind="failed"]').wait_for(
            timeout=180000
        )
        assert el("#job").get_attribute("data-kind") == "complete", el(
            "#job"
        ).inner_text()
        el("#start:enabled").wait_for()
        return recipe

    el("#browseTasks:visible").wait_for()
    groups = [
        ("Gymnasium", 3, "Reacher-v5"),
        ("Gymnasium Robotics", 5, "HandReach-v3"),
        ("Control Suite", 4, "cheetah-run"),
    ]
    if robosuite:
        groups = [("robosuite", 3, "TwoArmLift")]
    elif not strict:
        groups.append(("robosuite", 3, "TwoArmLift"))
    runs = 0
    for group, count, filmed in groups:
        page.click("#browseTasks")
        page.click(f'[data-suite-tab="{group}"]')
        tasks = el("[data-example]:visible").evaluate_all(
            "els=>els.map(el=>el.dataset.example)"
        )
        assert len(tasks) == count and filmed in tasks
        el("#taskGallery img:visible").evaluate_all(
            "images=>Promise.all(images.map(el=>el.decode()))"
        )
        snapshot(group.split()[0] + str(count))
        for width in (320, 390, 760, 1360):
            screen(width)
            assert el("#taskDialog").evaluate("d=>d.scrollWidth<=d.clientWidth")
        page.keyboard.press("Escape")
        for task in tasks:
            page.click("#browseTasks")
            page.click(f'[data-suite-tab="{group}"]')
            page.click(f'[data-example="{task}"]')
            assert group in el("#exampleMeta").inner_text()
            page.click("#exampleLaunch")
            el('#code:has-text("example ' + task + '")').wait_for()
            assert el("#toolTask").input_value() == task
            assert el("#suiteCamera option").count() == 3
            assert el("#suiteSeed").input_value() == "1"
            for width in (340, 1140, 1360):
                screen(width)
            if el("#suiteInstall").is_visible():
                assert el("#start").is_disabled()
                assert "pip install" in el("#suitePip").text_content()
                assert not strict, el("#suiteMissing").inner_text()
                snapshot("setup-" + task)
                page.click("#homeBtn")
                continue
            el("#suiteSeed").fill("-1")
            el("#error:visible").wait_for()
            assert el("#start").is_disabled()
            el("#suiteSeed").fill("1")
            if task == filmed:
                el("#suiteCamera").select_option(index=1)
                el('#code:has-text("--camera")').wait_for()
                snapshot("run-" + task)
            else:
                el("#toolStateOnly").check()
                el('#code:has-text("--no-images")').wait_for()
                assert el("#suiteCamera").is_hidden()
            out = el("#out").input_value()
            assert out == task.lower() and not (folder / out).exists()
            assert not errors, errors
            submit("example")
            assert "transitions.npz" in el("#job").inner_text()
            run = folder / out
            info = json.loads((run / "result.json").read_bytes())
            assert info["task"] == task and info["max_abs_qpos_error"] <= 1e-7
            assert info["images"] == (info["samples"] if task == filmed else 0)
            assert (run / "transitions.npz").is_file()
            assert (run / "path/index.html").is_file()
            page.click("#follow button:nth-of-type(2)")
            viewer = page.frame_locator("#report")
            viewer.locator("#path").wait_for()
            assert (
                el('[data-output="path_view"]').get_attribute("aria-pressed") == "true"
            )
            if task == "Reacher-v5":
                viewer.locator("#against").select_option("1")
                with page.expect_download() as saved:
                    viewer.locator("#difference").click()
                assert saved.value.suggested_filename == "gap-0-1.csv"
                assert len(saved.value.path().read_text().splitlines()) == 51
                saved.value.delete()
            page.click('[data-output="report"]')
            viewer.locator("#metrics").wait_for()
            assert "allow-downloads" not in el("#report").get_attribute("sandbox")
            page.click("#hideViewer")
            el("#viewer").wait_for(state="hidden")
            if task == filmed:
                snapshot("result-" + task)
                page.click("#follow button:nth-of-type(3)")
                el('#code:has-text("extract"),#error:visible').first.wait_for()
                assert el("#error").is_hidden(), el("#error").inner_text()
                assert el("#toolSource").input_value() == out + "/rgb"
                if task == "Reacher-v5":
                    page.click('#follow button:has-text("Training windows")')
                    el('#code:has-text("--image-history")').wait_for()
                    assert el("#toolSource").input_value() == out + "/transitions.npz"
                    assert el("#windowFrames").input_value() == out + "/rgb"
                    el("#windowHoldout").fill("50%")
                    el('#code:has-text("50%")').wait_for()
                    preview = submit("windows")
                    assert preview["holdout"] == "50%"
                    assert "Train 80" in el("#job").inner_text()
                    assert el(".windowEpisodes b").count() == 2
                    el(
                        '.windowEpisodes button:has-text("Move to training")'
                    ).first.click()
                    page.wait_for_function(
                        "() => /^[0-9]$/.test(document.querySelector('#windowHoldout').value)"
                    )
                    el("#windowHoldout").fill("3,1")
                    el('#code:has-text("1,3")').wait_for()
                    saved = submit("windows")
                    assert saved["holdout"] == "1,3"
                    assert el(".windowEpisodes b").count() == 2
                    page.click('#follow button:has-text("Set up export")')
                    el("#outputBlock").wait_for()
                    request = submit("windows")
                    windows = json.loads(
                        (folder / request["out"] / "windows.json").read_bytes()
                    )
                    assert windows["evaluation_episodes"] == [1, 3]
                    assert windows["evaluation"] == windows["train"] == 80
                    print("Verified image histories and episode holdouts", flush=True)
            elif task in ("FetchPush-v4", "Swimmer-v5", "finger-spin", "Stack"):
                page.click('#follow button:has-text("Measure a frame")')
                el('#code:has-text("snapshot")').wait_for()
                assert el("#toolSource").input_value() == out + "/state"
                camera = info["cameras"][1]
                el("#snapshotCamera").select_option(camera)
                el("#snapshotFrame").fill("31")
                el('#code:has-text("--frame 31")').wait_for()
                shot = submit("snapshot")
                frame = json.loads((folder / shot["out"] / "frame.json").read_bytes())
                assert frame["frame"] == 31 and frame["camera"] == camera
                assert not (run / "rgb").exists()
                print("Measured", task, camera, flush=True)
            elif task in ("InvertedDoublePendulum-v5", "PickPlaceCan"):
                page.click('#follow button:has-text("Render cameras")')
                el('#code:has-text("render")').wait_for()
                assert el("#source").input_value() == out + "/state"
                first, second = info["cameras"]
                el("#cam-" + second).check()
                el("#cam-" + first).uncheck()
                page.wait_for_function(
                    "name=>!document.getElementById('code').innerText.includes('--camera '+name)",
                    arg=first,
                )
                rgb = submit("render")
                assert rgb["cameras"] == [second], rgb
                assert (folder / rgb["out"] / "render.json").is_file()
                print("Rendered", task, second, flush=True)
            page.click("#homeBtn")
            print(
                "Passed",
                task,
                info["controls"],
                info["samples"],
                info["images"],
                flush=True,
            )
            runs += 1
    assert not errors, errors
    assert not strict or runs == sum(group[1] for group in groups)
    page.click("#exit")
    page.close()
    print(runs, "tasks ran in Studio", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    suites = p.add_mutually_exclusive_group()
    suites.add_argument(
        "--all",
        action="store_true",
        help="Require Gymnasium, Robotics and Control Suite",
    )
    suites.add_argument(
        "--robosuite",
        action="store_true",
        help="Require all Panda tasks in their MuJoCo 3.2.3 environment",
    )
    p.add_argument("--media", type=Path, help="Save gallery and results screenshots")
    args = p.parse_args()
    if args.media:
        args.media.mkdir(parents=True, exist_ok=True)
    root = Path(".work")
    root.mkdir(exist_ok=True)
    exe = os.getenv("S2H_TEST_PYTHON", sys.executable)
    with TemporaryDirectory(dir=root) as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.getenv("S2H_BROWSER"),
            headless=True,
            args=["--disable-gpu"],
        )
        folder = Path(tmp) / "runs"
        with studio_server(exe, folder) as addr:
            check(
                browser,
                addr,
                folder,
                args.media,
                args.all or args.robosuite,
                args.robosuite,
            )
        browser.close()


if __name__ == "__main__":
    main()
