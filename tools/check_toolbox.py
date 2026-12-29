"""End-to-end Studio test with a real native MuJoCo model and offscreen renderer."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from playwright.sync_api import sync_playwright

from check_studio import studio_server


def check_clips(browser, folder, media=None):
    """Exercise the exported files without a simulator, local server or network."""
    spec = json.loads((folder / "columns.json").read_bytes())
    pieces = spec["mp4"]["clips"]
    page = browser.new_page(
        offline=True, locale="en-US", viewport=dict(width=1250, height=880)
    )
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    el = page.locator
    try:
        page.set_default_timeout(11000)
        page.goto((folder / "index.html").as_uri())

        def check_position(row):
            page.wait_for_function("""() => {
                const v=document.querySelector("video");
                return !v.seeking && v.readyState>=2 && v.videoWidth>0
            }""")
            assert int(el("#sample").input_value()) == row
            assert not el("#warning").is_visible()
            piece = pieces[int(el("#segment").input_value())]
            t = el("video").evaluate("v=>v.currentTime")
            assert abs(t * spec["record_hz"] - (row - piece["start"])) < 0.26
            assert el("#file").inner_text() in spec["files"]

        check_position(0)
        assert el("#camera option").all_text_contents() == spec["cameras"]
        assert el("#segment option").count() == len(pieces)
        el("#speed").select_option(".5")
        el("#play").click()
        page.wait_for_function(
            "() => document.querySelector('video').currentTime > .06"
        )
        el("video").evaluate("v=>v.pause()")
        el("#scrub").press("Home")
        el("#next").click()
        check_position(1)
        row = spec["samples"] - 2
        el("#sample").fill(str(row))
        el("#sample").press("Enter")
        check_position(row)
        assert int(el("#segment").input_value()) == len(pieces) - 1
        for i, name in enumerate(spec["cameras"]):
            el("#camera").select_option(str(i))
            check_position(row)
            assert el("#file").inner_text().startswith(name + ".")
            assert el("video").evaluate("v=>v.playbackRate") == 0.5
        el("#prev").click()
        check_position(row - 1)
        el("#language").click()
        assert el("h1").inner_text() == "视频回放"
        check_position(row - 1)
        if media:
            page.screenshot(path=media / "film-review.png", full_page=True)
        for w in (760, 390, 320):
            page.set_viewport_size(dict(width=w, height=806))
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        if media:
            page.screenshot(path=media / "film-small.png", full_page=True)
        el("#language").click()
        if len(pieces) > 1:
            el("#segment").select_option("0")
            check_position(0)
        assert not errors, errors
        print("Offline film controls, languages and sample mapping passed", flush=True)
    finally:
        page.close()


def check(browser, addr, root, media, video):
    errors = []
    page = browser.new_page(viewport=dict(width=1400, height=900), locale="en-US")
    page.on("pageerror", lambda e: errors.append(e.stack or str(e)))
    page.set_default_timeout(14000)
    el = page.locator

    def language(code):
        if el("html").get_attribute("lang") != code:
            el("#language").click()
        el(f'html[lang="{code}"] #home:not([inert])').wait_for()

    def snap(name):
        if media is not None:
            assert str(root.parent) not in el("body").inner_text()
            page.mouse.move(0, 0)
            page.screenshot(path=media / (name + ".png"))

    def click(selector):
        el(selector).click()

    def choose_example(task):
        click("#browseTasks")
        click(f"[data-example={task}]")
        el("#taskDialog").wait_for(state="hidden")
        el("#" + task + "Image:visible").evaluate("i=>i.decode()")

    def submit(operation, name=""):
        if name:
            el("#out").fill(name)
            page.wait_for_function(
                "name => document.getElementById('code').textContent.includes(name)",
                arg=name,
            )
        el("#start:enabled").wait_for()
        assert not errors, errors
        with page.expect_response(addr + "api/run") as req:
            click("#start")
        assert req.value.ok, req.value.text()
        recipe = req.value.request.post_data_json
        assert recipe["operation"] == operation, recipe
        page.wait_for_selector(
            '#job[data-kind="complete"],#job[data-kind="failed"],#error:visible',
            timeout=480000,
        )
        assert el("#job").get_attribute("data-kind") == "complete", (
            el("#job").inner_text(),
            el("#error").inner_text(),
        )
        el("#start:enabled").wait_for()
        print("Passed", operation, el("#job").inner_text().splitlines()[0], flush=True)

    try:
        page.goto(addr)
        ids = el("[id]").evaluate_all("items=>items.map(n=>n.id)")
        assert len(ids) == len(set(ids)), {i for i in ids if ids.count(i) > 1}
        for code, suffix in (("zh-CN", ".zh-CN"), ("en", "")):
            language(code)
            el("#nativeNotice").wait_for(state="hidden")
            assert el("[data-tool]").count() == 8
            click("#browseTasks")
            find = el("#findTask")
            find.fill("双臂")
            assert set(
                el("[data-example]:visible").evaluate_all(
                    "els=>els.map(e=>e.dataset.example)"
                )
            ) == {"panda", "tower", "TwoArmLift"}
            find.fill("Panda wrist")
            assert set(
                el("[data-example]:visible").evaluate_all(
                    "els=>els.map(e=>e.dataset.example)"
                )
            ) == {"panda", "Stack", "PickPlaceCan", "TwoArmLift"}
            if media:
                snap("search" + suffix)
            find.fill("nonexistent")
            assert el("[data-example]:visible").count() == 0
            find.press("Escape")
            assert el("#taskDialog").is_visible() and find.input_value() == ""
            find.fill("Isaac stack")
            find.press("Enter")
            el("#taskDialog").wait_for(state="hidden")
            assert el("#towerImage").is_visible()
            page.keyboard.press("/")
            find.wait_for()
            find.fill("无人机")
            find.press("Enter")
            assert el("#flightImage").is_visible()
            assert not list(root.glob("flight*"))
            for sim, tasks in (
                ("isaac", ["panda", "tower", "desk"]),
                (
                    "mujoco",
                    [
                        "reach",
                        "relay",
                        "insert",
                        "catch",
                        "dial",
                        "tilt",
                        "slalom",
                        "flight",
                        "crane",
                        "flywheel",
                        "orbit",
                        "push",
                    ],
                ),
            ):
                click(f"[data-engine={sim}]")
                click("#browseTasks")
                assert el("[data-example]:visible").count() == len(tasks)
                assert el("#taskGallery button.on:visible").count() == 1
                if sim == "mujoco" and media is not None:
                    el("#taskGallery img").evaluate_all(
                        "images => Promise.all(images.map(i => i.decode()))"
                    )
                    snap("chooser" + suffix)
                if code == "en":
                    assert not re.search("[一-龥]", el("#taskDialog").inner_text())
                page.keyboard.press("Escape")
                for task in tasks:
                    choose_example(task)
            click("#previousTask")
            assert el("#reachImage").is_visible()
            click("#nextTask")
            assert el("#pushImage").is_visible()
            if code == "en":
                assert not re.search("[一-龥]", el("#home").inner_text())
            snap("studio" + suffix)
            for w in [320, 390, 768, 1070]:
                page.set_viewport_size({"width": w, "height": 850})
                assert page.evaluate(
                    "document.documentElement.scrollWidth<=innerWidth"
                ), w
                click("#browseTasks")
                assert el("#taskDialog").evaluate("d=>d.scrollWidth<=d.clientWidth")
                assert el("#taskGallery img").evaluate_all(
                    "async images=>{await Promise.all(images.map(i=>i.decode()));return images.every(i=>i.naturalWidth>0)}"
                )
                click("#dismissTasks")
            page.set_viewport_size({"width": 1400, "height": 900})
            choose_example("tilt")
            click("[data-tool=controls]")
            el("#start:enabled").wait_for()
            assert [
                i.input_value() for i in el("#targetRows input[type=text]").all()
            ] == ["roll", "pitch"]
            click('[data-tab="json"]')
            page.wait_for_function(
                "() => document.getElementById('code').textContent.includes('tilt')"
            )
            snap("controls" + suffix)
            click('[data-tab="cli"]')
            click("#homeBtn")
        click("[data-engine=isaac]")
        choose_example("tower")
        click("#exampleLaunch")
        el("#start:enabled").wait_for()
        assert "--variant tower" in el("#code").inner_text()
        assert "--controls" not in el("#code").inner_text()
        click("#homeBtn")
        choose_example("desk")
        click("#exampleLaunch")
        el("#preset").select_option("compact")
        el('#code:has-text("--preset compact")').wait_for()
        assert el("#previewSet").is_hidden()
        el("#finishCameras .later").first.click()
        el("#finishCameras .orderTools button").last.click()
        el('#code:has-text("--camera left")').wait_for()
        el("#preset").select_option("batch")
        el('#code:has-text("--preset batch")').wait_for()
        assert el("#code").inner_text().count("--camera ") == 1
        el("#preset").select_option("low-vram")
        el("#cam-high").select_option("policy")
        el("#preset").select_option("compact")
        el('#error:has-text("Compact")').wait_for()
        assert el("#start").is_disabled()
        assert el("#cam-high").input_value() == "policy"
        el("#cam-high").select_option("deferred")
        el('#code:has-text("--preset compact")').wait_for()
        el("#preset").select_option("low-vram")
        click("[data-op=doctor]")
        click("#micrave summary")
        assert el("#micrave code").inner_text() == "s2h micrave"
        assert el("#job").is_hidden()
        click("#homeBtn")
        click("[data-engine=mujoco]")
        for task, metric in (
            ("insert", "Gripper released"),
            ("catch", "3/3"),
            ("slalom", "Parking error"),
            ("flight", "Rings passed 2/2"),
            ("crane", "Final peak sway"),
            ("orbit", "Peak tracking error"),
            ("flywheel", "Peak tilt in final second"),
        ):
            choose_example(task)
            click("#exampleLaunch")
            if task not in ("insert", "catch"):
                assert el("#motionSteps").input_value() == "250"
                assert el("#motionHz").input_value() == "25"
            if task == "insert":
                el("#captureCameras .later").first.click()
                el('#code:has-text("--camera=top")').wait_for()
            submit("collect", task)
            assert metric in el("#job").inner_text(), el("#job").inner_text()
            if task == "insert":
                cameras = json.loads((root / task / "manifest.json").read_bytes())[
                    "scene"
                ]["cameras"]
                assert [v["id"] for v in cameras] == ["top", "overview", "wrist"]
                click('#follow button:has-text("Training windows")')
                el('#code:has-text("s2h windows")').wait_for()
                assert el("#outputBlock").is_hidden()
                submit("windows")
                assert "Train 71" in el("#jobBody").inner_text()
                click('#follow button:has-text("Set up export")')
                el("#outputBlock").wait_for()
                el("#imageHistory").check()
                el('#code:has-text("--image-history")').wait_for()
                submit("windows", "insert-windows")
                assert (root / "insert-windows/windows.npz").is_file()
                split = json.loads((root / "insert-windows/windows.json").read_bytes())
                assert split["image_history"] and split["train"] == 70
                click("#homeBtn")
                click("[data-tool=inspect]")
                el("#source").select_option("insert")
                click("#viewContacts")
                assert el("#toolSource").input_value() == "insert"
                el("#minForce").fill("0.05")
                el('#code:has-text("--min-force 0.05")').wait_for()
                submit("contacts", "grip")
                assert len((root / "grip/ticks.csv").read_text().splitlines()) == 81
                click('#follow button:has-text("Open timeline")')
                view = page.frame_locator("#report")
                view.locator('#lanes[data-ready="true"]').wait_for()
                assert view.locator(".lane").count() >= 3
                assert " N" in view.locator("#value").inner_text()
                t = view.locator("#scrub").input_value()
                view.locator("#next").click()
                assert int(view.locator("#scrub").input_value()) > int(t)
                view.locator("#prev").click()
                assert view.locator("#scrub").input_value() == t
                view.locator("#language").click()
                assert view.locator("h1").inner_text() == "接触时间线"
                if media:
                    view.locator("body").screenshot(path=media / "grip.png")
                click("#hideViewer")
                click("#homeBtn")
                click("[data-tool=extract]")
                el("#toolSource").select_option("insert")
                assert el("#mediaPick").is_hidden()
                el("#extractImages").check()
                if video:
                    el("#extractVideo").check()
                assert "one camera" in el("#mediaExportHint").inner_text()
                assert el("#exportCameras input:checked").count() == 3
                for name in ("overview", "top"):
                    el(f'#exportCameras input[value="{name}"]').uncheck()
                el('#code:has-text("--camera=wrist")').wait_for()
                click('[data-tab="json"]')
                el('#code:has-text("wrist")').wait_for()
                assert json.loads(el("#code").text_content())["cameras"] == ["wrist"]
                snap("wrist-export")
                click('[data-tab="cli"]')
                submit("extract", "wrist-only")
                clips = root / "wrist-only"
                info = json.loads((clips / "columns.json").read_bytes())
                assert info["image_source"] == "mujoco_state"
                assert info["cameras"] == ["wrist"]
                assert len(list(clips.glob("images/*/*.jpg"))) == 80
                assert not list(clips.rglob("*.hdf5"))
                if video:
                    assert [p.name for p in clips.glob("*.mp4")] == ["wrist.mp4"]
                    assert info["mp4"]["clips"][0]["samples"] == 80
            if task == "flight":
                click('#follow button:has-text("Motion path")')
                assert el("#toolSource").input_value() == "flight"
                assert el("#traceTarget").input_value() == "flight"
                assert el("#traceVideo").is_hidden()
                submit("trace", "flight-object")
                click('#follow button:has-text("Open path")')
                plot = page.frame_locator("#report")
                canvas = plot.locator('#path[data-ready="true"]')
                canvas.wait_for()
                assert plot.locator("#name").inner_text() == "flight"
                frame = int(plot.locator("#frame").inner_text())
                plot.locator("#pin").click()
                canvas.press("Shift+ArrowRight")
                assert int(plot.locator("#frame").inner_text()) == frame + 10
                direct = float(plot.locator("#straight").inner_text().split()[0])
                length = float(plot.locator("#distance").inner_text().split()[0])
                assert length >= direct > 0
                plot.locator("#metric").select_option("6")
                plot.locator('[data-view="xz"]').click()
                plot.locator("#language").click()
                assert int(plot.locator("#frame").inner_text()) == frame + 10
                assert plot.locator("#pin").inner_text() == "清除"
                plot.locator("#language").click()
                if media:
                    assert str(root.parent) not in plot.locator("body").inner_text()
                    plot.locator("body").screenshot(path=media / "path.png")
                click("#hideViewer")
                el("#traceTarget").select_option(label="Body · quadrotor")
                el("#traceVideo").wait_for()
                if video:
                    el("#traceCamera").select_option("chase")
                    el("#traceTail").fill("18")
                    el('#code:has-text("--tail=18")').wait_for()
                assert "--body=quadrotor" in el("#code").inner_text() or not video
                submit("trace", "flight-body")
                if video:
                    assert (root / "flight-body/trace.mp4").stat().st_size > 2000
                for item in ("flight-body", "flight-object"):
                    assert (
                        len((root / item / "path.csv").read_text().splitlines()) == 126
                    )
                assert (root / "flight-body/path.csv").read_bytes() == (
                    root / "flight-object/path.csv"
                ).read_bytes()
            click("#homeBtn")
        choose_example("dial")
        click("#exampleLaunch")
        el("#start:enabled").wait_for()
        assert "--task dial" in el("#code").inner_text()
        el("#motionHz").fill("5")
        submit("collect", "dial")
        assert "Angle error" in el("#job").inner_text()
        assert (root / "dial" / "trajectory.hdf5").is_file()
        click('#follow button:has-text("Measure a frame")')
        assert el("#toolSource").input_value() == "dial"
        assert el("#snapshotFrame").get_attribute("max") == "19"
        el("#toolSource").select_option("insert")
        assert el("#snapshotFrame").get_attribute("max") == "79"
        el("#snapshotCamera").select_option("wrist")
        el("#snapshotFrame").fill("43")
        el("#pointCloud").check()
        assert el("#frameSlider").input_value() == "43"
        page.wait_for_function(
            "() => document.getElementById('code').textContent.includes('--cloud')"
        )
        code = el("#code").inner_text()
        assert "snapshot" in code and "--frame 43" in code and "wrist" in code
        submit("snapshot", "sample")
        shot = json.loads((root / "sample/frame.json").read_bytes())
        assert shot["camera"] == "wrist" and shot["frame"] == 43
        assert shot["points"] > 0 and (root / "sample/cloud.ply").is_file()
        assert (root / "sample/index.html").is_file()
        click("#follow button:first-child")
        pixel = page.frame_locator("#report")
        target = pixel.locator('#photo[data-ready="true"]')
        target.wait_for()
        assert pixel.locator("h1").inner_text() == "Pixel inspector"
        assert pixel.locator("#z").inner_text().endswith("mm")
        target.focus()
        page.keyboard.press("Enter")
        for _ in range(2):
            page.keyboard.press("Shift+ArrowRight")
        page.keyboard.press("Enter")
        pixel.locator("#b").wait_for()
        distance = pixel.locator("#distance").inner_text()
        assert float(distance.split()[0]) > 0
        for layer in ("depth", "bodies", "rgb"):
            pixel.locator(f'[data-layer="{layer}"]').click()
            pixel.locator("#layer").evaluate("i=>i.decode()")
            assert pixel.locator("#distance").inner_text() == distance
        pixel.locator("#language").click()
        assert pixel.locator("h1").inner_text() == "像素信息"
        assert pixel.locator("#distance").inner_text() == distance
        pixel.locator("#clear").click()
        assert pixel.locator("#a").is_hidden()
        click("#hideViewer")
        click("#backToRender")
        assert el("#source").input_value() == "insert"
        click("#measureFrame")
        assert el("#toolSource").input_value() == "insert"
        click("#homeBtn")
        el("#recent button").first.wait_for()
        click("[data-tool=replay]")
        assert el("#toolSource").input_value() == "dial"
        submit("replay", "replayed")
        assert (root / "replayed" / "action-replay.json").is_file()
        click("#homeBtn")
        choose_example("tilt")
        click("[data-tool=scene]")
        el("#toolPreview").check()
        submit("scene", "maze")
        assert (root / "maze" / "controls.csv").is_file()
        assert len(list((root / "maze").glob("*.jpg"))) == 3
        click("#follow button:first-child")
        el("#toolSource:visible").wait_for()
        assert el("#toolSource").input_value() == "maze"
        assert el("#toolTask").input_value() == "tilt"
        submit("controls", "maze-trial")
        assert (root / "maze-trial" / "trajectory.hdf5").is_file()
        el("#follow button").last.click()
        el("#source").wait_for()
        assert el("#source").input_value() == "maze-trial"
        click("#renderOptions summary")
        el("#fastPreview").check()
        el('#code:has-text("--preset preview")').wait_for()
        assert "512" in el("#reuseHint").inner_text()
        el("#autoRender").check()
        el("#renderWidth").fill("160")
        el("#cameras .later").first.click()
        el('#code:has-text("--width 160")').wait_for()
        assert "--preset auto" in el("#code").inner_text()
        assert "160 × 120" in el("#camSize").inner_text()
        submit("render", "maze-rgb")
        assert (root / "maze-rgb" / "render.json").is_file()
        for code, suffix in (("en", ""), ("zh-CN", ".zh-CN")):
            if code == "zh-CN":
                click("#homeBtn")
                language(code)
                click("[data-tool=inspect]")
                el("#source").select_option("maze-rgb")
                submit("inspect")
            click('[data-tab="json"]')
            el("#follow button").first.click()
            view = page.frame_locator("#report")
            view.locator("#sample").wait_for()
            page.wait_for_timeout(350)
            if view.locator("html").get_attribute("lang") != code:
                view.locator("#language").click()
                view.locator(f'html[lang="{code}"] #sample').wait_for()
            for _ in range(9):
                view.locator("#next").click()
            page.wait_for_timeout(300)
            snap("inspect" + suffix)
            click("#hideViewer")
        click("#homeBtn")
        click("[data-tool=extract]")
        el("#toolSource").select_option("maze-rgb")
        el("#extractImages").check()
        assert el("#exportCameras input:checked").count() == 3
        assert "已有图像" in el("#mediaExportHint").inner_text()
        if video:
            el("#extractVideo").check()
        el("#tableFormat").select_option("csv")
        submit("extract", "data")
        info = json.loads((root / "data" / "columns.json").read_bytes())
        assert info["samples"] == 80 and info["format"] == "csv"
        assert info["image_source"] == "render"
        assert len(list((root / "data").glob("images/*/*.jpg"))) == 240
        if video:
            assert len(list((root / "data").glob("*.mp4"))) == 3
            check_clips(browser, root / "data", media)
            check_clips(browser, root / "wrist-only")
        click("#homeBtn")
        click("[data-engine=isaac]")
        click("[data-tool=scene]")
        submit("scene", "panda-plan")
        assert (
            len((root / "panda-plan" / "controls.csv").read_text().splitlines()) == 1201
        )
        assert not errors, errors
        # Simulate a library refresh that has received its data but finishes
        # decoding only after the user closes Studio.
        click("#homeBtn")
        page.evaluate("""() => {
          const fetch = window.fetch;
          const held = new Promise(resolve => {window.resumeList = resolve;});
          window.fetch = async (...args) => {
            const response = await fetch(...args);
            if (!args[0].endsWith("/list")) return response;
            const data = await response.json();
            window.listReady = true;
            await held;
            return new Response(JSON.stringify(data));
          };
          window.refreshed = document.getElementById("homeRefresh").onclick();
        }""")
        page.wait_for_function("() => window.listReady")
        click("#exit")
        el("#studioClosed h2").wait_for()
        page.keyboard.press("/")
        page.evaluate("""async () => {
            window.resumeList();
            await window.refreshed;
            Object.defineProperty(document, "hidden", {value:true, configurable:true});
            document.dispatchEvent(new Event("visibilitychange"));
        }""")
        assert not errors, errors
        page.close()
    except Exception:
        print(errors, el("body").inner_text()[-800:], flush=True)
        page.screenshot(path=".work/toolbox-failure.png", full_page=True)
        raise


def check_bound_model(browser, exe, folder, model):
    """Select a keyframe and move the client's own actuators without typing names."""
    with studio_server(exe, folder, "--model", str(model)) as addr:
        page = browser.new_page(viewport={"width": 1210, "height": 880}, locale="en-US")
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(addr + "#en")
        el = page.locator
        el("#toolTask:visible").wait_for()
        assert el("#toolTask").input_value() == ":model"
        el("#mjKey").select_option("home")

        def submit(name):
            el("#out").fill(name)
            el(f'#code:has-text("{name}")').wait_for()
            with page.expect_response(addr + "api/run") as req:
                el("#start:enabled").click()
            assert req.value.ok
            submitted = req.value.request.post_data_json
            assert submitted["keyframe"] == "home" and "model_sha256" in submitted
            assert str(model) not in json.dumps(submitted)
            el('#job[data-kind="complete"], #job[data-kind="failed"]').wait_for(
                timeout=90000
            )
            assert el("#job").get_attribute("data-kind") == "complete", el(
                "#job"
            ).inner_text()

        submit("custom-inventory")
        el('#follow button:has-text("Set actuator targets")').click()
        control = el("#targetRows select").first
        assert control.input_value() == "roll"
        assert el("#mjKey").input_value() == "home"
        el("#targetRows input").first.fill("9")
        el('#error:visible:has-text("actuator range")').wait_for()
        assert el("#start").is_disabled()
        el("#targetRows input").first.fill("0.15")
        el("#newTarget").click()
        assert el("#targetRows select").last.input_value() == "pitch"
        assert el("#newTarget").is_disabled()
        el("#targetRows input").last.fill("0.10")
        el("#motionSteps").fill("20")
        el('#code:has-text("--target=roll=0.15")').wait_for()
        assert el(".targetRange").first.inner_text().startswith("Input range")
        submit("custom-drive")
        assert (folder / "custom-drive" / "trajectory.hdf5").is_file()
        assert not errors, errors
        page.click("#exit")
        page.close()
        print(
            "Bound MJCF, keyframe, actuator ranges and control job passed", flush=True
        )


def check_bound_stage(browser, exe, folder):
    """Inspect a USD in Studio without redirecting capture to a sample robot."""
    stage = folder.parent / "lab.usda"
    stage.write_text(
        '#usda 1.0\n(\n upAxis = "Z"\n metersPerUnit = 1\n)\n'
        'def Xform "Lab" {\n def Camera "Top" {}\n def Camera "Side" {}\n}\n',
        encoding="utf-8",
    )
    before = stage.read_bytes()
    with studio_server(exe, folder, "--scene", str(stage)) as addr:
        page = browser.new_page(viewport={"width": 1210, "height": 880}, locale="en-US")
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(addr + "#en")
        el = page.locator
        el("#toolTask:visible").wait_for()
        assert el("#toolTask").input_value() == ":stage"
        el("#out").fill("lab-info")
        el('#code:has-text("lab-info")').wait_for()
        with page.expect_response(addr + "api/run") as req:
            el("#start:enabled").click()
        assert req.value.ok
        data = req.value.request.post_data_json
        assert "stage_sha256" in data and "variant" not in data
        assert str(stage) not in json.dumps(data)
        el('#job[data-kind="complete"], #job[data-kind="failed"]').wait_for(
            timeout=90000
        )
        assert el("#job").get_attribute("data-kind") == "complete", el(
            "#job"
        ).inner_text()
        assert not el("#follow button").count()
        el("#toolResult details").first.locator("summary").click()
        assert (
            "Side" in el(".sceneList").inner_text()
            and "Top" in el(".sceneList").inner_text()
        )
        el("#toolResult .hostHelp summary").click()
        assert "s2h ui --host my_scene.py" in el("#toolResult").inner_text()
        assert stage.read_bytes() == before
        assert (folder / "lab-info/cameras.json").is_file()
        assert not (folder / "lab-info/controls.csv").exists()
        assert not errors, errors
        page.click("#exit")
        page.close()
        print("Bound USD, camera inventory and script handoff passed", flush=True)


def check_cli_run(browser, exe, folder):
    """Open a CLI example with two nested sources and run a saved path recipe."""
    run = folder / "orbit"
    subprocess.run(
        [exe, "-m", "sim2hand", "example", "orbit", "--camera", "board", "--out", run],
        check=True,
        capture_output=True,
    )
    assert (run / "path/index.html").is_file()
    with studio_server(exe, folder) as addr:
        page = browser.new_page(viewport=dict(width=1260, height=840), locale="en-US")
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(12000)
        page.goto(addr)
        el = page.locator
        row = el('.homeRow:has-text("orbit/state")')
        row.wait_for()
        assert el('.homeRow:has-text("orbit/rgb")').is_visible()
        for width in (320, 390, 768, 1260):
            page.set_viewport_size(dict(width=width, height=840))
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        row.locator('button:has-text("Path")').click()
        el("#start:enabled").wait_for()
        assert el("#toolSource").input_value() == "orbit/state"
        assert "/" not in el("#out").input_value()
        assert "s2h trace" in el("#code").inner_text()
        el("#toolSource").select_option("orbit/rgb")
        el('#code:has-text("orbit-rgb-path")').wait_for()
        el("#homeBtn").click()
        recipe = dict(
            schema="s2h.recipe.v1",
            operation="trace",
            source="orbit/rgb",
            object="ball",
            segment=0,
            out="test-path",
        )
        el("#file").set_input_files(
            {
                "name": "path.json",
                "mimeType": "application/json",
                "buffer": json.dumps(recipe).encode(),
            }
        )
        el('#code:has-text("test-path")').wait_for()
        assert el("#traceSegment").input_value() == "0"
        assert el("#traceTarget").input_value() == "ball"
        assert el("#job").is_hidden()
        with page.expect_response(addr + "api/run") as req:
            el("#start:enabled").click()
        assert req.value.request.post_data_json == recipe
        el('#job[data-kind="complete"]').wait_for(timeout=60000)
        assert (run / "path/path.csv").read_bytes() == (
            folder / "test-path/path.csv"
        ).read_bytes()
        assert not errors, errors
        page.click("#exit")
        page.close()
    print("CLI state, RGB, path recipes and Studio CSV parity passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--media", type=Path, help="Directory for bilingual Studio screenshots"
    )
    parser.add_argument("--video", action="store_true", help="Also check FFmpeg export")
    parser.add_argument(
        "--usd", action="store_true", help="Also check a local USD with OpenUSD"
    )
    args = parser.parse_args()
    if args.media:
        args.media.mkdir(exist_ok=True, parents=True)
    exe = os.getenv("S2H_TEST_PYTHON", sys.executable)
    root = Path(".work")
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp, sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=os.getenv("S2H_BROWSER"),
            headless=True,
            args=["--disable-gpu"],
        )
        folder = Path(tmp).resolve() / "runs"
        with studio_server(exe, folder) as addr:
            check(browser, addr, folder, args.media, args.video)
        check_cli_run(browser, exe, folder.parent / "examples")
        check_bound_model(
            browser, exe, folder.parent / "custom", folder / "maze/model.xml"
        )
        if args.usd:
            check_bound_stage(browser, exe, folder.parent / "usd")
        browser.close()
    print("Studio simulation tools passed")


if __name__ == "__main__":
    main()
