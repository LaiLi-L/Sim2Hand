"""Browser integration test. Pass --isaac to run a real local capture and render."""

from __future__ import annotations
import argparse
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from playwright.sync_api import sync_playwright


def check_timing(page):
    """Compare scheduled post-step IDs, including a fractional sample rate."""
    el = page.locator
    assert el("#tickId").inner_text() == "#2"
    el("#cycle").press("End")
    assert el("#cycleId").inner_text() == "#59"
    assert el("#tickId").inner_text() == "#179"
    assert el("#sampleTime").inner_text() == "3.0000 s"
    el("#prevSample").click()
    assert el("#tickId").inner_text() == "#176"
    assert page.evaluate("""() => {
        const hz = document.getElementById("hz");
        hz.value = "7.3";
        hz.dispatchEvent(new Event("input", {bubbles: true}));
        return ["copy", "download", "start"].every(id => document.getElementById(id).disabled);
    }""")
    el('#recordRate:has-text("7.3 Hz")').wait_for()
    assert el("#targetTime").inner_text() == "0.1370 s"
    assert el("#sampleTime").inner_text() == "0.1500 s"
    assert el("#tickId").inner_text() == "#8"
    el("#cycle").press("End")
    assert el("#tickId").inner_text() == "#172"
    el("#hz").fill("20")
    el('#recordRate:has-text("20 Hz")').wait_for()
    el("[data-tab=cli]").press("ArrowRight")
    assert "execute(" in el("#code").text_content()
    el("#expandCode").click()
    assert el("#timing").is_hidden() and el("#code").is_visible()
    page.keyboard.press("Escape")
    assert el("#timing").is_visible()
    el("[data-tab=python]").press("Home")
    assert el("#code").inner_text().startswith("s2h demo --backend cpu")


def check_starter(page):
    """Use the CPU follow-up without touching the real clipboard or running a host."""
    el = page.locator
    el('#follow button:has-text("接入自己的脚本")').click()
    assert el("#hostHelp[open] summary").evaluate("e => e === document.activeElement")
    commands = el("#hostHelp code").all_text_contents()
    el("#start:enabled").wait_for()
    page.screenshot(path=".work/studio-starter.png")
    assert commands == [
        "s2h init --out quickstart",
        "s2h preflight quickstart/cameras.json --mount pusher",
        "s2h ui --host quickstart/isaac.py",
        "python quickstart/mujoco.py --out runs/arm",
        "s2h inspect runs/arm --html runs/arm/report.html",
    ]
    page.evaluate("""() => Object.defineProperty(navigator, "clipboard", {
        configurable: true, value: {writeText: async text => {window.copied = text}}
    })""")
    for i, command in enumerate(commands):
        el("#hostHelp button").nth(i).click()
        assert page.evaluate("window.copied") == command
    page.evaluate("""() => {
        navigator.clipboard.writeText = async () => {throw Error('denied')};
    }""")
    el("#hostHelp button").first.click()
    assert page.evaluate("getSelection().toString()") == commands[0]
    page.evaluate("delete navigator.clipboard")
    el("#hostHelp summary").click()


def check_probe_plan(page, folder):
    """Keep mandatory inputs and the capture rate through a probe recipe round trip."""
    el = page.locator
    el("#hz").fill("20")
    el("#probePlan").click()
    assert el("#probe").is_checked()
    el('#camHint.warn:has-text("必须实时")').wait_for()
    assert el("#targetHz").input_value() == "20"
    assert "20 Hz" in el("#stats").inner_text()
    assert "俯视" in el("#camHint").inner_text()
    assert "s2h launch sim2hand.json" in el("#code").inner_text()
    assert "sim2hand.json" in el("#codeNote").inner_text()
    with page.expect_download() as event:
        el("#download").click()
    target = folder / "probe-recipe.json"
    event.value.save_as(target)
    recipe = json.loads(target.read_bytes())
    assert recipe["target_hz"] == 20 and recipe["variant"] == "panda"
    assert set(recipe["config"]) == {"cameras", "consumers"}
    assert recipe["config"]["consumers"]["high"] == ["policy", "training"]
    el("#cam-high").select_option("deferred")
    el('#code:has-text("--probe-scene")').wait_for()
    for flag in (
        "--target-hz 20",
        "--reserve-mib 2304",
        "--variant panda",
        "--width 1280",
    ):
        assert flag in el("#code").inner_text()
    el("#file").set_input_files(target)
    el('#camHint.warn:has-text("必须实时")').wait_for()
    el("[data-tab=json]").click()
    assert json.loads(el("#code").inner_text()) == recipe
    el("[data-tab=cli]").click()
    el("#probe").uncheck()
    el("[data-op=collect]").click()
    el("#camHint.warn").wait_for()
    assert el("#hz").input_value() == "20"
    assert el("#cam-high").input_value() == "policy"
    assert el("#out").input_value() == "draft with spaces"
    el("#hz").fill("5")


def check_render_editor(page, folder, addr):
    """Use CPU points for camera UI checks only. Never launch a Kit worker."""
    source = folder / "中文 演示 01"
    dry = folder / "Synthetic editor fixture"
    dry.mkdir()
    meta = json.loads((source / "manifest.json").read_bytes())
    assert meta["scene"]["synthetic"]
    meta["scene"].update(
        backend="isaac",
        profile="isaac_portable_v1",
        mounts=[],
        cameras=[
            dict(
                id=name,
                resolution=[320, 240],
                projection="pinhole",
                parent="world",
                offset=[x, 1, 1],
                look_at=[0, 0, 0],
                fx_px=240,
            )
            for name, x in (("front", 1), ("side", -1))
        ],
    )
    (dry / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    shutil.copyfile(source / "trajectory.hdf5", dry / "trajectory.hdf5")
    for i in range(4):
        (folder / f"catalog-{i}.h5").touch()
    previews = []
    page.on(
        "request",
        lambda req: previews.append(req.url)
        if req.url == addr + "api/framing"
        else None,
    )
    el = page.locator
    el("#refresh").click()
    el("#filter").fill("synthetic")
    assert el(".fileRow").count() == 1
    el("#probe").check()
    el("#cam-left").select_option("policy")
    el("#watchOptions > summary").click()
    el("#targetHz").fill("17")
    el('#stats:has-text("17 Hz")').wait_for()
    el("#probeSource").select_option(dry.name)
    el('#stats:has-text("20 Hz")').wait_for()
    assert el("#cameraBlock").is_hidden() and not el("#targetHz").input_value()
    el("[data-tab=json]").click()
    probe = json.loads(el("#code").inner_text())
    assert probe["source"] == dry.name
    assert not {"target_hz", "config", "variant", "width"} & probe.keys()
    # The status fixture exercises navigation, without claiming a real capture.
    page.evaluate(
        """name => status({state: "complete", result: {
        episode:name, wall_s:1, summary:{profile:"isaac_portable_v1", frames:60,
          decoded:60, image_layout:"recording", image_sources:{front:"live"}}}})""",
        dry.name,
    )
    assert "在线录制，待合并" in el("#jobBody").inner_text()
    assert "60 张图像" in el("#jobBody").inner_text()
    el('#follow button:has-text("补图并合并")').click()
    el("#framing").wait_for()
    assert el("#source").input_value() == dry.name
    el("[data-tab=cli]").click()
    el('#code:has-text("--preset serial")').wait_for()
    assert len(previews) == 1
    el("#renderOptions summary").click()
    assert el("#fastPreviewField").is_hidden()
    el("#reuse").check()
    el('#code:has-text("--preset reuse")').wait_for()
    el("#out").fill("Preview only")
    el('#code:has-text("Preview only")').wait_for()
    assert len(previews) == 1, "Changing output or worker mode reread the trajectory"
    el("#optics > summary").click()
    el("[data-scale='2']").click()
    el('#frameSpecs:has-text("640")').wait_for()
    assert len(previews) == 2
    el("#cam-side").uncheck()
    el('#stats:has-text("60")').wait_for()
    el("#start:enabled").wait_for()
    el("[data-tab=json]").click()
    recipe = json.loads(el("#code").inner_text())
    assert recipe["render_preset"] == "reuse" and recipe["cameras"] == ["front"]
    assert recipe["view_changes"]["front"]["resolution"] == [640, 480]
    el("[data-op=collect]").click()
    el("[data-op=render]").click()
    el('#code:has-text("Preview only")').wait_for()
    el("#start:enabled").wait_for()
    assert json.loads(el("#code").inner_text()) == recipe
    with page.expect_download() as event:
        el("#download").click()
    target = folder / "render-recipe.json"
    event.value.save_as(target)
    assert json.loads(target.read_bytes()) == recipe
    el("#serial").check()
    el('#chip:has-text("SERIAL")').wait_for()
    el("#file").set_input_files(target)
    el('#chip:has-text("REUSE")').wait_for()
    assert el("#reuse").is_checked()
    assert json.loads(el("#code").inner_text()) == recipe
    assert not (folder / "Preview only").exists()


def check_presets(browser, addr):
    """Loading a built-in preset must preserve its camera order without starting a job."""
    page = browser.new_page(locale="en-US", viewport=dict(width=1320, height=850))
    page.goto(addr)
    page.wait_for_selector("#home:not([inert])")
    page.select_option("#homeSetup", "flight-rig")
    page.wait_for_function("() => prepared?.recipe?.out === 'flight-rig'")
    presets = json.loads(
        (
            Path(__file__).resolve().parents[1] / "src/sim2hand/profiles/setups.json"
        ).read_text(encoding="utf-8")
    )
    assert page.locator("#quickSetup option").count() == 1 + len(presets)
    jobs = []
    page.on(
        "request", lambda r: jobs.append(r.url) if r.url.endswith("/api/run") else None
    )
    for name, item in presets.items():
        recipe = item["recipe"]
        if not page.locator("#quickSetup").is_visible():
            page.click("[data-op=collect]")
        page.select_option("#quickSetup", name)
        page.wait_for_function("name => prepared?.recipe?.out === name", arg=name)
        current = page.evaluate("prepared.recipe")
        for key, value in recipe.items():
            if key == "config":
                for field, expected in value.items():
                    actual = current["config"][field]
                    if field == "cameras":
                        assert all(actual[k] == v for k, v in expected.items())
                    else:
                        assert actual == expected, (name, field, actual, expected)
            else:
                assert current[key] == value, (name, key, current[key], value)
        assert page.locator("#start").is_enabled()
    assert not jobs
    page.close()


def check(browser, addr, folder, media=None):
    page = browser.new_page(
        viewport=dict(width=1340, height=930), accept_downloads=True, locale="zh-CN"
    )
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    rejected = []

    def check_response(response):
        if response.status < 400:
            return
        if response.status == 400 and response.url == addr + "api/plan":
            recipe = response.request.post_data_json
            if recipe.get("out") == "../unsafe":
                rejected.append("invalid output")
                return
        errors.append(f"HTTP {response.status} at {response.url}")

    page.on("response", check_response)
    page.on(
        "console",
        lambda msg: errors.append(msg.text[:260])
        if msg.type == "error" and not msg.text.startswith("Failed to load resource:")
        else None,
    )
    page.set_default_timeout(18000)
    page.goto(addr)
    page.wait_for_selector("#home:not([inert])")
    page.locator("#exampleCPU").click()
    page.wait_for_selector("#start:enabled")
    assert page.locator("#stats").inner_text().find("60") >= 0
    assert page.locator("#code").inner_text().startswith("s2h demo --backend cpu")
    logo = page.locator('.brand svg[aria-label="Sim2Hand"]')
    assert logo.get_attribute("viewBox") == "0 0 325 64"
    assert logo.evaluate(
        "el => Math.abs(el.clientWidth/el.clientHeight - 325/64) < 0.05"
    )
    assert page.locator('link[rel="icon"][href^="data:image/svg+xml"]').count() == 1
    page.screenshot(path=".work/studio-cpu.png")
    check_timing(page)
    page.locator('[data-backend="isaac"]').click()
    page.wait_for_selector("#start:enabled")
    views = page.locator("#views")
    assert views.is_visible() and page.locator("#reference").is_visible()
    assert page.locator("#drawing").is_hidden()
    page.locator("#toggleTiming").click()
    assert page.locator("#tickId").inner_text() == "#11"
    page.locator("#toggleTiming").click()
    assert views.is_visible()
    assert views.locator("img").evaluate_all(
        "async imgs=>{await Promise.all(imgs.map(i=>i.decode()));return imgs.length===4 && imgs.every(i=>i.naturalWidth>=320)}"
    )
    for view in ("left", "right", "high", "preview"):
        views.locator(f'[data-angle="{view}"]').click()
        active = views.locator('[aria-pressed="true"]')
        assert active.get_attribute("data-angle") == view
        assert active.bounding_box()["width"] > views.bounding_box()["width"] * 0.95
    page.locator('[data-op="render"]').click()
    page.wait_for_selector("#emptyPlan")
    assert not views.is_visible() and not page.locator("#reference").is_visible()
    assert page.locator("#drawing").is_hidden()
    page.click("#captureFirst")
    page.wait_for_selector("#views")
    page.wait_for_selector("#start:enabled")
    assert "--preset low-vram" in page.locator("#code").inner_text()
    assert "--variant panda" in page.locator("#code").inner_text()
    assert page.locator("#steps").input_value() == "1200"
    page.select_option("#variant", "desk")
    page.wait_for_selector('#code:not(:has-text("--variant panda"))')
    assert page.locator("#steps").input_value() == "420"
    page.locator("#steps").fill("600")
    page.select_option("#variant", "panda")
    page.wait_for_selector('#code:has-text("--steps 600")')
    assert page.locator("#out").input_value() == "panda-handover"
    page.locator("#steps").fill("1200")
    page.locator("#advanced summary").click()
    page.locator("#savePreview").check()
    page.wait_for_selector('#code:has-text("--save-preview")')
    page.locator("#hz").fill("10")
    page.wait_for_selector('#previewWarning:has-text("200")')
    assert "180" in page.locator("#previewWarning").inner_text()
    assert page.locator("#start").is_enabled()
    page.locator("#hz").fill("9")
    page.wait_for_selector('#stats:has-text("180")')
    assert page.locator("#previewWarning").is_hidden()
    page.locator("#hz").fill("5")
    page.locator("#savePreview").uncheck()
    page.locator("#advanced summary").click()
    assert page.locator("#start").bounding_box()["y"] < 890
    page.locator("#budgetBlock summary").click()
    page.locator("#reserve").fill("2304")
    page.locator("#disk").fill("8192")
    page.wait_for_selector('#code:has-text("--reserve-mib 2304")')
    assert "--disk-mib 8192" in page.locator("#code").inner_text()
    page.locator("#budgetBlock summary").click()
    page.select_option("#width", "1280")
    page.wait_for_selector('#code:has-text("--width 1280")')
    assert "1280 × 960" in page.locator("#camSize").inner_text()
    page.locator("#cam-high").select_option("policy")
    page.wait_for_selector("#camHint.warn")
    assert "s2h launch sim2hand.json" in page.locator("#code").inner_text()
    assert "1 / 3" in page.locator("#stats").text_content()
    assert "100" in page.locator("#liveCount").inner_text()
    assert "200" in page.locator("#laterCount").inner_text()
    page.locator("#out").fill("draft with spaces")
    check_probe_plan(page, folder)
    page.locator("#out").fill("panda-handover")
    page.wait_for_selector("#start:enabled")
    page.locator('[data-tab="python"]').click()
    page.screenshot(path=".work/studio-isaac.png", full_page=True)

    def snapshot(filename):
        if media is None:
            return
        page.locator('[data-tab="json"]').click()
        assert str(folder.parent) not in page.locator("body").inner_text()
        assert page.locator("#root").inner_text() == "runs"
        assert page.evaluate("""() => {
            const controls=document.querySelector('.actions').getBoundingClientRect();
            const form=document.querySelector('#form').getBoundingClientRect();
            return controls.left>form.right && controls.bottom<innerHeight;
        }""")
        page.screenshot(path=media / filename, full_page=True)
        page.locator('[data-tab="python"]').click()

    snapshot("studio-panda.zh-CN.png")
    page.locator("#hostHelp summary").click()
    page.locator("#language").click()
    page.wait_for_selector('html[lang="en"] #camHint.warn')
    assert page.locator("#import").inner_text().strip() == "Import recipe"
    assert page.locator("#refresh").inner_text().strip() == "Refresh"
    assert page.evaluate(
        """() => [0, 1, 2].map(n => [
            countLabel(n, " 路在线训练相机"), countLabel(n, " 路离线补图"),
            countLabel(n, " 个分段"), countLabel(n, " 行可导出")
        ])"""
    ) == [
        [
            "0 live training cameras",
            "0 offline views",
            "0 episodes",
            "0 exportable rows",
        ],
        ["1 live training camera", "1 offline view", "1 episode", "1 exportable row"],
        [
            "2 live training cameras",
            "2 offline views",
            "2 episodes",
            "2 exportable rows",
        ],
    ]
    assert not re.search(r"[\u4e00-\u9fff]", page.locator("main").inner_text())
    assert page.locator("#cam-high").input_value() == "policy"
    assert page.locator("#width").input_value() == "1280"
    assert page.locator("#disk").input_value() == "8192"
    assert "Live input" in page.locator("#camHint").text_content()
    assert "execute(" in page.locator("#code").text_content()
    page.wait_for_selector("#hostHelp[open] code")
    assert "Use your own script" in page.locator("#hostHelp").inner_text()
    page.locator("#hostHelp summary").click()
    snapshot("studio-panda.png")
    page.screenshot(path=".work/studio-en.png", full_page=True)
    page.locator("#hostHelp summary").click()
    for width, height in [
        (320, 568),
        (375, 812),
        (640, 780),
        (780, 800),
        (935, 780),
        (1024, 640),
        (1235, 720),
        (1360, 910),
    ]:
        page.set_viewport_size(dict(width=width, height=height))
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), (
            width,
            page.evaluate("document.documentElement.scrollWidth"),
        )
        assert page.locator("#start").evaluate("""button => {
            const r = button.getBoundingClientRect();
            return r.top >= 0 && r.bottom <= innerHeight &&
                button.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2));
        }"""), (width, height)
        if width == 375:
            page.locator("#hostHelp summary").click()
            page.screenshot(path=".work/studio-narrow.png", full_page=True)
            page.locator("#jump").click()
            assert page.locator("#sceneName").evaluate(
                "el => el === document.activeElement"
            )
            page.locator("[data-op=collect]").click()
    page.locator("#language").click()
    page.wait_for_selector('html[lang="zh-CN"] #camHint.warn')
    with page.expect_download() as info:
        page.locator("#download").click()
    path = folder / "recipe.json"
    info.value.save_as(path)
    assert json.loads(path.read_text(encoding="utf-8"))["config"]["consumers"][
        "high"
    ] == ["policy", "training"]
    page.locator('[data-backend="cpu"]').click()
    page.locator("#file").set_input_files(path)
    page.wait_for_selector("[data-backend=isaac].on")
    page.wait_for_selector("#start:enabled")
    assert page.locator("#cam-high").input_value() == "policy"
    imported = json.loads(path.read_text(encoding="utf-8"))
    assert imported["variant"] == "panda" and imported["steps"] == 1200
    assert imported["budget"] == {"reserve_mib": 2304, "disk_mib": 8192}
    uses = ["task", "policy", "training"]
    imported["config"]["consumers"]["high"] = uses
    path.write_text(json.dumps(imported), encoding="utf-8")
    page.locator("#file").set_input_files(path)
    page.wait_for_selector(
        '#cam-high option[value="imported"]:checked', state="attached"
    )
    page.wait_for_selector("#start:enabled")
    page.locator('[data-tab="json"]').click()
    assert (
        json.loads(page.locator("#code").inner_text())["config"]["consumers"]["high"]
        == uses
    )
    assert "1 / 3" in page.locator("#stats").inner_text()
    # An imported camera can already be live while serving multiple consumers.
    imported["config"]["cameras"].update(high="live", left="live", right="live")
    path.write_text(json.dumps(imported), encoding="utf-8")
    page.locator("#file").set_input_files(path)
    page.wait_for_selector('#stats:has-text("3 / 3")')
    page.wait_for_selector('#camHint.warn:has-text("俯视")')
    page.locator("#deferTraining").click()
    page.wait_for_selector('#stats:has-text("1 / 3")')
    assert page.locator("#deferTraining").is_hidden()
    config = json.loads(page.locator("#code").inner_text())["config"]
    assert config["consumers"]["high"] == uses
    assert config["cameras"] == dict(high="live", left="deferred", right="deferred")
    # An injected budget stop checks routing only. It never launches Isaac.
    page.locator('[data-op="doctor"]').click()
    page.evaluate("""() => status({state: "complete",recipe: {width:640, variant:"panda"},
        result: {wall_s: 0,doctor: {source: "synthetic-probe",gpu: [],free_disk_mib: 10000,
           levels:[{stage:"one",free_mib:4900}],gate:{free_mib:4900,margin_mib:600,disk_mib:10000},
           reserve:4608,disk:4096,status:"budget_stop",stop:"two"}}})""")
    page.locator('#follow button:has-text("改用离线训练相机")').click()
    page.wait_for_selector("#start:enabled")
    recovered = json.loads(page.locator("#code").inner_text())
    assert recovered["width"] == 640 and recovered["variant"] == "panda"
    assert recovered["budget"] == {"reserve_mib": 4608, "disk_mib": 4096}
    assert recovered["config"]["consumers"]["high"] == uses
    assert "1 / 3" in page.locator("#stats").inner_text()
    # An interrupted capture may leave logs. Reopen the plan without starting it.
    page.evaluate(
        """recipe => status({state:"failed", recipe, retry_out:"retry-02",
        reason:"GPU busy", advice:"nvidia-smi"})""",
        recovered,
    )
    page.locator('#follow button:has-text("retry-02")').click()
    page.wait_for_selector('#code:has-text("retry-02")')
    assert json.loads(page.locator("#code").inner_text()) == dict(
        recovered, out="retry-02"
    )
    assert not (folder / "retry-02").exists()
    page.locator('[data-backend="cpu"]').click()
    page.locator("#out").fill("../unsafe")
    page.wait_for_selector("#error:visible")
    assert page.locator("#start").is_disabled()
    page.locator("#out").fill("中文 演示 01")
    # Lose one response while a real CPU capture is running. Never replay the POST.
    runs = []
    page.on(
        "request",
        lambda req: runs.append(req.url) if req.url == addr + "api/run" else None,
    )
    page.route(
        addr + "api/status",
        lambda route: route.fulfill(
            status=200, content_type="application/json", body="{"
        ),
        times=1,
    )
    page.locator("#start").click()
    try:
        page.wait_for_selector("#job:visible", timeout=5000)
    except Exception:
        print(page.locator("#error").inner_text(), errors)
        raise
    page.wait_for_selector('#job[data-kind="reconnecting"]')
    assert page.locator("#start").is_disabled()
    page.wait_for_selector('#job[data-kind="complete"]')
    assert len(runs) == 1
    assert (folder / "中文 演示 01" / "manifest.json").is_file()
    page.locator("#follow button").first.click()
    viewer = page.frame_locator("#report")
    viewer.locator('#sample:has-text("#0")').wait_for()
    viewer.locator("#next").click()
    page.screenshot(path=".work/studio-embedded.png")
    viewer.locator('#sample:has-text("#1")').wait_for(timeout=3000)
    assert viewer.locator("#sample").text_content() == "sample #1"
    viewer.locator("#language").click()
    viewer.locator('html[lang="en"] #sample:has-text("#1")').wait_for(timeout=5000)
    viewer.locator("#language").click()
    viewer.locator('html[lang="zh-CN"] #sample:has-text("#1")').wait_for(timeout=5000)
    page.locator("#hideViewer").click()
    check_starter(page)
    assert len(runs) == 1
    page.locator('#follow button:has-text("切分训练样本")').click()
    page.locator('[data-tab="cli"]').click()
    page.locator('#code:has-text("s2h windows")').wait_for()
    assert page.locator("#outputBlock").is_hidden()
    page.locator("#start").click()
    page.locator('#jobBody:has-text("训练 171")').wait_for()
    assert page.locator("#toolSource").input_value() == "中文 演示 01"
    page.locator("#windowHoldout").fill("0")
    page.locator('#code:has-text("--holdout 0")').wait_for()
    page.locator("#start").click()
    page.locator('#jobBody:has-text("请选另一个验证回合")').wait_for()
    page.locator("#windowHoldout").fill("")
    page.locator("#library button").last.click()
    page.wait_for_selector('#title:has-text("检查数据")')
    page.locator("#start").click()
    page.wait_for_selector('#job[data-kind="complete"]')
    page.wait_for_selector("#start:enabled")
    assert page.locator('#follow button:has-text("接入自己的脚本")').count() == 0
    page.locator('[data-op="render"]').click()
    page.wait_for_selector('#error:has-text("请先录制带相机的轨迹")')
    assert page.locator("#source").input_value() == ""
    assert page.locator("#start").is_disabled()
    page.locator('[data-op="doctor"]').click()
    # Exercise the controls without opening a separate native window in a browser test.
    requests = []

    def monitor(route):
        requests.append(route.request.post_data_json)
        route.fulfill(json={"started": len(requests) == 1})

    page.route(addr + "api/micrave", monitor)
    page.click("#micrave summary")
    assert not requests
    page.click("#openMicrave")
    page.wait_for_selector('#micraveStatus:has-text("已启动")')
    page.click("#openMicrave")
    page.wait_for_selector('#micraveStatus:has-text("已在运行")')
    assert requests == [{}, {}]
    page.unroute(addr + "api/micrave", monitor)
    page.click("#micrave summary")
    page.locator("#start").click()
    page.wait_for_selector("#diagnostic:visible")
    page.wait_for_selector("#start:enabled")
    page.locator("#dismiss").click()
    check_render_editor(page, folder, addr)
    assert not errors, errors
    assert len(runs) == 5, "Editor changes must never submit a render"
    assert set(rejected) == {"invalid output"}, rejected
    page.locator("#exit").click()
    page.wait_for_selector('h2:has-text("工作台已关闭")')
    page.close()
    print(
        "Browser workflow passed, including local CPU job, config, report, doctor and shutdown"
    )


def check_failure(browser, folder, exe):
    source = folder / "broken & incomplete.h5"
    source.write_bytes(b"invalid")
    html = folder / "failure.html"
    p = subprocess.run(
        [exe, "-m", "sim2hand", "validate", source, "--html", html],
        capture_output=True,
    )
    assert p.returncode == 1 and html.exists(), p.stderr
    assert source.read_bytes() == b"invalid"
    page = browser.new_page(viewport=dict(width=360, height=700), locale="en-US")
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(html.as_uri())
    page.locator('html[lang="en"] #errors:not(:empty)').wait_for(timeout=5000)
    assert page.locator("#source").inner_text() == source.name
    assert page.locator("h1").inner_text() == "Validation failed"
    assert re.match("[A-Za-z]", page.locator("#advice").inner_text())
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    reason = page.locator("#errors").inner_text()
    page.locator("#language").click()
    page.locator('html[lang="zh-CN"] #advice:not(:empty)').wait_for(timeout=5000)
    assert page.locator("h1").inner_text() == "检查未通过"
    assert page.locator("#errors").inner_text() == reason
    assert not errors, errors
    page.close()
    print("Offline failure report and bilingual recovery passed")


def wait_between_kit_jobs(page):
    """Wait for GPU clients to exit between real runs, including driver teardown."""
    from time import monotonic

    exe = os.environ.get("S2H_TEST_PYTHON", sys.executable)
    probe = "import json; from sim2hand.doctor import gpu_info; print(json.dumps(gpu_info()))"
    allowed = {
        name.strip().casefold()
        for name in os.getenv("S2H_IDLE_DESKTOP_CLIENTS", "").split(",")
    }
    until = monotonic() + 1800
    idle = 0
    while monotonic() < until:
        cards, error = json.loads(
            subprocess.check_output([exe, "-c", probe], timeout=45)
        )
        if error or not cards:
            raise RuntimeError(error or "No GPU available")
        active = any(c["name"].casefold() not in allowed for c in cards[0]["clients"])
        idle = idle + 1 if not active and cards[0]["utilization"] <= 15 else 0
        if idle >= 2:
            return
        page.wait_for_timeout(5000)
    raise TimeoutError("The GPU remained busy between Studio jobs")


def check_isaac(browser, addr, folder, *, reuse=False):
    page = browser.new_page(viewport=dict(width=1360, height=940), locale="zh-CN")
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on(
        "response",
        lambda res: errors.append(f"HTTP {res.status} at {res.url}")
        if res.status >= 400
        else None,
    )
    page.goto(addr)
    page.locator('[data-engine="isaac"]').click()
    page.locator("#exampleLaunch").click()
    page.wait_for_selector("#start:enabled")

    def submit(expected, *, episode=True, wait_for_kit=False):
        if wait_for_kit:
            wait_between_kit_jobs(page)
        page.wait_for_selector("#start:enabled")
        with page.expect_response(addr + "api/run") as request:
            page.locator("#start").click()
        assert request.value.ok
        # The in-process dataset check may finish before the first status poll.
        page.wait_for_selector(
            f'#job[data-kind="complete"]:has-text("{expected}"),#job[data-kind="failed"],'
            '#job[data-kind="reconnecting"] #follow button, #error:visible',
            timeout=1800000,
        )
        job = page.locator("#job").inner_text()
        print(job, flush=True)
        if page.locator("#error").is_visible():
            print(page.locator("#error").inner_text(), flush=True)
        assert expected in job and (not episode or "100 个样本" in job), job

    page.locator('[data-op="doctor"]').click()
    page.locator("#probe").check()
    page.locator("#width").select_option("1280")
    page.locator("#out").fill("probe")
    submit("环境检查完成", episode=False)
    diagnostic = page.locator("#diagnostic").inner_text()
    assert (
        "Below the Isaac" not in diagnostic and "Render training-only" not in diagnostic
    )
    assert (folder / "probe" / "diagnosis.html").is_file()
    page.locator("#follow button").first.click()
    probe = page.frame_locator("#report")
    probe.locator('#products:has-text("3")').wait_for()
    assert probe.locator(".entry").count() == 6
    probe.locator(".entry").nth(3).click()
    assert probe.locator("#products").inner_text() == "2"
    page.locator("#hideViewer").click()
    page.reload()
    page.locator('#recent button[title="probe"]').click()
    probe.locator('#products:has-text("3")').wait_for()
    page.locator("#hideViewer").click()
    page.locator('[data-op="collect"]').click()
    page.locator('[data-backend="isaac"]').click()
    page.locator("#width").select_option("320")
    page.locator("#advanced summary").click()
    page.locator("#savePreview").check()
    page.wait_for_selector('#code:has-text("--save-preview")')
    page.locator("#advanced summary").click()
    page.locator("#out").fill("工作台 实测")

    submit("0 路在线训练相机", wait_for_kit=True)
    captured = json.loads(
        (folder / "工作台 实测" / "manifest.json").read_text(encoding="utf-8")
    )
    assert (
        captured["scene"]["profile"] == "panda_handover_1"
        and captured["samples"] == 100
    )
    page.wait_for_selector("#library button")
    page.locator('#follow button:has-text("相机渲染")').click()
    page.wait_for_selector('#title:has-text("相机渲染")')
    assert page.locator("#source").input_value() == "工作台 实测"
    assert page.locator("#cameras input:checked").count() == 3
    if reuse:
        page.locator("#renderOptions summary").click()
        page.locator("#reuse").check()
        page.wait_for_selector('#code:has-text("--preset reuse")')
    rendered = folder / page.locator("#out").input_value()
    submit("300 张图像", wait_for_kit=True)
    assert "3 路离线补图" in page.locator("#jobBody").inner_text()
    trace = json.loads((rendered / "last-run.json").read_bytes())
    workers = [s["worker"]["result"] for s in trace["stages"] if "worker" in s]
    assert len(workers) == (1 if reuse else 3)
    assert trace["decoded"] == 300 and trace["status"] == "complete"
    assert all(len(w["training_products"]) == 1 for w in workers)
    if reuse:
        assert trace["released_cache_bytes"] > 0
        assert not list((rendered / "cache").glob("*.hdf5"))
        passes = workers[0]["passes"]
        assert [p["camera_ids"] for p in passes] == [["high"], ["left"], ["right"]]
        assert all(
            p["training_products"] == workers[0]["training_products"] for p in passes
        )
        assert len({p["tick"] for p in passes}) == 1
    page.locator("#follow button").first.click()
    report = page.frame_locator("#report")
    report.locator("#frames img").first.wait_for()
    assert report.locator("#frames img").count() == 3
    assert report.locator('#frames figcaption [data-source="offline"]').count() == 3
    assert "已合并" in report.locator("#details").inner_text()
    report.locator("#camera").select_option(label="left")
    assert report.locator("#frames figure:visible img").get_attribute("alt") == "left"
    report.locator("#next").click()
    assert report.locator("#sample").text_content() != "sample #0"
    report.locator("#frames figure:visible img").click()
    assert report.locator("#frames figure:visible").count() == 3
    assert report.locator("#frames img").evaluate_all(
        "async x=>{await Promise.all(x.map(i=>i.decode()));return x.every(i=>i.naturalWidth===320&&i.naturalHeight===240)}"
    )
    page.screenshot(path=".work/studio-isaac-complete.png")
    page.locator('[data-output="playback"]').click()
    assert (
        page.locator("#saveReport").get_attribute("download")
        == "sim2hand-playback.html"
    )
    report.locator('#contact:has-text("双臂共持")').wait_for()
    playback = page.locator("#report").get_attribute("src")
    assert report.locator("#id").inner_text() == "26"
    report.locator("#phase").select_option("1")
    assert report.locator("#id").inner_text() == "76"
    report.locator("#release").click()
    assert report.locator("#contact").inner_text() == "桌面"
    page.screenshot(path=".work/studio-handover.png")
    page.locator('[data-output="report"]').click()
    report.locator("#frames img").first.wait_for()
    assert (
        page.locator("#saveReport").get_attribute("download") == "sim2hand-report.html"
    )
    page.locator("#hideViewer").click()
    page.locator('[data-op="inspect"]').click()
    page.locator("#source").select_option(rendered.name)
    page.locator("#exportCheck").check()
    page.locator("#exportTask").fill("双臂交接")
    page.wait_for_selector('#code:has-text("--check-only"):has-text("双臂交接")')
    assert "--state-only" not in page.locator("#code").inner_text()
    submit("99 行可导出")
    assert "297 张配对图像" in page.locator("#jobBody").inner_text()
    page.locator("#follow button").first.click()
    report.locator("#exportNumbers").click()
    assert "双臂交接" in report.locator("#training").inner_text()
    assert "未调用加载器" in report.locator("#exportNumbers").inner_text()
    report.locator("#language").click()
    numbers = report.locator('html[lang="en"] #exportNumbers')
    numbers.wait_for()
    assert (
        "1 episode" in numbers.inner_text() and "1 episodes" not in numbers.inner_text()
    )
    assert "297 paired images" in numbers.inner_text()
    page.locator("#hideViewer").click()
    assert not errors, errors
    page.locator("#exit").click()
    page.wait_for_selector('h2:has-text("工作台已关闭")')
    page.close()
    print(
        f"Real Kit probe, capture, three views in {len(workers)} worker(s) and embedded reports passed",
        flush=True,
    )
    return rendered.name, playback


def check_reopened_isaac(browser, addr, dataset, playback):
    """Inspect a previous render from a new Studio process, without starting Kit."""
    page = browser.new_page(locale="zh-CN")
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(addr + "#zh")
    page.locator("#homeTitle:visible").wait_for()
    page.locator('[data-op="inspect"]').click()
    page.locator("#source").select_option(dataset)
    page.locator("#start:enabled").click()
    page.locator('#job[data-kind="complete"]:has-text("300 张图像")').wait_for(
        timeout=90000
    )
    page.locator('#follow button:has-text("同步回放")').click()
    report = page.frame_locator("#report")
    report.locator('#contact:has-text("双臂共持")').wait_for()
    assert page.locator("#report").get_attribute("src") == playback
    assert report.locator("#id").inner_text() == "26"
    report.locator("#phase").select_option("1")
    assert report.locator("#id").inner_text() == "76"
    page.locator("#hideViewer").click()
    page.locator("#exit").click()
    page.wait_for_selector('h2:has-text("工作台已关闭")')
    assert not errors, errors
    page.close()
    print("Reopened an existing RGB dataset and verified synchronized playback.")


@contextmanager
def studio_server(exe, folder, *args):
    proc = subprocess.Popen(
        [exe, "-u", "-m", "sim2hand", "ui", "--no-open", "--root", folder, *args],
        stdout=subprocess.PIPE,
        encoding="utf-8",
    )
    try:
        line = proc.stdout.readline()
        yield re.search(r"http://127[.]0[.]0[.]1:[0-9]+/", line)[0]
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)


def check_bound_starter(browser, folder, exe):
    """A user-selected host should open on its plan, without running the script."""
    starter = folder.parent / "quickstart"
    cli = [exe, "-m", "sim2hand"]
    subprocess.run([*cli, "init", "--out", starter], check=True, capture_output=True)
    subprocess.run(
        [*cli, "preflight", starter / "cameras.json", "--mount", "pusher"],
        check=True,
        capture_output=True,
    )
    with studio_server(exe, folder, "--host", starter / "isaac.py") as addr:
        page = browser.new_page(locale="en-US")
        page.set_default_timeout(8000)
        page.goto(addr)
        page.wait_for_selector("#start:enabled")
        assert page.locator("#hostHelp").is_hidden()
        assert "isaac.py" in page.locator("#boundHost.on").inner_text()
        assert page.locator("#code").inner_text().startswith("s2h capture ")
        page.locator("[data-tab=json]").click()
        recipe = json.loads(page.locator("#code").inner_text())
        assert recipe["backend"] == "host" and recipe["host_sha256"]
        assert "isaac.py" not in json.dumps(recipe)
        page.locator("#probePlan").click()
        page.wait_for_selector("#start:enabled")
        assert page.locator("#probeSource").input_value() == ":host"
        assert page.locator("#job").is_hidden()
        page.locator("#exit").click()
        page.close()
    print("Starter preflight and bound script planning passed without simulation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--media",
        type=Path,
        help="Write public Studio screenshots from a clean CPU workspace",
    )
    parser.add_argument(
        "--isaac",
        type=Path,
        metavar="NEW_FOLDER",
        help="Retain real simulator outputs here",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Run the real Studio workflow with a single offline render product",
    )
    args = parser.parse_args()
    if args.reuse and not args.isaac:
        parser.error("--reuse requires --isaac NEW_FOLDER")
    if args.media:
        if args.isaac:
            parser.error("Use --media with the isolated CPU check only")
        args.media.mkdir(exist_ok=True, parents=True)
    root = Path(".work").resolve()
    root.mkdir(exist_ok=True)
    if args.isaac:
        args.isaac.mkdir(parents=True, exist_ok=False)
    context = (
        nullcontext(args.isaac.resolve())
        if args.isaac
        else tempfile.TemporaryDirectory(dir=root)
    )
    with context as temp:
        folder = Path(temp) if args.isaac else Path(temp) / "runs"
        exe = os.environ.get("S2H_TEST_PYTHON", sys.executable)
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=os.getenv("S2H_BROWSER"),
                headless=True,
                args=["--disable-gpu"],
            )
            with studio_server(exe, folder) as addr:
                if args.isaac:
                    rendered, playback = check_isaac(
                        browser, addr, folder, reuse=args.reuse
                    )
                else:
                    check_presets(browser, addr)
                    check(browser, addr, folder, args.media)
            if args.isaac:
                with studio_server(exe, folder) as addr:
                    check_reopened_isaac(browser, addr, rendered, playback)
            else:
                check_failure(browser, folder, exe)
                check_bound_starter(browser, folder, exe)
            browser.close()


if __name__ == "__main__":
    main()
