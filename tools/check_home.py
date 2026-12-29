"""Check all task films, view switching, localized walkthroughs and packaged replay."""

import csv
import json
import math
from pathlib import Path
import shlex
from urllib.parse import urlsplit

from performance_figure import web_data
from release import ROOT, package_version


def check_comparison(page, view, rows):
    """Recompute paired geometry from the raw path download."""
    el = view.locator
    el("#segment").select_option("0")
    el("#metric").select_option("6")
    el("#against").select_option("1")
    assert el("#metric").input_value() == "gap"
    with page.expect_download() as download:
        el("#difference").click()
    pairs = list(csv.DictReader(download.value.path().read_text().splitlines()))
    download.value.delete()
    first, second = ([r for r in rows if r["segment"] == str(k)] for k in range(2))
    assert len(pairs) == len(first) == len(second)
    distances = []
    for a, b, pair in zip(first, second, pairs):
        assert (pair["sample"], pair["other_sample"]) == (a["sample"], b["sample"])
        for row, zero in ((a, first[0]), (b, second[0])):
            elapsed = float(row["time_s"]) - float(zero["time_s"])
            assert abs(float(pair["elapsed_s"]) - elapsed) < 1e-7
        delta = []
        for key in ("x_m", "y_m", "z_m"):
            delta.append(float(a[key]) - float(b[key]))
            assert abs(float(pair["d" + key]) - delta[-1]) < 1e-10
        distances.append(math.hypot(*delta))
        assert abs(float(pair["gap_m"]) - distances[-1]) < 1e-10
    rms = math.hypot(*distances) / math.sqrt(len(distances))
    assert abs(float(el("#rmse").inner_text().split()[0]) - rms * 1000) < 0.00501
    peak = pairs[distances.index(max(distances))]
    el("#widest").click()
    assert el("#frame").inner_text() == peak["sample"]
    assert el("#otherFrame").inner_text() == peak["other_sample"]
    assert el("#liveGap").inner_text() == el("#widest").inner_text()
    el("#flip").click()
    assert el("#frame").inner_text() == peak["other_sample"]
    assert el("#otherFrame").inner_text() == peak["sample"]
    el("#against").select_option("")
    assert el("#pairs").is_hidden() and el("#metric").input_value() == "6"


def check_page(browser, path: Path, *, standalone=False):
    page = browser.new_page(
        offline=True,
        locale="en-US",
        reduced_motion="reduce",
        viewport={"width": 1380, "height": 880},
    )
    page.set_default_timeout(24000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    requests = []
    page.on("request", lambda request: requests.append(request.url[:150]))
    url = path.resolve().as_uri()
    page.goto(url)
    el = page.locator
    click = page.click
    ids = el("[id]").evaluate_all("nodes=>nodes.map(n=>n.id)")
    assert len(ids) == len(set(ids))
    assert el("html").get_attribute("lang") == "en"
    assert el("footer span").inner_text() == "v" + package_version()
    assert el("#bundle").count() == int(standalone)
    if standalone:
        index = el("#bundle").text_content()
        assert len(index) < 16384 and "data:video" not in index
        assert (
            len(json.loads(index))
            == el('script[type="application/octet-stream"]').count()
        )
    assert el(".tile:visible").count() == 6
    assert el(".tile video[poster]").count() == 6
    assert el("video").evaluate_all("videos=>videos.every(v=>v.paused)")
    assert el(".tile video").evaluate_all(
        "videos=>videos.every(v=>!v.hasAttribute('src'))"
    )
    for sim, engine in (("isaac", "Isaac Sim"), ("mj", "MuJoCo")):
        click(f"[data-sim={sim}]")
        assert el("#engine").inner_text() == engine
        el("#product").evaluate("i=>i.decode()")
        assert el("#product").evaluate(
            "i=>i.naturalWidth === 3200 && i.naturalHeight === 2240"
        )
        click(".watch")
        page.wait_for_function(
            "()=>[...document.querySelectorAll('.pair video')].every(v=>v.readyState>=2&&!v.seeking)"
        )
        assert el("#pairNote").is_hidden()
        frame = 80 if sim == "isaac" else 99
        assert el("#timeline").input_value() == str(frame)
        el("#timeline").press("Home")
        page.wait_for_function(
            "()=>[...document.querySelectorAll('.pair video')].every(v=>v.currentTime<.1&&!v.seeking)"
        )
        click("#coverFrame")
        page.wait_for_function(
            "()=>[...document.querySelectorAll('.pair video')].every(v=>v.currentTime>1&&!v.seeking)"
        )
        assert el("#timeline").input_value() == str(frame)
        times = el(".pair video").evaluate_all("videos=>videos.map(v=>v.currentTime)")
        assert len(times) == 2 and abs(times[0] - times[1]) < 0.001
        click("#playPair")
        page.wait_for_function(
            "()=>[...document.querySelectorAll('.pair video')].every(v=>!v.paused)"
        )
        click("#playPair")
        assert el(".pair video").evaluate_all("videos=>videos.every(v=>v.paused)")
        assert sim in el('[data-install][aria-pressed="true"]').get_attribute(
            "data-install"
        )
    starters = json.loads(el("#starterPresets").text_content())
    for name, item in starters.items():
        click(f"[data-install={item['site']}]")
        el("#trial").select_option(name)
        lines = el("#commands").inner_text().splitlines()
        assert "s2h launch --preset " + name in lines
        root = "runs/" + name
        if name in ("wrist", "flight-rig"):
            assert lines[-2:] == [
                f"s2h render {root} --preset auto --width 160 --out {root}-rgb",
                f"s2h windows {root}-rgb --image-history --out {root}-train",
            ]
        elif name == "policy":
            assert lines[-1] == (
                f"s2h windows {root}/transitions.npz --frames {root}/rgb "
                f"--image-history --holdout 3 --out {root}-train"
            )
        if name in ("wrist", "flight-rig", "policy"):
            assert f"{root}-train/" in el("#setupHint").inner_text()
        with page.expect_download() as download:
            click("#readyRecipe")
        assert json.loads(download.value.path().read_bytes()) == item["recipe"]
        download.value.delete()
    click("[data-install=cpu]")
    assert 'pip install "."' in el("#commands").inner_text()
    click("[data-install=gym]")
    el("#trial").select_option("Reacher-v5")
    assert ".[mujoco,gym]" in el("#commands").inner_text()
    el("#trial").select_option("HandReach-v3")
    assert '"gymnasium-robotics==1.4.3"' in el("#commands").inner_text()
    assert "s2h example HandReach-v3" in el("#commands").inner_text()
    el("#runMode").select_option("state")
    assert el("#commands").inner_text().endswith("HandReach-v3 --no-images")
    el("#runMode").select_option("studio")
    assert el("#commands").inner_text().endswith("s2h ui")
    with page.expect_download() as job:
        click("#readyRecipe")
    assert json.loads(job.value.path().read_bytes())["task"] == "HandReach-v3"
    job.value.delete()
    el("#runMode").select_option("rgb")
    assert el("#readyRecipe").is_hidden() and not el("#readyRecipe").get_attribute(
        "href"
    )
    el("#platform").select_option("win")
    commands = el("#commands").inner_text().splitlines()
    assert commands[0] == "py -3.11 -m venv .venv-s2h-gym"
    assert all(
        c.startswith(r".\.venv-s2h-gym\Scripts\python.exe ") for c in commands[1:]
    )
    click("[data-install=control]")
    for task in ("ball_in_cup-catch", "fish-swim", "finger-spin", "cheetah-run"):
        el("#trial").select_option(task)
        code = el("#commands").inner_text()
        assert '"dm-control==1.0.50"' in code
        assert f"-m sim2hand example {task}" in code
    click("[data-install=suite]")
    assert "robosuite==1.5.1" in el("#commands").inner_text()
    assert " -m sim2hand example Stack" in el("#commands").inner_text()
    el("#trial").select_option("TwoArmLift")
    assert " -m sim2hand example TwoArmLift" in el("#commands").inner_text()
    click("[data-install=mj]")
    el("#trial").select_option("slalom")
    el("#platform").select_option("uv")
    assert el("#commands").text_content() == (
        'uv run --isolated --no-project --python 3.11 --with-editable ".[mujoco]" s2h example slalom'
    )
    for platform in ("linux", "mac"):
        el("#platform").select_option(platform)
        commands = el("#commands").inner_text().splitlines()
        assert commands[0] == "python3.11 -m venv .venv-s2h-mj"
        assert commands[-1] == ".venv-s2h-mj/bin/python -m sim2hand example slalom"
    click("[data-install=isaac]")
    assert el("#platform").input_value() == "active"
    assert el('#platform option[value="mac"]').evaluate(
        "node=>node.disabled && node.hidden"
    )
    click("[data-install=mj]")
    el("#trial").select_option("studio")
    assert el("#commands").inner_text().endswith("s2h ui")
    click("#findDemo")
    search = el("#searchDemo")
    search.fill("双臂")
    assert set(el(".tile:visible").evaluate_all("els=>els.map(e=>e.dataset.task)")) == {
        "tower",
        "Handover",
        "TwoArmLift",
    }
    click("[data-filter=suite]")
    assert el(".tile:visible").get_attribute("data-task") == "TwoArmLift"
    search.fill("missing robot")
    assert (
        el(".tile:visible").count() == 0
        and "No matches" in el("#resultsCount").inner_text()
    )
    click("#clearDemo")
    search.fill("DRONE")
    search.press("Enter")
    el("#player").wait_for()
    assert (
        el("#recipe").get_attribute("download") and "flight" in el("#run").inner_text()
    )
    page.keyboard.press("Escape")
    el("#player").wait_for(state="hidden")
    search.press("Escape")
    assert el("#demoQuery").is_hidden() and el(".tile:visible").count() == 6
    for key, count in [
        ("mj", 12),
        ("suite", 3),
        ("isaac", 3),
        ("gym", 8),
        ("control", 4),
    ]:
        click(f"[data-filter={key}]")
        n = el(".tile:visible").count()
        assert n == count
    click("[data-filter=all]")
    click("#more")
    tiles = el(".tile:visible").all()
    native = json.loads((ROOT / "docs/media/tasks/native.json").read_bytes())
    recorded = {
        name: data["samples"] / data["record_hz"] for name, data in native.items()
    }
    assert all(d["max_abs_qpos_error"] == 0 and d["reached"] for d in native.values())
    gym = json.loads((ROOT / "docs/media/tasks/gym.json").read_bytes())
    robots = json.loads((ROOT / "docs/media/tasks/robotics.json").read_bytes())
    gym.update(robots)
    assert all(d["max_abs_qpos_error"] <= 1e-7 and d["reached"] for d in gym.values())
    recorded.update({k: v["samples"] / v["record_hz"] for k, v in gym.items()})
    control = json.loads((ROOT / "docs/media/tasks/control.json").read_bytes())
    assert all(
        d["max_abs_qpos_error"] <= 1e-7 and d["episode_return"] > 0
        for d in control.values()
    )
    recorded.update({k: v["samples"] / v["record_hz"] for k, v in control.items()})
    recorded.update(
        {
            d["task"]: d["seconds"]
            for d in json.loads((ROOT / "docs/media/tasks.json").read_bytes())
        }
    )
    pandas = {"Stack", "PickPlaceCan", "TwoArmLift"}
    recorded.update(Handover=20, desk=7, tower=20)
    assert {t.get_attribute("data-task") for t in tiles} == recorded.keys()
    cameras = 0
    for tile in tiles:
        task = tile.get_attribute("data-task")
        tile.click()
        page.wait_for_function("document.getElementById('clip').currentTime>0")
        assert el("#player").is_visible() and len(el("#run").inner_text()) > 30
        if task in native or task in gym or task in control or task in pandas:
            assert el("#run").inner_text() == f"s2h example {task} --out runs/{task}"
            click("#stepsMode")
            assert f"--task {task} " in el("#run").inner_text()
            if task in native:
                assert "--width 960" in el("#run").inner_text()
        else:
            assert el("#stepsMode").is_hidden()
        with page.expect_download() as download:
            click("#recipe")
        recipe = json.loads(download.value.path().read_bytes())
        assert recipe["schema"] == "s2h.recipe.v1"
        assert recipe["out"] == task.lower()
        assert recipe["width"] == 320
        if task in native:
            assert recipe["steps"] == native[task]["controls"]
            assert recipe["record_hz"] == native[task]["record_hz"]
            assert recipe["task"] == task
        elif task in gym or task in control or task in pandas:
            assert recipe["operation"] == "example" and recipe["task"] == task
            assert recipe["seed"] == 1 and recipe["images"] is True
        else:
            assert recipe["variant"] == ("panda" if task == "Handover" else task)
        download.value.delete()
        assert el("#recipeHint").is_visible()
        commands = [shlex.split(line) for line in el("#run").inner_text().splitlines()]
        for args in commands:
            if args[0] == "python":
                assert args[1].startswith("examples/") and (ROOT / args[1]).is_file()
            else:
                assert args[0] == "s2h"
            if "--task" in args:
                assert args[args.index("--task") + 1] == task
            if "--cameras-json" in args:
                assert (ROOT / args[args.index("--cameras-json") + 1]).is_file()
        if task in pandas:
            assert "--task" in commands[0]
            assert commands[1][2] == commands[0][-1] + "/" + task + "/state"
        jumps = el("#moments button")
        rate = int(el("#fps").inner_text().split()[0])
        assert jumps.count() and rate > 0
        slider = el("#scrub")
        samples = round(recorded[task] * rate)
        assert (
            slider.is_visible() and int(slider.get_attribute("max")) == samples - 1
        ), task
        segments = len(gym[task]["episodes"]) if task in gym else 1
        assert el("#curve").get_attribute("d").count("M") == segments
        assert el("#boundaries").get_attribute("d").count("M") == segments - 1
        with page.expect_download() as download:
            click("#samples")
        table = download.value.path().read_text(encoding="utf-8")
        download.value.delete()
        header, *rows = list(csv.reader(table.splitlines()))
        assert header[:3] == ["frame", "video_s", "segment"] and len(rows) == samples
        assert all(
            int(row[0]) == i and abs(float(row[1]) - i / rate) < 1e-6
            for i, row in enumerate(rows)
        )
        assert sorted({int(row[2]) for row in rows}) == list(range(segments))
        if task in control:
            assert "control.py" in commands[0][1]
            assert rate == control[task]["record_hz"]
            assert rows[-1][0] == str(control[task]["samples"] - 1)
        if task in robots:
            assert "robotics.py" in commands[0][1]
            end = 0
            for episode in robots[task]["episodes"]:
                end += episode["controls"]
                assert (
                    abs(float(rows[end - 1][-1]) - episode["distance_m"] * 1000) < 0.001
                )
        for mark in jumps.all():
            point = float(mark.locator("time").inner_text().split()[0])
            assert point < recorded[task], (task, point)
            mark.click()
            page.wait_for_function("!document.getElementById('clip').seeking")
            assert el("#clip").evaluate("v=>v.paused")
            assert abs(el("#clip").evaluate("v=>v.currentTime") - point) < 0.01
            i = round(point * rate)
            assert int(slider.input_value()) == i
            value = el("#reading").inner_text().split()[0].rstrip("°")
            assert abs(float(value) - float(rows[i][-1])) <= 0.05001
            assert el("#reading").inner_text() in slider.get_attribute("aria-valuetext")
        slider.focus()
        page.keyboard.press("ArrowLeft")
        assert int(slider.input_value()) == i - 1
        page.keyboard.press("ArrowRight")
        assert int(slider.input_value()) == i
        click("#backFrame")
        assert abs(el("#clip").evaluate("v=>v.currentTime") - point + 1 / rate) < 0.01
        page.keyboard.press(".")
        assert abs(el("#clip").evaluate("v=>v.currentTime") - point) < 0.01
        click("#viewPath")
        view = page.frame_locator("#measurement iframe")
        view.locator('#path[data-ready="true"]').wait_for()
        assert view.locator("#task").input_value() == task
        assert int(view.locator("#frame").inner_text()) == i
        assert view.locator("#segment option").count() == segments
        assert view.locator("#against").is_visible() == (segments > 1)
        assert view.locator("#task").is_hidden()
        pointer = task in ("tower", "Reacher-v5", "flight", "HandReach-v3")
        if pointer:
            # Let the browser finish presenting the newly attached sandboxed frame
            # before sending pointer events. Other tasks use keyboard activation.
            page.wait_for_timeout(500)
            with page.expect_download() as download:
                view.locator("#csv").click()
            path_rows = list(
                csv.DictReader(download.value.path().read_text().splitlines())
            )
            download.value.delete()
            assert len(path_rows) == samples
            point_z = float(path_rows[i]["z_m"]) * 1000
            assert abs(point_z - float(view.locator("#z").inner_text())) < 0.00501
            assert all(a["segment"] == b[2] for a, b in zip(path_rows, rows))
            if segments > 1:
                check_comparison(page, view, path_rows)
        view.locator("#scrub").press("Home")
        view.locator("#scrub").press("ArrowRight")
        target = int(view.locator("#frame").inner_text())
        if pointer:
            view.locator("#goFrame").click()
        else:
            view.locator("#goFrame").press("Enter")
        el("#measurement iframe").wait_for(state="detached")
        page.wait_for_function("!document.getElementById('clip').seeking")
        assert abs(el("#clip").evaluate("v=>v.currentTime") - target / rate) < 0.01
        assert int(slider.input_value()) == target and el("#clip").evaluate(
            "v=>v.paused"
        )
        if el("#viewContacts").is_visible():
            click("#viewContacts")
            view = page.frame_locator("#measurement iframe")
            view.locator('#lanes[data-ready="true"]').wait_for()
            jump = view.locator("#goFrame")
            assert view.locator("#task").input_value() == task
            assert int(jump.get_attribute("data-sample")) == target
            assert view.locator("#segment option").count() == segments
            view.locator("#scrub").press("End")
            other = int(jump.get_attribute("data-sample"))
            assert other >= target
            if pointer:
                jump.press("Enter")
            else:
                jump.click()
            el("#measurement iframe").wait_for(state="detached")
            page.wait_for_function("!document.getElementById('clip').seeking")
            assert int(slider.input_value()) == other
            assert abs(el("#clip").evaluate("v=>v.currentTime") - other / rate) < 0.01
        assert el("#angles button").count() >= 2, task
        for b in el("#angles button").all():
            cameras += 1
            page.evaluate(
                "() => {const v=document.getElementById('clip');v.pause();v.currentTime=1.1}"
            )
            page.wait_for_function("!document.getElementById('clip').seeking")
            b.click()
            page.wait_for_function("""() => {
                const v=document.getElementById('clip');
                return v.paused && !v.seeking && v.readyState>=2 && Math.abs(v.currentTime-1.1)<.1
            }""")
            duration, width, height, embedded = el("#clip").evaluate(
                "v=>[v.duration,v.videoWidth,v.videoHeight,v.currentSrc.startsWith('data:')]"
            )
            assert abs(duration - recorded[task]) < 0.02, (task, duration)
            assert width >= 640 and width * 3 == height * 4 and embedded == standalone
            assert b.get_attribute("aria-pressed") == "true"
            assert int(slider.input_value()) == int(1.1 * rate + 1e-6)
        page.keyboard.press("Escape")
        el("#player").wait_for(state="hidden")
    click("[data-task=tilt]")
    click("#next")
    assert el("#taskName").inner_text() == "Dial alignment"
    page.keyboard.press("ArrowLeft")
    assert el("#taskName").inner_text() == "Tilt maze"
    click("#player .dismiss")
    click("[data-task=FetchPush-v4]")
    click("#setup")
    assert el("#trial").input_value() == "FetchPush-v4"
    assert "example FetchPush-v4" in el("#commands").inner_text()
    assert not el("#player").is_visible()
    click("#demos #motion")
    page.wait_for_function(
        "Array.from(document.querySelectorAll('.tile video')).some(v=>!v.paused&&v.currentTime>0)"
    )
    click("#motion")
    assert el(".tile video").evaluate_all("videos=>videos.every(v=>v.paused)")
    page.evaluate("scrollTo({top:0,behavior:'instant'})")
    page.wait_for_function("!document.querySelector('.tile video[src]')")
    for lang in ["en", "zh-CN"]:
        if lang == "zh-CN":
            click("#locale")
        assert el("html").get_attribute("lang") == lang
        for key in ["studio", "chooser", "controls", "inspect"]:
            click(f"[data-shot={key}]")
            el("#screen").evaluate("i=>i.decode()")
            assert el("#screen").evaluate("i=>i.naturalWidth>=1200")
            click("#zoom")
            el("#zoomed").evaluate("i=>i.decode()")
            page.keyboard.press("Escape")
        expected = web_data()
        assert json.loads(el("#benchData").text_content()) == expected
        for protocol in ("headless", "preview"):
            click(f"[data-protocol='{protocol}']")
            for key in ("320", "1280"):
                click(f"[data-size='{key}']")
                data = expected[protocol][key]
                for metric, labels, unit, precision in (
                    ("memory", ("memA", "memB", "vdelta"), "MiB", 0),
                    ("time", ("timeA", "timeB", "tdelta"), "s", 1),
                    ("control", ("controlA", "controlB", "cdelta"), "ms", 2),
                ):
                    a, b, change = data[metric]
                    shown = [el("#" + name).inner_text() for name in labels]
                    sign = "−" if change < 0 else "+" if change > 0 else ""
                    assert shown == [
                        f"{a:,.{precision}f} {unit}",
                        f"{b:,.{precision}f} {unit}",
                        f"{sign}{abs(change):.2f}%",
                    ]
                assert str(data["pairs"]) in el("#studyWorkload").inner_text()
                assert ("900" if protocol == "preview" else "300") in el(
                    "#studyWorkload"
                ).inner_text()
                section = (
                    ("交互预览" if protocol == "preview" else "无窗口")
                    if lang.startswith("zh")
                    else protocol
                )
                assert (
                    el("#studyMethod")
                    .get_attribute("href")
                    .endswith("benchmarks.md#" + section)
                )
        for index, layer in enumerate(("rgb", "depth", "bodies")):
            button = el(f'.sensorViews [data-measure="{index}"]')
            button.locator("img").evaluate("i=>i.decode()")
            button.click()
            view = page.frame_locator("#measurement iframe")
            photo = view.locator('#photo[data-ready="true"]')
            photo.wait_for()
            assert view.locator("html").get_attribute("lang") == lang
            assert (
                view.locator("[data-layer][aria-pressed=true]").get_attribute(
                    "data-layer"
                )
                == layer
            )
            assert "43" in view.locator("#view").inner_text()
            assert "key" in view.locator("#body").inner_text()
            photo.focus()
            page.keyboard.press("Enter")
            page.keyboard.press("Shift+ArrowLeft")
            page.keyboard.press("Enter")
            distance = view.locator("#distance").inner_text()
            assert float(distance.split()[0]) > 0
            view.locator("#language").click()
            assert view.locator("html").get_attribute("lang") != lang
            assert view.locator("#distance").inner_text() == distance
            assert (
                view.locator("[data-layer][aria-pressed=true]").get_attribute(
                    "data-layer"
                )
                == layer
            )
            click("#sensor .dismiss")
            el("#measurement iframe").wait_for(state="detached")
        for button, ready, task, angle, sample in (
            ("tryPaths", "path", "Reacher-v5", "top", 68),
            ("tryContacts", "lanes", "tower", "detail", 80),
        ):
            el(f"#{button} img").evaluate("i=>i.decode()")
            click("#" + button)
            view = page.frame_locator("#measurement iframe")
            view.locator(f'#{ready}[data-ready="true"]').wait_for()
            assert view.locator("html").get_attribute("lang") == lang
            assert view.locator("#task").input_value() == task
            if button == "tryPaths":
                assert view.locator("#frame").inner_text() == "18"
                assert view.locator("#against").input_value() == "1"
                view.locator("#flip").click()
            view.locator("#goFrame").click()
            el("#measurement iframe").wait_for(state="detached")
            page.wait_for_function(
                "hash=>location.hash===hash && !document.getElementById('clip').seeking",
                arg=f"#demo/{task}/{angle}/{sample}",
            )
            assert int(el("#scrub").input_value()) == sample
            page.keyboard.press("Escape")
            el("#player").wait_for(state="hidden")
        for width in [1440, 1024, 876, 768, 701, 390, 320]:
            page.set_viewport_size({"width": width, "height": 870})
            assert page.evaluate("document.documentElement.scrollWidth===innerWidth"), (
                lang,
                width,
            )
            assert el(".tile .caption").evaluate_all(
                "nodes=>nodes.every(n=>n.scrollWidth<=n.clientWidth+1)"
            )
        click("#menu")
        click('nav a[href="#demos"]')
        assert not el("nav").is_visible()
        click("[data-filter=mj]")
        click("[data-task=relay]")
        assert el("#player").evaluate("d=>d.scrollWidth<=d.clientWidth+1")
        click("#viewPath")
        view = page.frame_locator("#measurement iframe")
        view.locator('#path[data-ready="true"]').wait_for()
        assert view.locator("html").get_attribute("lang") == lang
        assert view.locator("html").evaluate("e=>e.scrollWidth<=e.clientWidth+1")
        click("#sensor .dismiss")
        page.keyboard.press("Escape")
        click("[data-filter=all]")
        page.set_viewport_size({"width": 1380, "height": 900})
    click("#studyOpen")
    frame = page.frame_locator("#studyFrame iframe")
    frame.locator("#inspect").wait_for()
    assert frame.locator("html").get_attribute("lang") == "zh-CN"
    frame.locator("#inspect").click()
    player = frame.frame_locator("#host iframe")
    player.locator('#contact:has-text("双臂共持")').wait_for()
    assert player.locator("#id").inner_text() == "26"
    player.locator("#phase").select_option("1")
    assert player.locator("#id").inner_text() == "76"
    frame.locator("#close").click()
    click("#lab .dismiss")
    page.evaluate("location.hash = '#demo/insert/wrist/67'")
    page.wait_for_function("""() => {
        const v = document.getElementById('clip');
        return document.querySelector('#player[open] [data-view="wrist"][aria-pressed=true]') &&
               v.paused && !v.seeking && v.readyState >= 2 && Math.abs(v.currentTime-3.35)<.01;
    }""")
    click("#nextFrame")
    page.wait_for_function("location.hash === '#demo/insert/wrist/68'")
    click('[data-view="overview"]')
    page.wait_for_function("location.hash === '#demo/insert/overview/68'")
    el("#scrub").click()
    page.wait_for_function(
        "location.hash === '#demo/insert/overview/' + document.getElementById('scrub').value"
    )
    assert int(el("#scrub").input_value()) in (39, 40)
    page.keyboard.press("Escape")
    page.wait_for_function("location.hash === '#demos'")
    page.evaluate("location.hash = '#demo/orbit/board/9999'")
    page.wait_for_function("location.hash === '#demo/orbit/board/124'")
    page.keyboard.press("Escape")
    assert not errors, errors
    files = [s for s in requests if urlsplit(s).scheme not in ("blob", "data", "about")]
    assert all(urlsplit(s).scheme == "file" for s in files), files
    if standalone:
        assert files == [url[:150]], files
    page.close()
    print(
        path.name,
        len(tiles),
        "tasks,",
        cameras,
        "views and bilingual Studio passed",
        flush=True,
    )
