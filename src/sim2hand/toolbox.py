"""Validate Studio tasks before dispatch. A recipe can name workspace data,
but only the launcher can bind an external MJCF or USD file.
"""

from functools import lru_cache
from pathlib import Path
from time import perf_counter
import math

from .inspect import require
from .storage import digest
from .tasks import FEEDBACK, FEEDBACK_HZ, FEEDBACK_STEPS, FEEDBACK_RECORD_HZ, TASKS

TOOLS = {
    "scene",
    "controls",
    "replay",
    "extract",
    "windows",
    "check",
    "snapshot",
    "trace",
    "contacts",
    "example",
}
TRACE_KEYS = ("object", "mount", "body", "site")


def handles(r):
    return r.get("operation") in TOOLS or (
        r.get("operation") == "collect" and r.get("backend") == "mujoco"
    )


def binding(path, kind="model"):
    p = Path(path).resolve(strict=True)
    extensions = (".xml", ".mjcf") if kind == "model" else (".usd", ".usda", ".usdc")
    require(
        p.is_file() and p.suffix.lower() in extensions,
        "Choose a trusted local simulation scene",
    )
    result = dict(path=str(p), sha256=digest(p))
    if kind == "model":
        from .adapters.mujoco import actuator_names
        from .mj.models import load_model, fingerprint
        from .mj.record import control_rate
        from .motion import model_targets

        model = load_model(p)
        result["compiled"] = fingerprint(model)
        result["inputs"] = dict(
            rate=control_rate(model),
            targets=model_targets(model),
            actuators=[
                dict(
                    name=name,
                    limits=model.actuator_ctrlrange[i].tolist()
                    if model.actuator_ctrllimited[i]
                    else None,
                )
                for i, name in enumerate(actuator_names(model))
            ],
            keyframes=[
                model.key(i).name for i in range(model.nkey) if model.key(i).name
            ],
        )
    return result


def _bound(r, runtime, key):
    info = (runtime or {}).get(key)
    require(
        info and info["sha256"] == r.get(key + "_sha256"),
        "用启动命令绑定相同的本地场景文件",
    )
    return info


def model_path(r, runtime):
    if "model_sha256" in r:
        bound = _bound(r, runtime, "model")
        require(binding(bound["path"]) == bound, "模型已变化，请重新打开工作台")
        return bound["path"]


def native_model(scene, runtime):
    if "example" in scene:
        from .suites._restore import settings

        settings(scene)
        return None
    if scene.get("builtin") in TASKS:
        return None
    bound = (runtime or {}).get("model")
    require(
        bound and bound["compiled"] == scene["integration"]["model_sha256"],
        "用 --model 绑定录制时的 MJCF",
    )
    return bound


@lru_cache(maxsize=16)
def _builtin_targets(task):
    """Compile only toolkit models, once per task. Never open paths from a recording."""
    from .mj.models import load_model, fingerprint
    from .motion import model_targets

    model = load_model(task=task)
    return fingerprint(model), model_targets(model)


def trace_targets(scene, runtime):
    from .motion import recorded_targets

    choices = recorded_targets(scene)
    if scene.get("profile") != "mujoco_qpos_v1" or "integration" not in scene:
        return choices
    try:
        if "example" in scene:
            native_model(scene, runtime)
            choices.update(scene["example"]["targets"])
            return choices
        import mujoco

        if scene.get("version") != mujoco.__version__:
            return choices
        bound = native_model(scene, runtime)
        if bound:
            choices.update(bound["inputs"]["targets"])
        else:
            checksum, targets = _builtin_targets(scene["builtin"])
            if checksum == scene["integration"]["model_sha256"]:
                choices.update(targets)
    except (ImportError, KeyError, ValueError, RuntimeError, OSError):
        # Saved poses are usable even without a matching local engine or model.
        pass
    return choices


def _plan_measurement(recipe, r, extra, meta):
    parts = [p for p in meta["segments"] if p["samples"]]
    if "segment" in recipe:
        segment = r["segment"] = recipe["segment"]
        parts = [p for p in parts if p["id"] == segment and type(segment) is int]
    require(parts, "请选择有采样数据的回合")
    extra.update(
        segments=len(parts),
        samples=sum(p["samples"] for p in parts),
        controls=sum(p["controls"] for p in parts),
    )


def _plan_trace(recipe, r, extra, meta, runtime):
    scene = meta["scene"]
    keys = [key for key in TRACE_KEYS if key in recipe]
    require(len(keys) == 1, "请选择一个轨迹目标")
    key = keys[0]
    target = recipe[key]
    require(
        isinstance(target, str)
        and target.isprintable()
        and target in trace_targets(scene, runtime).get(key, ()),
        "请选择录制中的物体、挂点或匹配模型中的刚体和定位点",
    )
    r[key] = target
    if key in ("site", "body"):
        bound = native_model(scene, runtime)
        if bound:
            r["model_sha256"] = bound["sha256"]
        if "camera" in recipe:
            require(extra["segments"] == 1, "录制轨迹视频时请选择一个回合")
            r["camera"] = recipe["camera"]
            require(
                r["camera"] in [v["id"] for v in scene["cameras"]],
                "请选择录制中的相机",
            )
            tail = r["tail"] = recipe.get("tail", 50)
            require(type(tail) is int and 2 <= tail <= 500, "拖尾长度须为 2 到 500 帧")


def _table(root, name):
    from .workbench import child

    source = child(root, name)
    path = source / "controls.csv" if source.is_dir() else source
    require(
        path.resolve() == path and path.is_file() and path.suffix.lower() == ".csv",
        "请选择工作区里的控制表",
    )
    return path


def rendered_cameras(source):
    """Read only the camera names of the active render, including edited views."""
    import json
    from .render import version_path
    from .config import Config

    index = version_path(source) / "index.json"
    require(
        index.resolve() == index and index.stat().st_size < 4 * 2**20,
        "请选择工作区内的普通文件或目录",
    )
    views = json.loads(index.read_bytes())["recipe"]["cameras"]
    names = [v["id"] for v in views]
    Config().resolve([dict(id=k) for k in names])
    return names


def episode_meta(root, name):
    from .workbench import source_entry
    from .episode import metadata

    source = source_entry(root, name)
    require(source.is_dir(), "请选择录制目录")
    if (source / "render.json").is_file():
        from .render import version_path

        source = version_path(source) / "episode"
    require(source.resolve() == source, "请选择工作区内的普通文件或目录")
    return metadata(source, verify=False)


def _rate(hz):
    require(
        type(hz) in (int, float) and math.isfinite(hz) and 0 < hz <= 10000,
        "请输入有效的采样频率",
    )
    return hz


def _window_source(root, name):
    """Only recordings and the two named numeric tables are valid inputs."""
    from .workbench import child, source_entry

    allowed = ("trajectory.npz", "transitions.npz")
    if isinstance(name, str) and "/" in name and name.split("/", 1)[1] in allowed:
        folder, leaf = name.split("/", 1)
        path = child(child(root, folder), leaf)
    else:
        path = source_entry(root, name)
    if path.is_dir():
        if all(
            child(path, leaf).is_file() for leaf in ("manifest.json", "trajectory.hdf5")
        ):
            return path
        if child(path, "render.json").is_file():
            from .render import version_path

            episode = version_path(path) / "episode"
            require(
                episode.resolve() == episode and episode.is_dir(),
                "请选择工作区内的普通文件或目录",
            )
            return path
    elif path.name in allowed and path.is_file():
        return path
    raise ValueError("请选择录制、trajectory.npz 或 transitions.npz")


def _plan_windows(recipe, root, r, extra):
    # Keep form edits cheap. File verification happens on explicit preview or save.
    r["source"] = recipe.get("source")
    source = _window_source(root, r["source"])
    extra["backend"] = "cpu"
    for key, default in (("history", 3), ("horizon", 8)):
        n = r[key] = recipe.get(key, default)
        require(type(n) is int and 0 < n <= 2**31 - 1, "历史步数和预测步数须为正整数")
    if "holdout" in recipe:
        from .windows import parse_holdout

        try:
            r["holdout"] = parse_holdout(recipe["holdout"], maximum=2**53 - 1)
        except ValueError as exc:
            raise ValueError("请输入不重复的回合编号或 1% 到 99% 的整数比例。") from exc
    if "frames" in recipe:
        frames = _window_source(root, recipe["frames"])
        require(
            source.name == "transitions.npz"
            and (frames.is_dir() or frames.name == "trajectory.npz"),
            "仅 transitions.npz 可配对录制或 trajectory.npz",
        )
        r["frames"] = recipe["frames"]
    if "image_history" in recipe:
        require(type(recipe["image_history"]) is bool, "请选择历史观测的采样方式")
        require(
            not recipe["image_history"]
            or source.name != "transitions.npz"
            or "frames" in r,
            "请先为交互数据配对采样帧",
        )
        r["image_history"] = recipe["image_history"]


def plan(recipe, root, runtime):
    from .workbench import child, source_entry, SCHEMA
    from .adapters.isaac.desk import WIDTHS

    op = recipe["operation"]
    r = dict(schema=SCHEMA, operation=op)
    extra = {}
    if op != "check" and (op != "windows" or "out" in recipe):
        out = child(root, recipe.get("out"))
        require(not out.exists(), "已有同名目录，请换一个新名称")
        r["out"] = out.name
    if op == "windows":
        _plan_windows(recipe, root, r, extra)
    elif op == "example":
        from . import suites

        r.update(
            backend=recipe.get("backend", "mujoco"),
            task=recipe.get("task"),
            width=recipe.get("width", 320),
            images=recipe.get("images", True),
            seed=recipe.get("seed", 1),
        )
        require(r["backend"] == "mujoco", "请选择仿真器")
        require(
            type(r["seed"]) is int and 0 <= r["seed"] < 2**32,
            "请输入 0 到 4294967295 之间的整数种子",
        )
        require(type(r["width"]) is int and r["width"] in WIDTHS, "请选择相机宽度")
        if "camera" in recipe:
            r["camera"] = recipe["camera"]
        suites.validate(
            r["task"],
            seed=r["seed"],
            width=r["width"],
            images=r["images"],
            cameras=[r["camera"]] if "camera" in r else None,
        )
        spec = suites.TASKS[r["task"]]
        extra.update(
            backend="mujoco",
            suite=spec.suite,
            episodes=spec.episodes,
            record_hz=spec.record_hz,
            requirements=suites.requirements(spec.suite, images=r["images"]),
        )
    elif op in ("replay", "extract", "snapshot", "trace", "contacts"):
        name = recipe.get("source")
        r["source"] = name
        meta = episode_meta(root, name)
        scene = meta["scene"]
        extra.update(
            backend=scene["backend"],
            profile=scene["profile"],
            controls=meta["controls"],
            samples=meta["samples"],
        )
        if op in ("trace", "contacts"):
            _plan_measurement(recipe, r, extra, meta)
        if op == "contacts":
            from .contacts import method

            mode = method(scene)
            require(mode, "请选择可回放的 MuJoCo 录制或 Isaac Sim 的双臂、桌面录制")
            extra["method"] = mode
            if mode == "sample":
                bound = native_model(scene, runtime)
                if bound:
                    r["model_sha256"] = bound["sha256"]
                threshold = r["min_force"] = recipe.get("min_force", 0.0)
                require(
                    type(threshold) in (int, float)
                    and math.isfinite(threshold)
                    and threshold >= 0,
                    "请填写非负的法向力阈值",
                )
        elif op == "trace":
            _plan_trace(recipe, r, extra, meta, runtime)
        elif op == "snapshot":
            require(
                (source_entry(root, name) / "manifest.json").is_file()
                and scene["backend"] == "mujoco"
                and "integration" in scene,
                "请选择带相机的 MuJoCo 原始录制",
            )
            bound = native_model(scene, runtime)
            if bound:
                r["model_sha256"] = bound["sha256"]
            camera = r["camera"] = recipe.get("camera")
            views = {v["id"]: v for v in scene["cameras"]}
            require(isinstance(camera, str) and camera in views, "请选择录制中的相机")
            from .mj.registry import check_views

            check_views([views[camera]], scene["mounts"])
            extra["resolution"] = views[camera]["resolution"]
            r["frame"] = recipe.get("frame", 0)
            r["cloud"] = recipe.get("cloud", False)
            require(
                type(r["frame"]) is int and 0 <= r["frame"] < meta["samples"],
                "帧号超出录制范围",
            )
            require(type(r["cloud"]) is bool, "请检查点云选项")
        elif op == "extract":
            r["format"] = recipe.get("format", "npz")
            r["images"] = recipe.get("images", False)
            r["video"] = recipe.get("video", False)
            require(
                r["format"] in ("npz", "csv")
                and type(r["images"]) is bool
                and type(r["video"]) is bool,
                "选择 CSV 或 NumPy",
            )
            if r["images"] or r["video"]:
                from .extract import _views

                path = source_entry(root, name)
                direct = extra["direct"] = not (path / "render.json").is_file()
                if direct:
                    require(
                        scene["backend"] == "mujoco"
                        and "integration" in scene
                        and scene.get("cameras"),
                        "请选择已渲染的图像数据或带相机的 MuJoCo 回放状态",
                    )
                    bound = native_model(scene, runtime)
                    if bound:
                        r["model_sha256"] = bound["sha256"]
                    available = [v["id"] for v in scene["cameras"]]
                else:
                    available = rendered_cameras(path)
                if "cameras" in recipe:
                    names = recipe["cameras"]
                    require(isinstance(names, list) and names, "请至少选择一台相机")
                    r["cameras"] = names
                extra["media_views"] = _views(available, r.get("cameras"))
                if r["video"]:
                    from .extract import _clips, _encoder

                    pieces = _clips(meta["segments"])
                    require(pieces, "请选择有采样数据的回合")
                    require(
                        not any(
                            s["missed"] or s["missing_ticks"] for s in meta["segments"]
                        ),
                        "采样有间断，请改为导出 JPEG。",
                    )
                    extra.update(
                        segments=len(pieces),
                        record_hz=meta["plan"]["requested"]["record_hz"],
                    )
                    try:
                        _encoder()
                    except ValueError:
                        extra["encoder_missing"] = True
        else:
            require(
                (source_entry(root, name) / "manifest.json").is_file(),
                "回放需要原始录制",
            )
            default = (
                "state"
                if scene["backend"] == "mujoco"
                and scene.get("controller") != "data.ctrl"
                else "action"
            )
            mode = r["mode"] = recipe.get("mode", default)
            require(mode in ("state", "action"), "请选择状态或动作回放")
            if scene["backend"] == "mujoco":
                require("integration" in scene, "这份录制未保存回放状态")
                if mode == "action":
                    require(
                        scene.get("controller") == "data.ctrl",
                        "动作回放需要原始执行器指令",
                    )
                bound = native_model(scene, runtime)
                if bound:
                    r["model_sha256"] = bound["sha256"]
            else:
                from .workbench import DESK, PANDA

                require(
                    mode == "action"
                    and scene["backend"] == "isaac"
                    and scene["profile"] in (DESK, PANDA)
                    and not scene.get("diagnostic"),
                    "请选择内置 Isaac 场景的动作回放",
                )
        if "example" in scene and (
            op in ("snapshot", "replay", "contacts")
            or extra.get("direct")
            or (op == "trace" and ("site" in r or "body" in r))
        ):
            from .suites._restore import dependencies

            extra["requirements"] = dependencies(
                scene,
                images=op == "snapshot" or "camera" in r or bool(extra.get("direct")),
            )
    else:
        backend = r["backend"] = recipe.get("backend", "mujoco")
        require(
            backend in ("mujoco", "isaac")
            and (backend == "mujoco" or op in ("scene", "controls")),
            "请选择仿真器",
        )
        extra["backend"] = backend
        if op != "check":
            r["width"] = recipe.get("width", 320)
            require(type(r["width"]) is int and r["width"] in WIDTHS, "请选择相机宽度")
        if backend == "mujoco":
            if "model_sha256" in recipe:
                info = _bound(recipe, runtime, "model")
                r["model_sha256"] = info["sha256"]
                extra["model"] = Path(info["path"]).name
                if "keyframe" in recipe and op != "check":
                    key = recipe["keyframe"]
                    require(
                        isinstance(key, str)
                        and key.isprintable()
                        and key in info["inputs"]["keyframes"],
                        "请选择模型中的关键帧",
                    )
                    r["keyframe"] = key
            elif op != "check":
                r["task"] = recipe.get("task", "push")
                require(
                    isinstance(r["task"], str) and r["task"] in TASKS,
                    "请选择内置的 MuJoCo 任务",
                )
        elif "stage_sha256" in recipe and op == "scene":
            info = _bound(recipe, runtime, "stage")
            r["stage_sha256"] = info["sha256"]
            extra["stage"] = Path(info["path"]).name
        else:
            r["variant"] = recipe.get("variant", "desk")
            require(
                r["variant"] in ("panda", "desk", "bench", "tower"), "请选择内置场景"
            )
        if op == "scene" and backend == "mujoco":
            r["preview"] = recipe.get("preview", False)
            require(type(r["preview"]) is bool, "请选择是否保存预览")
        if op in ("collect", "controls"):
            if op == "controls" and "source" in recipe:
                _table(root, recipe["source"])
                r["source"] = recipe["source"]
            elif op == "controls" and r.get("variant") == "tower":
                extra["controls"] = 1200
            else:
                require(backend == "mujoco", "请选择工作区里的控制表")
                default_steps = FEEDBACK_STEPS if r.get("task") in FEEDBACK else 80
                steps = r["steps"] = recipe.get("steps", default_steps)
                require(
                    type(steps) is int and 1 <= steps <= 36000,
                    "示例支持 1 至 36000 条控制命令",
                )
                if op == "controls":
                    targets = recipe.get("targets")
                    require(
                        isinstance(targets, dict)
                        and targets
                        and all(
                            isinstance(k, str)
                            and k
                            and k.isprintable()
                            and type(v) in (int, float)
                            and math.isfinite(v)
                            for k, v in targets.items()
                        ),
                        "请填写执行器名称和目标值",
                    )
                    r["targets"] = targets
            if backend == "mujoco":
                r["state_only"] = recipe.get("state_only", False)
                require(type(r["state_only"]) is bool, "请选择录制模式")
                if "model_sha256" in r:
                    inputs = info["inputs"]
                    ranges = {a["name"]: a["limits"] for a in inputs["actuators"]}
                    require(ranges, "这个模型没有执行器，请使用场景检查")
                    for name, value in r.get("targets", {}).items():
                        require(name in ranges, "请选择模型中的执行器")
                        limits = ranges[name]
                        require(
                            not limits or limits[0] <= value <= limits[1],
                            "目标值超出执行器范围",
                        )
                    extra["control_hz"] = inputs["rate"]
                else:
                    extra["control_hz"] = FEEDBACK_HZ if r["task"] in FEEDBACK else 20
                if op == "collect" and "task" in r and not r["state_only"]:
                    from .examples import catalog

                    available = catalog()[r["task"]]["cameras"]
                    if "cameras" in recipe:
                        views = recipe["cameras"]
                        require(
                            isinstance(views, list)
                            and views
                            and all(v in available for v in views)
                            and len(set(views)) == len(views),
                            "请选择有效的相机，至少保留一路",
                        )
                        r["cameras"] = views
                    extra["views"] = r.get("cameras", available)
            else:
                extra["control_hz"] = 60
            if "record_hz" in recipe:
                r["record_hz"] = _rate(recipe["record_hz"])
            elif r.get("task") in FEEDBACK:
                r["record_hz"] = FEEDBACK_RECORD_HZ
            elif "control_hz" in extra:
                r["record_hz"] = 5 if backend == "isaac" else extra["control_hz"]
            if "control_hz" in extra:
                require(
                    r["record_hz"] <= extra["control_hz"], "采样频率不能超过控制频率"
                )
                if "steps" in r or "controls" in extra:
                    if r.get("variant") == "tower":
                        require(r["record_hz"] >= 2, "叠放检查至少需要 2 Hz 采样")
                    extra["samples"] = int(
                        (r.get("steps") or extra["controls"])
                        * r["record_hz"]
                        / extra["control_hz"]
                    )
                    require(
                        extra["samples"] > 0, "采样点太少，请增加控制步数或采样频率"
                    )
    require(recipe.keys() <= r.keys(), "配置包含未知字段")
    if "model_sha256" in recipe:
        require(
            recipe["model_sha256"] == r["model_sha256"], "用 --model 绑定录制时的 MJCF"
        )
    return dict(recipe=r, plan=extra)


def terminal(data, root, runtime, *, powershell):
    from .workbench import command_line, runtime_flags

    r = data["recipe"]
    op = r["operation"]
    engine = data["plan"]["backend"]
    flags, custom = [], {}
    if (op == "replay" or op == "controls") and engine == "isaac":
        flags, custom = runtime_flags(runtime)
    if op == "windows":
        args = [
            "windows",
            root / r["source"],
            "--history",
            r["history"],
            "--horizon",
            r["horizon"],
        ]
        if "holdout" in r:
            args.extend(["--holdout", r["holdout"]])
        if "frames" in r:
            args.extend(["--frames", root / r["frames"]])
        if r.get("image_history"):
            args.append("--image-history")
    elif op == "example":
        args = ["example", r["task"], "--seed", r["seed"], "--width", r["width"]]
        if not r["images"]:
            args.append("--no-images")
        if "camera" in r:
            args.extend(["--camera", r["camera"]])
    elif op == "replay":
        args = ["replay", root / r["source"], "--mode", r["mode"]]
    elif op in ("trace", "contacts"):
        args = [op, root / r["source"]]
        if "min_force" in r:
            args.extend(["--min-force", r["min_force"]])
        for k in (*TRACE_KEYS, "segment", "camera", "tail"):
            if k in r:
                args.append(f"--{k}={r[k]}")
    elif op == "snapshot":
        args = [
            "snapshot",
            root / r["source"],
            "--camera",
            r["camera"],
            "--frame",
            r["frame"],
        ]
        if r["cloud"]:
            args.append("--cloud")
    elif op == "extract":
        args = ["extract", root / r["source"], "--format", r["format"]]
        if r["images"]:
            args.append("--images")
        if r["video"]:
            args.append("--video")
        for camera in r.get("cameras", ()):
            args.append(f"--camera={camera}")
    else:
        command = {
            "check": "doctor",
            "scene": "scene",
            "controls": "run",
            "collect": "demo",
        }[op]
        if op == "collect" and "model_sha256" in r:
            command = "run"
        args = [command, "--backend", engine]
        if op == "controls":
            if r.get("source"):
                args.extend(["--controls", _table(root, r["source"])])
            elif "targets" in r:
                for name, value in r["targets"].items():
                    args.append(f"--target={name}={value}")
        for k in ("width", "steps", "task", "variant", "record_hz", "keyframe"):
            if k in r:
                args.extend(["--" + k.replace("_", "-"), r[k]])
        for k in ("state_only", "preview"):
            if r.get(k):
                args.append("--" + k.replace("_", "-"))
        for camera in r.get("cameras", ()):
            args.append(f"--camera={camera}")
    for key, flag in (("model", "--model"), ("stage", "--scene")):
        if key + "_sha256" in r:
            bound = _bound(r, runtime, key)
            args.extend([flag, bound["path"]])
            custom[key] = bound
    if "out" in r:
        args.extend(["--out", root / r["out"]])
    return dict(
        command=command_line([*args, *flags], powershell=powershell),
        needs_file=False,
        runtime=custom or None,
    )


def _inventory(info, out):
    """Keep the live status small even when a model has thousands of links."""
    from base64 import b64encode

    labels = (
        "joints",
        "actuators",
        "bodies",
        "sites",
        "sensors",
        "cameras",
        "keyframes",
        "articulations",
    )
    result = dict(
        counts={k: len(info[k]) for k in labels if k in info},
        fields={
            k: info[k]
            for k in (
                "control_hz",
                "physics_dt",
                "meters_per_unit",
                "up_axis",
                "nq",
                "nv",
                "nu",
            )
            if k in info
        },
        entries={k: info[k][:64] for k in labels if k in info},
        previews={},
    )
    if info.get("preview"):
        from io import BytesIO
        from PIL import Image

        for key, item in list(info["preview"].items())[:4]:
            with Image.open(out / item["file"]) as image:
                image.thumbnail((360, 270))
                buf = BytesIO()
                image.save(buf, format="JPEG", quality=86)
                result["previews"][key] = b64encode(buf.getvalue()).decode("ascii")
    return result


def execute(checked, root, runtime, progress):
    from .workbench import child, source_entry

    r = checked["recipe"]
    backend = checked["plan"]["backend"]
    op = r["operation"]
    out = child(root, r["out"]) if r.get("out") else None
    if op == "windows":
        from .windows import windows

        start = perf_counter()
        progress("校验数据并按回合切分训练样本")
        result = windows(
            _window_source(root, r["source"]),
            history=r["history"],
            horizon=r["horizon"],
            holdout=r.get("holdout"),
            frames=_window_source(root, r["frames"]) if "frames" in r else None,
            image_history=r.get("image_history", False),
            out=out,
        )
        return dict(
            operation=op,
            episode=r.get("out"),
            tool=result,
            backend=backend,
            wall_s=perf_counter() - start,
        )
    source = source_entry(root, r["source"]) if r.get("source") else None
    model = model_path(r, runtime)
    kit = {
        k: v
        for k, v in runtime.items()
        if k not in ("model", "stage", "factory", "binding")
    }
    start = perf_counter()
    if op == "scene":
        from .scenes import scene

        progress("读取模型和相机")
        path = None
        if r.get("stage_sha256"):
            bound = _bound(r, runtime, "stage")
            require(
                binding(bound["path"], "stage") == bound, "场景已变化，请重新打开工作台"
            )
            path = bound["path"]
        info = scene(
            backend,
            out=out,
            model=model,
            stage=path,
            **{
                k: r[k]
                for k in ("task", "keyframe", "width", "preview", "variant")
                if k in r
            },
        )
        result = _inventory(info, out)
    elif op == "check":
        from .tool_cli import native_doctor

        result = native_doctor(model=model)
    elif op in ("snapshot", "trace", "contacts", "example"):
        from .workbench import _store_player

        reports = root / ".s2h-reports"
        require(
            not reports.is_symlink() and reports.resolve() == reports, "报告路径无效"
        )
        reports.mkdir(exist_ok=True)
        if op == "example":
            from . import suites

            progress("运行控制器并核对回放")
            pages = {}
            result = suites.run(
                r["task"],
                out,
                seed=r["seed"],
                width=r["width"],
                images=r["images"],
                cameras=[r["camera"]] if "camera" in r else None,
                pages=pages,
            )
            return dict(
                operation=op,
                episode=r["out"],
                backend=backend,
                tool=result,
                report=_store_player(reports, pages["report"]),
                path_view=_store_player(reports, pages["path"]),
                wall_s=perf_counter() - start,
            )
        if op == "contacts":
            from .contacts import save_contacts

            progress("计算接触时间线")
            info, html = save_contacts(
                source,
                out,
                model=model,
                segment=r.get("segment"),
                min_force=r.get("min_force"),
            )
            result = {k: info[k] for k in ("method", "threshold_n", "ticks", "windows")}
        elif op == "trace":
            from .motion import save_trace

            progress("计算三维轨迹与速度")
            info, html = save_trace(
                source,
                out,
                model=model,
                **{
                    k: r[k]
                    for k in (*TRACE_KEYS, "segment", "camera", "tail")
                    if k in r
                },
            )
            result = dict(
                target=info["target"],
                camera=info["camera"],
                samples=info["samples"],
                distance_m=sum(info["segment_distance_m"].values()),
                segments=len(info["segments"]),
            )
        else:
            from .mj.snapshot import save_snapshot

            progress("生成彩色图、深度与分割标注")
            shot, html = save_snapshot(
                source,
                out,
                camera=r["camera"],
                frame=r["frame"],
                cloud=r["cloud"],
                model=model,
            )
            result = {
                key: shot[key]
                for key in (
                    "frame",
                    "camera",
                    "resolution",
                    "points",
                    "cloud",
                    "time_s",
                )
            }
        return dict(
            operation=op,
            episode=r["out"],
            backend=backend,
            tool=result,
            report=_store_player(reports, html),
            wall_s=perf_counter() - start,
        )
    elif op == "extract":
        from .extract import extract

        progress("读取指令和采样表")
        result = extract(
            source,
            out,
            format=r["format"],
            images=r["images"],
            video=r["video"],
            cameras=r.get("cameras"),
            model=model,
        )
    elif op == "replay":
        progress("核对回放与原始轨迹")
        if backend == "mujoco":
            from .mj import replay

            result = replay(source, out, model=model, mode=r["mode"])["result"]
        else:
            from .replay import replay

            result = replay(source, out, mode=r["mode"], **kit)["result"]
    else:
        progress("执行控制并记录轨迹")
        controls = _table(root, r["source"]) if source else None
        if backend == "isaac":
            from .controls import isaac_run

            run = isaac_run(
                out,
                variant=r["variant"],
                width=r["width"],
                controls=controls,
                record_hz=r["record_hz"],
                **kit,
            )
            metrics = dict(peak_mib=run["device_peak_mib"])
            if "stack" in run["result"]:
                metrics["task_success"] = run["result"]["stack"]["passed"]
                metrics["stack"] = run["result"]["stack"]
            return metrics
        from .mj import record

        run = record(
            out,
            model=model,
            controls=controls,
            **({"names": r["cameras"]} if "cameras" in r else {}),
            **{
                k: r[k]
                for k in (
                    "task",
                    "steps",
                    "keyframe",
                    "width",
                    "record_hz",
                    "state_only",
                    "targets",
                )
                if k in r
            },
        )
        metrics = {
            k: run[k]
            for k in (
                "goal_distance_m",
                "angle_error_rad",
                "tipped",
                "pieces",
                "caught",
                "released",
                "posts_passed",
                "parking_error_m",
                "hoops_passed",
                "landing_error_m",
                "placement_error_m",
                "final_sway_deg",
                "final_second_peak_deg",
                "max_tracking_error_m",
                "obstacle_contact",
            )
            if k in run
        }
        if "reached" in run:
            metrics["task_success"] = run["reached"]
        return metrics
    return dict(
        operation=op,
        episode=r.get("out"),
        tool=result,
        backend=backend,
        wall_s=perf_counter() - start,
    )
