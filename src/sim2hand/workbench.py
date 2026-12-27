"""Small, reproducible recipes shared by the local editor, CLI and Python."""

from __future__ import annotations
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import shlex
import time
from uuid import uuid4

from .adapters.isaac.desk import VERSION as DESK
from .adapters.isaac.handover import DEMO_STEPS, PROFILE as PANDA
from .config import Config
from .inspect import inspect, require
from .storage import write_json

SCHEMA = "s2h.recipe.v1"
_BUDGET = {"reserve": 1200, "disk": 1024}
_SAFE = re.compile(r"[\w\-][\w\-. ()]{0,79}", re.UNICODE)


def _steps(backend, variant):
    if backend == "isaac" and variant == "panda":
        return DEMO_STEPS
    return {"cpu": 180, "isaac": 420, "robosuite": 120}[backend]


def child(root, name):
    """The editor accepts one ordinary file or folder name under its chosen workspace."""
    if (
        not isinstance(name, str)
        or not _SAFE.fullmatch(name)
        or name.endswith((" ", "."))
        or Path(name).is_reserved()
        or name.endswith(".inprogress")
    ):
        raise ValueError("使用一个项目名，可包含中文、数字、空格、短横线、点和下划线")
    root = Path(root).resolve()
    path = root / name
    require(
        path.resolve() == path and not path.is_symlink(),
        "请选择工作区内的普通文件或目录",
    )
    return path


def _restorable(scene, runtime):
    from .adapters.isaac.bundle import PROFILE
    from .adapters.isaac.rigid import PROFILE as RIGID

    if scene.get("backend") != "isaac":
        return False
    if scene.get("profile") in (DESK, PANDA, PROFILE):
        return True
    factory = (runtime or {}).get("factory")
    return bool(
        scene.get("profile") == RIGID
        and factory
        and scene.get("asset", {}).get("sha256") == factory["host_sha256"]
    )


def catalog(root, runtime=None):
    items = []
    for path in Path(root).iterdir():
        try:
            path = child(root, path.name)
        except (ValueError, OSError, RuntimeError):
            continue
        kind = None
        details = {}
        if path.is_dir():
            if (path / "render.json").is_file():
                kind = "rgb"
            elif (path / "compat.json").is_file():
                kind = "compat"
            elif (path / "manifest.json").is_file():
                try:
                    m = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
                    if m.get("status") == "complete":
                        scene = m.get("scene", {})
                        kind = scene.get("backend", "episode")
                        if kind == "isaac":
                            if _restorable(scene, runtime):
                                cameras = scene.get("cameras", [])
                                Config().resolve(cameras)
                                details = dict(
                                    profile=scene.get("profile"),
                                    mounts=scene.get("mounts", []),
                                    cameras=[
                                        {
                                            k: c[k]
                                            for k in (
                                                "id",
                                                "resolution",
                                                "parent",
                                                "fx_px",
                                                "offset",
                                                "look_at",
                                                "up",
                                                "clip_m",
                                            )
                                            if k in c
                                        }
                                        for c in cameras
                                    ],
                                )
                            else:
                                kind = "custom"
                except (OSError, ValueError, AttributeError, KeyError, TypeError):
                    continue
            elif (path / "diagnosis.json").is_file():
                kind = "diagnosis"
        elif path.is_file() and path.suffix.lower() in (".h5", ".hdf5"):
            kind = "native"
        if kind:
            items.append(
                dict(
                    name=path.name,
                    kind=kind,
                    mtime=int(path.stat().st_mtime),
                    **details,
                )
            )
    return sorted(items, key=lambda x: -x["mtime"])


def _views(scene, changes):
    from .render import validate_spec

    names = {view["id"] for view in scene["cameras"]}
    require(
        isinstance(changes, dict) and changes.keys() <= names, "请检查修改的相机名称"
    )
    result = []
    for view in scene["cameras"]:
        override = changes.get(view["id"], {})
        require(
            isinstance(override, dict)
            and override.keys()
            <= {"parent", "resolution", "fx_px", "offset", "look_at", "up", "clip_m"},
            "补图只能修改镜头参数与挂点",
        )
        updated = {**view, **override}
        if override:
            if "clip_m" in override:
                clip = override["clip_m"]
                require(
                    isinstance(clip, list)
                    and len(clip) == 2
                    and all(type(v) in (float, int) for v in clip)
                    and 0 < clip[0] < clip[1] < float("inf"),
                    "近裁剪距离须大于零且小于远裁剪距离",
                )
            validate_spec(updated, scene)
        result.append(updated)
    return result


def framing(request, root, *, runtime=None):
    """Revalidate the recipe and the chosen camera. No USD or script execution."""
    from .episode import metadata
    from .framing import preview

    recipe = plan(request["recipe"], root, runtime=runtime)["recipe"]
    require(recipe["operation"] == "render", "请选择状态源和独立的补图输出")
    source = child(root, recipe["source"])
    scene = metadata(source, verify=False)["scene"]
    views = _views(scene, recipe.get("view_changes", {}))
    match = [view for view in views if view["id"] == request["camera"]]
    require(len(match) == 1, "请检查修改的相机名称")
    return preview(source, match[0])


def plan(recipe, root, *, runtime=None):
    require(
        isinstance(recipe, dict) and recipe.get("schema") == SCHEMA,
        "请选择 Sim2Hand v1 配置",
    )
    op = recipe.get("operation")
    require(op in ("collect", "render", "inspect", "doctor"), "未知操作")
    fields = {
        "schema",
        "operation",
        "source",
        "out",
        "backend",
        "steps",
        "variant",
        "width",
        "config",
        "cameras",
        "render_preset",
        "probe",
        "save_preview",
        "budget",
        "host_sha256",
        "view_changes",
        "watch_frames",
        "target_hz",
        "export_check",
        "export_task",
        "legacy_post_update",
    }
    require(not set(recipe) - fields, "配置包含未知字段")
    require(
        "export_check" not in recipe
        or (op == "inspect" and type(recipe["export_check"]) is bool),
        "导出预检仅适用于数据检查",
    )
    require(
        not {"export_task", "legacy_post_update"} & recipe.keys()
        or recipe.get("export_check"),
        "请先启用导出预检",
    )
    require(op == "render" or "render_preset" not in recipe, "仅在补图时设置渲染方式")
    require(op == "render" or "view_changes" not in recipe, "仅在补图时修改镜头")
    require(
        (op == "doctor" and recipe.get("probe"))
        or not {"watch_frames", "target_hz"} & recipe.keys(),
        "连续测量仅适用于显存探针",
    )
    r = dict(schema=SCHEMA, operation=op)
    extra = {}
    if op in ("collect", "render") or (op == "doctor" and recipe.get("probe")):
        out = child(root, recipe.get("out"))
        require(not out.is_file(), "此名称已被文件使用")
        if op != "render":
            from .runtime import preflight_only

            require(
                not out.exists()
                or (
                    (op == "doctor" or recipe.get("backend") in ("host", "isaac"))
                    and preflight_only(out)
                ),
                "已有同名目录，请换一个新名称",
            )
        elif out.exists():
            require(
                (out / ".render-lock").is_file()
                and not (out / "manifest.json").exists(),
                "请选择新的补图目录，或先前的渲染目录",
            )
        r["out"] = out.name
    use_source = op in ("render", "inspect") or (op == "doctor" and "source" in recipe)
    if use_source:
        src = child(root, recipe.get("source"))
        require(src.exists(), "找不到源数据，请选择工作区中的轨迹")
        r["source"] = src.name
        if recipe.get("export_check"):
            require(
                not src.is_dir()
                or (src / "manifest.json").is_file()
                or (src / "render.json").is_file(),
                "请选择原生 RGB 文件、完整录制或已合并的补图结果",
            )
            r["export_check"] = True
            if "legacy_post_update" in recipe:
                require(
                    src.is_file() and recipe["legacy_post_update"] is True,
                    "仅对原生 Cobot RGB 文件确认更新后采样",
                )
                r["legacy_post_update"] = True
            extra["state_only"] = (
                src.is_dir()
                and (src / "manifest.json").is_file()
                and not (src / "render.json").is_file()
            )
            if "export_task" in recipe:
                task = recipe["export_task"]
                require(
                    src.is_dir()
                    and isinstance(task, str)
                    and task.strip()
                    and task.isprintable(),
                    "请为 Sim2Hand 录制填写单行任务描述",
                )
                r["export_task"] = task.strip()
    if "save_preview" in recipe:
        require(
            op == "collect"
            and recipe.get("backend") == "isaac"
            and type(recipe["save_preview"]) is bool,
            "录制视口仅用于 Isaac 采集",
        )
    variant = recipe.get("variant", "desk")
    host = op == "collect" and recipe.get("backend") == "host"
    setup = op == "doctor" and recipe.get("probe") is True and "host_sha256" in recipe
    require(
        "config" not in recipe
        or op == "collect"
        or (
            op == "doctor"
            and recipe.get("probe") is True
            and not use_source
            and not setup
        ),
        "仅内置场景探针可配置相机用途",
    )
    require(
        host or setup or "host_sha256" not in recipe, "脚本摘要仅用于已绑定的本机脚本"
    )
    if "variant" in recipe:
        require(
            (
                (op == "collect" and recipe.get("backend") == "isaac")
                or (op == "doctor" and recipe.get("probe") is True)
            )
            and variant in ("desk", "bench", "panda"),
            "请选择内置场景",
        )
    if host or setup:
        bound = (runtime or {}).get("binding")
        require(
            bound and recipe.get("host_sha256") == bound["host_sha256"],
            "用 --host 明确选择相同的本机脚本，工作台不从配置文件加载代码",
        )
        r["host_sha256"] = bound["host_sha256"]
        extra["script"] = Path(bound["host"]).name
    if host:
        require(
            set(recipe)
            <= {"schema", "operation", "out", "backend", "host_sha256", "budget"},
            "自有脚本管理控制步数、相机和记录频率",
        )
        r["backend"] = "host"
    elif op == "collect":
        backend = recipe.get("backend", "cpu")
        require(backend in ("cpu", "isaac", "robosuite"), "未知后端")
        steps = recipe.get("steps", _steps(backend, variant))
        require(
            type(steps) is int and 1 <= steps <= 36000, "示例支持 1 至 36000 条控制命令"
        )
        r.update(backend=backend, steps=steps)
        if backend == "robosuite":
            extra.update(samples=steps, sim_s=steps / 20, cameras={}, conflicts=[])
        else:
            cfg = Config(**recipe.get("config", {}))
            require(
                cfg.record_hz <= 60
                and cfg.preview_fps <= 60
                and cfg.preset != "serial",
                "采集和预览频率上限为 60 Hz",
            )
            require(
                cfg.queue_bytes <= 512 * 1024**2
                and cfg.queue_frames <= 65536
                and cfg.timeout_s <= 120,
                "本地界面限制队列为 512 MiB、65536 帧和 120 秒超时",
            )
            cameras = []
            if backend == "isaac":
                from .adapters.isaac.desk import training_views

                r["variant"] = variant
                r["width"] = recipe.get("width", 320)
                cameras = training_views(variant, r["width"])
            r["config"] = asdict(cfg)
            extra = cfg.resolve(cameras)
            from fractions import Fraction

            count = int(steps * Fraction(str(cfg.record_hz)) / 60)
            require(
                count >= (2 if backend == "cpu" else 1),
                "采样点太少，请增加控制步数或采样频率",
            )
            if recipe.get("save_preview"):
                from .showcase import PREVIEW_LIMIT

                require(
                    cfg.preset == "low-vram" and cfg.preview_fps > 0,
                    "录制视口需要可见的低显存预览",
                )
                r["save_preview"] = True
                extra["preview_limit"] = PREVIEW_LIMIT
            extra.update(samples=count, sim_s=steps / 60)
    elif op == "render":
        require(
            (src / "manifest.json").is_file() and src != out,
            "请选择状态源和独立的补图输出",
        )
        from .episode import metadata

        m = metadata(src, verify=False)
        scene = m["scene"]
        require(
            _restorable(scene, runtime),
            "此场景没有已注册的独立还原器",
        )
        Config().resolve(scene["cameras"])
        names = [c["id"] for c in scene["cameras"]]
        extra["profile"] = scene["profile"]
        requested = recipe.get("cameras", names)
        require(
            isinstance(requested, list)
            and requested
            and len(set(requested)) == len(requested)
            and set(requested) <= set(names),
            "请选择有效的相机，至少保留一路",
        )
        r["cameras"] = requested
        if "render_preset" in recipe:
            require(
                recipe["render_preset"] in ("serial", "reuse"),
                "请选择逐路独立启动或复用渲染进程",
            )
            r["render_preset"] = recipe["render_preset"]
        changes = recipe.get("view_changes", {})
        views = _views(scene, changes)
        if changes:
            r["view_changes"] = changes
        extra["sizes"] = {c["id"]: c["resolution"] for c in views}
        extra.update(
            samples=m["samples"], images=m["samples"] * len(requested), cameras=names
        )
    elif op == "doctor":
        require(type(recipe.get("probe", False)) is bool, "请指定是否启动 Isaac 诊断")
        r["probe"] = recipe.get("probe", False)
        if "watch_frames" in recipe:
            n = recipe["watch_frames"]
            require(type(n) is int and 1 <= n <= 600, "连续观测组数应在 1 到 600 之间")
            r["watch_frames"] = n
        if "target_hz" in recipe:
            hz = recipe["target_hz"]
            require(
                type(hz) in (int, float) and 0 < hz <= 1000,
                "目标频率应大于 0 且不超过 1000 Hz",
            )
            r["target_hz"] = hz
        if setup:
            extra.update(target_hz=r.get("target_hz"), live=[])
            require(
                set(recipe)
                <= {
                    "schema",
                    "operation",
                    "out",
                    "probe",
                    "host_sha256",
                    "budget",
                    "watch_frames",
                    "target_hz",
                },
                "请单独选择已绑定的本机脚本",
            )
        elif use_source:
            from .episode import metadata

            require(r["probe"] and "variant" not in recipe, "请单独选择已采集的场景")
            recording = metadata(src, verify=False)
            scene = recording["scene"]
            require(_restorable(scene, runtime), "此场景没有已注册的独立还原器")
            extra.update(
                profile=scene["profile"],
                cameras=[c["id"] for c in scene["cameras"]],
                target_hz=r.get(
                    "target_hz", recording["plan"]["requested"]["record_hz"]
                ),
                live=[
                    name
                    for name, view in recording["plan"]["cameras"].items()
                    if view["effective"] == "live"
                ],
            )
        elif r["probe"]:
            from .adapters.isaac.desk import training_views

            r["width"] = recipe.get("width", 320)
            if "variant" in recipe:
                r["variant"] = variant
            views = training_views(variant, width=r["width"])
            config = recipe.get("config", {})
            require(
                isinstance(config, dict) and set(config) <= {"cameras", "consumers"},
                "探针仅接受相机模式和用途",
            )
            cameras = Config(**config).resolve(views)["cameras"]
            if config:
                r["config"] = config
            extra.update(
                target_hz=r.get("target_hz", 5),
                live=[
                    name
                    for name, view in cameras.items()
                    if view["effective"] == "live"
                ],
            )
    require(
        "width" not in recipe or "width" in r, "分辨率仅适用于 Isaac 采集和场景诊断"
    )
    if "budget" in recipe:
        require(
            (op == "collect" and r["backend"] in ("isaac", "host"))
            or op == "render"
            or r.get("probe"),
            "资源预留仅适用于 Isaac 任务",
        )
        limits = recipe["budget"]
        require(
            isinstance(limits, dict)
            and set(limits) == {"reserve_mib", "disk_mib"}
            and all(type(v) is int and 0 <= v <= 2**31 - 1 for v in limits.values()),
            "请用非负整数填写显存和磁盘预留量",
        )
        r["budget"] = dict(limits)
    return dict(recipe=r, plan=extra)


def effective_runtime(recipe, runtime):
    """An imported recipe may increase, never lower, the launcher's resource reserves."""
    settings = dict(runtime or {})
    if "budget" in recipe:
        for key, default in _BUDGET.items():
            settings[key] = max(
                settings.get(key, default), recipe["budget"][key + "_mib"]
            )
    return settings


def runtime_flags(runtime):
    """Keep interpreter, budget and timeout settings when suggesting another Kit job."""
    flags = []
    custom = {}
    for field, option, default in [
        ("python", "--isaac-python", None),
        ("graphics", "--graphics", None),
        ("reserve", "--reserve-mib", 1200),
        ("disk", "--disk-mib", 1024),
        ("timeout", "--timeout", 600),
    ]:
        value = runtime.get(field, default)
        if value != default:
            flags.extend([option, value])
            custom[field] = value
    return flags, custom


def command_line(args, *, powershell=os.name == "nt", executable="s2h"):
    def quote(arg):
        if not powershell:
            return shlex.quote(str(arg))
        if re.fullmatch(r"[A-Za-z0-9_.-]+", str(arg)):
            return str(arg)
        return "'" + re.sub(r"['‘’‚‛]", lambda m: "'" + m[0], str(arg)) + "'"

    return " ".join(map(quote, [executable, *args]))


def terminal_command(data, root, runtime=None, *, powershell=os.name == "nt"):
    """Translate a validated editor plan to CLI flags. Preserve richer recipes intact."""
    r = data["recipe"]
    runtime = effective_runtime(r, runtime)
    if runtime.get("python") is not None:
        from .doctor import interpreter

        # The copyable command and Python snippet may run from the downloads folder.
        # Preserve virtual-environment launchers rather than resolving the final symlink.
        launcher = interpreter(runtime["python"])
        if launcher:
            runtime["python"] = str(launcher)
    op = r["operation"]
    root = Path(root).resolve()
    use_kit = op != "inspect" and r.get("backend", "isaac") in ("isaac", "host")
    flags, custom = runtime_flags(runtime) if use_kit else ([], {})
    needs_file = False
    if op == "collect" and r["backend"] == "host":
        binding = runtime["binding"]
        args = ["capture", binding["host"], "--out", root / r["out"]]
        custom["binding"] = binding
    elif op == "collect":
        backend = r["backend"]
        args = [
            "demo",
            "--backend",
            backend,
            "--out",
            root / r["out"],
        ]
        if r["steps"] != _steps(backend, r.get("variant")):
            args.extend(["--steps", r["steps"]])
        if backend != "robosuite":
            c = Config(**r["config"])
            baseline = Config()
            needs_file = any(
                getattr(c, key) != getattr(baseline, key)
                for key in ("queue_frames", "queue_bytes", "timeout_s")
            ) or any(
                x["consumers"] != ["training"] for x in data["plan"]["cameras"].values()
            )
            defaults = (
                Config()
                if backend == "isaac"
                else Config(preset="minimal", record_hz=20, preview_fps=0)
            )
            if c.preset != defaults.preset or backend == "isaac":
                args.extend(["--preset", c.preset])
            if c.record_hz != defaults.record_hz:
                args.extend(["--record-hz", c.record_hz])
            if c.preview_fps != defaults.preview_fps:
                args.extend(["--preview-fps", c.preview_fps])
            if backend == "isaac":
                if r.get("save_preview"):
                    args.append("--save-preview")
                if r["variant"] != "desk":
                    args.extend(["--variant", r["variant"]])
                for name, spec in data["plan"]["cameras"].items():
                    if spec["effective"] == "live":
                        args.extend(["--live", name])
    elif op == "render":
        args = [
            "render",
            root / r["source"],
            "--preset",
            r.get("render_preset", "serial"),
            "--out",
            root / r["out"],
        ]
        if r["cameras"] != data["plan"]["cameras"]:
            for name in r["cameras"]:
                args.extend(["--camera", name])
        needs_file = bool(r.get("view_changes"))
    elif op == "inspect":
        report = root / ".s2h-reports" / (r["source"] + ".html")
        if r.get("export_check"):
            args = ["export", root / r["source"], "--check-only", "--html", report]
            if data["plan"]["state_only"]:
                args.append("--state-only")
            if r.get("legacy_post_update"):
                args.append("--legacy-post-update")
            if "export_task" in r:
                args.append("--task=" + r["export_task"])
        else:
            args = ["inspect", root / r["source"], "--html", report]
    else:
        args = ["doctor", "--backend", "isaac", "--out", root / r.get("out", "probe")]
        if r["probe"]:
            args.append("--probe-scene")
            if "watch_frames" in r:
                args.extend(["--watch-frames", r["watch_frames"]])
            if "target_hz" in r:
                args.extend(["--target-hz", r["target_hz"]])
            if "config" in r:
                needs_file = any(
                    consumers != ["training"]
                    for consumers in (r["config"].get("consumers") or {}).values()
                )
                for name in data["plan"]["live"]:
                    args.extend(["--live", name])
            if r.get("source"):
                args.extend(["--episode", root / r["source"]])
            if "host_sha256" in r:
                custom["binding"] = runtime["binding"]
                args.extend(["--host", runtime["binding"]["host"]])
            if r.get("variant", "desk") != "desk":
                args.extend(["--variant", r["variant"]])
    if data["plan"].get("profile") == "isaac_rigid_v1":
        custom["factory"] = runtime["factory"]
        flags.extend(["--restorer", runtime["factory"]["host"]])
    if needs_file:
        args = ["launch", "sim2hand.json", "--root", root]
    elif r.get("width", 320) != 320:
        args.extend(["--width", r["width"]])

    return dict(
        command=command_line([*args, *flags], powershell=powershell),
        needs_file=needs_file,
        runtime=custom or None,
    )


def execute(recipe, root="runs", *, runtime=None, progress=lambda s: None):
    """Run one explicit job. No shell, package manager or background daemon."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    checked = plan(recipe, root, runtime=runtime)
    r = checked["recipe"]
    runtime = effective_runtime(r, runtime)
    binding = runtime.pop("binding", None)
    factory = runtime.pop("factory", None)
    if checked["plan"].get("profile") == "isaac_rigid_v1":
        runtime["restorer"] = factory["host"]
    op = r["operation"]
    out = child(root, r["out"]) if r.get("out") else None
    source = child(root, r["source"]) if r.get("source") else None
    begin = time.perf_counter()
    measurement = {}
    if op == "collect":
        backend = r["backend"]
        if backend == "host":
            from .workflow import capture_host

            progress("运行已绑定的本机脚本")
            result = capture_host(binding, out, **runtime)
            measurement = dict(peak_mib=result["device_peak_mib"])
        elif backend == "cpu":
            from .demo import cpu_demo

            progress("生成 CPU 示例并检查错位反例")
            cpu_demo(out, Config(**r["config"]), r["steps"])
        elif backend == "isaac":
            from .workflow import collect

            progress("启动 Isaac Sim，按选定频率记录状态")
            result = collect(
                out,
                config=Config(**r["config"]),
                steps=r["steps"],
                variant=r["variant"],
                width=r["width"],
                save_preview=r.get("save_preview", False),
                **runtime,
            )
            measurement = dict(
                peak_mib=result["device_peak_mib"],
                products=len(result["result"]["training_products"]),
                task_success=result["result"]["success"],
            )
        else:
            from .adapters.robosuite import demo

            progress("在 MuJoCo 中运行双 Panda 控制器")
            demo(out, steps=r["steps"])
        source = out
    elif op == "render":
        from .render import render
        from .episode import metadata

        progress("预检场景和轨迹，逐路补图")
        result = render(
            source,
            out,
            names=r["cameras"],
            preset=r.get("render_preset", "serial"),
            cameras=_views(metadata(source, verify=False)["scene"], r["view_changes"])
            if "view_changes" in r
            else None,
            after_camera=lambda n: progress(n + " 已验证并提交"),
            **runtime,
        )
        measurement.update(render_id=result["render_id"])
        source = out
    elif op == "doctor":
        from .doctor import assess, doctor

        progress("检查解释器、监控权限和设备状态")
        data = doctor("isaac", runtime.get("python"), root)
        if r["probe"]:
            from .workflow import probe

            progress("启动隔离探针，依次测量预览、训练相机和编码")
            run = probe(
                out,
                width=r.get("width", 320),
                variant=r.get("variant", "desk"),
                episode=source,
                host=binding if "host_sha256" in r else None,
                watch_frames=r.get("watch_frames", 24),
                target_hz=r.get("target_hz"),
                camera_config=r.get("config"),
                **runtime,
            )
            data.update(
                source=out.name,
                levels=run["result"]["levels"],
                advice=run["advice"],
                status=run["result"]["status"],
                stop=run["result"].get("stopped_before"),
                gate=run["result"].get("gate"),
                reserve=run["result"]["reserve_mib"],
                disk=run["result"]["disk_mib"],
            )
        else:
            data = assess(data, runtime)
        return dict(operation=op, doctor=data, wall_s=time.perf_counter() - begin)
    if r.get("export_check"):
        from .export import check_export

        progress("核对分段、时间戳与训练配对")
        result = check_export(
            source,
            state_only=checked["plan"]["state_only"],
            task=r.get("export_task"),
            legacy_post_update=r.get("legacy_post_update", False),
        )
    else:
        progress("核对时间索引、状态、图像并制作本地报告")
        result = inspect(source)
    from .report import write_report

    token = uuid4().hex
    reports = root / ".s2h-reports"
    require(not reports.is_symlink() and reports.resolve() == reports, "报告路径无效")
    reports.mkdir(exist_ok=True)
    write_report(source, result, reports / (token + ".html"))
    write_json(reports / (token + ".json"), result)
    if op == "render" and set(r["cameras"]) == {"high", "left", "right"}:
        capture = child(root, r["source"])
        from .showcase import PREVIEW_LIMIT, showcase

        preview = (capture / "preview/index.json").is_file()
        if preview and result["frames"] > PREVIEW_LIMIT:
            measurement["playback_error"] = (
                f"同步回放最多支持 {PREVIEW_LIMIT} 个样本，图像与报告已保留"
            )
        elif preview:
            progress("制作同步回放")
            player = uuid4().hex
            try:
                showcase(capture, out, reports / (player + ".html"))
            except (ValueError, OSError, KeyError, TypeError) as exc:
                # The optional viewport file may be missing or have a different
                # render mode. Preserve the already validated training data.
                measurement["playback_error"] = str(exc)
            else:
                measurement["playback"] = player
    summary = {
        k: result.get(k)
        for k in (
            "task",
            "profile",
            "backend",
            "frames",
            "controls",
            "decoded",
            "image_layout",
            "image_sources",
            "missed",
            "dt_range",
            "phase",
            "nominal_fps",
            "cameras",
            "notes",
            "capabilities",
        )
    }
    summary["missing_ticks"] = result.get("missing_ticks")
    if "export_check" in result:
        summary["export_check"] = result["export_check"]
    return dict(
        operation=op,
        episode=source.name,
        report=token,
        summary=summary,
        wall_s=time.perf_counter() - begin,
        **measurement,
    )
