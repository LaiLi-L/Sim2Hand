"""Thin console entry point over the same Python operations used by the UI."""

import argparse
import json
from pathlib import Path
import sys


def parser():
    from . import __version__
    from .tasks import TASKS
    from .config import BENCHMARK_TIMEOUT_S
    from .tool_cli import add_commands, model_option
    from .preflight import add_arguments as add_preflight_arguments

    root = argparse.ArgumentParser(
        prog="s2h",
        description="A lightweight robotics toolkit for MuJoCo and Isaac Sim.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Quick start
  s2h ui
  s2h demo --backend cpu --out runs/check
  s2h inspect runs/check --html runs/check/report.html
  s2h init --out quickstart

MuJoCo
  s2h example
  s2h example flight
  s2h trace runs/flight/state --list
  s2h snapshot runs/flight/state --camera chase --frame 50 --out runs/shot
  s2h trace runs/flight/state --object flight --out runs/path
  s2h demo --backend mujoco --task push --out runs/push
  s2h contacts runs/push --out runs/touch
  s2h scene --backend mujoco --model robot.xml --out runs/robot
  s2h run --backend mujoco --model robot.xml --controls runs/robot/controls.csv --out runs/trial
  s2h extract runs/push --format csv --out runs/tables

Camera setup
  s2h preflight quickstart/cameras.json --mount pusher

Isaac Sim
  s2h doctor --backend isaac --probe-scene --variant panda --out runs/probe
  s2h demo --backend isaac --variant panda --out runs/handover
  s2h render runs/handover --out runs/rgb
  s2h validate runs/rgb --html runs/report.html""",
    )
    root.add_argument("--version", action="version", version=f"Sim2Hand {__version__}")
    commands = root.add_subparsers(dest="command", required=True)
    from .micrave import add_arguments as monitor_arguments
    from .windows import add_arguments as window_arguments

    monitor_arguments(
        commands.add_parser(
            "micrave", help="Pin a small CPU, GPU and memory monitor to the desktop"
        )
    )
    window_arguments(
        commands.add_parser(
            "windows", help="Prepare episode-safe observation and action windows"
        )
    )
    p = commands.add_parser(
        "init",
        help="Create editable Isaac Sim and MuJoCo scripts without launching either engine",
    )
    p.add_argument("--out", type=Path, required=True, help="New project directory")
    add_preflight_arguments(
        commands.add_parser(
            "preflight", help="Check camera declarations before launching a simulator"
        )
    )
    p = commands.add_parser(
        "ui", help="Start a temporary local editor and launch jobs on this computer"
    )
    p.add_argument(
        "--root",
        type=Path,
        default=Path("runs"),
        help="Workspace for recordings, renders and reports (default: runs)",
    )
    p.add_argument(
        "--port", type=int, default=0, help="Local port (default: select a free port)"
    )
    p.add_argument(
        "--no-open",
        action="store_true",
        help="Print the local URL without opening a browser",
    )
    p.add_argument(
        "--host",
        type=Path,
        help="Bind one reviewed local Isaac capture script to Studio",
    )
    p.add_argument(
        "--restorer",
        type=Path,
        help="Allow a reviewed local RigidScene factory for matching recordings",
    )
    model_option(p)
    p.add_argument(
        "--scene", type=Path, help="Bind one trusted local USD for the scene inspector"
    )
    runtime_options(p)
    add_commands(commands)
    p = commands.add_parser(
        "capture", help="Run your trusted Isaac script with s2h.attach(adapter)"
    )
    p.add_argument(
        "host", type=Path, help="Your Python file. Forward script arguments after --"
    )
    p.add_argument("--out", type=Path, required=True)
    runtime_options(p)
    p = commands.add_parser(
        "pack",
        help="Copy a recording and its pinned scene without worker logs or scripts",
    )
    p.add_argument("path", type=Path)
    p.add_argument("--out", type=Path, required=True, help="New folder or .zip archive")
    from .presets import setups

    p = commands.add_parser(
        "launch", help="Run or preview a built-in preset or a Studio JSON recipe"
    )
    launch = p.add_mutually_exclusive_group(required=True)
    launch.add_argument("recipe", type=Path, nargs="?")
    launch.add_argument("--preset", choices=tuple(setups()), help="Built-in recipe")
    launch.add_argument(
        "--list", action="store_true", help="List the available presets"
    )
    p.add_argument("--out", help="Use a new run name inside --root")
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument(
        "--plan-only",
        action="store_true",
        help="Check the recipe and print the plan without starting a job",
    )
    p.add_argument(
        "--host",
        type=Path,
        help="Explicitly bind the script matching a host capture recipe",
    )
    p.add_argument(
        "--restorer",
        type=Path,
        help="Explicitly bind a reviewed local RigidScene factory",
    )
    model_option(p)
    p.add_argument(
        "--scene", type=Path, help="Explicitly bind a USD matching the recipe"
    )
    runtime_options(p)
    p = commands.add_parser("demo", help="Collect a deterministic example")
    camera_width_option(p)
    p.add_argument(
        "--backend", choices=["cpu", "isaac", "robosuite", "mujoco"], default="cpu"
    )
    p.add_argument("--task", choices=TASKS, help="Native MuJoCo example")
    p.add_argument(
        "--state-only",
        action="store_true",
        help="Minimal MuJoCo capture without replay data",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--preset",
        choices=["low-vram", "minimal", "compact", "batch"],
        help="Isaac: low-vram for a preview, minimal for headless state. Finish RGB before closing with compact (one view at a time) or batch (all selected views at once).",
    )
    p.add_argument(
        "--steps", type=int, help="Number of control steps, before subsampling"
    )
    p.add_argument(
        "--diagnostic",
        action="store_true",
        help="Add a calibration target (separate from training data)",
    )
    p.add_argument(
        "--save-preview",
        action="store_true",
        help="Record the visible Kit viewport for synchronized replay (up to 180 samples)",
    )
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument(
        "--keyboard",
        action="store_true",
        help="Operate the public desk in the visible Kit window",
    )
    inputs.add_argument(
        "--intents",
        type=Path,
        help="One MotionIntent JSONL row per public desk control",
    )
    p.add_argument(
        "--variant",
        choices=["desk", "bench", "panda", "tower"],
        default="desk",
        help="Isaac scene. The dual Panda tower runs headless.",
    )
    p.add_argument(
        "--record-hz",
        type=float,
        help="State samples per simulated second (Isaac 5, CPU 20, robosuite fixed at 20)",
    )
    p.add_argument(
        "--preview-fps",
        type=float,
        help="Visible Isaac viewport limit in wall time (default 15)",
    )
    p.add_argument(
        "--live",
        choices=("high", "left", "right"),
        action="append",
        help="Keep a camera online during capture. Repeat for each live view.",
    )
    p.add_argument(
        "--camera",
        action="append",
        metavar="ID",
        help="Select ordered views for a MuJoCo demo or Isaac compact/batch. Repeat for several cameras.",
    )
    runtime_options(p)
    p = commands.add_parser(
        "benchmark",
        help="Paired A–F experiment on the Isaac Sim Panda or Cartesian scene",
    )
    p.add_argument("--backend", choices=["isaac"], default="isaac")
    p.add_argument("--suite", choices=["desk", "panda"], default="desk")
    camera_width_option(p)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Test correctness over 10 simulated seconds for Panda or 7 for the Cartesian scene",
    )
    runtime_options(p, timeout=BENCHMARK_TIMEOUT_S)
    p = commands.add_parser(
        "summarize",
        help="Revalidate paired Isaac experiments offline and write three plots",
    )
    p.add_argument("path", type=Path)
    p = commands.add_parser(
        "showcase",
        help="Compare the recorded viewport, three camera streams and device memory offline",
    )
    p.add_argument("source", type=Path)
    p.add_argument("rgb", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p = commands.add_parser(
        "export", help="Check training pairs or export through LeRobot 0.3.3"
    )
    p.add_argument(
        "--state-only",
        action="store_true",
        help="Export a state recording without RGB, using the next full-rate command",
    )
    p.add_argument("--task", help="Task description for a Sim2Hand recording")
    p.add_argument("path", type=Path)
    destination = p.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path, help="New LeRobot dataset directory")
    destination.add_argument(
        "--check-only",
        action="store_true",
        help="Verify source rows and show export counts without installing LeRobot or writing a dataset",
    )
    p.add_argument(
        "--html", type=Path, help="Optional inspector report for --check-only"
    )
    p.add_argument(
        "--legacy-post-update",
        action="store_true",
        help="Keep historical sparse Cobot pairs exactly as recorded",
    )
    p = commands.add_parser(
        "doctor", help="Check your simulator and optionally probe a scene."
    )
    p.add_argument("--backend", choices=["cpu", "isaac", "mujoco"], default="isaac")
    model_option(p)
    p.add_argument(
        "--probe-scene",
        action="store_true",
        help="Test MuJoCo rendering or start Kit to measure an Isaac scene.",
    )
    p.add_argument(
        "--host",
        type=Path,
        help="Run a trusted portable script through the first attach and measure its setup. Forward script arguments after --",
    )
    p.add_argument(
        "--episode",
        type=Path,
        help="Verify a local recording and probe its actual camera configuration",
    )
    p.add_argument(
        "--watch-frames",
        type=int,
        help="Frozen groups for sustained memory and write checks (default 24, maximum 600)",
    )
    p.add_argument(
        "--target-hz",
        type=float,
        help="Desired full camera sets per second (default recording rate or 5 Hz)",
    )
    p.add_argument(
        "--live",
        action="append",
        choices=("high", "left", "right"),
        help="Mark a built-in camera as required during recording. Repeat for each live view.",
    )
    p.add_argument("--variant", choices=["desk", "bench", "panda"], default="desk")
    p.add_argument(
        "--restorer",
        type=Path,
        help="With --probe-scene, measure cameras from an explicitly trusted Python build_scene(app) file.",
    )
    camera_width_option(p)
    p.add_argument(
        "--out",
        type=Path,
        help="Check free space here. A probe writes to this folder (default runs/probe).",
    )
    p.add_argument("--scene", type=Path)
    p.add_argument(
        "--asset-root",
        action="append",
        type=Path,
        default=[],
        help="Additional authorized directory for local USD references",
    )
    runtime_options(p)
    p = commands.add_parser(
        "cobot-render",
        help="Offline compatibility run with a verified Cobot stage mirror",
    )
    p.add_argument(
        "--readbacks", type=int, default=1, help="Frozen reads per legacy row (1–12)"
    )
    p.add_argument("path", type=Path)
    p.add_argument("--assets", required=True, type=Path)
    p.add_argument("--mdl", required=True, type=Path)
    p.add_argument("--camera", action="append")
    p.add_argument("--out", type=Path, required=True)
    runtime_options(p)
    p = commands.add_parser(
        "replay", help="Reconstruct state or replay the full control stream open-loop"
    )
    p.add_argument("path", type=Path)
    model_option(p)
    p.add_argument("--mode", required=True, choices=("state", "action"))
    p.add_argument("--out", type=Path, required=True)
    runtime_options(p)
    p = commands.add_parser(
        "render",
        help="Render training views and merge recorded live images",
        description="Reconstruct the selected cameras from a recording. Repeat the same command after an interruption to reuse complete views.",
    )
    p.add_argument(
        "path", type=Path, help="Recording directory containing manifest.json"
    )
    p.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Separate folder for the render and its checkpoints",
    )
    p.add_argument(
        "--preset",
        choices=["auto", "serial", "reuse", "parallel", "preview"],
        default="serial",
        help="Use serial for isolated views, reuse for one camera at a time, parallel for simultaneous Isaac views, or auto to batch small views. MuJoCo preview limits shadow maps to 512 px.",
    )
    p.add_argument(
        "--camera",
        action="append",
        metavar="ID",
        help="Select a camera by ID. Repeat to select several. Default: all views.",
    )
    p.add_argument(
        "--cameras-json",
        type=Path,
        help="JSON list of replacement camera specifications",
    )
    p.add_argument(
        "--rerender-live",
        action="store_true",
        help="Reconstruct even recorded live views from state. Useful for independent calibration.",
    )
    p.add_argument(
        "--width",
        type=int,
        help="Resize selected views at the same horizontal field of view (32 to 4096)",
    )
    p.add_argument(
        "--restorer",
        type=Path,
        help="Run your explicitly trusted RigidScene factory in each Kit worker",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Rebuild offline views and keep the previous published version",
    )
    model_option(p)
    runtime_options(p)
    for name in ("inspect", "validate"):
        p = commands.add_parser(name, help="Inspect an episode or native HDF5")
        p.add_argument("path", type=Path)
        p.add_argument("--profile")
        p.add_argument("--html", type=Path)
        p.add_argument("--json", type=Path)
        if name == "inspect":
            p.add_argument(
                "--skip-images",
                action="store_true",
                help="Skip JPEG decoding and raw recording camera checks",
            )
    return root


def camera_width_option(p):
    from .adapters.isaac.desk import WIDTHS

    p.add_argument(
        "--width",
        type=int,
        choices=WIDTHS,
        default=320,
        help="Camera width for built-in scenes. 4:3 at a fixed field of view.",
    )


def runtime_options(p, *, timeout=600):
    p.add_argument(
        "--isaac-python",
        help="Trusted Isaac Sim folder, python.bat, python.sh or configured Python. Overrides S2H_ISAAC_PYTHON and ISAAC_PATH.",
    )
    p.add_argument("--graphics", choices=["d3d12", "vulkan"])
    p.add_argument(
        "--reserve-mib",
        type=int,
        default=1200,
        help="Free device memory to leave at preflight checks, in MiB (default %(default)s)",
    )
    p.add_argument(
        "--disk-mib",
        type=int,
        default=1024,
        help="Free disk space to leave at preflight checks, in MiB (default %(default)s)",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=timeout,
        help="Timeout per Kit worker in seconds (default %(default)s).",
    )


def runtime(a):
    return dict(
        python=a.isaac_python,
        graphics=a.graphics,
        reserve=a.reserve_mib,
        disk=a.disk_mib,
        timeout=a.timeout,
    )


def _report_command(path, command="inspect"):
    from .workbench import command_line

    return command_line([command, path, "--html", Path(path) / "report.html"])


def run(a):
    if a.command == "micrave":
        from .micrave import run as monitor

        return monitor(a)
    if a.command == "windows":
        from .windows import run as windows

        return windows(a)
    if (
        a.command
        in ("scene", "run", "extract", "example", "trace", "snapshot", "contacts")
        or (a.command in ("demo", "doctor") and a.backend == "mujoco")
        or (a.command == "demo" and a.backend == "isaac" and a.variant == "tower")
    ):
        from .tool_cli import run as tool_run

        return tool_run(a)
    if a.command == "demo" and a.camera and a.backend != "isaac":
        raise ValueError("Use --camera with a MuJoCo or Isaac Sim demo")
    if a.command == "demo" and (a.task or a.state_only):
        raise ValueError("--task and --state-only require --backend mujoco")
    if a.command == "doctor" and a.model:
        raise ValueError("Use --model with --backend mujoco")
    if a.command in ("render", "replay"):
        from .mj.replay import is_native

        native = is_native(a.path)
        if a.model and not native:
            raise ValueError("--model is for native MuJoCo recordings")
    if a.command == "preflight":
        from .preflight import run as run_preflight

        return run_preflight(a)
    if a.command == "init":
        from .starter import create
        from .workbench import command_line

        folder = create(a.out)
        print("Start here:", folder / "README.md")
        print(command_line(["preflight", folder / "cameras.json", "--mount", "pusher"]))
        print(command_line(["ui", "--host", folder / "isaac.py"]))
        print(
            command_line(
                [folder / "mujoco.py", "--out", folder / "runs" / "arm"],
                executable="python",
            )
        )
        return 0
    if a.command == "pack":
        from .transfer import pack
        from .workbench import command_line

        result = pack(a.path, a.out)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        dest = a.out
        if result["archive_sha256"]:
            base = a.out.stem + "-unpacked"
            dest = a.out.with_name(base)
            number = 1
            while dest.exists() or dest.is_symlink():
                number += 1
                dest = a.out.with_name(f"{base}-{number}")
            print(
                "For a trusted archive, extract into a new folder on the render machine."
            )
            print(
                command_line(["-m", "zipfile", "-e", a.out, dest], executable="python")
            )
        if result["profile"] == "mujoco_qpos_v1":
            print(command_line(["inspect", dest]))
        else:
            print(command_line(["doctor", "--episode", dest]))
        return 0
    if (
        a.command in ("demo", "doctor")
        and a.width != 320
        and (a.backend != "isaac" or (a.command == "doctor" and not a.probe_scene))
    ):
        raise ValueError("--width requires an Isaac scene run or --probe-scene")
    if a.command in ("demo", "doctor") and a.variant != "desk" and a.backend != "isaac":
        raise ValueError("Built-in scene variants require --backend isaac")
    if a.command == "showcase":
        from .showcase import showcase

        print(showcase(a.source, a.rgb, a.out))
        return 0
    if (
        a.command == "demo"
        and a.backend != "isaac"
        and (a.save_preview or a.live or a.diagnostic)
    ):
        raise ValueError(
            "--save-preview, --live and --diagnostic require --backend isaac"
        )
    if a.command == "demo":
        if a.preset in ("compact", "batch") and (
            a.backend != "isaac" or a.preview_fps not in (None, 0)
        ):
            raise ValueError("Compact and batch are headless Isaac presets")
        if a.preset is None:
            a.preset = "low-vram" if a.backend == "isaac" else "minimal"
        if a.preview_fps is None:
            a.preview_fps = 15 if a.backend == "isaac" else 0
    if a.command == "demo" and (a.keyboard or a.intents) and a.backend != "isaac":
        raise ValueError("The CLI controller example requires Isaac Sim")
    if a.command == "summarize":
        from .results import summarize

        data = summarize(a.path)
        print(
            json.dumps(
                dict(
                    comparable=data["comparable"],
                    issues=data["issues"],
                    changes=data["paired_reduction_percent"],
                ),
                indent=2,
                ensure_ascii=False,
            )
        )
        print(a.path / "report.html")
        return int(bool(data["issues"]))
    if a.command == "cobot-render":
        from .compat import render_cobot
        from .contracts import CAMERAS

        result = render_cobot(
            a.path,
            a.out,
            assets=a.assets,
            mdl=a.mdl,
            cameras=a.camera or CAMERAS,
            readbacks=a.readbacks,
            **runtime(a),
        )
        print(json.dumps(result["checks"], indent=2))
        print(_report_command(a.out, "validate"))
        return 0
    if a.command in ("ui", "launch"):
        from .workflow import host_binding

        settings = runtime(a)
        from .toolbox import binding as bind_scene

        if a.model:
            settings["model"] = bind_scene(a.model)
        if a.scene:
            settings["stage"] = bind_scene(a.scene, "stage")
        if a.host:
            settings["binding"] = host_binding(a.host)
        if a.restorer:
            settings["factory"] = host_binding(a.restorer)
    if a.command == "ui":
        from .ui import open_ui

        open_ui(a.root, port=a.port, auto_open=not a.no_open, runtime=settings)
        return 0
    if a.command == "capture":
        from .workflow import capture_host
        from .workbench import command_line, runtime_flags
        from .render import PORTABLE, PANDA, VERSION

        result = capture_host(
            a.host, a.out, args=getattr(a, "host_args", ()), **runtime(a)
        )
        run = result["result"]
        print(
            f"{a.out} · {run['controls']} controls · {run['samples']} samples · {run['profile']}"
        )
        flags, _ = runtime_flags(runtime(a))
        rgb = a.out / "rgb"
        if (rgb / "render.json").is_file():
            print(_report_command(rgb, "validate"))
        elif run["profile"] in (PORTABLE, PANDA, VERSION):
            print(command_line(["render", a.out, "--out", str(a.out) + "-rgb", *flags]))
        else:
            print(_report_command(a.out))
        return 0
    if a.command == "launch":
        from .workbench import execute, plan

        from .presets import setups

        if a.list:
            for name, item in setups().items():
                print(f"{name:16} {item['en']}")
            return 0
        request = (
            setups()[a.preset]["recipe"]
            if a.preset
            else json.loads(a.recipe.read_text(encoding="utf-8-sig"))
        )
        if a.out is not None:
            if not isinstance(request, dict):
                raise ValueError("Expected a Studio recipe")
            request["out"] = a.out
        result = (
            plan(request, a.root, runtime=settings)
            if a.plan_only
            else execute(
                request,
                a.root,
                runtime=settings,
                progress=lambda s: print(s, flush=True),
            )
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        if result.get("report"):
            print(a.root / ".s2h-reports" / (result["report"] + ".html"))
        if result.get("tool", {}).get("passed") is False:
            return 1
        status = result.get("doctor", {}).get("status")
        return {"budget_stop": 2, "blocked": 1}.get(status, 0)
    if a.command == "replay":
        if native:
            from .mj import replay

            result = replay(a.path, a.out, mode=a.mode, model=a.model)
        else:
            from .replay import replay

            result = replay(a.path, a.out, mode=a.mode, **runtime(a))
        print(json.dumps(result.get("result", result), indent=2))
        return int(a.mode == "action" and not result["result"]["passed"])
    if a.command == "demo" and a.backend == "robosuite":
        from .adapters.robosuite import demo

        if a.record_hz not in (None, 20):
            raise ValueError("The dual Panda smoke test is CPU physics only at 20 Hz")
        demo(a.out, steps=120 if a.steps is None else a.steps)
        print("Dual Panda captured.")
        print(_report_command(a.out))
        return 0
    if a.command == "export":
        from .export import check_export, export_lerobot

        options = dict(
            legacy_post_update=a.legacy_post_update,
            state_only=a.state_only,
            task=a.task,
        )
        if a.check_only:
            from .report import invalid_report, output_paths, write_report

            output_paths(a.path, a.html)
            try:
                report = check_export(a.path, **options)
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                IndexError,
                RuntimeError,
            ) as exc:
                failure = invalid_report(a.path, exc, a.html, export_check=True)
                print(
                    json.dumps(failure, indent=2, ensure_ascii=False), file=sys.stderr
                )
                return 1
            if a.html:
                write_report(a.path, report, a.html)
            print(json.dumps(report["export_check"], indent=2, ensure_ascii=False))
            return 0
        if a.html:
            raise ValueError(
                "Use --html with --check-only. Dataset exports write s2h-proof.json."
            )

        result = export_lerobot(a.path, a.out, _cli=True, **options)
        print(
            f"{result['episodes']} episode(s) · {result['frames']} rows · {result['fps']} Hz · {len(result['checked'])} action windows · {result['status']}"
        )
        print("Local loader proof", a.out / "s2h-proof.json")
        return 0
    if a.command == "benchmark":
        from .bench import benchmark

        result = benchmark(
            a.out,
            repeat=a.repeat,
            width=a.width,
            suite=a.suite,
            steps=(600 if a.suite == "panda" else 420) if a.smoke else 3600,
            progress=lambda msg: print(msg, flush=True),
            **runtime(a),
        )
        from .workbench import command_line

        print(f"Experiment complete. Raw results in {result}.")
        print(command_line(["summarize", result]))
        return 0
    if a.command == "render":
        from .tool_cli import _views

        options = dict(
            cameras=_views(a.cameras_json),
            names=a.camera,
            width=a.width,
            preset=a.preset,
            force=a.force,
        )
        if native:
            from .mj import render

            if a.rerender_live or a.restorer:
                raise ValueError("Use --model for an external MuJoCo scene")
            result = render(a.path, a.out, model=a.model, **options)
        else:
            from .render import render

            result = render(
                a.path,
                a.out,
                online=False if a.rerender_live else None,
                restorer=a.restorer,
                **options,
                **runtime(a),
            )
        print(json.dumps(result, indent=2))
        print("Render complete.")
        print(_report_command(a.out, "validate"))
        return 0
    if a.command == "doctor":
        if a.live and (
            not a.probe_scene or a.episode or a.host or a.restorer or a.scene
        ):
            raise ValueError("Use --live only with a built-in --probe-scene")
        if a.host and (
            not a.probe_scene
            or a.episode
            or a.restorer
            or a.width != 320
            or a.variant != "desk"
        ):
            raise ValueError("Use --host with --probe-scene and no other scene source")
        if a.host_args and not a.host:
            raise ValueError("Forward script arguments only after --host")
        from .doctor import assess, doctor

        if (
            a.watch_frames is not None or a.target_hz is not None
        ) and not a.probe_scene:
            raise ValueError("--watch-frames and --target-hz require --probe-scene")
        if a.variant != "desk" and not a.probe_scene:
            raise ValueError("Use --variant with --probe-scene")
        if a.restorer and not (a.probe_scene or a.episode):
            raise ValueError("Use --restorer only with --probe-scene")
        if a.episode and (
            a.scene or a.variant != "desk" or a.width != 320 or a.backend != "isaac"
        ):
            raise ValueError(
                "Choose --episode by itself for an Isaac recording with its own scene and cameras"
            )
        if a.probe_scene and (a.backend != "isaac" or a.scene):
            raise ValueError(
                "Use --scene for a static USD check. Use --probe-scene with Isaac and an optional --restorer."
            )
        if a.restorer and a.width != 320:
            raise ValueError(
                "Custom probe resolutions come from build_scene(app). Omit --width."
            )
        if a.out is None:
            if a.episode and not a.probe_scene:
                a.out = Path(str(a.episode) + "-rgb")
            else:
                base = Path("runs/check" if a.backend == "cpu" else "runs/probe")
                a.out = base
                number = 1
                while not a.probe_scene and (a.out.exists() or a.out.is_symlink()):
                    number += 1
                    a.out = base.with_name(f"{base.name}-{number}")
        result = doctor(a.backend, a.isaac_python, a.out, a.scene, a.asset_root)
        if a.episode:
            from .workflow import episode_plan

            result["episode"], _ = episode_plan(a.episode, restorer=a.restorer)
        if a.probe_scene:
            result.pop("next", None)
        elif not a.scene:
            from .workbench import command_line, runtime_flags

            result = assess(result, runtime(a))
            if a.backend == "cpu":
                result["next"] = command_line(
                    ["demo", "--backend", "cpu", "--out", a.out]
                )
            elif result["status"] == "checked":
                flags, _ = runtime_flags(runtime(a))
                if a.restorer:
                    flags.extend(["--restorer", a.restorer])
                command = (
                    ["render", a.episode] if a.episode else ["doctor", "--probe-scene"]
                )
                result["next"] = command_line([*command, "--out", a.out, *flags])
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        if a.probe_scene:
            from .workflow import probe

            probe_run = probe(
                a.out,
                width=a.width,
                variant=a.variant,
                restorer=a.restorer,
                episode=a.episode,
                host=a.host,
                args=a.host_args,
                watch_frames=24 if a.watch_frames is None else a.watch_frames,
                target_hz=a.target_hz,
                camera_config={"cameras": dict.fromkeys(a.live, "live")}
                if a.live
                else None,
                **runtime(a),
            )
            for item in probe_run["result"]["levels"]:
                print(
                    f"{item['stage']:10} {item['device_mib']:.0f} MiB | {len(item['training_products'])} training products"
                )
            print(probe_run["advice"])
            for message in probe_run.get("observations", []):
                print(message)
            print(a.out / "diagnosis.html", a.out / "diagnosis.json")
            if probe_run["result"]["status"] == "budget_stop":
                stop = probe_run["result"]
                gate = stop["gate"]
                print("Budget stop before", stop["stopped_before"])
                if (
                    not a.restorer
                    and not a.episode
                    and not a.host
                    and not a.live
                    and stop["stopped_before"] in ("two", "three")
                    and gate["disk_mib"] >= stop["disk_mib"]
                    and any(
                        x["stage"] == "one" and x["free_mib"] >= stop["reserve_mib"]
                        for x in stop["levels"]
                    )
                ):
                    from .workbench import command_line, runtime_flags

                    flags, _ = runtime_flags(runtime(a))
                    print(
                        "For training-only views, keep the viewport and record state first:"
                    )
                    print(
                        command_line(
                            [
                                "demo",
                                "--backend",
                                "isaac",
                                "--variant",
                                a.variant,
                                "--width",
                                a.width,
                                "--preset",
                                "low-vram",
                                "--out",
                                str(a.out) + "-state",
                                *flags,
                            ]
                        )
                    )
                return 2
        return int(
            bool(
                result.get("status") == "blocked"
                or result["scene"].startswith("missing")
                or (
                    a.backend == "isaac"
                    and (not result["gpu"] or not result["isaac_python"])
                )
            )
        )
    if a.command == "demo" and a.backend == "isaac":
        from .workflow import collect
        from .config import Config

        finish = {"compact": "reuse", "batch": "parallel"}.get(a.preset)
        if a.camera and not finish:
            raise ValueError(
                "Select --preset compact or batch to render those cameras before closing"
            )
        if finish and (a.live or a.keyboard or a.save_preview):
            raise ValueError(
                "Use compact or batch for headless recording without live inputs"
            )
        cfg = Config(
            preset="minimal" if finish else a.preset,
            record_hz=5 if a.record_hz is None else a.record_hz,
            preview_fps=0 if finish else a.preview_fps,
            cameras=dict.fromkeys(a.live, "live") if a.live else None,
        )
        if a.keyboard:
            print(
                "Focus Kit. Space starts/saves, WASD moves, Q/E up/down, H/G close/open, Tab switches, Backspace discards.",
                flush=True,
            )
        result = collect(
            a.out,
            config=cfg,
            steps=a.steps,
            diagnostic=a.diagnostic,
            variant=a.variant,
            width=a.width,
            save_preview=a.save_preview,
            keyboard=a.keyboard,
            intents=a.intents,
            finish=finish,
            names=a.camera,
            **runtime(a),
        )
        print(json.dumps(result, indent=2))
        from .workbench import command_line, runtime_flags

        flags, _ = runtime_flags(runtime(a))
        if finish:
            print(_report_command(a.out / "rgb", "validate"))
            return 0
        print(f"Collected {a.out}. Next:")
        print(
            command_line(
                [
                    "render",
                    a.out,
                    "--preset",
                    "serial",
                    "--out",
                    str(a.out) + "-rgb",
                    *flags,
                ]
            )
        )
        return 0
    if a.command == "demo" and a.backend == "cpu":
        from .demo import cpu_demo
        from .config import Config

        path = cpu_demo(
            a.out,
            config=Config(
                preset=a.preset,
                record_hz=20 if a.record_hz is None else a.record_hz,
                preview_fps=a.preview_fps,
            ),
            steps=180 if a.steps is None else a.steps,
        )
        print("CPU synthetic recording complete. Delayed-state example rejected.")
        print(_report_command(path))
        return 0
    if a.command in ("inspect", "validate"):
        from .inspect import inspect
        from .report import invalid_report, output_paths

        output_paths(a.path, a.html, a.json)
        try:
            result = inspect(a.path, a.profile, not getattr(a, "skip_images", False))
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            RuntimeError,
        ) as exc:
            invalid = invalid_report(a.path, exc, a.html, a.json)
            print(json.dumps(invalid, ensure_ascii=False, indent=2), file=sys.stderr)
            return 1
        if a.json:
            a.json.parent.mkdir(parents=True, exist_ok=True)
            from .storage import write_json

            write_json(a.json, result)
        if a.html:
            from .report import write_report

            write_report(a.path, result, a.html)
        print(
            json.dumps(
                {k: v for k, v in result.items() if k not in ("samples", "thumbnails")},
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        gaps = result.get("missed") or result.get("missing_ticks")
        return int(bool(result.get("errors") or (a.command == "validate" and gaps)))
    raise ValueError(a.command)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["micrave"]:
        from .micrave import main as monitor

        return monitor(argv[1:])
    tail = []
    if argv and argv[0] in ("capture", "doctor") and "--" in argv:
        index = argv.index("--")
        tail, argv = argv[index + 1 :], argv[:index]
    args = parser().parse_args(argv)
    if args.command in ("capture", "doctor"):
        args.host_args = tail
    try:
        return run(args)
    except KeyboardInterrupt:
        print("Interrupted. Check incomplete output before resuming.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"s2h {args.command}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
