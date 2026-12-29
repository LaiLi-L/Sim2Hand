"""Command-line options for scene inspection, controls and lightweight exports."""

import json
from pathlib import Path

from .inspect import require
from .tasks import TASKS


def model_option(parser):
    parser.add_argument(
        "--model", type=Path, help="Explicitly trusted local MuJoCo XML with its assets"
    )


def native_options(parser):
    model_option(parser)
    parser.add_argument(
        "--task", choices=TASKS, help="Native MuJoCo example (default push)"
    )
    parser.add_argument("--keyframe", help="Named MuJoCo keyframe at startup")
    parser.add_argument(
        "--control-hz",
        type=float,
        help="MuJoCo control rate in Hz (50 for feedback demos, otherwise the closest integer stride to 20 Hz)",
    )
    parser.add_argument(
        "--cameras-json",
        type=Path,
        help="MuJoCo pinhole views in world or body coordinates",
    )


def add_commands(commands):
    from .cli import camera_width_option, runtime_options

    p = commands.add_parser(
        "example",
        help="List MuJoCo examples or run one through capture, replay and inspection",
        description="Omit the task to list examples. Each run saves a report and the underlying data.",
    )
    from . import suites

    p.add_argument(
        "task",
        choices=[*TASKS, *suites.TASKS],
        metavar="TASK",
        nargs="?",
        help="A task ID from s2h example --all",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="Include Gymnasium, Gymnasium Robotics, Control Suite and robosuite",
    )
    p.add_argument(
        "--find",
        metavar="WORDS",
        help="Search all MuJoCo examples by task, camera or skill, e.g. --find 'panda wrist'",
    )
    p.add_argument(
        "--seed", type=int, help="First reset seed for an optional task (default 1)"
    )
    p.add_argument("--out", type=Path, help="New folder (default: runs/TASK)")
    camera_width_option(p)
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--camera", action="append", help="Render this camera. Repeat to select several"
    )
    g.add_argument(
        "--no-images",
        action="store_true",
        help="Record and check replay without OpenGL. Use s2h render later for images",
    )
    p.add_argument(
        "--json", action="store_true", help="Print the catalog or run result as JSON"
    )

    p = commands.add_parser(
        "scene", help="Inspect joints, controls and cameras. Save editable inputs"
    )
    p.add_argument("--backend", required=True, choices=["mujoco", "isaac"])
    native_options(p)
    camera_width_option(p)
    p.add_argument(
        "--preview",
        action="store_true",
        help="Render one JPEG per MuJoCo camera at the initial pose",
    )
    p.add_argument(
        "--scene", type=Path, help="Trusted local USD stage for OpenUSD inspection"
    )
    p.add_argument("--asset-root", type=Path, action="append", default=[])
    p.add_argument(
        "--variant",
        choices=("desk", "bench", "panda", "tower"),
        default="desk",
        help="Built-in Isaac Sim host",
    )
    p.add_argument(
        "--camera", action="append", help="Select views by ID. Repeat for several"
    )
    p.add_argument(
        "--out",
        type=Path,
        help="New folder for inventory, cameras and control examples",
    )
    p = commands.add_parser(
        "run", help="Record a MuJoCo model or drive an Isaac example with a control CSV"
    )
    p.add_argument("--backend", required=True, choices=["mujoco", "isaac"])
    native_options(p)
    camera_width_option(p)
    p.add_argument(
        "--variant", choices=("desk", "bench", "panda", "tower"), default="desk"
    )
    p.add_argument("--label", help="Task label for the recording")
    p.add_argument(
        "--controls",
        type=Path,
        help="CSV with a named column per actuator and one row per control",
    )
    p.add_argument(
        "--target",
        action="append",
        metavar="NAME=VALUE",
        help="Ramp a MuJoCo actuator to a target. Repeat for several",
    )
    p.add_argument("--steps", type=int, help="MuJoCo ramp or hold length (default 80)")
    p.add_argument(
        "--record-hz",
        type=float,
        help="Sample rate (default control rate for MuJoCo, 5 Hz for Isaac)",
    )
    p.add_argument(
        "--state-only",
        action="store_true",
        help="Use the minimal state-only MuJoCo recorder",
    )
    p.add_argument("--out", required=True, type=Path)
    runtime_options(p)
    p = commands.add_parser(
        "trace",
        help="Measure paths from a recording. Inspect an object, mount, body or site",
    )
    p.add_argument("path", type=Path, help="Recording or rendered data folder")
    model_option(p)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true", help="List targets and segment sizes")
    g.add_argument("--object", help="Track a recorded object without a simulator")
    g.add_argument("--mount", help="Track a recorded mount without a simulator")
    g.add_argument("--body", help="Track this body's frame origin")
    g.add_argument("--site", help="Track a named MuJoCo site")
    p.add_argument("--camera", help="Also draw a trail in this camera and save an MP4")
    p.add_argument(
        "--tail", type=int, help="Recent samples in the trail (2 to 500, default 50)"
    )
    p.add_argument("--segment", type=int, help="Select one zero-based reset segment")
    p.add_argument(
        "--out", type=Path, help="New directory for index.html, CSV and JSON"
    )
    p = commands.add_parser(
        "contacts", help="Find contact intervals, body pairs and normal loads"
    )
    p.add_argument("path", type=Path, help="Recording or rendered data folder")
    model_option(p)
    p.add_argument("--segment", type=int, help="Select one zero-based reset segment")
    p.add_argument(
        "--min-force",
        type=float,
        help="MuJoCo only. Keep pair loads above this value in N",
    )
    p.add_argument(
        "--out",
        required=True,
        type=Path,
        help="New directory for index.html, CSV and JSON",
    )
    p = commands.add_parser(
        "snapshot",
        help="Save one calibrated MuJoCo frame with RGB, depth and object IDs",
    )
    p.add_argument("path", type=Path, help="Replayable MuJoCo state recording")
    model_option(p)
    p.add_argument("--camera", required=True, help="Registered pinhole camera ID")
    p.add_argument(
        "--frame", type=int, default=0, help="Zero-based sample across all segments"
    )
    p.add_argument(
        "--cloud",
        action="store_true",
        help="Also write a colored world-space PLY point cloud",
    )
    p.add_argument("--out", required=True, type=Path)
    p = commands.add_parser(
        "extract", help="Save full command and observation tables as NumPy or CSV"
    )
    p.add_argument("path", type=Path)
    p.add_argument("--format", choices=("npz", "csv"), default="npz")
    model_option(p)
    p.add_argument(
        "--camera",
        action="append",
        help="Limit images or video to this camera. Repeat for several views",
    )
    p.add_argument(
        "--images",
        action="store_true",
        help="Copy rendered JPEGs or generate them directly from replayable MuJoCo state",
    )
    p.add_argument(
        "--video",
        action="store_true",
        help="Save one MP4 per view and segment with an offline player. Use a render or MuJoCo state",
    )
    p.add_argument("--out", type=Path, required=True)


def _views(path):
    if path is not None:
        from .preflight import _unique

        views = json.loads(
            path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique
        )
        require(isinstance(views, list), "Expected a JSON list of cameras")
        return views


def _targets(items):
    if items:
        targets = {}
        for item in items:
            name, sep, value = item.rpartition("=")
            if not sep or not name or name in targets:
                raise ValueError("Specify each --target once as NAME=VALUE")
            targets[name] = float(value)
        return targets


def native_doctor(*, model=None, width=320, probe=False, out=None):
    from .scenes import scene
    from .mj.models import engine

    engine()
    info = scene(
        "mujoco",
        model=model,
        width=width,
        preview=probe,
        out=(out or "runs/mujoco-probe") if probe else None,
    )
    return dict(
        status="ready",
        backend="mujoco",
        version=info["version"],
        timestep=info["physics_dt"],
        control_hz=info["control_hz"],
        nq=info["nq"],
        nv=info["nv"],
        nu=info["nu"],
        cameras=[v["id"] for v in info["cameras"]],
        preview=info.get("preview", {}),
        renderer="checked" if probe else "not requested",
    )


def _example(a):
    from .examples import catalog, run_example

    if a.task is None:
        require(
            a.out is None
            and not a.camera
            and not a.no_images
            and a.width == 320
            and a.seed is None,
            "Choose a task first, e.g. s2h example flight",
        )
        if a.find is not None:
            from .task_search import find

            items = find(a.find)
        else:
            items = catalog(include_suites=a.all)
        if a.json:
            print(json.dumps(items, indent=2))
        elif not items:
            print("No matching examples. Try s2h example --all")
        else:
            heading = None
            for key, task in items.items():
                if task.get("suite", "MuJoCo") != heading:
                    heading = task.get("suite", "MuJoCo")
                    if heading != "MuJoCo":
                        print()
                    print(f"{heading:<26} Goal")
                print(f"{key:<26} {task['goal']}")
            first = next(iter(items)) if a.find is not None else "flight"
            print(f"\nRun a task with s2h example {first}")
            if not a.all and a.find is None:
                print("List optional tasks with s2h example --all")
                print("Search all tasks with s2h example --find wrist")
            print("Use --no-images for a state report without OpenGL.")
        return 0
    require(not a.all, "To list all tasks, omit the task ID")
    require(a.find is None, "To search examples, omit the task ID")
    out = a.out if a.out is not None else Path("runs") / a.task
    result = run_example(
        a.task,
        out,
        width=a.width,
        cameras=a.camera,
        images=not a.no_images,
        seed=a.seed,
    )
    if a.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        info = result.get("capture", result)
        print(
            f"{a.task} | {info['controls']} controls | {info['samples']} samples | {result['images']} images"
        )
        if "suite" in result:
            print(
                f"Replay checked | Max joint error {result['max_abs_qpos_error']:.3g}"
            )
            if "episode_return" in result:
                print(f"Episode return {result['episode_return']:.3f}")
            else:
                print(
                    "All goals reached"
                    if result["reached"]
                    else "Some goals missed. See result.json"
                )
            print(f"Transitions {out / 'transitions.npz'}")
        else:
            print(
                "Goal and both replays passed"
                if result["passed"]
                else "Check result.json for goal or replay errors"
            )
        print(f"Open {out / result['report']}")
        print(f"3D path {out / result['trace']['viewer']}")
        if a.no_images:
            from .workbench import command_line

            first = catalog(include_suites=True)[a.task]["defaults"][0]
            print(
                command_line(
                    ["render", out / "state", "--camera", first, "--out", out / "rgb"]
                )
            )
    return 0 if result["passed"] else 1


def run(args):
    from .cli import runtime, _report_command
    from .workbench import command_line

    a = args
    if a.command == "example":
        return _example(a)
    if a.command == "contacts":
        from .contacts import contacts

        result = contacts(
            a.path, a.out, model=a.model, segment=a.segment, min_force=a.min_force
        )
    elif a.command == "snapshot":
        from .mj import snapshot

        result = snapshot(
            a.path, a.out, model=a.model, camera=a.camera, frame=a.frame, cloud=a.cloud
        )
    elif a.command == "trace":
        from .motion import list_targets, trace

        if a.list:
            require(
                all(x is None for x in (a.out, a.segment, a.camera, a.tail)),
                "Use --list without output or motion settings",
            )
            print(
                json.dumps(
                    list_targets(a.path, model=a.model), indent=2, ensure_ascii=False
                )
            )
            return 0
        require(a.out is not None, "Choose a destination with --out")
        require(a.camera is not None or a.tail is None, "--tail requires a camera")
        result = trace(
            a.path,
            a.out,
            model=a.model,
            body=a.body,
            site=a.site,
            object_name=a.object,
            mount=a.mount,
            camera=a.camera,
            segment=a.segment,
            tail=50 if a.tail is None else a.tail,
        )
    elif a.command == "extract":
        from .extract import extract

        result = extract(
            a.path,
            a.out,
            format=a.format,
            images=a.images,
            video=a.video,
            model=a.model,
            cameras=a.camera,
        )
    elif a.command == "scene":
        from .scenes import scene

        result = scene(
            a.backend,
            out=a.out,
            model=a.model,
            task=a.task,
            keyframe=a.keyframe,
            variant=a.variant,
            stage=a.scene,
            asset_roots=a.asset_root,
            width=a.width,
            preview=a.preview,
            cameras=_views(a.cameras_json),
            names=a.camera,
            control_hz=a.control_hz,
        )
    elif a.command == "doctor":
        require(
            not (
                a.host
                or a.episode
                or a.live
                or a.restorer
                or a.scene
                or a.asset_root
                or a.host_args
                or a.variant != "desk"
                or a.target_hz is not None
                or a.watch_frames is not None
            ),
            "Use --model for MuJoCo, or select the isaac backend",
        )
        result = native_doctor(
            model=a.model, width=a.width, probe=a.probe_scene, out=a.out
        )
    elif a.backend == "isaac":
        from .controls import isaac_run

        if a.command == "demo":
            require(
                a.preset in (None, "minimal")
                and not a.camera
                and a.steps is None
                and a.preview_fps is None
                and not (
                    a.intents
                    or a.keyboard
                    or a.save_preview
                    or a.diagnostic
                    or a.live
                    or a.task
                    or a.state_only
                ),
                "The tower demo runs 1,200 headless controls. Use --variant panda for interactive capture",
            )
        else:
            require(
                (a.controls or a.variant == "tower")
                and not (
                    a.model
                    or a.task
                    or a.target
                    or a.keyframe
                    or a.steps is not None
                    or a.control_hz is not None
                    or a.state_only
                    or a.cameras_json
                ),
                "Use --variant and --controls with the Isaac CSV runner",
            )
        result = isaac_run(
            a.out,
            variant=a.variant,
            width=a.width,
            controls=getattr(a, "controls", None),
            record_hz=5 if a.record_hz is None else a.record_hz,
            label=getattr(a, "label", None),
            **runtime(a),
        )["result"]
    else:
        from .mj import record

        require(a.variant == "desk", "Use --task for MuJoCo")
        options = {}
        if a.command == "demo":
            require(
                not (
                    a.intents
                    or a.keyboard
                    or a.save_preview
                    or a.diagnostic
                    or a.live
                    or a.preview_fps is not None
                    or a.preset is not None
                ),
                "Use --task and --record-hz with a native MuJoCo demo",
            )
            options["names"] = a.camera
        else:
            options = dict(
                model=a.model,
                controls=a.controls,
                targets=_targets(a.target),
                keyframe=a.keyframe,
                control_hz=a.control_hz,
                cameras=_views(a.cameras_json),
                label=a.label,
            )
        result = record(
            a.out,
            task=a.task,
            steps=a.steps,
            state_only=a.state_only,
            width=a.width,
            record_hz=a.record_hz,
            **options,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    if a.command in ("run", "demo"):
        print(_report_command(a.out))
        if a.backend == "mujoco" and result.get("cameras"):
            model = getattr(a, "model", None)
            flags = ["--model", model] if model else []
            print(command_line(["render", a.out, *flags, "--out", str(a.out) + "-rgb"]))
    return 0
