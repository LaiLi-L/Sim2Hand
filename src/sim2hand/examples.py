"""Run an included MuJoCo model from commands to a local inspection report."""

from pathlib import Path

from .tasks import FEEDBACK, FEEDBACK_HZ, FEEDBACK_RECORD_HZ, FEEDBACK_STEPS, TASKS

# Curated pairs are the two views to show on a first run. The catalog also
# lists every selectable camera, without opening a model or importing MuJoCo.
_DETAIL = {
    "catch": "basket",
    "tilt": "board",
    "relay": "finish",
    "slalom": "bumper",
    "flight": "pilot",
    "crane": "carriage",
    "flywheel": "face",
    "orbit": "board",
}


PATH_TARGETS = {
    "push": ("object", "puck"),
    "reach": ("site", "tip"),
    "insert": ("object", "key"),
    "tilt": ("object", "ball"),
    "relay": ("body", "tile22"),
    "catch": ("object", "ball1"),
    "dial": ("site", "tip"),
    "slalom": ("object", "chassis"),
    "flight": ("body", "quadrotor"),
    "crane": ("body", "load"),
    "orbit": ("object", "ball"),
    "flywheel": ("body", "wheel"),
}


def catalog(*, include_suites=False):
    """Return JSON-ready metadata even on a machine with no simulator."""
    items = {}
    for key, goal in TASKS.items():
        feedback = key in FEEDBACK
        follow = key in ("slalom", "flight")
        detail = _DETAIL.get(key, "wrist")
        views = ["overview", detail] if feedback else ["overview", "top", detail]
        if follow:
            views.append("chase")
        items[key] = dict(
            goal=goal,
            trace=dict(kind=PATH_TARGETS[key][0], name=PATH_TARGETS[key][1]),
            control_hz=FEEDBACK_HZ if feedback else 20,
            record_hz=FEEDBACK_RECORD_HZ if feedback else 20,
            controls=FEEDBACK_STEPS if feedback else 80,
            cameras=views,
            defaults=["chase" if follow else "overview", detail],
        )
    if include_suites:
        from . import suites

        items.update(suites.catalog())
    return items


def run_example(task, out, *, width=320, cameras=None, images=True, seed=None):
    """Record a new trial, check replay and produce a portable HTML report."""
    from . import suites
    from .inspect import inspect, require

    if task in suites.TASKS:
        return suites.run(
            task,
            out,
            width=width,
            images=images,
            cameras=cameras,
            seed=1 if seed is None else seed,
        )
    require(seed is None, "--seed applies to the optional tasks in s2h example --all")
    from .mj import engine, record, render, replay
    from .motion import save_trace
    from .report import write_report
    from .storage import write_json

    require(task in TASKS, "Choose a task with s2h example")
    plan = catalog()[task]
    require(images or cameras is None, "Select cameras or omit images")
    views = plan["defaults"] if cameras is None else cameras
    require(
        isinstance(views, (list, tuple))
        and views
        and all(name in plan["cameras"] for name in views)
        and len(views) == len(set(views)),
        f"Choose each camera once from {', '.join(plan['cameras'])}",
    )
    version = engine().__version__
    out = Path(out)
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ValueError(
            f"{out} already exists. Select a new folder with --out"
        ) from exc
    state, rgb = out / "state", out / "rgb"
    capture = record(state, task=task, width=width)
    checks = {
        mode: replay(state, out / "replay", mode=mode)["result"]
        for mode in ("action", "state")
    }
    passed = capture["reached"] and all(v["passed"] for v in checks.values())
    kind, name = PATH_TARGETS[task]
    path, _ = save_trace(state, out / "path", **{kind: name})
    result = dict(
        task=task,
        trace=dict(
            target=path["target"],
            viewer="path/index.html",
            distance_m=path["segment_distance_m"]["0"],
        ),
        version=version,
        capture=capture,
        replay=checks,
        passed=passed,
        images=0,
        views=[],
        report="report.html",
    )

    def finish(source):
        report = inspect(source)
        require(
            not report.get("errors")
            and not report.get("missed")
            and not report.get("missing_ticks"),
            "Inspect the recording for missing samples or controls",
        )
        write_report(source, report, out / result["report"])
        write_json(out / "result.json", result)

    if images:
        try:
            frames = render(state, rgb, names=views, preset="reuse")
        except (ImportError, OSError, RuntimeError) as exc:
            # A headless machine can still use the state report and replay.
            result["passed"] = False
            finish(state)
            raise RuntimeError(
                f"{exc} The recording and replay checks are in {out}. "
                f"Open {out / 'report.html'} for the state report. "
                "Use --no-images to run without OpenGL."
            ) from exc
        require(
            frames["decoded"] == capture["samples"] * len(views),
            "Incomplete image sequence",
        )
        result.update(
            images=frames["decoded"], views=[s["camera"] for s in frames["stages"]]
        )
    finish(rgb if images else state)
    return result
