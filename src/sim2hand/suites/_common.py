"""Reports and camera passes shared by the optional MuJoCo tasks."""

from ..inspect import inspect, require
from ..mj import render
from ..motion import save_trace
from ..report import report_html
from ..storage import write_json
from . import TASKS


def finish(out, result, model, *, images, names, pages):
    """Keep the state report available if the host cannot open a renderer."""
    task = result["task"]
    spec = TASKS[task]
    state = out / "state"
    kind, name = spec.target
    path, viewer = save_trace(
        state, out / "path", model=None if kind == "object" else model, **{kind: name}
    )
    result.update(
        suite=spec.suite,
        trace=dict(
            target=path["target"],
            viewer="path/index.html",
            distance_m=sum(path["segment_distance_m"].values()),
        ),
        report="report.html",
        samples=path["samples"],
        passed=result.get("reached", True),
        images=0,
        views=[],
    )

    def save(source):
        report = inspect(source)
        require(
            report["frames"] == path["samples"]
            and not report.get("errors")
            and not report.get("missed")
            and not report.get("missing_ticks"),
            "Inspect the recording for missing samples or controls",
        )
        html = report_html(source, report)
        (out / "report.html").write_bytes(html.encode())
        write_json(out / "result.json", result)
        if pages is not None:
            pages.update(report=html, path=viewer)
        return result

    if images:
        views = list(names or spec.cameras)
        rgb = out / "rgb"
        try:
            frames = render(state, rgb, model=model, preset="reuse", names=views)
        except (ImportError, OSError, RuntimeError) as exc:
            result["passed"] = False
            save(state)
            raise RuntimeError(
                f"{exc} Open {out / 'report.html'} for the state report. "
                "Use --no-images to run without OpenGL."
            ) from exc
        require(
            frames["decoded"] == path["samples"] * len(views),
            "Incomplete image sequence",
        )
        result.update(
            images=frames["decoded"], views=[s["camera"] for s in frames["stages"]]
        )
        return save(rgb)
    return save(state)
