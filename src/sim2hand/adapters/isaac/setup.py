"""The explicit doctor --host handoff. No controller loop, sampled episode or saved script."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ...inspect import require
from ...storage import digest, write_json
from .bundle import PROFILE, validate_registry, verified_files

SNAPSHOT = "initial.json"


def stop_before_loop(session):
    """Only reached in a dedicated, PID-bound setup worker at the first attach."""
    from ...session import _snapshot

    desc = session.desc
    require(desc["profile"] == PROFILE, "Use portable=True for --host diagnostics")
    validate_registry(desc)
    state = _snapshot(session.adapter, desc)
    write_json(
        session.path / SNAPSHOT,
        dict(
            capture_id=session.manifest["capture_id"],
            scene=desc,
            state={k: v.tolist() for k, v in state.items()},
            config=session.plan["requested"],
        ),
    )
    # Leave through the host's finally block, including its own app.close().
    raise SystemExit(0)


def read_setup(folder, capture_id):
    root = Path(folder)
    data = json.loads((root / SNAPSHOT).read_text(encoding="utf-8"))
    require(
        data["capture_id"] == capture_id and data["scene"]["profile"] == PROFILE,
        "Missing the portable setup for this invocation",
    )
    validate_registry(data["scene"])
    verified_files(root / "scene", data["scene"]["asset"])
    return data


def probe_host(job, out, host, args, target_hz, runtime):
    from ...runtime import launch
    from ...workflow import host_job

    with TemporaryDirectory(dir=out, prefix=".s2h-setup-") as td:
        request = host_job(host, td, args)
        request["setup_only"] = True
        initial = launch(request, out / "logs", **runtime)
        data = read_setup(td, request["capture_id"])
        job.update(
            setup=td,
            setup_id=request["capture_id"],
            setup_sha256=digest(Path(td) / SNAPSHOT),
            specs=data["scene"]["cameras"],
            capture_config=data["config"],
            target_hz=target_hz or data["config"]["record_hz"],
        )
        run = launch(job, out / "logs", **runtime)
        run["setup"] = dict(
            host_sha256=request["host_sha256"],
            duration_s=initial["duration_s"],
            device_peak_mib=initial["device_peak_mib"],
        )
    return run


def load_setup(app, job):
    import numpy as np
    from .portable import load_portable

    folder = Path(job["setup"])
    require(
        digest(folder / SNAPSHOT) == job["setup_sha256"],
        "Host setup changed before probe",
    )
    data = read_setup(folder, job["setup_id"])
    host = load_portable(app, folder, data["scene"])
    host.restore({k: np.asarray(v) for k, v in data["state"].items()})
    return host
