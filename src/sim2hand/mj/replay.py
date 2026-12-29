"""State reconstruction and independent open-loop actuator replay."""

from pathlib import Path

import h5py
import numpy as np

from ..episode import inspect_episode, metadata
from ..geometry import angle_deg
from ..inspect import require
from ..render import exclusive
from ..storage import write_json
from .models import TASKS, engine, fingerprint, load_model
from .record import control_rate
from .registry import mount_ids, mount_poses


def is_native(source):
    path = Path(source)
    return (path / "manifest.json").is_file() and metadata(path, verify=False)["scene"][
        "backend"
    ] == "mujoco"


class Source:
    """Rebuild only from an explicit model or a known built-in identifier."""

    def __init__(self, source, model=None):
        mj = engine()
        self.path = Path(source).resolve()
        report = self.report = inspect_episode(self.path)
        self.meta = metadata(self.path, verify=False)
        require(
            not report["missing_ticks"] and not report["missed"],
            "Incomplete control stream",
        )
        scene = self.scene = self.meta["scene"]
        require(
            scene["backend"] == "mujoco"
            and scene["profile"] == "mujoco_qpos_v1"
            and "integration" in scene,
            "This recording has state only. Record with MuJoCoAdapter(..., replay=True)",
        )
        task = scene.get("builtin")
        require(
            model is not None or task in TASKS or "example" in scene,
            "Supply the original trusted MJCF with --model",
        )
        require(
            mj.__version__ == scene["version"],
            f"Use MuJoCo {scene['version']} to match this recording",
        )
        if model is None and "example" in scene:
            from ..suites._restore import rebuild

            model = rebuild(scene)
        m = self.model = load_model(model, task=task)
        saved = scene["integration"]
        require(
            fingerprint(m) == saved["model_sha256"],
            "Compiled model differs from the recording",
        )
        self.spec = mj.mjtState.mjSTATE_INTEGRATION
        self.size = mj.mj_stateSize(m, self.spec)
        require(
            saved["size"] == self.size
            and saved["spec"] == int(self.spec)
            and m.nq == len(scene["joints"])
            and m.opt.timestep == scene["physics_dt"],
            "Unexpected MuJoCo integration state layout",
        )
        hz = control_rate(m, scene["clock"]["hz"])
        self.stride = round(1 / (m.opt.timestep * hz))
        frames = mount_ids(m)
        require(set(scene["mounts"]) <= frames.keys(), "Unknown recorded camera mount")
        self.indices = [frames[k] for k in scene["mounts"]]
        self.data = mj.MjData(m)
        self._last_group = None
        self.file = self.path / "trajectory.hdf5"
        with h5py.File(self.file, "r") as f:
            for key in ("initial", "samples", "final"):
                require(
                    f[key + "/visual"].shape == (len(f[key + "/q"]), self.size),
                    "Wrong MuJoCo integration vector length",
                )

    def restore(self, group, i, *, forward=True):
        mj = engine()
        d = self.data
        if self._last_group is not group:
            keys = ["q", "velocity", "time", "visual"]
            if self.indices:
                keys.append("mounts")
            self._columns = {key: group[key] for key in keys}
            self._last_group = group
        cols = self._columns
        q, vel, stamp = cols["q"][i], cols["velocity"][i], cols["time"][i]
        row = np.ascontiguousarray(cols["visual"][i], dtype=np.float64)
        mj.mj_setState(self.model, d, row, self.spec)
        require(
            np.array_equal(d.qpos, q)
            and np.array_equal(d.qvel, vel)
            and d.time == stamp,
            f"State disagrees with trajectory at {group.name} row {i}",
        )
        if forward:
            mj.mj_forward(self.model, d)
        errors = np.array(
            [
                np.max(np.abs(d.qpos - q)),
                np.max(np.abs(d.qvel - vel)),
                0.0,
                0.0,
            ]
        )
        if self.indices and forward:
            for a, b in zip(mount_poses(d, self.indices), cols["mounts"][i]):
                errors[2] = max(errors[2], np.linalg.norm(a[:3] - b[:3]))
                errors[3] = max(errors[3], angle_deg(a[3:], b[3:]))
        require(
            errors[0] <= 1e-10
            and errors[1] <= 1e-10
            and errors[2] < 1e-6
            and errors[3] < 1e-4
            and d.time == stamp,
            f"State restoration drift at {group.name} row {i}",
        )
        return errors

    def actions(self, f):
        mj = engine()
        m, d, c = self.model, self.data, f["commands"]
        require(
            self.scene["controller"] == "data.ctrl"
            and c["action"].shape[1:] == (m.nu,),
            "Action replay needs the full data.ctrl vector in actuator order. Use --mode state for controller inputs",
        )
        peak = 0.0
        first = None
        k = 0
        before, commands, after, times = (
            c[key] for key in ("pre_q", "action", "post_q", "time")
        )
        for j, segment in enumerate(self.meta["segments"]):
            mj.mj_resetData(m, d)
            self.restore(f["initial"], j, forward=False)
            for _ in range(segment["controls"]):
                pre = np.max(np.abs(before[k] - d.qpos))
                d.ctrl[:] = commands[k]
                mj.mj_step(m, d, nstep=self.stride)
                error = float(max(pre, np.max(np.abs(after[k] - d.qpos))))
                require(
                    np.isfinite(error) and abs(times[k] - d.time) < 1e-7,
                    f"Replay clock or physics diverged at command {k}",
                )
                peak = max(peak, error)
                if error > 1e-7 and first is None:
                    first = k
                k += 1
        return dict(
            passed=first is None,
            commands=k,
            max_abs_qpos_error=peak,
            first_divergent_row=first,
            tolerance=1e-7,
        )

    def states(self, f):
        peaks = np.zeros(4)
        count = 0
        for name in ("initial", "samples", "final"):
            group = f[name]
            for i in range(len(group["q"])):
                peaks = np.maximum(peaks, self.restore(group, i))
                count += 1
        return dict(
            passed=True,
            restored=count,
            samples=self.meta["samples"],
            max_abs_qpos_error=float(peaks[0]),
            max_abs_qvel_error=float(peaks[1]),
            mount_position_m=float(peaks[2]),
            mount_angle_deg=float(peaks[3]),
        )


def replay(source, out, *, mode="action", model=None):
    """Compare every actuator command, or restore sampled integration states."""
    dest = Path(out).resolve()
    src = Source(source, model)
    require(mode in ("state", "action"), "Choose state or action")
    require(
        not src.path.is_relative_to(dest) and not dest.is_relative_to(src.path),
        "Select a separate replay folder",
    )
    with exclusive(dest), h5py.File(src.file, "r") as f:
        result = src.actions(f) if mode == "action" else src.states(f)
        run = dict(
            backend="mujoco",
            mode=mode,
            segments=len(src.meta["segments"]),
            source_sha256=src.meta["trajectory_sha256"],
            result=result,
        )
        write_json(dest / (mode + "-replay.json"), run)
        return run
