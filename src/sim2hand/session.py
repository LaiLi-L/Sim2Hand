"""Synchronous host hooks. S2H never steps, resets or closes the host."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import time
import uuid

import numpy as np

from .clock import Clock
from .config import Config
from .storage import Writer, digest, owned, write_json


@dataclass(frozen=True)
class Stamp:
    tick: int
    sim_time: float
    physics_step: int | None = None


def attach(adapter, *, output=None, preset=None, config=None, isaac_app=None):
    """Record host-owned steps. s2h capture supplies the destination when omitted."""
    if output is None:
        output = os.environ.get("S2H_OUTPUT")
        if not output:
            raise ValueError("Pass output=... or run the script using s2h capture")
    if preset is not None and config is not None:
        raise ValueError("Choose config or preset, not both")
    rec = Session(adapter, output, config or Config(preset=preset or "low-vram"))
    if isaac_app is not None:
        from .adapters.isaac.training import recording

        return recording(isaac_app, rec)
    return rec


def _snapshot(adapter, desc):
    data = {k: owned(v) for k, v in adapter.snapshot().items()}
    if set(data) - {
        "q",
        "root",
        "other_roots",
        "objects",
        "mounts",
        "velocity",
        "events",
        "visual",
        "native_qpos",
    }:
        raise ValueError("Unexpected snapshot fields")
    if data["q"].shape != (len(desc["joints"]),):
        raise ValueError("State length must match the registered joints")
    for name, registry in (("objects", "objects"), ("mounts", "mounts")):
        count = len(desc.get(registry, []))
        if count and (name not in data or data[name].shape != (count, 7)):
            raise ValueError(f"Missing poses for {registry}")
    if "root" in data and data["root"].shape != (7,):
        raise ValueError("Expected root xyz + wxyz")
    others = len(desc.get("actors", [])) - 1
    if others > 0 and (
        "other_roots" not in data or data["other_roots"].shape != (others, 7)
    ):
        raise ValueError("Missing robot root poses")
    for name in ("objects", "root", "other_roots", "mounts"):
        if name in data and not np.allclose(
            np.linalg.norm(data[name][..., 3:], axis=-1), 1, atol=1e-4
        ):
            raise ValueError(f"Invalid quaternion in {name}")
    return data


def _stamp(stamp):
    return dict(
        tick=owned(stamp.tick),
        time=owned(float(stamp.sim_time)),
        physics_step=owned(-1 if stamp.physics_step is None else stamp.physics_step),
    )


class Session:
    def __init__(self, adapter, output, config):
        self.adapter, self.path, self.config = adapter, Path(output), config
        self.writer = None
        self.pending = None
        self.segment = -1
        self.samples = self.controls = 0
        self.closed = False
        self.failure = None
        self._sample_sink = None
        self.live_products = {}

    def __enter__(self):
        if self.writer is not None or self.closed:
            raise RuntimeError("Create a new session for each capture")
        self.path.mkdir(parents=True, exist_ok=True)
        if any(
            (self.path / name).exists()
            for name in (
                "manifest.json",
                "trajectory.hdf5",
                "trajectory.hdf5.inprogress",
                "render.json",
            )
        ):
            raise FileExistsError(f"Choose a new recording directory: {self.path}")
        desc = json.loads(json.dumps(self.adapter.describe(), allow_nan=False))
        for key in ("backend", "profile", "joints", "action_names", "clock", "units"):
            if not desc.get(key):
                raise ValueError(f"Scene declaration missing {key}")
        if len(desc["units"]) != len(desc["joints"]):
            raise ValueError("Declare one unit for each joint")
        for key in ("joints", "action_names", "objects", "mounts"):
            names = desc.get(key, [])
            if len(names) != len(set(names)):
                raise ValueError(f"Duplicate {key}")
        self.desc = desc
        self.clock = Clock(
            desc["clock"]["hz"],
            self.config.record_hz,
            variable=desc["clock"].get("variable", False),
        )
        self.plan = self.config.resolve(desc.get("cameras", []))
        if hasattr(self.adapter, "prepare_capture"):
            self.adapter.prepare_capture(self.path)
            desc["asset"] = json.loads(
                json.dumps(self.adapter.describe()["asset"], allow_nan=False)
            )
        self.manifest = dict(
            schema="s2h.episode.v1",
            episode_id=uuid.uuid4().hex,
            status="incomplete",
            created_unix=time.time(),
            python=platform.python_version(),
            scene=desc,
            plan=self.plan,
            phase="pre-command observation / post-step sample",
            segments=[],
            controls=0,
            samples=0,
        )
        if self.clock.variable:
            self.manifest["variable_deadline_ulps"] = self.clock.deadline_ulps
        if (
            os.getenv("S2H_CAPTURE_ID")
            and self.path.resolve() == Path(os.environ.get("S2H_OUTPUT", "")).resolve()
        ):
            self.manifest["capture_id"] = os.environ["S2H_CAPTURE_ID"]
            if os.environ.get("S2H_SETUP_PID") == str(os.getpid()):
                from .adapters.isaac.setup import stop_before_loop

                stop_before_loop(self)
        manifest = self.path / "manifest.json"
        with manifest.open("x", encoding="utf-8") as file:
            json.dump(self.manifest, file, ensure_ascii=False, indent=2)
        self.tmp = self.path / "trajectory.hdf5.inprogress"
        self.writer = Writer(self.tmp, self.config)
        try:
            self.new_segment()
        except BaseException as exc:
            self._close(exc)
            raise
        return self

    def _boundary(self, name, state, stamp):
        self.writer.submit(
            {name: dict(segment=owned(self.segment), **_stamp(stamp), **state)}
        )

    def _finish_segment(self):
        self._boundary("final", self.last_state, self.last_stamp)
        self.manifest["segments"][-1].update(
            samples=self.clock.count,
            missed=self.clock.missed,
            missing_ticks=self.clock.missing_ticks,
            controls=self.segment_controls,
        )

    def new_segment(self):
        """Call immediately after a host reset. No implicit host operations."""
        if self.writer is None or self.closed or self.failure is not None:
            raise RuntimeError("Start a segment inside an active recording")
        if self.pending is not None:
            raise RuntimeError("Cannot reset during a command")
        try:
            self._start_segment()
        except BaseException as exc:
            # The old boundary may already have been submitted. Never publish a
            # second final state if a host catches an error and leaves the loop.
            self.failure = exc
            raise

    def _start_segment(self):
        if self.segment >= 0:
            self._finish_segment()
        self.segment += 1
        self.segment_controls = 0
        self.last_id = None
        if self.segment and hasattr(self.adapter, "rebase_clock"):
            self.adapter.rebase_clock()
        self.last_stamp = self.adapter.stamp()
        self.last_state = _snapshot(self.adapter, self.desc)
        self.clock.reset(self.last_stamp.tick, self.last_stamp.sim_time)
        self.manifest["segments"].append(dict(id=self.segment))
        self._boundary("initial", self.last_state, self.last_stamp)

    def before_step(self, obs, action, *, control_id, loop_id=None, input_seq=-1):
        if (
            self.closed
            or self.writer is None
            or self.pending is not None
            or self.failure
        ):
            raise RuntimeError(
                "Expected exactly one before_step per command in an open session"
            )
        if (
            not isinstance(control_id, int)
            or control_id < 0
            or (self.last_id is not None and control_id <= self.last_id)
        ):
            raise ValueError("control_id must increase within the segment")
        stamp = self.adapter.stamp()
        if stamp != self.last_stamp:
            raise ValueError(
                "Unobserved host advance or reset between controls. Start a new segment."
            )
        q = owned(obs["q"] if isinstance(obs, dict) else obs)
        act = owned(action)
        if q.shape != (len(self.desc["joints"]),) or act.shape != (
            len(self.desc["action_names"]),
        ):
            raise ValueError("Observation/action size differs from registered profile")
        self.pending = dict(
            segment=owned(self.segment),
            control_id=owned(control_id),
            source=owned(self.controls),
            loop=owned(control_id if loop_id is None else loop_id),
            input_seq=owned(input_seq),
            pre_q=q,
            action=act,
            begin=owned(float(stamp.sim_time)),
            begin_tick=owned(stamp.tick),
            begin_physics=owned(
                -1 if stamp.physics_step is None else stamp.physics_step
            ),
            submit_ns=owned(time.perf_counter_ns()),
        )

    def after_step(self, *, control_id):
        if (
            self.pending is None
            or int(self.pending["control_id"]) != control_id
            or self.failure
        ):
            raise RuntimeError("after_step must match the pending control_id")
        try:
            stamp = self.adapter.stamp()
            end = time.perf_counter_ns()
            sample = self.clock.advance(stamp.tick, stamp.sim_time)
            state = _snapshot(self.adapter, self.desc)
            command = dict(
                **self.pending, **_stamp(stamp), end_ns=owned(end), post_q=state["q"]
            )
            if "events" in state:
                command["events"] = state["events"]
            groups = {"commands": command}
            if sample is not None:
                keys = (
                    "segment",
                    "control_id",
                    "source",
                    "loop",
                    "tick",
                    "time",
                    "physics_step",
                    "end_ns",
                )
                groups["samples"] = dict(
                    **{k: command[k] for k in keys},
                    sample_id=owned(self.samples),
                    target_time=owned(sample.target),
                    missed=owned(sample.missed),
                    **state,
                )
            self.writer.submit(groups)
            if sample is not None and self._sample_sink is not None:
                self._sample_sink(self.samples, self.segment, control_id, state)
            self.samples += int(sample is not None)
            self.controls += 1
            self.segment_controls += 1
            self.last_id = control_id
            self.last_state, self.last_stamp, self.pending = state, stamp, None
            return self.samples - 1 if sample is not None else None
        except BaseException as exc:
            self.failure = exc
            raise

    def _close(self, exc):
        if self.closed:
            return
        self.closed = True
        reason = exc or self.failure
        try:
            if reason is None:
                if self.pending is not None or not self.samples:
                    raise ValueError("No samples or a command is still pending")
                self._finish_segment()
        except BaseException as err:
            reason = reason or err
        try:
            self.writer.close()
        except BaseException as err:
            reason = reason or err
        self.manifest.update(
            controls=self.controls, samples=self.samples, writer=self.writer.stats
        )
        if reason is None:
            destination = self.path / "trajectory.hdf5"
            if destination.exists():
                reason = FileExistsError(destination)
            else:
                self.manifest["trajectory_sha256"] = digest(self.tmp)
                os.rename(self.tmp, destination)
                self.manifest["status"] = "complete"
        if reason is not None:
            count = self.writer.stats["written"].get("commands", 0)
            self.manifest.update(
                reason=f"{type(reason).__name__}: {reason}",
                first_uncommitted_source=count,
                pending_control=int(self.pending["control_id"])
                if self.pending
                else None,
            )
        write_json(self.path / "manifest.json", self.manifest)
        if exc is None and reason is not None:
            raise reason

    def __exit__(self, kind, exc, tb):
        self._close(exc)
        return False
