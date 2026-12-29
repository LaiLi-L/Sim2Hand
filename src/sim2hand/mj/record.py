"""Explicitly owned demo loop. Existing hosts can use MuJoCoAdapter directly."""

from itertools import chain
import math
from pathlib import Path

import numpy as np

from ..adapters.mujoco import MuJoCoAdapter, actuator_names
from ..config import Config
from ..controls import read_csv
from ..session import attach
from ..tasks import FEEDBACK, FEEDBACK_HZ, FEEDBACK_STEPS, FEEDBACK_RECORD_HZ
from . import puzzles, workcells
from .models import (
    GOAL,
    TASKS,
    checked,
    engine,
    initial,
    load_model,
    ramp,
    scripted,
)


def control_rate(model, hz=None):
    dt = float(model.opt.timestep)
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("Choose a model with a positive finite timestep")
    if hz is None:
        hz = 1 / (dt * max(1, round(0.05 / dt)))
    if type(hz) not in (int, float) or not math.isfinite(hz) or hz <= 0:
        raise ValueError("Use a positive control rate")
    n = round(1 / (dt * hz))
    if n < 1 or abs(dt * n * hz - 1) > 1e-7:
        raise ValueError(
            f"Choose an integer number of physics steps per control, e.g. {control_rate(model):g} Hz"
        )
    return hz


def record(
    out,
    *,
    model=None,
    task=None,
    steps=None,
    controls=None,
    targets=None,
    keyframe=None,
    control_hz=None,
    record_hz=None,
    width=320,
    cameras=None,
    names=None,
    state_only=False,
    label=None,
):
    """Use the sample arm, replay a controls CSV, or ramp actuator inputs."""
    mj = engine()
    builtin = model is None
    if not builtin and task is not None:
        raise ValueError("Select a local model or a built-in task")
    task = task or "push"
    if state_only and (cameras is not None or names is not None):
        raise ValueError("Remove camera declarations for state-only capture")
    if controls is not None and (targets is not None or steps is not None):
        raise ValueError("Control CSV supplies all actuators and the number of steps")
    if steps is not None and (type(steps) is not int or steps < 1):
        raise ValueError("Choose a positive number of controls")
    if targets is not None and (not isinstance(targets, dict) or not targets):
        raise ValueError("Supply actuator targets by name")
    m = load_model(model, task=task)
    if names is not None:
        from ..render import select_views
        from .registry import camera_specs

        cameras = select_views(
            camera_specs(m, width) if cameras is None else cameras, names
        )
    if not m.nu:
        raise ValueError(
            "This model has no actuators. Use scene for inspection or declare host action_names"
        )
    feedback = builtin and task in FEEDBACK
    planned = builtin and controls is None and targets is None
    if feedback and control_hz is None:
        control_hz = FEEDBACK_HZ
    hz = control_rate(m, control_hz)
    if feedback and planned and hz != FEEDBACK_HZ:
        raise ValueError(f"The {task} controller runs at {FEEDBACK_HZ} Hz")
    default_hz = min(FEEDBACK_RECORD_HZ, hz) if feedback else hz
    fps = default_hz if record_hz is None else record_hz
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Choose a positive finite recording rate")
    if fps > hz * (1 + 1e-9):
        raise ValueError("Recording rate cannot exceed control rate")
    if builtin and keyframe is None:
        keyframe = "home"
    d = initial(m, keyframe)
    trial = None
    length = steps or (FEEDBACK_STEPS if feedback else 80)
    if controls is not None:
        if isinstance(controls, (str, Path)):
            length = sum(1 for _ in checked(m, read_csv(controls, actuator_names(m))))
            rows = read_csv(controls, actuator_names(m))
        else:
            length = len(controls) if hasattr(controls, "__len__") else None
            rows = controls
    elif planned and feedback:
        from .feedback import POLICIES, Trial

        trial = Trial(task, m, d)
        policy = POLICIES[task]
        rows = (policy(d.qpos.copy(), d.qvel.copy(), k / hz) for k in range(length))
    elif planned:
        rows = scripted(task, length)
    else:
        rows = ramp(m, d, targets or {}, length)
    if length and length * fps < hz * (1 - 1e-9):
        raise ValueError(
            "Increase the recording rate or provide enough controls for one sample"
        )
    if not label:
        label = (
            TASKS[task]
            if planned
            else (
                f"MuJoCo · {task.title()} trajectory"
                if builtin
                else "MuJoCo actuator trajectory"
            )
        )
    host = MuJoCoAdapter(
        m,
        d,
        control_hz=hz,
        task=label,
        replay=not state_only,
        cameras=cameras,
        width=width,
    )
    if builtin:
        host.desc["builtin"] = task
    actions = iter(checked(m, rows))
    first = next(actions)
    cfg = Config(record_hz=fps, preset="minimal")

    with attach(host, output=out, config=cfg) as rec:
        for i, u in enumerate(chain((first,), actions)):
            d.ctrl[:] = u
            rec.before_step(host.q(), d.ctrl, control_id=i)
            if trial is None:
                mj.mj_step(m, d, nstep=host.stride)
            else:
                trial.advance(host.stride)
            rec.after_step(control_id=i)
    result = dict(
        backend="mujoco",
        task=label,
        controls=rec.controls,
        samples=rec.samples,
        control_hz=hz,
        record_hz=fps,
        substeps=host.stride,
        cameras=[c["id"] for c in host.desc["cameras"]],
    )
    if trial is not None:
        result.update(trial.score())
    elif planned:
        mj.mj_forward(m, d)
        result.update(score(task, d))
    return result


def score(task, d):
    """Evaluate the final physical state, including the passive pieces."""
    if task == "insert":
        key = d.body("key")
        distance = float(np.linalg.norm(key.xpos - workcells.SOCKET))
        turn = math.acos(np.clip(key.xmat[3], -1, 1))
        released = float(d.body("grip").xpos[2]) > 0.24 and all(
            d.joint(name).qpos[0] < 0.003 for name in ("near", "far")
        )
        return dict(
            goal_distance_m=distance,
            angle_error_rad=turn,
            released=bool(released),
            reached=bool(
                distance < 0.004 and turn < 0.035 and key.xmat[8] > 0.999 and released
            ),
        )
    if task == "catch":
        tray = d.body("tray").xpos
        caught = 0
        for i in range(3):
            x, y, z = d.body(f"ball{i}").xpos - tray
            if (
                abs(x - (i - 1) * workcells.POCKET) < 0.023
                and abs(y) < 0.044
                and abs(z - 0.024) < 0.002
            ):
                caught += 1
        return dict(caught=caught, reached=caught == 3)
    if task == "dial":
        error = abs(float(d.joint("dial").qpos[0]) + math.pi / 2)
        return dict(angle_error_rad=error, reached=error < 0.05)
    if task == "relay":
        tipped = sum(
            int(d.body(f"tile{i}").xmat[8] < math.cos(math.pi / 4))
            for i in range(puzzles.PIECES)
        )
        return dict(
            tipped=tipped, pieces=puzzles.PIECES, reached=tipped == puzzles.PIECES
        )
    if task == "tilt":
        board = d.body("board")
        local = board.xmat.reshape(3, 3).T @ (d.body("marble").xpos - board.xpos)
        distance = float(np.linalg.norm(local[:2] - puzzles.BAY))
        return dict(
            goal_distance_m=distance,
            reached=distance < 0.027 and abs(float(local[2]) - 0.023) < 0.002,
        )
    if task in ("push", "reach"):
        xy = (
            d.qpos[2:4]
            if task == "push"
            else d.xpos[2, :2] + 0.25 * d.xmat[2].reshape(3, 3)[:2, 0]
        )
        distance = float(np.linalg.norm(xy - GOAL))
        return dict(
            goal_distance_m=distance,
            reached=distance < (0.024 if task == "push" else 0.01),
        )
    raise ValueError(f"Unknown task {task}")
