"""Reopen a packaged scene using only installed task definitions."""

from contextlib import closing
from copy import copy

from ..inspect import require
from . import CONTROL, GYM, ROBOSUITE, ROBOTICS, TASKS, requirements, validate


def describe(task, settings, model):
    """Keep a small recipe and the model names Studio needs for the trace picker."""
    from ..motion import model_targets

    seed, width = settings
    validate(task, seed=seed, width=width, images=False)
    return dict(
        schema="s2h.suite.v1", seed=seed, width=width, targets=model_targets(model)
    )


def settings(scene):
    """Validate inert fields without importing, constructing or stepping a simulator."""
    spec = scene.get("example")
    require(
        isinstance(spec, dict)
        and set(spec) == {"schema", "seed", "width", "targets"}
        and spec["schema"] == "s2h.suite.v1"
        and "builtin" not in scene
        and scene.get("backend") == "mujoco"
        and scene.get("profile") == "mujoco_qpos_v1",
        "Invalid Sim2Hand task description",
    )
    task, seed, width = scene.get("task"), spec["seed"], spec["width"]
    validate(task, seed=seed, width=width, images=False)
    targets = spec["targets"]
    require(
        isinstance(targets, dict)
        and set(targets) <= {"body", "site"}
        and all(
            isinstance(labels, list)
            and len(labels) <= 512
            and all(
                isinstance(v, str) and v.isprintable() and 0 < len(v) <= 256
                for v in labels
            )
            and len(labels) == len(set(labels))
            for labels in targets.values()
        ),
        "Invalid task target names",
    )
    return task, seed, width


def dependencies(scene, *, images):
    task, _, _ = settings(scene)
    return requirements(
        TASKS[task].suite, images=images, engine_version=scene["version"]
    )


def rebuild(scene):
    """Build the model for an explicit replay or render. The caller checks its fingerprint."""
    task, seed, width = settings(scene)
    group = TASKS[task].suite
    deps = dependencies(scene, images=False)
    if deps["missing"]:
        if group == ROBOSUITE and scene["version"] == "3.2.3":
            raise RuntimeError(
                f"Open {task} in its original robosuite 1.5.1 environment "
                f"or use Python 3.11 on Linux with {deps['install']}"
            )
        raise RuntimeError(
            f"Open {task} in its {group} environment. Install the matching dependencies with {deps['install']}"
        )
    if group == CONTROL:
        from .control import load

        with closing(load(task, seed)) as env:
            env.reset()
            return copy(env.physics.model.ptr)
    if group == ROBOSUITE:
        from .panda import cameras, make, placement, start

        with closing(make(task, seed)[0]) as env:
            start(env, task, placement(seed))
            model = env.sim.model._model
            cameras(model, task, width)
            return copy(model)
    if group == ROBOTICS:
        from .robotics import gym
    elif group == GYM:
        from .gym_tasks import gym
    else:
        raise ValueError("Unknown task suite")
    with gym.make(task) as env:
        env.reset(seed=seed)
        return copy(env.unwrapped.model)
