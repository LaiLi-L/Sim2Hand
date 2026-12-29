"""Optional MuJoCo tasks. Importing the catalog never imports a simulator."""

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
import re
import sys


@dataclass(frozen=True)
class Task:
    suite: str
    goal: str
    episodes: int
    record_hz: int
    cameras: tuple[str, str]
    target: tuple[str, str]


GYM, ROBOTICS, CONTROL = "Gymnasium", "Gymnasium Robotics", "Control Suite"
ROBOSUITE = "robosuite"
PANDA_VERSIONS = {"3.3.7": "1.5.2", "3.2.3": "1.5.1"}
TASKS = {
    "Reacher-v5": Task(
        GYM, "Reach four targets", 4, 50, ("top", "detail"), ("body", "fingertip")
    ),
    "InvertedDoublePendulum-v5": Task(
        GYM,
        "Balance two links on a moving cart",
        1,
        20,
        ("front", "detail"),
        ("site", "tip"),
    ),
    "Swimmer-v5": Task(
        GYM,
        "Swim with a traveling wave",
        1,
        25,
        ("overview", "track"),
        ("body", "torso"),
    ),
    "FetchPickAndPlace-v4": Task(
        ROBOTICS,
        "Lift the cube to a target",
        2,
        25,
        ("front", "detail"),
        ("object", "object0:joint"),
    ),
    "FetchPush-v4": Task(
        ROBOTICS,
        "Push the cube into place",
        2,
        25,
        ("table", "edge"),
        ("object", "object0:joint"),
    ),
    "FetchSlide-v4": Task(
        ROBOTICS,
        "Slide the puck to a target",
        2,
        25,
        ("side", "top"),
        ("object", "object0:joint"),
    ),
    "FetchReach-v4": Task(
        ROBOTICS,
        "Guide the gripper to a target",
        2,
        25,
        ("front", "detail"),
        ("site", "robot0:grip"),
    ),
    "HandReach-v3": Task(
        ROBOTICS,
        "Bring the thumb to a fingertip",
        2,
        25,
        ("palm", "tips"),
        ("site", "robot0:S_thtip"),
    ),
    "ball_in_cup-catch": Task(
        CONTROL, "Catch a tethered ball", 1, 50, ("front", "oblique"), ("body", "ball")
    ),
    "finger-spin": Task(
        CONTROL,
        "Spin the wheel with a fingertip",
        1,
        50,
        ("front", "oblique"),
        ("site", "tip"),
    ),
    "cheetah-run": Task(
        CONTROL, "Run with a six-motor gait", 1, 50, ("side", "back"), ("body", "ffoot")
    ),
    "fish-swim": Task(
        CONTROL,
        "Steer a fish to the target",
        1,
        25,
        ("reef", "above"),
        ("body", "torso"),
    ),
    "Stack": Task(
        ROBOSUITE,
        "Stack two cubes",
        1,
        20,
        ("overview", "wrist"),
        ("object", "cubeA_joint0"),
    ),
    "TwoArmLift": Task(
        ROBOSUITE,
        "Lift a pot by both handles",
        1,
        20,
        ("overview", "wrist"),
        ("object", "pot_joint0"),
    ),
    "PickPlaceCan": Task(
        ROBOSUITE,
        "Sort a can into its bin",
        1,
        20,
        ("overview", "wrist"),
        ("object", "Can_joint0"),
    ),
}


def catalog():
    """Describe each task, including the two cameras that can be rendered."""
    return {
        name: dict(
            suite=item.suite,
            goal=item.goal,
            episodes=item.episodes,
            record_hz=item.record_hz,
            cameras=list(item.cameras),
            defaults=list(item.cameras),
            trace=dict(kind=item.target[0], name=item.target[1]),
            seed=1,
        )
        for name, item in TASKS.items()
    }


def _installed(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return ""


def _legacy_binding():
    """The 1.5.1 Windows loader looks for MuJoCo inside robosuite itself."""
    if sys.platform != "win32":
        return True
    origin = getattr(find_spec("robosuite"), "origin", None)
    return bool(origin and (Path(origin).parent / "utils" / "mujoco.dll").is_file())


def requirements(suite, *, images=True, engine_version=None):
    """Return missing modules and a command for a separate Python 3.11 environment."""
    if engine_version is not None:
        # A version from a recording can appear in a copyable shell command.
        if not isinstance(engine_version, str) or not re.fullmatch(
            r"[34]\.[0-9]{1,3}\.[0-9]{1,3}", engine_version
        ):
            raise ValueError("Unknown MuJoCo version in the task recording")
    extras = {
        GYM: dict(
            gymnasium="gymnasium>=1.0,<2",
            imageio="imageio>=2.34",
            packaging="packaging>=23",
        ),
        ROBOTICS: dict(gymnasium_robotics="gymnasium-robotics==1.4.3"),
        CONTROL: dict(dm_control="dm-control==1.0.50", dm_env="dm-env"),
        ROBOSUITE: dict(numpy="numpy<2"),
    }[suite]
    deps = dict(mujoco="mujoco>=3.2.3,<4", **extras)
    if suite == ROBOSUITE:
        target = engine_version or "3.3.7"
        if target not in PANDA_VERSIONS:
            raise ValueError("Unknown MuJoCo version for this Panda recording")
        if (
            engine_version is None
            and _installed("robosuite") == "1.5.1"
            and _installed("mujoco") == "3.2.3"
            and _legacy_binding()
        ):
            target = "3.2.3"
        deps.update(
            mujoco=f"mujoco=={target}", robosuite=f"robosuite=={PANDA_VERSIONS[target]}"
        )
    if engine_version is not None:
        core = engine_version.startswith("4.")
        name = "mujoco-core[rendering]" if core else "mujoco"
        deps["mujoco"] = f"{name}=={engine_version}"
    if images:
        deps["PIL"] = "Pillow>=10"
    missing = [k for k in deps if find_spec(k) is None]
    if engine_version and "mujoco" not in missing:
        current = getattr(sys.modules.get("mujoco"), "__version__", None)
        if current is None:
            current = _installed("mujoco-core" if core else "mujoco")
        if current != engine_version:
            missing.append(deps["mujoco"])
    if suite == ROBOSUITE:
        if engine_version == "3.2.3" and not _legacy_binding():
            missing.append("original Panda environment or Linux")
        for name in ("robosuite", "mujoco", "numpy"):
            if name in missing or (engine_version and name == "mujoco"):
                continue
            v = _installed(name)
            supported = (
                v.startswith("1.") if name == "numpy" else deps[name].endswith("==" + v)
            )
            if not supported:
                missing.append(deps[name])
    if suite == ROBOTICS and sys.version_info < (3, 11):
        missing.insert(0, "Python 3.11+")
    install = "python -m pip install " + " ".join(f'"{v}"' for v in deps.values())
    return dict(missing=missing, install=install)


def validate(task, *, seed, width, images, cameras=None):
    from ..inspect import require

    require(
        isinstance(task, str) and task in TASKS, "Choose a task with s2h example --all"
    )
    require(
        type(seed) is int and 0 <= seed < 2**32,
        "Choose a seed between 0 and 4294967295",
    )
    require(
        type(width) is int and 48 <= width <= 4096, "Choose a width from 48 to 4096"
    )
    require(type(images) is bool, "Choose whether to save images")
    views = TASKS[task].cameras
    if cameras is not None:
        require(
            images
            and isinstance(cameras, (list, tuple))
            and cameras
            and all(v in views for v in cameras)
            and len(set(cameras)) == len(cameras),
            f"Choose each camera once from {', '.join(views)} or omit --camera",
        )


def run(task, out, *, seed=1, width=320, images=True, cameras=None, pages=None):
    """Run a fixed task with an optional subset of its views, after an explicit request."""
    validate(task, seed=seed, width=width, images=images, cameras=cameras)
    suite = TASKS[task].suite
    deps = requirements(suite, images=images)
    if deps["missing"]:
        names = ", ".join(deps["missing"])
        raise RuntimeError(
            f"{suite} needs {names}. In a Python 3.11 environment with Sim2Hand, run {deps['install']}"
        )
    if Path(out).exists():
        raise FileExistsError(f"{out} already exists. Select a new folder with --out")
    if suite == GYM:
        from .gym_tasks import run as record
    elif suite == ROBOTICS:
        from .robotics import run as record
    elif suite == ROBOSUITE:
        from .panda import run as record
    else:
        from .control import run as record
    return record(
        task,
        out,
        seed=seed,
        width=width,
        images=images,
        cameras_to_render=cameras,
        pages=pages,
    )
