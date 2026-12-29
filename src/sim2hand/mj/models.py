"""Small standalone tasks and explicit, caller-selected MJCF files."""

from hashlib import sha256
import math
import os
from pathlib import Path

import numpy as np

from ..adapters.mujoco import actuator_names
from ..tasks import FEEDBACK, FEEDBACK_HZ, TASKS
from . import puzzles, workcells

GOAL = np.array([0.18, 0.065])
START = np.array([-0.235, 0.065])


def engine():
    try:
        import mujoco
    except ImportError as exc:
        raise RuntimeError(
            'Install MuJoCo in the same Python environment as s2h: python -m pip install "mujoco>=3.2.3,<4" "Pillow>=10"'
        ) from exc
    return mujoco


def _ik(xy):
    x, y = xy + (0, 0.25)
    elbow = math.acos((x * x + y * y - 2 * 0.25**2) / (2 * 0.25**2))
    return np.array([math.atan2(y, x) - elbow / 2, elbow])


def scripted(task, steps):
    # All tasks use actuator commands. No external motion of passive pieces.
    if task not in TASKS:
        raise ValueError(f"Choose a task from {list(TASKS)}")
    if task in FEEDBACK:
        # A control table freezes one run of the feedback controller. A demo
        # evaluates it against the live state instead.
        from .feedback import POLICIES

        model = load_model(task=task)
        data = initial(model, "home")
        stride = round(1 / (FEEDBACK_HZ * model.opt.timestep))
        for k in range(steps):
            data.ctrl[:] = POLICIES[task](
                data.qpos.copy(), data.qvel.copy(), k / FEEDBACK_HZ
            )
            yield data.ctrl.copy()
            engine().mj_step(model, data, nstep=stride)
        return
    path = {
        "insert": workcells.insert_path,
        "catch": workcells.catch_path,
        "tilt": puzzles.tilt_path,
        "relay": puzzles.relay_path,
    }.get(task)
    for i in range(1, steps + 1):
        if path:
            yield path((i - 1) / steps)
            continue
        t = min(1, i / (steps * 0.85))
        s = t * t * (3 - 2 * t)
        if task == "dial":
            yield _ik(puzzles.dial_path(s))
            continue
        xy = START + (GOAL - START) * s
        if task == "push":
            xy[0] -= 0.049 * s
        else:
            xy[1] += 0.12 * math.sin(math.pi * s)
        yield _ik(xy)


def table_xml(task="push"):
    if task not in TASKS:
        raise ValueError(f"Choose a task from {list(TASKS)}")
    if task in FEEDBACK:
        from .feedback import flywheel_xml, orbit_xml

        if task == "flywheel":
            return flywheel_xml()
        if task == "orbit":
            return orbit_xml()
        return (Path(__file__).parent / "assets" / (task + ".xml")).read_text(
            encoding="utf-8"
        )
    if task == "insert":
        return workcells.insert_xml()
    if task == "catch":
        return workcells.catch_xml()
    if task == "tilt":
        return puzzles.tilt_xml()
    if task == "relay":
        return puzzles.relay_xml()
    a, b = _ik(puzzles.dial_path(0) if task == "dial" else START)
    block = (
        """
    <geom name="near_guide" pos="0 .027 .004" size=".155 .003 .004" material="rail"/>
    <geom name="far_guide" pos="0 .103 .004" size=".155 .003 .004" material="rail"/>
    <body name="puck" pos="-.126 .065 .021">
      <freejoint name="puck"/>
      <geom type="cylinder" size=".032 .021" material="amber" mass=".085"
            condim="4" friction=".48 .003 .0001"/>
      <geom class="trim" type="cylinder" pos="0 0 .021" size=".022 .0004" material="saffron"/>
    </body>"""
        if task == "push"
        else ""
    )
    state = " -.126 .065 .021 1 0 0 0" if block else ""
    face = """    <geom class="trim" size=".355 .125 .0003" pos="0 .065 0" material="rail"/>
    <geom class="trim" size=".355 .001 .0003" pos="0 .19 .0003" material="steel"/>
    <geom class="trim" size=".355 .001 .0003" pos="0 -.06 .0003" material="steel"/>
    <geom class="trim" type="cylinder" pos=".18 .065 .0004" size=".062 .0003" material="target"/>
    <geom class="trim" type="cylinder" pos=".18 .065 .0008" size=".056 .0003" material="inlay"/>
    <site name="goal" pos=".18 .065 .002" size=".005" rgba=".03 .55 .31 1"/>"""
    if task == "dial":
        face, block = puzzles.dial_parts()
        state = " 0"
    index = "\n".join(
        f'    <geom class="trim" size=".00085 {0.012 if i % 5 == 0 else 0.005} .0004" '
        f'pos="{i / 50} .242 0" material="steel"/>'
        for i in range(-17, 18)
    )
    bolts = "\n".join(
        f'    <geom class="trim" type="cylinder" pos="{x} {y} .016" size=".0065 .002" material="steel"/>'
        for x in (-0.083, 0.083)
        for y in (-0.325, -0.175)
    )
    return f"""<mujoco model="Sim2Hand {task}">
  <compiler angle="radian"/>
  <option timestep=".002" integrator="implicitfast" cone="elliptic"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <quality shadowsize="2048" offsamples="4" numslices="48" numstacks="24"/>
    <map znear=".025" zfar="8" shadowclip="1.5"/>
    <headlight diffuse=".22 .22 .22" ambient=".37 .37 .37" specular=".13 .13 .13"/>
    <rgba haze=".04 .07 .1 1"/>
  </visual>
  <statistic center="0 -.045 .04" extent=".89"/>
  <default>
    <joint damping=".42" armature=".012"/>
    <geom type="box" material="white" friction=".62 .005 .0001"/>
    <default class="trim">
      <geom contype="0" conaffinity="0" density="0"/>
    </default>
  </default>
  <asset>
    <material name="white" rgba=".84 .88 .91 1" specular=".38"/>
    <material name="rail" rgba=".20 .27 .34 1" specular=".65"/>
    <material name="graphite" rgba=".075 .12 .16 1"/>
    <material name="blue" rgba=".075 .30 .78 1"/>
    <material name="steel" rgba=".52 .60 .69 1" specular=".43"/>
    <material name="mat" rgba=".175 .225 .28 1" specular=".08"/>
    <material name="amber" rgba=".98 .30 .03 1"/>
    <material name="saffron" rgba="1 .57 .095 1"/>
    <material name="target" rgba=".08 .89 .68 1" emission=".22"/>
    <material name="inlay" rgba=".06 .33 .30 1"/>
  </asset>
  <worldbody>
    <light pos=".25 .21 1.75" dir="-.08 -.12 -1" diffuse=".45 .435 .405" directional="true"/>
    <light pos=".3 .55 1" dir="-.25 -.4 -1" diffuse=".12 .15 .18" castshadow="false"/>
    <camera name="overview" pos=".42 .69 .63" xyaxes="-.868 .496 0 -.284 -.497 .82" fovy="37"/>
    <camera name="top" pos="0 -.052 .97" quat="0 0 0 1" fovy="42"/>
    <geom class="trim" type="plane" size="0 0 .05" pos="0 0 -.115" rgba=".04 .06 .085 1"/>
    <geom class="trim" size=".454 .362 .026" pos="0 -.042 -.044" material="graphite"/>
    <geom name="table" type="plane" size="0 0 .05" rgba="0 0 0 0"/>
    <geom class="trim" size=".45 .36 .01" pos="0 -.042 -.01" material="mat"/>
{index}
{face}
    <geom class="trim" size=".102 .095 .008" pos="0 -.25 .008" material="graphite"/>
{bolts}
    <geom class="trim" type="cylinder" pos="0 -.25 .027" size=".070 .010" material="steel"/>
    <geom class="trim" type="cylinder" pos="0 -.25 .057" size=".063 .045" material="graphite"/>
    <geom class="trim" type="cylinder" pos="0 -.25 .098" size=".059 .009" material="blue"/>
    <body name="shoulder" pos="0 -.25 .138">
      <joint name="shoulder" type="hinge" axis="0 0 1" range="-2.8 2.8"/>
      <geom type="capsule" fromto="0 0 0 .25 0 0" size=".034" mass=".32"/>
      <geom class="trim" pos=".125 0 .032" size=".091 .010 .002" material="rail"/>
      <geom class="trim" type="cylinder" size=".049 .038" material="white"/>
      <geom class="trim" type="cylinder" size=".029 .003" pos="0 0 .038" material="graphite"/>
      <geom class="trim" type="cylinder" size=".015 .003" pos="0 0 .041" material="blue"/>
      <geom class="trim" type="cylinder" size=".041 .039" pos=".25 0 -.005" material="graphite"/>
      <geom class="trim" type="cylinder" size=".034 .003" pos=".25 0 .035" material="white"/>
      <geom class="trim" type="cylinder" size=".018 .003" pos=".25 0 .038" material="blue"/>
      <body name="forearm" pos=".25 0 -.071">
        <joint name="elbow" type="hinge" axis="0 0 1" range="0 2.9"/>
        <geom type="capsule" fromto="0 0 0 .25 0 0" size=".023" mass=".23"/>
        <geom class="trim" pos=".125 0 .021" size=".077 .009 .003" material="blue"/>
        <geom class="trim" type="cylinder" size=".04 .027" material="rail"/>
        <geom class="trim" type="cylinder" size=".035 .026" pos=".25 0 0" material="graphite"/>
        <geom class="trim" type="cylinder" size=".030 .005" pos=".25 0 .027" material="white"/>
        <geom class="trim" type="cylinder" size=".021 .003" pos=".25 0 .034" material="blue"/>
        <geom name="tool" type="cylinder" pos=".25 0 -.039" size=".017 .024" material="blue" mass=".05"/>
        <site name="tip" pos=".25 0 -.058" size=".006" rgba=".1 .4 .9 1"/>
        <camera name="wrist" pos=".196 -.13 .143" xyaxes=".957 -.29 0 .233 .770 .64" fovy="65"/>
      </body>
    </body>{block}
  </worldbody>
  <actuator>
    <position name="shoulder" joint="shoulder" kp="95" kv="4.5" ctrlrange="-2.8 2.8"/>
    <position name="elbow" joint="elbow" kp="75" kv="2.7" ctrlrange="0 2.9"/>
  </actuator>
  <keyframe>
    <key name="home" qpos="{a} {b}{state}" ctrl="{a} {b}"/>
  </keyframe>
</mujoco>
"""


def _unicode_xml(path):
    """Use MuJoCo's in-memory filesystem for Windows paths outside the ANSI code page."""
    from xml.etree import ElementTree

    xml = path.read_text(encoding="utf-8-sig")
    assets = {}
    documents = [ElementTree.fromstring(xml)]
    for root in documents:
        for element in root.iter("include"):
            name = element.get("file")
            if name and name not in assets:
                data = (path.parent / name).read_bytes()
                assets[name] = data
                documents.append(ElementTree.fromstring(data))
    dirs = {}
    for root in documents:
        for compiler in root.iter("compiler"):
            dirs.update(compiler.attrib)
    for root in documents:
        for element in root.iter():
            if element.tag == "include":
                continue
            folder = {
                "texture": "texturedir",
                "mesh": "meshdir",
                "skin": "meshdir",
            }.get(element.tag)
            base = dirs.get(folder, dirs.get("assetdir", "")) if folder else ""
            for key, value in element.attrib.items():
                if key == "file" or (
                    element.tag == "texture" and key.startswith("file")
                ):
                    asset = Path(base) / value
                    assets[asset.as_posix()] = (path.parent / asset).read_bytes()
    return engine().MjModel.from_xml_string(xml, assets=assets)


def load_model(model=None, *, task="push"):
    """Compile an explicit local XML, use a supplied MjModel, or build a table."""
    mj = engine()
    if isinstance(model, mj.MjModel):
        return model
    if model is None:
        return mj.MjModel.from_xml_string(table_xml(task))
    path = Path(model).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in (".xml", ".mjcf"):
        raise ValueError("Select a trusted local MJCF (.xml or .mjcf) file")
    if os.name == "nt" and not str(path).isascii():
        return _unicode_xml(path)
    return mj.MjModel.from_xml_path(str(path))


def initial(model, keyframe=None):
    mj = engine()
    data = mj.MjData(model)
    if keyframe is not None:
        key = mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, keyframe)
        if key < 0:
            raise ValueError(f"Unknown keyframe {keyframe!r}")
        mj.mj_resetDataKeyframe(model, data, key)
    mj.mj_forward(model, data)
    return data


def fingerprint(model):
    """Hash a compiled model in memory. No binary model is saved or imported."""
    mj = engine()
    buf = np.zeros(mj.mj_sizeModel(model), dtype=np.uint8)
    mj.mj_saveModel(model, buffer=buf)
    return sha256(buf).hexdigest()


def checked(model, rows):
    limited = model.actuator_ctrllimited.astype(bool)
    lo, hi = model.actuator_ctrlrange.T
    seen = 0
    for seen, row in enumerate(rows, 1):
        action = np.asarray(row, dtype=float)
        if action.shape != (model.nu,) or not np.isfinite(action).all():
            raise ValueError(f"Control {seen} needs {model.nu} finite values")
        bad = np.flatnonzero(limited & ((action < lo) | (action > hi)))
        if bad.size:
            j = bad[0]
            raise ValueError(
                f"Control {seen}, {actuator_names(model)[j]} outside [{lo[j]}, {hi[j]}]"
            )
        yield action
    if not seen:
        raise ValueError("Supply at least one control")


def ramp(model, data, targets, steps):
    names = actuator_names(model)
    start = data.ctrl.copy()
    stop = start.copy()
    for key, value in targets.items():
        if key not in names:
            raise ValueError(f"Unknown actuator {key!r}. Choose from {names}")
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"Supply a finite number for {key}")
        stop[names.index(key)] = value
    # Validate the end of the ramp before the recorder creates any files.
    next(checked(model, [stop]))
    for j in range(1, steps + 1):
        s = j / steps
        yield (1 - s) * start + s * stop
