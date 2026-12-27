"""Native dataset semantics. No simulator or machine-local MJCF assets needed."""

from xml.etree import ElementTree as ET

import numpy as np

COBOT_STATE = "cobot_magic_native_state14_replay_v2"
COBOT_RGB = ("cobot_magic_native_rgb14_replay_v2", "cobot_magic_native_rgb14_replay_v3")
PANDA_RAW = "robosuite_dual_panda_rgb14_v1"
PANDA_MODEL = "dual_panda_joint16_osc14_left_first_v2"
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
PANDA_CAMERAS = dict(
    zip(CAMERAS, ("birdview", "robot1_eye_in_hand", "robot0_eye_in_hand"))
)


def array(data, width):
    x = np.asarray(data, dtype=np.float64)
    if not x.ndim or x.shape[-1] != width or not np.isfinite(x).all():
        raise ValueError(f"Expected finite array [...,{width}], got {x.shape}")
    return x


def front16(q):
    """Cobot half-width in metres, ordered (+w, -w) per hand."""
    q = array(q, 14)
    x = q.reshape(*q.shape[:-1], 2, 7)
    w = x[..., 6:7].clip(0, 0.04)
    return np.concatenate((x[..., :6], w, -w), axis=-1).reshape(*q.shape[:-1], 16)


def qpos14(front):
    """Lossy projection for asymmetric fingers. Callers can inspect front16(qpos14(x))-x."""
    x = array(front, 16)
    hands = x.reshape(*x.shape[:-1], 2, 8)
    width = (0.5 * (hands[..., 6] - hands[..., 7])).clip(0, 0.04)
    return np.concatenate((hands[..., :6], width[..., None]), axis=-1).reshape(
        *x.shape[:-1], 14
    )


def swap_osc(actions):
    """Bidirectional conversion between robosuite order and parallel left-first order."""
    a = array(actions, 14)
    return (
        a.reshape(*a.shape[:-1], 2, 7)[..., ::-1, :].reshape(a.shape).astype(np.float32)
    )


def panda_indices(xml):
    """Walk expanded MJCF in qpos order. Never resolve meshes, includes or external paths."""
    if isinstance(xml, bytes):
        xml = xml.decode("utf-8")
    if "<!DOCTYPE" in xml or "<!ENTITY" in xml:
        raise ValueError("Unsupported MJCF declarations")
    doc = ET.fromstring(xml)
    world = doc.find("worldbody")
    if world is None or doc.find(".//include") is not None:
        raise ValueError("Expected expanded MJCF with worldbody")
    sizes = {"free": (7, 6), "ball": (4, 3), "hinge": (1, 1), "slide": (1, 1)}
    nq = nv = 0
    loc = {}
    for node in world.iter():
        if node.tag not in ("freejoint", "joint"):
            continue
        kind = "free" if node.tag == "freejoint" else node.get("type", "hinge")
        if kind not in sizes:
            raise ValueError(f"Unknown joint type {kind}")
        dq, dv = sizes[kind]
        name = node.get("name")
        if name:
            if name in loc:
                raise ValueError(f"Duplicate joint {name}")
            loc[name] = nq if dq == 1 else None
        nq += dq
        nv += dv
    indices = []
    for robot in (1, 0):
        names = [f"robot{robot}_joint{n}" for n in range(1, 8)]
        names += [f"gripper{robot}_right_finger_joint{n}" for n in (1, 2)]
        for name in names:
            if loc.get(name) is None:
                raise ValueError(f"Missing scalar MJCF joint {name}")
            indices.append(loc[name] + 1)  # flattened states start with simulation time
    return (1 + nq + nv, indices)


def panda_state(states, layout):
    width, idx = layout
    states = array(states, width)
    hands = states[..., idx].reshape(*states.shape[:-1], 2, 9)
    opening = hands[..., 7:8] - hands[..., 8:9]
    state = np.concatenate([hands[..., :7], opening], axis=-1)
    return state.reshape(*states.shape[:-1], 16).astype(np.float32)
