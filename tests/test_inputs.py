import struct
import numpy as np
import pytest

from sim2hand.devices import (
    Keyboard,
    PandaOSC,
    CobotIK,
    record,
    replay,
    observer_to_world,
)
from sim2hand.devices.spacemouse import SpaceMouse
from sim2hand.contracts import swap_osc

POSE = dict(forward=[0, 1, 0], up=[0, 0, 1], tool_axis=[1, 0, 0])


def report(*axes):
    return b"\x01" + struct.pack("<" + "h" * len(axes), *axes)


def test_observer_arms_edges_and_jsonl(tmp_path):
    assert np.array_equal(
        observer_to_world([1, 0, 0], [0, 0, -1], [0, 1, 0]), [0, 1, 0]
    )
    with pytest.raises(ValueError):
        observer_to_world([1, 0, 0], [0, 0, -1], [0, 0, 1])
    pad = Keyboard()
    args = dict(forward=[0, 1, 0], up=[0, 0, 1])
    items = []
    for k, (key, down) in enumerate(
        [
            ("w", True),
            ("tab", True),
            ("tab", True),
            ("w", False),
            ("d", True),
            ("h", True),
        ]
    ):
        pad.key(key, down)
        items.append(pad.sample(now=k, **args))
    assert items[0].translation == (0, 1, 0)
    assert items[1].arm == "right" and items[1].edges == ("select_right",)
    assert not items[2].edges and not any(items[2].translation)
    assert items[-1].translation == (1, 0, 0) and items[-1].closed
    p = tmp_path / "输入 01.jsonl"
    record(p, items)
    assert list(replay(p)) == items
    with p.open("a", encoding="utf-8") as f:
        f.write(p.read_text(encoding="utf-8").splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="Reordered"):
        list(replay(p))


def test_record_controls():
    for profile, keys, expected in (
        ("cobot", ["space", "space", "backspace"], ["start", "save", "discard"]),
        (
            "panda",
            ["space", "space", "space", "space", "enter"],
            ["start", "pause", "resume", "pause", "save"],
        ),
    ):
        kb = Keyboard(profile, frame="world")
        for key in keys:
            kb.key(key)
            kb.key(key)
            kb.key(key, False)
        assert list(kb.sample().edges) == expected


def test_reports_no_stale_no_mode_leak():
    device = SpaceMouse()

    def get(*a, now):
        device.feed(report(*a), now=now)
        return device.sample(**POSE, now=now)

    x = get(80, -350, 0, 350, 350, 350, now=0)
    assert x.translation == (0, 1, 0) and not any(x.rotation)
    assert get(0, 350, 0, 0, 0, 0, now=1).translation == (0, -1, 0)
    assert not any(get(0, 0, 0, 0, 0, 350, now=2).rotation)
    assert not any(get(0, 0, 0, 0, 0, 350, now=3).rotation)
    get(0, 0, 0, 0, 0, 0, now=4)
    assert get(0, 0, 0, 0, 0, 350, now=5).rotation == (1, 0, 0)
    assert not any(device.sample(now=300000006, **POSE).rotation)
    assert get(0, 0, -92, 0, 0, 0, now=300000007).translation[2] > 0
    # Positive report roll becomes negative HID roll, then positive screen left.
    assert get(0, 0, 0, 350, 0, 0, now=300000008).translation == (-1, 0, 0)
    device.feed(bytes([3, 1]), now=300000009)
    device.feed(bytes([3, 1]), now=300000010)
    x = device.sample(now=300000011, **POSE)
    assert x.closed and x.edges == ("button_0",)
    device.disconnect()
    stop = device.sample(now=300000012, **POSE)
    assert (
        stop.closed and not stop.connected and not any(stop.translation + stop.rotation)
    )
    with pytest.raises(ValueError):
        device.feed(b"\x02", now=300000013)


def test_select_and_disconnect_hold():
    pad = Keyboard(frame="world")
    pad.key("w")
    pad.key("h")
    x = pad.sample()
    convert = PandaOSC()
    osc = convert(x)
    assert np.isclose(osc[0], 0.24) and osc[6] == 1
    assert np.isclose(swap_osc(osc)[7], 0.24)
    ik = CobotIK(np.zeros(14), lambda side, q, d, omega: q + np.r_[d, omega])
    a = ik(x)
    assert np.isclose(a[0], 0.004) and not np.any(a[1:])
    stop = pad.sample(connected=False)
    assert np.array_equal(ik(stop), a)
    hold = convert(stop)
    assert hold[6] == 1 and np.count_nonzero(hold) == 1


def test_split_and_expiry():
    d = SpaceMouse(frame="world")
    d.feed(report(0, -350, 0), now=0)
    d.feed(bytes([2]) + struct.pack("<hhh", 0, 0, 350), now=200000000)
    assert np.array_equal(d.raw(310000000), [[0, 0, 0], [0, 0, 1]])
    d.select("right")
    assert not any(d.sample(now=310000000, **POSE).rotation)
    d.feed(report(0, 0, 0, 0, 0, 0), now=310000001)
    d.sample(now=310000001, **POSE)
    d.feed(report(350, 0, 0), now=310000002)
    assert d.sample(now=310000002, **POSE).translation == (-1, 0, 0)
