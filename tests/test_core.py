import json
import time
from collections import Counter
from fractions import Fraction
from threading import enumerate as threads

import h5py
import numpy as np
import pytest

from sim2hand import Config, Stamp, attach
from sim2hand.clock import Clock
from sim2hand.contracts import front16, qpos14, swap_osc
from sim2hand.demo import CpuHost, cpu_demo
from sim2hand.inspect import inspect
from sim2hand.storage import Writer, digest, write_json


def test_failed_json_update_preserves_old_file_and_removes_scratch(
    tmp_path, monkeypatch
):
    receipt = tmp_path / "record.json"
    write_json(receipt, {"controls": 12})
    before = receipt.read_bytes()

    def fail(*args):
        raise OSError("out of disk space")

    monkeypatch.setattr("sim2hand.storage.os.replace", fail)
    with pytest.raises(OSError, match="disk space"):
        write_json(receipt, {"controls": 36})
    assert receipt.read_bytes() == before and list(tmp_path.iterdir()) == [receipt]


@pytest.mark.parametrize(
    "rate,total", [(5, 3000), (20, 12000), (24, 14400), (Fraction(24000, 1001), 14385)]
)
def test_exact_600_seconds(rate, total):
    clock = Clock(60, rate)
    ids = [k for k in range(1, 36001) if clock.advance(k)]
    assert len(ids) == total and clock.missed == 0
    assert all(0 <= k * rate - i * 60 < rate for i, k in enumerate(ids, 1))
    if rate == 24:
        assert ids[:6] == [3, 5, 8, 10, 13, 15]
        assert Counter(np.diff([0, *ids])) == {2: 7200, 3: 7200}
    if rate == 5:
        assert ids[:3] == [12, 24, 36]


def test_gap_pause_reset():
    c = Clock(60, 20)
    assert c.advance(1) is None
    assert c.advance(12).missed == 3 and c.missing_ticks == 10
    with pytest.raises(ValueError):
        c.advance(12)
    c.reset(100, 9.0)
    assert c.advance(103, 9.05).target == 9.05
    c = Clock(60, 20, variable=True)
    assert c.advance(1, 0.04) is None
    assert c.advance(2, 0.151).missed == 2
    assert c.advance(3, 0.2).ordinal == 4
    with pytest.raises(ValueError):
        c.advance(4, 0.2)
    with pytest.raises(ValueError):
        Clock(60, 61)


def loop(host, rec=None, n=30, stall=False):
    for k in range(n):
        a = np.array([0.3, -0.2, 0.022, 0.4, 0.12, 0.03]) + k / 10000
        if rec:
            rec.before_step(host.q, a, control_id=k)
        host.step(a)
        if stall and k % 10 == 0:
            time.sleep(0.003)
        if rec:
            rec.after_step(control_id=k)
        a[:] = 99


def test_caught_reset_failure_cannot_publish_corrupt_segment(tmp_path, monkeypatch):
    host = CpuHost()

    def lost_view():
        raise ValueError("lost the body at reset")

    with (
        pytest.raises(ValueError, match="lost the body"),
        attach(host, output=tmp_path) as rec,
    ):
        loop(host, rec)
        monkeypatch.setattr(host, "snapshot", lost_view)
        with pytest.raises(ValueError, match="lost the body"):
            rec.new_segment()
        with pytest.raises(RuntimeError, match="active recording"):
            rec.new_segment()
    assert not (tmp_path / "trajectory.hdf5").exists()
    record = json.loads((tmp_path / "manifest.json").read_bytes())
    assert record["status"] == "incomplete"
    assert record["writer"]["written"]["final"] == 1


def test_host_ownership_and_segments(tmp_path):
    bare = CpuHost()
    loop(bare)
    host = CpuHost()
    out = tmp_path / "空间 path"
    with attach(host, output=out, config=Config(record_hz=20, queue_frames=3)) as rec:
        loop(host, rec, stall=True)
        np.testing.assert_array_equal(host.q, bare.q)
        assert host.stamp() == bare.stamp() == Stamp(30, 0.5, 60)
        host.__init__()
        rec.new_segment()
        loop(host, rec)
    assert host.stamp() == bare.stamp()
    report = inspect(out)
    assert report["controls"] == 60 and report["frames"] == 20
    assert report["writer"]["peak_frames"] <= 3 and report["missed"] == 0
    assert report["samples"][0]["action"][0] < 1
    assert report["samples"][10]["segment"] == 1
    before = digest(out / "manifest.json")
    with pytest.raises(FileExistsError), attach(host, output=out):
        pass
    assert before == digest(out / "manifest.json")


def test_partial_and_slow_writer(tmp_path, monkeypatch):
    flush = Writer._flush

    def delayed(*args):
        time.sleep(0.05)
        flush(*args)

    monkeypatch.setattr(Writer, "_flush", delayed)
    host = CpuHost()
    with (
        pytest.raises(TimeoutError),
        attach(
            host, output=tmp_path, config=Config(queue_frames=1, timeout_s=0.005)
        ) as rec,
    ):
        loop(host, rec)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["status"] == "incomplete" and manifest["pending_control"] == 0
    assert manifest["writer"]["blocked_s"] >= 0.005
    assert not (tmp_path / "trajectory.hdf5").exists()
    with pytest.raises(ValueError, match="Incomplete"):
        inspect(tmp_path)


def test_writer_failure(tmp_path, monkeypatch):
    def broken(*args):
        raise OSError("injected disk full")

    monkeypatch.setattr(Writer, "_flush", broken)
    host = CpuHost()
    with (
        pytest.raises(RuntimeError, match="disk full"),
        attach(host, output=tmp_path) as rec,
    ):
        loop(host, rec)
    assert "disk full" in (tmp_path / "manifest.json").read_text()


def test_bounded_and_lifecycle(tmp_path):
    with (
        pytest.raises(BufferError),
        attach(CpuHost(), output=tmp_path / "small", config=Config(queue_bytes=1)),
    ):
        pass
    for k in range(12):
        host = CpuHost()
        with attach(host, output=tmp_path / str(k)) as rec:
            loop(host, rec, 12)
    assert not any(t.name == "s2h-writer" for t in threads())


def test_corrupt(tmp_path):
    cpu_demo(tmp_path)
    with pytest.raises(ValueError, match="phase mismatch"):
        inspect(tmp_path / "counterexample")
    with h5py.File(tmp_path / "trajectory.hdf5", "r+") as f:
        f["commands/action"][5, 0] = np.nan
    with pytest.raises(ValueError, match="digest"):
        inspect(tmp_path)
    m = json.loads((tmp_path / "manifest.json").read_text())
    m["trajectory_sha256"] = digest(tmp_path / "trajectory.hdf5")
    write_json(tmp_path / "manifest.json", m)
    with pytest.raises(ValueError, match="Non-finite"):
        inspect(tmp_path)


def test_consumer():
    plan = Config().resolve([dict(id="top", consumers=["policy"]), dict(id="wrist")])
    assert plan["conflicts"] == ["top"]
    assert plan["cameras"]["top"]["effective"] == "live"
    assert plan["cameras"]["wrist"]["effective"] == "deferred"


def test_bilateral():
    q = np.arange(14, dtype=float) / 20
    q[6], q[-1] = 0.02, 0.03
    front = front16(q)
    assert tuple(front[6:8]) == (0.02, -0.02)
    np.testing.assert_array_equal(qpos14(front), q)
    front[7] = -0.01
    assert qpos14(front)[6] == 0.015
    np.testing.assert_array_equal(swap_osc(swap_osc(q)), q.astype(np.float32))
    assert swap_osc(q)[0] == np.float32(q[7])
