"""CPU-only regression cases for capture, readback and camera checkpoints."""

import json
import weakref

import h5py
import numpy as np
import pytest

from sim2hand import Config, Stamp, attach
from sim2hand.clock import Clock
from sim2hand.demo import CpuHost
from sim2hand.episode import inspect_episode, metadata
from sim2hand.inspect import RowError
from sim2hand.shard import Shards
from sim2hand.storage import Writer, digest, owned, write_json


class TimedHost(CpuHost):
    def __init__(self, dt, *, variable=False):
        super().__init__()
        self.dt, self.variable, self.t = dt, variable, 0.0

    def describe(self):
        scene = super().describe()
        scene["clock"]["variable"] = self.variable
        return scene

    def stamp(self):
        return Stamp(self.k, self.t, 2 * self.k)

    def step(self, action):
        super().step(action)
        self.t += self.dt


def record(host, path):
    with attach(host, output=path, config=Config(record_hz=20)) as rec:
        for i in range(6):
            rec.before_step(host.q, host.q, control_id=i)
            host.step(host.q)
            rec.after_step(control_id=i)


def test_fixed_rate_mismatch_rejected_at_capture_and_readback(tmp_path):
    failed = tmp_path / "failed"
    with pytest.raises(ValueError, match="Fixed-rate clock mismatch"):
        record(TimedHost(1 / 120), failed)
    assert json.loads((failed / "manifest.json").read_bytes())["status"] == "incomplete"
    assert not (failed / "trajectory.hdf5").exists()

    path = tmp_path / "recorded"
    record(CpuHost(), path)
    meta = metadata(path)
    assert "variable_deadline_ulps" not in meta
    # Keep all cross-stream timestamps and the digest consistent, but advance
    # simulated time at half the rate implied by the advertised tick frequency.
    trajectory = path / "trajectory.hdf5"
    with h5py.File(trajectory, "r+") as f:
        for key in ("commands/begin", "commands/time", "samples/time", "final/time"):
            f[key][:] /= 2
    meta["trajectory_sha256"] = digest(trajectory)
    write_json(path / "manifest.json", meta)
    with pytest.raises(RowError, match="Fixed-rate clock mismatch") as err:
        inspect_episode(path)
    assert err.value.location["field"] == "time" and err.value.location["row"] == 0


def test_float32_physics_step_and_missing_ticks_after_rebase():
    clock = Clock(60, 20)
    dt = float(np.float32(1 / 120))
    clock.reset(100, 32 * dt)
    sample = clock.advance(1300, (32 + 2400) * dt)
    assert sample.ordinal == 400 and sample.missed == 399
    assert clock.count == 1 and clock.missing_ticks == 1199


def test_variable_deadline_new_and_legacy_at_identical_boundary(tmp_path):
    host = TimedHost(1 / 60, variable=True)
    record(host, tmp_path)
    assert host.t == np.nextafter(0.1, 0.0)
    report = inspect_episode(tmp_path)
    assert [s["source"] for s in report["samples"]] == [2, 5]
    meta = metadata(tmp_path)
    assert meta.pop("variable_deadline_ulps") == 2
    manifest = tmp_path / "manifest.json"
    for invalid in (None, True, 2.0, 0, -1, 10**8):
        write_json(manifest, dict(meta, variable_deadline_ulps=invalid))
        with pytest.raises(ValueError, match="variable_deadline_ulps"):
            inspect_episode(tmp_path)

    # A legacy recorder scheduled only the first sample, even with exactly
    # the same six command timestamps. Keep that recording readable.
    trajectory = tmp_path / "trajectory.hdf5"
    with h5py.File(trajectory, "r+") as f:
        for ds in f["samples"].values():
            ds.resize(1, axis=0)
    meta["trajectory_sha256"] = digest(trajectory)
    meta["samples"] = meta["segments"][0]["samples"] = 1
    meta["writer"]["written"]["samples"] = 1
    write_json(manifest, meta)
    assert inspect_episode(tmp_path)["frames"] == 1


def test_variable_deadlines_preserve_early_steps_gaps_and_reset():
    clock = Clock(60, 20, variable=True)
    two_early = np.nextafter(np.nextafter(0.05, 0), 0)
    assert clock.advance(1, np.nextafter(two_early, 0)) is None
    assert clock.advance(2, two_early).ordinal == 1
    assert clock.advance(3, 0.05) is None
    assert clock.advance(8, 0.19).missed == 1
    assert clock.missing_ticks == 4
    with pytest.raises(ValueError, match="paused"):
        clock.advance(9, 0.19)
    clock.reset(100, 9.0)
    assert clock.advance(101, 9.05).ordinal == 1
    assert clock.missing_ticks == clock.missed == 0


def camera_row(i):
    return dict(
        rgb=np.full((8, 8, 3), 50 + i, dtype=np.uint8),
        frame_id=i + 1,
        pose=np.array([0, 0, 0, 1, 0, 0, 0], dtype=float),
        attempts=1,
        elapsed=0.04,
        errors=np.zeros(4),
        physics_delta=0,
        time_delta=0,
        front16=np.zeros(16),
    )


@pytest.mark.parametrize("fault", ["missing", "optional", "broadcast", "truncate"])
def test_camera_checkpoint_cannot_hide_partial_or_lossy_rows(tmp_path, fault):
    paths = {name: tmp_path / (name + ".hdf5") for name in ("left", "right")}
    row = camera_row(1)
    if fault == "missing":
        for key in ("errors", "physics_delta", "time_delta"):
            del row[key]
    elif fault == "optional":
        del row["front16"]
    elif fault == "broadcast":
        row["errors"] = np.zeros(1)
    else:
        row["time_delta"] = 0.25
    with Shards({"shards": paths}, [{"id": name} for name in paths]) as shards:
        shards.append(0, 0, 2, {name: camera_row(0) for name in paths})
        with pytest.raises(ValueError, match="right"):
            shards.append(1, 0, 5, {"left": camera_row(1), "right": row})
    for path in paths.values():
        with h5py.File(path, "r") as f:
            assert not f.attrs.get("complete", False)


def test_camera_checkpoint_preserves_optional_fields_across_chunk_boundary(tmp_path):
    path = tmp_path / "front.hdf5"
    with Shards({"shards": {"front": path}}, [{"id": "front"}]) as shards:
        for i in range(129):
            row = camera_row(i)
            row["front16"][0] = i
            shards.append(i, 0, 3 * i, {"front": row})
    with h5py.File(path, "r") as f:
        assert f.attrs["complete"] and all(len(ds) == 129 for ds in f.values())
        np.testing.assert_array_equal(f["front16"][:, 0], np.arange(129))


def test_writer_releases_last_batch_before_returning_queue_credits(tmp_path):
    writer = Writer(tmp_path / "q.hdf5", Config(queue_bytes=256, queue_frames=1))
    try:
        data = owned(np.arange(32, dtype=np.float64))
        first = weakref.ref(data)
        writer.submit({"state": {"values": data}})
        del data
        with writer.cv:
            assert writer.cv.wait_for(lambda: writer.pending == 0, timeout=5)
            assert writer.bytes == 0 and first() is None
    finally:
        writer.close()
