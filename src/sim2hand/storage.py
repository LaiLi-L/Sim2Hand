"""One HDF5 writer. The simulation thread submits owned numeric snapshots only."""

from collections import deque
import hashlib
import json
import os
from pathlib import Path
from threading import Condition, Thread
from time import perf_counter
from uuid import uuid4

import h5py
import numpy as np


def digest(path):
    with Path(path).open("rb") as f:
        return stream_digest(f)


def stream_digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(
            json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def owned(x):
    a = np.array(x, copy=True)
    if a.dtype.kind not in "bifu" or not np.isfinite(a).all() or not a.size:
        raise ValueError("Snapshot fields must be non-empty finite numeric values")
    a.flags.writeable = False
    return a


class Writer:
    def __init__(self, path, cfg):
        self.path, self.cfg = path, cfg
        self._columns = {}
        self.cv = Condition()
        self.q = deque()
        self.bytes = self.pending = 0
        self._pressure = False
        self.closing = False
        self.error = None
        self.stats = dict(
            peak_frames=0,
            peak_bytes=0,
            blocked_s=0.0,
            written={},
            waits=0,
            max_wait_s=0.0,
            flush_s=0.0,
            batches=0,
        )
        self.thread = Thread(name="s2h-writer", target=self._run)
        self.thread.start()

    def _check(self):
        if self.error is not None:
            raise RuntimeError(f"Episode writer failed: {self.error}") from self.error

    def submit(self, groups):
        cost = sum(v.nbytes for g in groups.values() for v in g.values())
        if cost > self.cfg.queue_bytes:
            raise BufferError(
                f"Snapshot requires {cost} bytes, larger than queue budget"
            )
        with self.cv:
            self._check()
            start = perf_counter()
            waiting = False
            while (
                self.pending >= self.cfg.queue_frames
                or self.bytes + cost > self.cfg.queue_bytes
            ):
                self._check()
                if not waiting:
                    self.stats["waits"] += 1
                    waiting = True
                    # A large incoming row may not fit even a half-empty queue.
                    self._pressure = True
                    self.cv.notify_all()
                left = self.cfg.timeout_s - (perf_counter() - start)
                if left <= 0:
                    self._waited(start)
                    raise TimeoutError(
                        "Writer backpressure timeout. Check disk speed and queue budget."
                    )
                self.cv.wait(left)
            self._check()
            if self.closing:
                raise RuntimeError("Writer already closed")
            if waiting:
                self._waited(start)
            self.q.append((groups, cost))
            self.pending += 1
            self.bytes += cost
            self.stats["peak_frames"] = max(self.pending, self.stats["peak_frames"])
            self.stats["peak_bytes"] = max(self.bytes, self.stats["peak_bytes"])
            self.cv.notify_all()

    def _waited(self, start):
        elapsed = perf_counter() - start
        self.stats["blocked_s"] += elapsed
        self.stats["max_wait_s"] = max(self.stats["max_wait_s"], elapsed)

    def _flush(self, f, batch):
        buckets = {}
        for groups, _ in batch:
            for key, row in groups.items():
                buckets.setdefault(key, []).append(row)
        for name, rows in buckets.items():
            columns = self._columns.setdefault(name, {})
            if (columns and columns.keys() != rows[0].keys()) or any(
                r.keys() != rows[0].keys() for r in rows
            ):
                raise ValueError(f"Fields changed in {name}")
            for key in rows[0]:
                data = np.stack([r[key] for r in rows])
                tail = data.shape[1:]
                if key not in columns:
                    columns[key] = f.create_dataset(
                        f"{name}/{key}",
                        (0, *tail),
                        maxshape=(None, *tail),
                        dtype=data.dtype,
                        chunks=(min(128, max(1, 65536 // data[0].nbytes)), *tail),
                    )
                ds = columns[key]
                if ds.shape[1:] != tail or not np.can_cast(
                    data.dtype, ds.dtype, casting="safe"
                ):
                    raise ValueError(f"Shape or type changed for {ds.name}")
                start = len(ds)
                ds.resize(start + len(data), axis=0)
                ds[start:] = data
            self.stats["written"][name] = start + len(data)

    def _run(self):
        try:
            # Coalesce small, paced writes. Stop waiting as soon as the producer
            # needs space or exits. A single-frame queue always drains immediately.
            target = min(32, max(1, self.cfg.queue_frames // 2))
            delay = min(0.08, self.cfg.timeout_s / 16)
            # Keep the append handles on this thread. Two 64 KiB chunks per
            # column suffice for sequential writes even during long episodes.
            with h5py.File(self.path, "x", rdcc_nbytes=128 * 1024) as f:
                while True:
                    with self.cv:
                        self.cv.wait_for(lambda: self.q or self.closing)
                        if not self.q:
                            break
                        self.cv.wait_for(
                            lambda: self.closing
                            or self._pressure
                            or len(self.q) >= target
                            or self.bytes * 2 >= self.cfg.queue_bytes,
                            timeout=delay,
                        )
                        self._pressure = False
                        batch = [self.q.popleft() for _ in range(min(64, len(self.q)))]
                    started = perf_counter()
                    self._flush(f, batch)
                    with self.cv:
                        self.stats["flush_s"] += perf_counter() - started
                        self.stats["batches"] += 1
                        self.pending -= len(batch)
                        self.bytes -= sum(item[1] for item in batch)
                        # Drop flushed snapshots before returning their queue credits.
                        del batch
                        self.cv.notify_all()
        except BaseException as exc:
            with self.cv:
                self.error = exc
                self.cv.notify_all()
        finally:
            self._columns.clear()

    def close(self):
        with self.cv:
            self.closing = True
            self.cv.notify_all()
        self.thread.join()
        self._check()
