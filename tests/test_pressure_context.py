"""Controlled faults establish diagnostic behavior, never GPU performance."""

import json
import re

import h5py
import numpy as np
import pytest

from sim2hand import Config, attach
from sim2hand.cli import main
from sim2hand.demo import CpuHost, cpu_demo
from sim2hand.episode import metadata
from sim2hand.inspect import RowError, inspect
from sim2hand.pressure import trend, window, writer_summary
from sim2hand.report import invalid_report
from sim2hand.storage import digest, write_json
from sim2hand.ui import Workbench
from sim2hand.workbench import SCHEMA


def test_growth_needs_multiple_windows_and_writer_risk_is_distinct():
    assert trend([2000] * 4)["status"] == "short"
    assert trend([2000] * 8 + [2800] * 8)["status"] == "no_signal"
    assert trend([2000 + i * 2 for i in range(24)])["status"] == "no_signal"
    assert trend([2000 + i * 12 for i in range(24)])["status"] == "rising"
    rows = [
        dict(
            device_mib=2000 + i * 10,
            products=2 + (i // 16),
            read_ms=6,
            write_ms=70,
            encode_ms=12,
            io_ms=58,
        )
        for i in range(20)
    ]
    report = window(rows, 20)
    assert report["codes"] == ["products", "growth", "disk", "cadence"]
    assert report["period_ms"] == 50 and report["times"]["write_ms"]["p95"] == 70
    assert window(rows, 5)["codes"] == ["products", "growth"]
    for row in rows:
        row.update(device_mib=500, products=1, encode_ms=67, io_ms=3)
    assert window(rows, 20)["codes"] == ["encoding", "cadence"]
    with pytest.raises(ValueError):
        window(rows, float("nan"))


def test_state_writer_and_legacy_backpressure(tmp_path):
    cpu_demo(tmp_path, Config(record_hz=20, queue_frames=1))
    meta = metadata(tmp_path)
    info = writer_summary(meta)
    assert info["status"] in ("no_wait", "waited") and info["peak_frames"] == 1
    assert 0 <= info["max_wait_s"] <= info["blocked_s"]
    meta["writer"].pop("waits")
    assert writer_summary(meta)["status"] == "legacy"


def test_clock_context_survives_downsampling(tmp_path):
    host = CpuHost()
    with attach(host, config=Config(record_hz=60), output=tmp_path) as rec:
        for j in range(1258):
            rec.before_step(host.q, host.q, control_id=j)
            host.step(host.q)
            if j in (717, 1024):
                host.k += 3
            rec.after_step(control_id=j)
    data = inspect(tmp_path)
    assert data["missing_ticks"] == data["missed"] == 6
    assert [x["id"] for x in data["anomalies"]] == [717, 1024]
    ids = [x["id"] for x in data["samples"]]
    assert ids == sorted(set(ids)) and {716, 717, 718, 1023, 1024, 1025} <= set(ids)
    assert len(ids) < 260
    assert (
        main(["validate", str(tmp_path), "--html", str(tmp_path / "clock.html")]) == 1
    )


def test_non_finite_has_exact_row_and_preserves_original(tmp_path):
    cpu_demo(tmp_path, steps=180)
    path = tmp_path / "trajectory.hdf5"
    meta = metadata(tmp_path)
    with h5py.File(path, "r+") as f:
        f["commands/action"][108, 3] = np.nan
    meta["trajectory_sha256"] = digest(path)
    write_json(tmp_path / "manifest.json", meta)
    with pytest.raises(RowError) as exc:
        inspect(tmp_path)
    report = invalid_report(
        tmp_path, exc.value, tmp_path / "fault.html", tmp_path / "fault.json"
    )
    assert report["location"] == dict(
        stream="commands", row=108, field="action", camera=None
    )
    assert [r["row"] for r in report["context"]] == [107, 108, 109]
    assert report["context"][1]["values"]["commands/action"][3] == "nan"
    assert json.loads((tmp_path / "fault.json").read_text(encoding="utf-8")) == report
    assert digest(path) == meta["trajectory_sha256"]
    assert "NaN" not in json.dumps(report, allow_nan=False)


def test_report_thumbnail_preserves_aspect_and_source_bytes():
    import base64
    import io
    from PIL import Image
    from sim2hand.context import thumbnail

    buf = io.BytesIO()
    Image.new("RGB", (1280, 960), "orange").save(buf, format="JPEG")
    raw = bytearray(buf.getvalue())
    small = thumbnail(np.frombuffer(raw, dtype=np.uint8))
    with Image.open(io.BytesIO(base64.b64decode(small))) as frame:
        assert frame.size == (384, 288) and frame.mode == "RGB"
    assert bytes(raw) == buf.getvalue()


def test_studio_failure_opens_a_bounded_report(tmp_path):
    root = tmp_path / "bad"
    cpu_demo(root)
    wb = Workbench(tmp_path)
    # Simulate a damaged post-step pairing, with the new digest, in a separate episode.
    bad = root / "counterexample"
    bad.rename(tmp_path / "bad-state")
    wb.start(dict(schema=SCHEMA, operation="inspect", source="bad-state"))
    wb.thread.join(10)
    state = wb.status()
    assert state["state"] == "failed" and re.fullmatch("[a-f0-9]{32}", state["report"])
    result = json.loads(
        (tmp_path / ".s2h-reports" / (state["report"] + ".json")).read_text(
            encoding="utf-8"
        )
    )
    assert result["location"]["field"] == "q" and result["location"]["row"] == 0
    assert [r["row"] for r in result["context"]] == [0, 1]
    assert "commands/post_q" in result["context"][0]["values"]
