"""Exercise the CPU evidence verifier independently of any published results."""

import json
from pathlib import Path
import runpy

import numpy as np
import pytest


@pytest.fixture(scope="module")
def study():
    return runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "tools/compact_study.py")
    )


def trial(mode, seed, seconds, peak):
    live = mode == "live"
    return dict(
        mode=mode,
        seed=seed,
        sim2hand="fixture",
        isaac="fixture",
        gpu="fixture",
        driver="fixture",
        graphics="fixture",
        total_mib=10000,
        controls=3600,
        images=900,
        steps=7200,
        previews=900,
        training_products=3 if live else 0,
        offline_products=0 if live else 1,
        sim_s=60,
        readings=15,
        p95_ms=1.0,
        max_gap_ms=75.0,
        peak_mib=peak,
        capture_s=5,
        output_s=seconds - 5,
        total_s=seconds,
        trace_sha256=str(seed),
    )


def test_pair_order_and_paired_changes(study):
    rows = [
        trial("live", 1, 100, 3000),
        trial("reuse", 1, 90, 2700),
        trial("reuse", 2, 150, 2500),
        trial("live", 2, 200, 2800),
    ]
    values = study["analyze"](rows)
    assert values["total_s"]["live"] == 150 and values["total_s"]["reuse"] == 120
    assert values["total_s"]["paired_change_pct"] == pytest.approx(-17.5)
    with pytest.raises(ValueError, match="order"):
        study["analyze"](rows[:2] + rows[:1:-1])
    for key, value in (
        ("images", 899),
        ("trace_sha256", "other"),
        ("training_products", 4),
        ("gpu", "another"),
        ("seed", 1),
        ("total_s", float("inf")),
        ("p95_ms", float("nan")),
    ):
        with pytest.raises(ValueError):
            study["analyze"](rows[:-1] + [{**rows[-1], key: value}])


def test_timing_counts_intervals_and_peak(study):
    verify = study["verify_timings"]
    summary = trial("live", 1, 6, 3000)
    summary["readings"] = 80
    data = dict(
        control_ns=np.arange(3600, dtype=np.int64) * 1_000_000,
        device_ns=np.arange(80, dtype=np.int64) * 75_000_000,
        device_mib=np.linspace(2000, 3000, 80),
    )
    verify(summary, data)
    for duration in (3, 9):
        with pytest.raises(ValueError, match="span the timed run"):
            verify({**summary, "total_s": duration}, data)
    for key in ("readings", "peak_mib", "p95_ms", "max_gap_ms"):
        with pytest.raises(ValueError):
            verify({**summary, key: summary[key] + 1}, data)
    for key, series in data.items():
        with pytest.raises(ValueError):
            verify(summary, {**data, key: series[:-1]})
    data["control_ns"][1] = 0
    with pytest.raises(ValueError):
        verify(summary, data)


def test_report_retains_reversed_pairs_and_both_directions(study, capsys):
    rows = [
        trial("live", 1, 100, 3000),
        trial("reuse", 1, 90, 2700),
        trial("reuse", 2, 250, 2800),
        trial("live", 2, 200, 2800),
    ]
    study["describe"](rows, study["analyze"](rows))
    report = capsys.readouterr().out
    assert "15 Hz preview | 2 pairs | 900 images per run" in report
    assert "+7.50%    -10.00% to +25.00%" in report
    assert "-5.00%    -10.00% to +0.00%" in report


def test_headless_pair_requires_one_session_and_zero_preview(study):
    rows = [trial("live", 1, 60, 3000), trial("reuse", 1, 55, 2700)]
    for row in rows:
        row.update(
            headless=True,
            in_session=row["mode"] == "reuse",
            controls=1200,
            images=300,
            steps=2400,
            previews=0,
            sim_s=20,
        )
    values = study["analyze"](rows)
    assert values["peak_mib"]["paired_change_pct"] == pytest.approx(-10)
    for changed in ({"headless": False}, {"in_session": False}, {"previews": 1}):
        with pytest.raises(ValueError, match="Invalid trial"):
            study["analyze"]([rows[0], {**rows[1], **changed}])


def test_homepage_charts_match_measured_pairs(study):
    root = Path(__file__).resolve().parents[1]
    figures = runpy.run_path(str(root / "tools/performance_figure.py"))
    docs = root / "docs"
    html = (docs / "index.html").read_text(encoding="utf-8")
    marker = '<script id="benchData" type="application/json">'
    payload = json.loads(html.split(marker)[1].split("</script>")[0])
    assert payload == figures["web_data"]()
    for protocol, folder in (("preview", "compact"), ("headless", "headless")):
        raw = json.loads((docs / "results" / folder / "trials.json").read_bytes())
        metrics = study["analyze"](raw["trials"])
        shown = payload[protocol]["320"]
        assert shown["pairs"] * 2 == len(raw["trials"])
        for digits, (metric, field) in enumerate(
            [("memory", "peak_mib"), ("time", "total_s"), ("control", "p95_ms")]
        ):
            record = metrics[field]
            assert shown[metric] == [
                round(record["live"], digits),
                round(record["reuse"], digits),
                round(record["paired_change_pct"], 2),
            ]
        for zh in (False, True):
            suffix = "-headless" if protocol == "headless" else ""
            language = ".zh-CN" if zh else ""
            svg = docs / "media" / f"performance{suffix}{language}.svg"
            expected = figures["chart"](zh, headless=protocol == "headless")
            assert svg.read_text(encoding="utf-8") == expected
