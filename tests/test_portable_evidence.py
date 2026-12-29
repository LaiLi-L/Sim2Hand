"""Reject damaged paired results even if the enclosing ZIP was checksummed again."""

import json
from pathlib import Path
import runpy

import numpy as np
import pytest


@pytest.fixture
def verifier(monkeypatch):
    tools = Path(__file__).resolve().parents[1] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    return runpy.run_path(str(tools / "verify_portable.py"))


def test_archived_measurement_rejects_a_missing_or_changed_source(verifier, tmp_path):
    path = verifier["MEASURED"].parent / "acceptance.json"
    receipt = json.loads(path.read_bytes())
    sources = receipt["source_sha256_lf"]
    assert verifier["check_source"](path.parent) == len(sources)

    def save():
        (tmp_path / "acceptance.json").write_text(json.dumps(receipt), encoding="utf8")

    sources["src/sim2hand/render.py"] = "0" * 64
    save()
    with pytest.raises(
        ValueError, match="Measured source differs at src/sim2hand/render.py"
    ):
        verifier["check_source"](tmp_path)
    del sources["src/sim2hand/render.py"]
    save()
    with pytest.raises(ValueError, match="Measured source list differs"):
        verifier["check_source"](tmp_path)


def test_workload_check_includes_installed_adapter_and_rejects_drift(
    verifier, tmp_path
):
    sources = verifier["workload_hashes"]()
    receipt = tmp_path / "acceptance.json"

    def save():
        receipt.write_text(json.dumps(dict(source_sha256_lf=sources)), encoding="utf8")

    save()
    assert verifier["check_source"](tmp_path, installed=True) == len(sources)
    del sources["src/sim2hand/adapters/isaac/vision.py"]
    sources["src/sim2hand/storage.py"] = "0" * 64
    sources["outside.py"] = "ignored"
    save()
    with pytest.raises(ValueError, match="outside.py.*vision.py.*storage.py"):
        verifier["check_source"](tmp_path, installed=True)


def test_reader_update_requires_both_exact_files(verifier, tmp_path):
    from hashlib import sha256

    import sim2hand

    name = "src/sim2hand/render.py"
    reader = Path(sim2hand.__file__).resolve().with_name("render.py")
    data = reader.read_text(encoding="utf-8")
    first = data.splitlines()[0]
    released = verifier["workload_hashes"]()
    update = dict(released_sha256_lf=released[name], added_lines=[first])
    recorded = released.copy()
    recorded[name] = sha256(data.split("\n", 1)[1].encode()).hexdigest()

    def check():
        receipt = dict(source_sha256_lf=recorded, reader_update=update)
        (tmp_path / "acceptance.json").write_text(json.dumps(receipt), encoding="utf8")
        verifier["check_source"](tmp_path, installed=True)

    check()
    update["released_sha256_lf"] = "0" * 64
    with pytest.raises(ValueError, match="Released render.py"):
        check()
    update["released_sha256_lf"] = released[name]
    update["added_lines"] = ["unrelated"]
    with pytest.raises(ValueError, match="reader update"):
        check()
    update["added_lines"] = [first]
    recorded[name] = "0" * 64
    with pytest.raises(ValueError, match="Measured render.py"):
        check()


def test_host_example_allows_only_line_ending_changes(verifier, tmp_path):
    from hashlib import sha256

    path = tmp_path / "example.py"
    lf, crlf = b"one\ntwo\n", b"one\r\ntwo\r\n"
    for original, checkout in ((lf, crlf), (crlf, lf)):
        ref = sha256(original).hexdigest()
        path.write_bytes(checkout)
        assert verifier["matches_script"](path, ref)
        path.write_bytes(checkout + b" ")
        assert not verifier["matches_script"](path, ref)


def test_aggregate_preserves_matching(verifier):
    def measure(x):
        return dict(
            capture_peak_mib=x,
            full_peak_mib=x,
            capture_s=x,
            total_s=x,
            p95_interval_ms=x,
        )

    values = verifier["aggregate"](
        [
            dict(live=measure(a), deferred=measure(b))
            for a, b in [(100, 50), (200, 220), (400, 200)]
        ]
    )
    assert values["full_peak_mib"] == dict(
        live=200, deferred=200, paired_change_pct=-50, paired_range_pct=[-50, 10]
    )


def test_failed_build_never_publishes_partial_data(verifier, tmp_path):
    dest = tmp_path / "results"
    folders = [tmp_path / str(width) for width in verifier["WIDTHS"]]
    for folder in folders:
        folder.mkdir()
    with pytest.raises(FileNotFoundError):
        verifier["assemble"](folders, dest)
    assert not dest.exists() and not list(tmp_path.glob(".s2h-study-*"))
    dest.mkdir()
    with pytest.raises(ValueError, match="fresh"):
        verifier["assemble"](folders, dest)


def test_pixel_identity_and_numeric_integrity(verifier):
    rows = [
        dict(
            camera=name,
            sample_id=i,
            control_id=12 * i + 11,
            mean_abs_rgb_255=2,
            rmse_rgb_255=3,
            max_abs_rgb_255=30,
        )
        for name in verifier["VIEWS"]
        for i in range(verifier["FRAMES"])
    ]
    comparison = dict(
        full_trace_equal=True,
        sample_columns_equal=True,
        image_ids_equal=True,
        mae_rgb_255={name: dict(mean=2, p95=2, worst=2) for name in verifier["VIEWS"]},
    )
    check = verifier["check_pixels"]
    assert check(rows, comparison) == comparison["mae_rgb_255"]
    wrong_size = rows[0] | dict(mean_abs_rgb_255=2 + 1 / (1280 * 960 * 3))
    with pytest.raises(ValueError, match="incompatible with width"):
        check([wrong_size, *rows[1:]], comparison, width=320)
    for change in (
        dict(camera="right"),
        dict(sample_id=1),
        dict(control_id=10),
        dict(rmse_rgb_255="nan"),
        dict(mean_abs_rgb_255=-1),
        dict(max_abs_rgb_255=256),
        dict(max_abs_rgb_255=30.5),
    ):
        with pytest.raises(ValueError, match="Misaligned"):
            check([rows[0] | change, *rows[1:]], comparison)
    with pytest.raises(ValueError, match="Missing"):
        check(rows[:-1], comparison)
    with pytest.raises(ValueError, match="Unmatched"):
        check(rows, comparison | dict(full_trace_equal=False))
    comparison["mae_rgb_255"]["high"]["p95"] += 1
    with pytest.raises(ValueError, match="Pixel summary"):
        check(rows, comparison)


def test_three_way_results_keep_paired_deltas_and_order(verifier):
    modes = verifier["THREE"]
    order = verifier["ROTATIONS"]
    assert len(order) == len(modes) == 3
    assert all(set(column) == set(modes) for column in zip(*order))
    paths = list(verifier["files"](modes))
    assert len(paths) == len(set(paths)) == 1 + 3 * 13
    assert "pair-03/reuse-pixels.csv" in paths
    assert "pair-01/deferred-comparison.json" in paths
    keys = (
        "capture_peak_mib",
        "full_peak_mib",
        "capture_s",
        "total_s",
        "p95_interval_ms",
        "post_capture_s",
        "bytes",
        "rgb_bytes",
        "cache_bytes",
        "released_cache_bytes",
        "offline_workers",
    )
    pairs = [
        {m: dict.fromkeys(keys, v) for m, v in zip(modes, (10, a, b))}
        for a, b in [(100, 50), (200, 220), (400, 200)]
    ]
    result = verifier["aggregate"](pairs, modes)
    assert result["total_s"]["reuse_vs_deferred"] == dict(
        median_pct=-50, range_pct=[-50, 10]
    )
    assert "reuse_vs_live" not in result["post_capture_s"]
    assert result["offline_workers"] == dict(live=10, deferred=200, reuse=200)


def test_verified_workers_and_retained_bytes(verifier):
    check = verifier["check_pipeline"]
    worker = dict(
        cameras=list(verifier["VIEWS"]),
        products=1,
        tick=[2, 2, 2],
        frames=300,
        render_s=2,
        duration_s=5,
        device_peak_mib=3000,
    )
    record = dict(
        offline=[worker],
        gpu=dict(total_mib=8192),
        capture_s=5,
        total_s=12,
        bytes=500,
        rgb_bytes=300,
        cache_bytes=20,
        released_cache_bytes=190,
    )
    assert check(record, "reuse")["post_capture_s"] == 7
    for changes in (
        dict(offline=[]),
        dict(offline=[worker, worker]),
        dict(total_s=10),
        dict(cache_bytes=400),
        dict(released_cache_bytes=0),
        dict(rgb_bytes=501),
        dict(cache_bytes=-10),
        dict(bytes=1.1),
    ):
        with pytest.raises(ValueError):
            check(record | changes, "reuse")
    for changes in (
        dict(products=2),
        dict(tick=[2, 2, 3]),
        dict(tick=[2]),
        dict(cameras=["right", "high", "left"]),
        dict(frames=299),
        dict(device_peak_mib=8193),
        dict(render_s=float("nan")),
    ):
        with pytest.raises(ValueError):
            check(record | dict(offline=[worker | changes]), "reuse")
    live = record | dict(offline=[], released_cache_bytes=0)
    assert check(live, "live")["offline_workers"] == 0
    with pytest.raises(ValueError):
        check(live, "deferred")
    serial = live | dict(
        offline=[worker | dict(cameras=[name], tick=[2]) for name in verifier["VIEWS"]],
        total_s=22,
    )
    assert check(serial, "deferred")["offline_workers"] == 3
    with pytest.raises(ValueError):
        check(serial, "reuse")


def test_timing_uses_actual_intervals_and_verified_counts(verifier):
    timing = verifier["timing"]
    writer = dict(
        written=dict(initial=1, commands=1200, samples=100, final=1),
        peak_frames=10,
        peak_bytes=1024,
        max_wait_s=0.02,
        blocked_s=0.04,
        waits=2,
        flush_s=2,
        batches=100,
    )
    worker = dict(
        cameras=["high", "left", "right"], pass_s=[4, 5, 6], render_s=15, duration_s=30
    )
    record = dict(
        writer=writer,
        offline=[worker],
        capture_s=20,
        total_s=60,
        decoded=300,
        before_launch=dict(cpu_percent=25, available_ram_mib=11280),
    )
    dt = np.asarray([15, 16, 17, 18, 19])
    data = timing(record, dt)
    assert data["p50_interval_ms"] == 17 and data["deadline_miss_fraction"] == 0.4
    assert data["capture_rtf"] == 1 and data["capture_physics_hz"] == 120
    assert data["end_to_end_rgb_hz"] == 5 and data["offline_view_s"]["right"] == 6
    for changes in (
        dict(peak_frames=129),
        dict(peak_bytes=2**23 + 1),
        dict(blocked_s=0.01),
        dict(written=writer["written"] | dict(commands=1199)),
    ):
        with pytest.raises(ValueError, match="Writer"):
            timing(record | dict(writer=writer | changes), dt)
    for values in ([4, 5, 7], [4, 11], [4, 0, 11]):
        with pytest.raises(ValueError, match="pass times"):
            timing(record | dict(offline=[worker | dict(pass_s=values)]), dt)


def test_bilingual_chart_refuses_stale_medians(verifier):
    fields = dict(full_peak_mib=3145, capture_peak_mib=827, total_s=231.2)
    modes = verifier["THREE"]
    item = {m: fields for m in modes}
    medians = {k: dict.fromkeys(modes, val) for k, val in fields.items()}
    data = dict(pairs=[item] * 3, medians=medians)
    summary = dict(
        schema="s2h.portable-results.v2",
        sizes={"1280": data, "320": data},
        environment=dict(
            version="5.1.0-rc", gpu=dict(name="NVIDIA Device <A>", total_mib=24576)
        ),
    )
    draw = verifier["comparison"]
    for zh in (True, False):
        svg = draw(summary, zh)
        assert "Device &lt;A&gt; 24 GiB" in svg and "4060" not in svg
        assert svg.count("<circle ") == 54
        assert "3,145" in svg and "231.2" in svg
    medians["full_peak_mib"]["reuse"] += 1
    with pytest.raises(ValueError, match="median"):
        draw(summary)


def test_breakdown_averages_whole_runs_and_refuses_invalid_displays(verifier):
    mean_cost, draw = verifier["cost_per_run"], verifier["timing_figure"]
    trials = [
        dict(reuse=dict(capture_s=c, total_s=t, offline_view_s={"wrist": p}))
        for c, t, p in [(1, 4, 1), (13, 21, 5), (4, 11, 3)]
    ]
    cost = mean_cost(trials, "reuse")
    assert cost == dict(capture=6, total=12, passes=3, other=3)
    modes = verifier["THREE"]
    row = dict(
        mean_seconds_per_run=dict.fromkeys(modes, cost),
        medians=dict(
            p50_interval_ms=dict.fromkeys(modes, 2),
            p95_interval_ms=dict.fromkeys(modes, 17),
            p99_interval_ms=dict.fromkeys(modes, 150),
            deadline_miss_fraction=dict.fromkeys(modes, 0.039),
        ),
    )
    data = dict(schema="s2h.portable-results.v2", sizes={"320": row})
    for zh in (False, True):
        svg = draw(data, zh)
        assert svg.count("3.9%") == 3
        assert "17.67 ms" in svg and svg.count(">12.0<") == 3
    row["medians"]["p50_interval_ms"]["reuse"] = 90
    with pytest.raises(ValueError, match="control interval"):
        draw(data)
    cost["total"] = 9
    with pytest.raises(ValueError, match="add up"):
        draw(data)
    trials[1]["reuse"]["total_s"] = 4
    with pytest.raises(ValueError, match="breakdown"):
        mean_cost(trials, "reuse")
