"""An optional evidence download must preserve a researcher's local files."""

from hashlib import sha256
import json
from pathlib import Path
import runpy
from zipfile import ZipFile

import pytest


def test_release_rejects_local_files_and_credentials(tmp_path):
    scan = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "tools/release.py")
    )["scan"]
    for name in ("source/.env", ".git/config", "dist/.work/log", ".venv/bin/python"):
        with pytest.raises(ValueError):
            scan(name, b"")
    for content in (
        b"github_pat_" + b"x" * 80,
        b"https://" + b"user:key@example.org/",
        b"E:" + rb"\workspace\project",
        b"/mnt/" + b"e/workspace/project",
    ):
        with pytest.raises(ValueError):
            scan("notes.md", content)
    archive = tmp_path / "sample.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("nested/.env", "test")
    with pytest.raises(ValueError):
        scan(archive.name, archive.read_bytes())


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    tools = Path(__file__).resolve().parents[1] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    helpers = runpy.run_path(str(tools / "restore_results.py"))
    sources = helpers["sources"]
    version = helpers["package_version"]()
    root = (tmp_path / "clean checkout").resolve()
    root.mkdir()
    files = sorted(set(sources(root)) - set(sources(root, evidence=False)))
    assert files and all(path.is_relative_to(root / "docs/results") for path in files)
    for p in files:
        p.parent.mkdir(parents=True, exist_ok=True)
        with (p.parent / "SHA256SUMS").open("a", encoding="utf8") as stream:
            stream.write(sha256(p.name.encode()).hexdigest() + "  " + p.name + "\n")
    bundle = tmp_path / "bundle.zip"

    def restore(corrupt=None):
        prefix = f"Sim2Hand-{version}/"
        with ZipFile(bundle, "w") as z:
            z.writestr(
                prefix + "README.md", "bundled code and docs stay in the archive"
            )
            for p in files:
                z.writestr(
                    prefix + p.relative_to(root).as_posix(),
                    b"wrong evidence" if p == corrupt else p.name.encode(),
                )
        helpers["restore"](bundle, root)

    return root, files, restore


def test_restore_uses_only_authenticated_frame_data_from_previous_player(monkeypatch):
    tools = Path(__file__).resolve().parents[1] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    helpers = runpy.run_path(str(tools / "restore_results.py"))
    previous = b'<script>oldTemplate()</script><script id="data" type="application/json">{"frames":[1]}</script>'
    key = "docs/results/showcase.html"
    monkeypatch.setitem(helpers["PREVIOUS_PLAYERS"], key, sha256(previous).hexdigest())
    build = helpers["current_player"]
    current = build(previous, key)
    assert b"oldTemplate()" not in current and b'{"frames":[1]}' in current
    assert helpers["player_page"](current) == current
    for bad in (
        previous + previous,
        previous.replace(b"[1]", b"<script>"),
        previous.removesuffix(b"</script>"),
    ):
        with pytest.raises(ValueError, match="embedded episode"):
            helpers["player_page"](bad)
    for bad, name in [(previous + b"!", key), (previous, "other")]:
        with pytest.raises(ValueError, match="Checksum mismatch"):
            build(bad, name)


def test_standalone_study_uses_the_same_wheel_and_verifier(tmp_path, monkeypatch):
    tools = Path(__file__).resolve().parents[1] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    import release
    from check_distribution import study_root

    root = (tmp_path / "source").resolve()
    wheel = tmp_path / "sample.whl"
    payload = {
        p.relative_to(release.ROOT).as_posix(): root / p.relative_to(release.ROOT)
        for p in release.sources(release.ROOT)
    }
    payload["wheels/" + wheel.name] = wheel
    compact = release.study_files(payload, wheel)
    assert "docs/results/reuse/measurements.zip" in compact
    assert not any(k.endswith((".mp4", ".gif", ".html")) for k in compact)
    assert compact["README.md"] == root / "docs/study.md"
    for name, path in compact.items():
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(name, encoding="utf-8")
    archive = tmp_path / f"Sim2Hand-{release.package_version()}-study.zip"
    release._write_archive(archive, compact)
    study = study_root(root, wheel, tmp_path / "ok")
    assert (
        study / "tools/verify_portable.py"
    ).read_bytes() == b"tools/verify_portable.py"
    wheel.write_bytes(b"unexpected build")
    with pytest.raises(ValueError, match="differs at wheels/"):
        study_root(root, wheel, tmp_path / "stale")
    with ZipFile(archive, "a") as z:
        z.writestr("unrelated.txt", b"x")
    with pytest.raises(ValueError, match="Unexpected study"):
        study_root(root, wheel, tmp_path / "unexpected")


def test_restore_only_missing_evidence(checkout):
    root, files, restore = checkout
    (root / "README.md").write_text("edited by user")
    restore()
    restore()
    assert (root / "README.md").read_text() == "edited by user"
    assert all(path.read_bytes() == path.name.encode() for path in files)


def test_verify_whole_set_before_writing(checkout):
    _, files, restore = checkout
    with pytest.raises(ValueError, match="Checksum mismatch"):
        restore(corrupt=files[-1])
    assert not any(path.exists() for path in files)


def test_never_replace_local_measurements(checkout):
    _, files, restore = checkout
    files[-1].write_bytes(b"independent run")
    with pytest.raises(ValueError, match="Local copy differs"):
        restore()
    assert files[-1].read_bytes() == b"independent run"
    assert not any(path.exists() for path in files[:-1])


def test_interruption_is_distinct_from_completed_retry(tmp_path, monkeypatch):
    tools = Path(__file__).resolve().parents[1] / "tools"
    monkeypatch.syspath_prepend(str(tools))
    from package_results import pack_interrupted
    from verify_results import verify_attempt_counts, verify_interrupted
    from sim2hand.results import aggregate

    folder = tmp_path / "F-incomplete-test"
    logs = folder / "rgb/logs/render-test"
    logs.mkdir(parents=True)
    journal = dict(group="F", seed=1, status="incomplete", start_ns=1000)
    (folder / "attempt.json").write_text(json.dumps(journal))
    (folder / "telemetry.csv").write_text(
        "monotonic_ns,unix_s,gpu_uuid,device_mib\n1001,40,local-device,512\n1004,43,local-device,518\n"
    )
    event = dict(stage="render", total=3, sample=1, monotonic_ns=1003, pid=61234)
    (logs / "events.jsonl").write_text(json.dumps(event) + '\n{"stage":')
    first = dict(journal, pair=1, qualified=False)
    prefix = "pair-01/F/"
    path = tmp_path / "history.zip"
    with ZipFile(path, "w") as z:
        pack_interrupted(tmp_path, first, z, prefix)
    with ZipFile(path) as z:
        verify_interrupted(z, first, prefix)
        assert all(p.startswith(prefix + "interrupted-1000/") for p in z.namelist())
        assert b"local-device" not in z.read(prefix + "interrupted-1000/telemetry.csv")
        assert json.loads(z.read(prefix + "interrupted-1000/progress.json")) == [
            {k: v for k, v in event.items() if k != "pid"}
        ]

    attempts = [first] + [
        dict(pair=1, qualified=True, group=g, status="complete", wall_s=10)
        for g in ("A", "B", "C", "D", "E", "F", "C-E")
    ]
    summary = dict(
        protocol={"repeat": 1}, attempts=attempts, aggregates=aggregate(attempts)
    )
    verify_attempt_counts(summary)
    interrupted = summary["aggregates"]["F"]
    assert interrupted["seconds_per_eligible"] is None
    assert interrupted["attempts"] == 2 and interrupted["eligible"] == 1
    interrupted["seconds_per_eligible"] = 10
    with pytest.raises(ValueError, match="total cost"):
        verify_attempt_counts(summary)


def test_resume_restarts_whole_chain_and_preserves_prior_telemetry(
    tmp_path, monkeypatch
):
    from sim2hand.bench import archive_partial_chain
    from sim2hand.results import partial_attempts, aggregate

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from package_results import pack_interrupted
    from verify_results import verify_interrupted

    trial = tmp_path.resolve() / "pair-02"
    (trial / "D").mkdir(parents=True)
    c = trial / "C"
    e = trial / "E"
    (c / "state/logs/capture").mkdir(parents=True)
    for name in ("trace.npy", "controls.csv"):
        (c / "state/logs/capture" / name).write_bytes(b"test fixture")
    e.mkdir()
    telemetry = "monotonic_ns,unix_s,gpu_uuid,device_mib\n1010,40,local-device,512\n1020,43,local-device,518\n"
    for path in (trial / "C-E-telemetry.csv", c / "telemetry.csv", e / "telemetry.csv"):
        path.write_text(telemetry)
    capture = dict(
        group="C",
        status="complete",
        seed=1,
        start_ns=900,
        wall_s=1e-7,
        readings=2,
        device_peak_mib=518,
        workers=[dict(jobdir="state/logs/capture")],
    )
    (c / "attempt.json").write_text(json.dumps(capture))
    (e / "attempt.json").write_text(
        json.dumps(dict(group="E", status="incomplete", seed=1, start_ns=1001))
    )
    previous = archive_partial_chain(trial)
    assert (trial / "D").is_dir() and not c.exists() and not e.exists()
    assert archive_partial_chain(trial) is None
    assert (previous / "C-E-telemetry.csv").read_text() == telemetry
    rows = list(partial_attempts(trial, 2, 1))
    assert [(row["group"], row["status"]) for row in rows] == [
        ("C", "unpaired"),
        ("E", "incomplete"),
        ("C-E", "incomplete"),
    ]
    assert not any(row["qualified"] for row in rows)
    with pytest.raises(ValueError, match="different seed"):
        list(partial_attempts(trial, 2, 2))
    retry = dict(pair=2, qualified=True, group="C-E", status="complete", wall_s=30)
    assert aggregate(rows + [retry])["C-E"]["seconds_per_eligible"] is None
    archive = tmp_path / "measurement.zip"
    with ZipFile(archive, "w") as z:
        for row in rows:
            pack_interrupted(trial, row, z, "pair-02/" + row["group"] + "/")
    with ZipFile(archive) as z:
        for row in rows:
            verify_interrupted(z, row, "pair-02/" + row["group"] + "/")
    # A completed chain stays in place when the suite resumes later.
    (trial / "C-E.json").write_text("{}")
    (trial / "C-E-telemetry.csv").write_text(telemetry)
    assert archive_partial_chain(trial) is None
    assert (trial / "C-E-telemetry.csv").read_text() == telemetry
