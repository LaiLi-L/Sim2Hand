"""Simulator-free pose analysis, path measurement and Studio handoff."""

import builtins
import csv
import json
import shlex

import numpy as np
import pytest

from sim2hand import Config, attach, motion, workbench as wb
from sim2hand.cli import main
from sim2hand.demo import CpuHost
from sim2hand.storage import digest


class FrameHost(CpuHost):
    """Fixture for the common pose columns. Time and object position reset."""

    def describe(self):
        return dict(
            super().describe(),
            backend="isaac",
            profile="isaac_rigid_v1",
            objects=["part"],
            mounts=["tool's tip"],
        )

    def snapshot(self):
        tool = self.cube.copy()
        tool[:3] += (0.5, 0.25, 0.125)
        return dict(super().snapshot(), mounts=tool[None, :])


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path / "two runs"
    host = FrameHost()
    with attach(host, output=root, config=Config(record_hz=60)) as rec:
        for segment, path in enumerate(
            (
                [(0, 0), (3, 4), (0, 0)],
                [(102, 200), (102, 201)],
                [(1, 2)],
            )
        ):
            if segment:
                host.k = 0
                rec.new_segment()
            for k, xy in enumerate(path):
                rec.before_step(host.q, host.q, control_id=10 + 2 * k)
                host.step(host.q)
                host.cube[:2] = np.array(xy) * 0.001
                rec.after_step(control_id=10 + 2 * k)
    return root


def _rows(folder):
    with (folder / "path.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _preview(folder):
    html = (folder / "index.html").read_text(encoding="utf-8")
    return json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])


def test_saved_poses_are_portable_and_reset_at_each_boundary(
    fixture, monkeypatch, capsys
):
    real_import = builtins.__import__

    def without_sim(name, *args, **kwargs):
        assert name.split(".")[0] not in {
            "isaacsim",
            "mujoco",
            "robosuite",
            "pxr",
            "PIL",
        }
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_sim)
    checksum = digest(fixture / "trajectory.hdf5")
    assert main(["trace", str(fixture), "--list"]) == 0
    options = json.loads(capsys.readouterr().out)
    assert options["targets"] == dict(object=["part"], mount=["tool's tip"])
    assert [d["samples"] for d in options["segments"]] == [3, 2, 1]
    out = fixture.parent / "motion"
    report = motion.trace(fixture, out, object_name="part")
    assert report["source_sha256"] == checksum == digest(fixture / "trajectory.hdf5")
    assert report["samples"] == 6
    assert report["segment_distance_m"] == pytest.approx(
        {"0": 0.01, "1": 0.001, "2": 0}
    )
    assert report["segments"]["0"]["peak_speed_m_s"] == pytest.approx(0.3)
    assert report["segments"]["0"]["displacement_m"] == 0
    assert report["segments"]["2"]["peak_speed_m_s"] is None
    assert report["segments"]["2"]["duration_s"] == 0
    rows = _rows(out)
    assert [int(r["sample"]) for r in rows] == list(range(6))
    assert [i for i, row in enumerate(rows) if not row["speed_m_s"]] == [0, 3, 5]
    assert _preview(out)["segments"][1]["rows"][0][0:3] == [3, 1, 3]
    dest = fixture.parent / "tool"
    assert (
        main(
            [
                "trace",
                str(fixture),
                "--mount",
                "tool's tip",
                "--segment",
                "1",
                "--out",
                str(dest),
            ]
        )
        == 0
    )
    first, last = _rows(dest)
    assert first["sample"] == "3" and last["source"] == "4"
    assert float(first["x_m"]) == pytest.approx(0.602)
    assert float(last["z_m"]) == pytest.approx(0.15)


def test_preview_is_bounded_and_includes_extremities(fixture, monkeypatch):
    monkeypatch.setattr(motion, "MAX_POINTS", 4)
    monkeypatch.setattr(motion, "MAX_SEGMENTS", 2)
    out = fixture.parent / "bounded"
    motion.trace(fixture, out, object_name="part")
    data = _preview(out)
    assert data["total_segments"] == 3
    assert [[row[0] for row in s["rows"]] for s in data["segments"]] == [[0, 2], [3, 4]]
    assert len(_rows(out)) == 6


def test_saved_poses_validate_integrity_and_never_overwrite(fixture):
    out = fixture.parent / "result"
    for selection in (
        {},
        dict(object_name="part", mount="tool's tip"),
        dict(object_name="other"),
        dict(mount="tool's tip", segment=3),
        dict(object_name="part", segment=False),
        dict(object_name="part", camera="top"),
        dict(object_name="part", model="other.xml"),
    ):
        with pytest.raises(ValueError):
            motion.trace(fixture, out, **selection)
    assert not out.exists()
    with pytest.raises(ValueError, match="outside"):
        motion.trace(fixture, fixture / "child", object_name="part")
    out.mkdir()
    (out / "path.csv").write_bytes(b"keep")
    with pytest.raises(ValueError):
        motion.trace(fixture, out, object_name="part")
    assert (out / "path.csv").read_bytes() == b"keep"
    with (fixture / "trajectory.hdf5").open("ab") as file:
        file.write(b"changed")
    with pytest.raises(ValueError, match="digest"):
        motion.trace(fixture, fixture.parent / "changed", object_name="part")
    assert not (fixture.parent / "changed").exists()


def test_viewer_keeps_target_names_as_data(fixture):
    path = fixture / "manifest.json"
    meta = json.loads(path.read_bytes())
    label = "</script><strong>角度</strong>"
    meta["scene"]["objects"] = [label]
    path.write_bytes(json.dumps(meta).encode())
    out = fixture.parent / "escaped"
    motion.trace(fixture, out, object_name=label)
    html = (out / "index.html").read_text(encoding="utf-8")
    assert label not in html and _preview(out)["target"]["name"] == label
    assert str(fixture) not in html and html.count("</script>") == 2


def test_studio_path_needs_no_host_or_render_binding(fixture):
    root = fixture.parent
    (item,) = wb.catalog(root)
    assert item["kind"] == "custom" and item["targets"]["object"] == ["part"]
    assert item["segments"] == [0, 1, 2] and not item.get("cameras")
    request = dict(
        schema=wb.SCHEMA,
        operation="trace",
        source=fixture.name,
        out="path",
        mount="tool's tip",
        segment=1,
    )
    checked = wb.plan(request, root)
    assert checked["plan"]["controls"] == checked["plan"]["samples"] == 2
    windows = wb.terminal_command(checked, root, powershell=True)
    assert "'--mount=tool''s tip'" in windows["command"]
    command = wb.terminal_command(checked, root, powershell=False)
    args = shlex.split(command["command"])
    assert "--mount=tool's tip" in args
    for change in (
        dict(segment=True),
        dict(segment=4),
        dict(object="part"),
        dict(mount="unknown"),
        dict(camera="top"),
        dict(tail=20),
        dict(model_sha256="0" * 64),
        dict(source="../other"),
    ):
        with pytest.raises(ValueError):
            wb.plan(dict(request, **change), root)
    result = wb.execute(request, root)
    assert result["tool"]["distance_m"] == pytest.approx(0.001)
    report = root / ".s2h-reports" / (result["report"] + ".html")
    assert report.read_bytes() == (root / "path/index.html").read_bytes()
    assert {x["kind"] for x in wb.catalog(root)} == {"custom", "trace"}
    args[-1] = str(root / "from-cli")
    assert main(args[1:]) == 0
    assert (root / "from-cli/path.csv").read_bytes() == (
        root / "path/path.csv"
    ).read_bytes()


def test_mujoco_pose_and_rebuilt_body_use_the_same_samples(tmp_path):
    pytest.importorskip("mujoco")
    from sim2hand.mj import record

    source = tmp_path / "flight"
    record(source, task="flight", record_hz=5)
    names = motion.list_targets(source)["targets"]
    assert "quadrotor" in names["body"] and "rear_left" in names["site"]
    assert "quadrotor" in names["mount"] and "flight" in names["object"]
    request = dict(schema=wb.SCHEMA, operation="trace", source="flight")
    for key, name in (
        ("body", "quadrotor"),
        ("mount", "quadrotor"),
        ("object", "flight"),
    ):
        result = wb.execute(dict(request, out=key, **{key: name}), tmp_path)
        assert result["tool"]["target"] == dict(kind=key, name=name)
    assert (
        _rows(tmp_path / "body")
        == _rows(tmp_path / "mount")
        == _rows(tmp_path / "object")
    )
    film = dict(request, out="trail", body="quadrotor", camera="chase")
    assert wb.plan(film, tmp_path)["recipe"]["tail"] == 50
    for change in (
        dict(camera="absent"),
        dict(tail=True),
        dict(tail=501),
        dict(body="absent"),
    ):
        with pytest.raises(ValueError):
            wb.plan(dict(film, **change), tmp_path)
