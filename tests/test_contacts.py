"""Contact loads, sensor timing, reset boundaries and Studio handoff."""

import builtins
import csv
import json
import shlex

import h5py
import numpy as np
import pytest

from sim2hand import Config, attach, contacts, workbench as wb
from sim2hand.cli import main
from sim2hand.demo import CpuHost
from sim2hand.storage import digest


class Flags(CpuHost):
    def describe(self):
        return dict(
            super().describe(),
            backend="isaac",
            profile="cartesian_desk_1",
            objects=["Target"],
            event_names=["pad A contact", "pad B contact", "table contact"],
        )

    def snapshot(self):
        return dict(
            super().snapshot(),
            events=np.array([self.k == 1, self.k in (2, 3), 1], np.int32),
        )


@pytest.fixture
def desk(tmp_path):
    host = Flags()
    source = tmp_path / "desk trial"
    with attach(host, output=source, config=Config(record_hz=20)) as rec:
        for part in range(2):
            if part:
                host.k = 0
                rec.new_segment()
            for k in range(6):
                rec.before_step(host.q, host.q, control_id=k + 4)
                host.step(host.q)
                rec.after_step(control_id=k + 4)
    return source


def read(out, filename):
    with (out / filename).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def preview(out):
    page = (out / "index.html").read_text(encoding="utf-8")
    assert page.count("</script>") == 2 and "__SCRIPT_HASH__" not in page
    return json.loads(page.split('id="data">', 1)[1].split("</script>")[0])


def test_desk_uses_all_commands_and_keeps_resets_separate(desk, monkeypatch):
    old = builtins.__import__

    def core(name, *args, **kwargs):
        assert name.split(".")[0] not in {"mujoco", "isaacsim", "pxr", "PIL", "torch"}
        return old(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", core)
    source_hash = digest(desk / "trajectory.hdf5")
    out = desk.parent / "touch"
    info = contacts.contacts(desk, out)
    assert info["source_sha256"] == source_hash == digest(desk / "trajectory.hdf5")
    assert info["method"] == "interval" and info["windows"] == 6
    ticks = read(out, "ticks.csv")
    assert [int(row["source"]) for row in ticks] == list(range(12))
    assert all(row["substep"] == "" for row in ticks)
    assert [row["active_pairs"] for row in ticks[:6]] == ["2", "2", "2", "1", "1", "1"]
    events = read(out, "contacts.csv")
    assert (
        events[0]["participant_a"] == "Target" and events[0]["participant_b"] == "pad A"
    )
    assert len(events) == 18 and all(
        row["normal_n"] == row["points"] == "" for row in events
    )
    windows = read(out, "windows.csv")
    assert windows[-1]["first_source"] == "6" and windows[-1]["last_source"] == "11"
    for part in ("0", "1"):
        spans = [
            (int(r["channel"]), int(r["first_tick"]), int(r["last_tick"]))
            for r in windows
            if r["segment"] == part
        ]
        assert spans == [(0, 0, 0), (1, 1, 2), (2, 0, 5)]
    assert all(not r["peak_normal_n"] and not r["peak_tick"] for r in windows)
    assert preview(out)["segments"][1]["lanes"][0]["values"] == [1, 0, 0, 0, 0, 0]


def test_substep_hits_have_distinct_times_and_one_command_row(tmp_path):
    with h5py.File(tmp_path / "trajectory.hdf5", "w") as f:
        c = f.create_group("commands")
        c["time"] = [1 / 60, 2 / 60]
        c["begin"] = [0, 1 / 60]
        c["segment"] = [0, 0]
        c["physics_step"] = [2, 4]
        c["begin_physics"] = [0, 2]
        bits = np.zeros((2, 20), dtype=np.int32)
        bits[0, 9] = bits[0, 10] = bits[1, 0] = 1
        c["events"] = bits
    labels = contacts._sensors("substep")
    assert labels[9] == ("Teal", "table") and labels[0] == ("Amber", "L1")
    rows = list(contacts._isaac(tmp_path, {"controls": 2}, 2, labels, None))
    assert [r[1:3] for r in rows] == [(0, 1), (0, 2), (1, 1), (1, 2)]
    assert [r[3] for r in rows] == pytest.approx(np.arange(1, 5) / 120)
    assert [list(r[4]) for r in rows] == [[9], [0], [0], []]


def test_csv_unabridged_when_plot_is_grouped(desk, monkeypatch):
    out = desk.parent / "summary"
    monkeypatch.setattr(contacts, "MAX_BINS", 2)
    monkeypatch.setattr(contacts, "MAX_PARTS", 1)
    contacts.contacts(desk, out)
    demo = preview(out)
    assert demo["total_segments"] == 2 and len(demo["segments"]) == 1
    first = demo["segments"][0]
    assert first["width"] == 3 and len(first["bins"]) == 2
    assert first["lanes"][0]["values"] == [1, 0]
    assert first["lanes"][1]["values"] == [1, 0]
    assert len(read(out, "ticks.csv")) == 12 and len(read(out, "windows.csv")) == 6


def test_studio_contacts_match_cli(desk):
    root = desk.parent
    (item,) = wb.catalog(root)
    assert item["contact"] == "interval"
    request = dict(
        schema=wb.SCHEMA,
        operation="contacts",
        source=desk.name,
        out="timeline",
        segment=1,
    )
    data = wb.plan(request, root)
    assert data["plan"]["controls"] == 6 and data["plan"]["samples"] == 2
    for changes in (
        dict(segment=True),
        dict(segment=2),
        dict(model_sha256="0" * 64),
        dict(min_force=0),
        dict(source="../other"),
    ):
        with pytest.raises(ValueError):
            wb.plan(dict(request, **changes), root)
    result = wb.execute(request, root)
    assert result["tool"]["windows"] == 3
    assert (root / ".s2h-reports" / (result["report"] + ".html")).read_bytes() == (
        root / "timeline/index.html"
    ).read_bytes()
    args = shlex.split(wb.terminal_command(data, root, powershell=False)["command"])
    assert "--segment=1" in args and "--isaac" not in args
    args[-1] = str(root / "cli")
    assert main(args[1:]) == 0
    assert (root / "timeline/windows.csv").read_bytes() == (
        root / "cli/windows.csv"
    ).read_bytes()
    assert {x["kind"] for x in wb.catalog(root)} == {"isaac", "contacts"}


def test_contacts_fail_cleanly_on_invalid_or_changed_sources(desk):
    out = desk.parent / "no"
    for kwargs in (
        dict(segment=-1),
        dict(segment=False),
        dict(segment=22),
        dict(min_force=1),
        dict(model="other.xml"),
    ):
        with pytest.raises(ValueError):
            contacts.contacts(desk, out, **kwargs)
    with pytest.raises(ValueError, match="outside"):
        contacts.contacts(desk, desk / "child")
    with h5py.File(desk / "trajectory.hdf5", "r+") as f:
        f["commands/events"][0, 1] = 2
    with pytest.raises(ValueError, match="digest"):
        contacts.contacts(desk, out)
    manifest = desk / "manifest.json"
    original = json.loads(manifest.read_bytes())
    original["trajectory_sha256"] = digest(desk / "trajectory.hdf5")
    manifest.write_text(json.dumps(original), encoding="utf-8")
    with pytest.raises(ValueError, match="binary"):
        contacts.contacts(desk, out)
    assert not out.exists()


def test_contact_labels_are_inert():
    assert contacts._cell(" =1+1") == "' =1+1"
    assert contacts._cell("fingertip") == "fingertip"
    name = "</script><script>alert(42)</script>"
    page = contacts.contact_page(dict(label=name))
    assert name not in page and page.count("</script>") == 2
    assert (
        json.loads(page.split('id="data">')[1].split("</script>")[0])["label"] == name
    )


def test_loaded_box_uses_sum_of_four_normal_forces(tmp_path):
    mj = pytest.importorskip("mujoco")
    from sim2hand.adapters.mujoco import MuJoCoAdapter

    xml = tmp_path / "box.xml"
    xml.write_text(
        """<mujoco><option timestep=".002"/>
      <worldbody><geom type="plane" size="1 1 .1"/>
      <body name="load" pos="0 0 .14">
      <joint name="z" type="slide" axis="0 0 1"/>
      <geom type="box" size=".06 .04 .05" mass="2"/>
      </body></worldbody><actuator><motor joint="z"/></actuator></mujoco>""",
        encoding="utf-8",
    )
    m = mj.MjModel.from_xml_path(str(xml))
    d = mj.MjData(m)
    src = tmp_path / "drop"
    host = MuJoCoAdapter(m, d, control_hz=20, replay=True)
    with attach(host, output=src, config=Config(record_hz=20)) as rec:
        for k in range(30):
            rec.before_step(host.q(), d.ctrl, control_id=k)
            mj.mj_step(m, d, nstep=25)
            rec.after_step(control_id=k)
    out = tmp_path / "measured"
    with pytest.raises(ValueError, match="--model"):
        contacts.contacts(src, out)
    info = contacts.contacts(src, out, model=xml)
    assert info["channels"] == [("world", "load")]
    hits = read(out, "contacts.csv")
    assert int(hits[0]["tick"]) > 0 and hits[-1]["points"] == "4"
    assert float(hits[-1]["normal_n"]) == pytest.approx(2 * 9.81, rel=1e-4)
    assert float(hits[-1]["min_distance_m"]) < 0
    for row in read(out, "windows.csv"):
        window = [
            r
            for r in hits
            if int(row["first_tick"]) <= int(r["tick"]) <= int(row["last_tick"])
        ]
        peak = max(window, key=lambda r: float(r["normal_n"]))
        assert (row["peak_tick"], row["peak_normal_n"]) == (
            peak["tick"],
            peak["normal_n"],
        )
    empty = tmp_path / "quiet"
    for threshold in (True, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            contacts.contacts(src, empty, model=m, min_force=threshold)
    result = contacts.contacts(src, empty, model=m, min_force=1e6)
    assert result["windows"] == 0 and not preview(empty)["segments"][0]["lanes"]
    assert len(read(empty, "ticks.csv")) == 30
    assert not read(empty, "contacts.csv") and not read(empty, "windows.csv")


def test_studio_default_threshold_and_filtered_run(tmp_path):
    pytest.importorskip("mujoco")
    from sim2hand.mj import record

    record(tmp_path / "insert", task="insert")
    recipe = dict(schema=wb.SCHEMA, operation="contacts", source="insert", out="check")
    data = wb.plan(recipe, tmp_path)
    assert data["recipe"]["min_force"] == 0
    for value in (-1, True, "0.1", float("inf")):
        with pytest.raises(ValueError):
            wb.plan(dict(recipe, min_force=value), tmp_path)
    assert wb.execute(dict(recipe, min_force=0.05), tmp_path)["tool"]["windows"] > 0
