"""Verify label alignment and optical calibration against analytic geometry."""

import json
import os
import re
from base64 import b64decode
import zlib

import numpy as np
import pytest

from sim2hand.cli import main
from sim2hand.mj import record, snapshot
from sim2hand.mj.models import fingerprint
from sim2hand.mj.registry import camera_specs, inventory
from sim2hand.storage import digest
from sim2hand import workbench as wb

mj = pytest.importorskip("mujoco")
gl = pytest.mark.skipif(
    os.getenv("S2H_TEST_GL") != "1", reason="Set S2H_TEST_GL=1 with OpenGL"
)


def board():
    return mj.MjModel.from_xml_string("""
    <mujoco>
      <option gravity="0 0 0"/>
      <worldbody>
        <camera name="top" pos="0 0 1" fovy="50"/>
        <body name="sample" pos=".12 .075 .1">
          <joint name="rail" type="slide" axis="1 0 0"/>
          <geom name="box" type="box" size=".13 .075 .1" rgba="1 0 0 1"/>
          <site size=".01" pos="0 0 -.09"/>
          <site name="site_0" pos=".01 0 -.09" size=".01"/>
        </body>
      </worldbody>
      <actuator><motor joint="rail"/></actuator>
    </mujoco>""")


def test_snapshot_rejects_bad_selection_before_creating_output(tmp_path):
    src = tmp_path / "run"
    record(src, task="insert", steps=5)
    before = digest(src / "trajectory.hdf5")
    out = tmp_path / "out"
    for name, i in [
        ("missing", 0),
        ("overview", 5),
        ("wrist", -1),
        ("overview", 0.5),
        ("overview", True),
    ]:
        with pytest.raises(ValueError):
            snapshot(src, out, camera=name, frame=i)
    assert not out.exists()
    with pytest.raises(ValueError, match="outside"):
        snapshot(src, src / "frame", camera="overview")
    out.mkdir()
    with pytest.raises(ValueError, match="new"):
        snapshot(src, out, camera="overview")
    assert not list(out.iterdir()) and not (src / "frame").exists()
    assert before == digest(src / "trajectory.hdf5")


def test_site_aliases_from_inventory_work_for_trace(tmp_path):
    from sim2hand.mj import trace

    model = board()
    names = inventory(model)["sites"]
    assert names == ["site_0_", "site_0"]
    record(tmp_path / "src", model=model, steps=3)
    for name in names:
        assert (
            trace(tmp_path / "src", tmp_path / name, site=name, model=model)["samples"]
            == 3
        )


@gl
@pytest.mark.parametrize("override", [False, True])
def test_depth_and_ply_match_real_box_with_edited_clip_planes(tmp_path, override):
    src = tmp_path / "capture"
    out = tmp_path / "sample"
    model = board()
    before = fingerprint(model)
    spec = camera_specs(model, width=181)[0]
    if override:
        spec["clip_m"] = [0.21, 1.85]
    record(src, model=model, steps=3, cameras=[spec])
    summary = snapshot(src, out, camera="top", frame=2, model=model, cloud=True)
    assert fingerprint(model) == before
    assert json.loads((out / "frame.json").read_bytes()) == summary
    assert summary["frame"] == summary["source"] == 2 and summary["segment"] == 0
    assert np.allclose(summary["clip_m"], spec["clip_m"])
    assert len(summary["geoms"]) == 1
    assert (
        summary["geoms"][0]["geom"] == "box" and summary["geoms"][0]["body"] == "sample"
    )
    with np.load(out / "frame.npz", allow_pickle=False) as images:
        depth = images["depth_m"]
        html = (out / "index.html").read_text(encoding="utf-8")
        packet = json.loads(
            re.search(
                r'<script type="application/json" id="data">(.*?)</script>', html, re.S
            )[1]
        )
        raw = zlib.decompress(b64decode(packet["values"]))
        assert packet["frame"] == summary
        np.testing.assert_array_equal(
            np.frombuffer(raw, "<f4", depth.size).reshape(depth.shape), depth
        )
        np.testing.assert_array_equal(
            np.frombuffer(raw, "<i4", offset=4 * depth.size).reshape(depth.shape),
            images["geom_id"],
        )
        assert depth.shape == (135, 181) and depth.dtype == np.float32
        mask = images["geom_id"] == 0
        assert summary["points"] == summary["geoms"][0]["pixels"] == mask.sum() > 500
        assert np.all(images["body_id"][mask] == 1)
        assert np.all(images["body_id"][~mask] == -1)
        assert np.all(images["object_type"][mask] == int(mj.mjtObj.mjOBJ_GEOM))
        np.testing.assert_allclose(depth[mask], 0.8, atol=1e-5, rtol=0)
        np.testing.assert_array_equal(depth[~mask], 0)
        np.testing.assert_allclose(
            images["T_world_camera"],
            [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1], [0, 0, 0, 1]],
            atol=1e-6,
        )
        K = images["K"]
        assert K[0, 2] == 90 and K[1, 2] == 67
        y, x = np.nonzero(mask)
        assert np.mean(y) < 67 and np.mean(x) > 90
        # A separate pixel-center ray test catches a half-pixel origin shift.
        v, u = np.indices(mask.shape)
        expected = (abs((u - 90) * 0.8 / K[0, 0] - 0.12) < 0.13) & (
            abs((67 - v) * 0.8 / K[1, 1] - 0.075) < 0.075
        )
        # A ray exactly on an edge may be included by the rasterizer.
        assert np.array_equal(mask[v != 67], expected[v != 67])
        color = images["rgb"]
        assert np.mean(color[mask, 0]) > np.mean(color[mask, 1]) + 20
        raw = (out / "cloud.ply").read_bytes()
        header, buf = raw.split(b"end_header\n", 1)
        assert f"element vertex {len(y)}".encode() in header
        cloud = np.frombuffer(buf, dtype=[("xyz", "<f4", 3), ("color", "u1", 3)])
        np.testing.assert_array_equal(cloud["color"], color[mask])
        np.testing.assert_allclose(cloud["xyz"][:, 2], 0.2, atol=1e-5)
        np.testing.assert_allclose(
            cloud["xyz"][:, 0], (x - 90) * 0.8 / K[0, 0], atol=1e-5
        )
        np.testing.assert_allclose(
            cloud["xyz"][:, 1], (67 - y) * 0.8 / K[1, 1], atol=1e-5
        )


@gl
def test_snapshot_cli_moving_camera_and_sparse_control_mapping(tmp_path):
    from PIL import Image

    src = tmp_path / "flight"
    record(src, task="flight", width=160)
    before = digest(src / "trajectory.hdf5")
    poses = []
    for frame in (23, 91):
        out = tmp_path / str(frame)
        assert (
            main(
                [
                    "snapshot",
                    str(src),
                    "--camera",
                    "chase",
                    "--frame",
                    str(frame),
                    "--out",
                    str(out),
                ]
            )
            == 0
        )
        info = json.loads((out / "frame.json").read_bytes())
        assert info["frame"] == frame and info["source"] == frame * 2 + 1
        assert info["time_s"] == pytest.approx((frame + 1) / 25)
        assert not (out / "cloud.ply").exists()
        with np.load(out / "frame.npz", allow_pickle=False) as data:
            poses.append(data["T_world_camera"])
            for field in ("rgb", "bodies", "depth"):
                with Image.open(out / f"{field}.png") as im:
                    assert im.size == (160, 120) and np.ptp(np.asarray(im)) > 0
                    if field == "rgb":
                        np.testing.assert_array_equal(data["rgb"], np.asarray(im))
    assert np.linalg.norm(poses[0][:3, 3] - poses[1][:3, 3]) > 0.2
    assert before == digest(src / "trajectory.hdf5")


def test_studio_plan_limits_source_frame_and_camera(tmp_path):
    record(tmp_path / "trial", task="dial", steps=8, width=160)
    request = dict(
        schema=wb.SCHEMA,
        operation="snapshot",
        source="trial",
        out="view",
        frame=6,
        camera="top",
        cloud=True,
    )
    checked = wb.plan(request, tmp_path)
    assert checked["recipe"] == request
    assert checked["plan"]["samples"] == 8 and checked["plan"]["resolution"] == [
        160,
        120,
    ]
    command = wb.terminal_command(checked, tmp_path, powershell=False)["command"]
    assert "snapshot" in command and "--frame 6" in command and "--cloud" in command
    for bad in (
        dict(frame=True),
        dict(frame=8),
        dict(camera="side"),
        dict(cloud=1),
        dict(source="../trial"),
        dict(path="file"),
        dict(out="trial"),
    ):
        with pytest.raises(ValueError):
            wb.plan(dict(request, **bad), tmp_path)
    assert not (tmp_path / "view").exists()


@gl
def test_studio_renders_verified_frame_and_registers_a_copy(tmp_path):
    from sim2hand.ui import Workbench

    record(tmp_path / "trial", task="dial", steps=8, width=160)
    request = dict(
        schema=wb.SCHEMA,
        operation="snapshot",
        source="trial",
        out="view",
        frame=2,
        camera="top",
        cloud=False,
    )
    result = wb.execute(request, tmp_path)
    assert result["tool"]["points"] > 0 and result["tool"]["frame"] == 2
    assert any(i["kind"] == "snapshot" for i in wb.catalog(tmp_path))
    session = Workbench(tmp_path)
    key = result["report"]
    assert session.read_report(key) is None
    session.register_report(key)
    report = (tmp_path / "view/index.html").read_bytes()
    assert session.read_report(key) == report
    (tmp_path / "view/index.html").write_bytes(b"replacement")
    assert session.read_report(key) == report


@gl
def test_empty_view_has_no_spurious_points(tmp_path):
    src = tmp_path / "trial"
    m = board()
    v = camera_specs(m, 96)[0]
    v["look_at"] = [0, 0, 2]
    record(src, model=m, steps=2, cameras=[v])
    out = tmp_path / "empty"
    with np.errstate(all="raise"):
        summary = snapshot(src, out, camera="top", frame=0, model=m, cloud=True)
    assert summary["points"] == 0 and summary["geoms"] == []
    assert (out / "cloud.ply").read_bytes().endswith(b"end_header\n")
    with np.load(out / "frame.npz", allow_pickle=False) as data:
        assert np.all(data["depth_m"] == 0) and np.all(data["geom_id"] == -1)
