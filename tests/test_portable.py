"""Wire-protocol checks with synthetic data. Actual Kit evidence is reported separately."""

from zipfile import ZIP_DEFLATED, ZipFile
import os

import h5py
import numpy as np
import pytest

from sim2hand import Config, attach
from sim2hand.adapters.isaac import pinhole
from sim2hand.adapters.isaac.bundle import PROFILE, STAGE, verified_files
from sim2hand.demo import CpuHost
from sim2hand.episode import inspect_episode, metadata
from sim2hand.render import render
from sim2hand.runtime import _host_receipt
from sim2hand.storage import digest, write_json
from sim2hand.transfer import pack
from sim2hand.workbench import SCHEMA, catalog, plan, terminal_command
from sim2hand.workflow import capture_host, episode_plan, host_binding, probe


class PortableFixture(CpuHost):
    def prepare_capture(self, output):
        root = output / "scene"
        root.mkdir()
        stage = root / STAGE
        stage.write_bytes(b"synthetic wire fixture, never loaded by Kit")
        self.asset = dict(
            kind="flattened_usd_v1", files={STAGE: digest(stage)}, kit_materials=[]
        )

    def describe(self):
        actors = [
            dict(
                id=name,
                path="/" + name,
                units=["m"] * 3,
                joints=["x", "y", "jaw"],
                links=["hand"],
                link_paths=["/" + name + "/hand"],
            )
            for name in ["L", "R"]
        ]
        names = [
            item["id"] + "/" + joint for item in actors for joint in item["joints"]
        ]
        mounts = {item["id"] + "/hand": item["link_paths"][0] for item in actors}
        return dict(
            super().describe(),
            backend="isaac",
            profile=PROFILE,
            diagnostic=False,
            stride=2,
            asset=getattr(self, "asset", None),
            actors=actors,
            joints=names,
            action_names=names,
            body_paths={"cube": "/Free"},
            mounts=list(mounts),
            mount_paths=mounts,
            mount_aliases={},
            cameras=[
                pinhole("custom-view", [1, 1, 1], [0, 0, 0]),
                pinhole("eye", [0, 0, 0], [0, 0, -1], parent="R/hand"),
            ],
        )

    def snapshot(self):
        state = super().snapshot()
        base = np.array(state["root"])
        other = base.copy()
        other[0] = 0.4
        return dict(state, mounts=np.stack([base, other]), other_roots=other[None])


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "我的 task"
    monkeypatch.setenv("S2H_OUTPUT", str(root))
    monkeypatch.setenv("S2H_CAPTURE_ID", "session")
    host = PortableFixture()
    with attach(host) as rec:
        for k in range(36):
            rec.before_step(host.q, host.q, control_id=k)
            host.step(host.q)
            rec.after_step(control_id=k)
    return root


def test_pack_suggests_an_unused_extraction_path(source, capsys):
    from sim2hand.cli import main
    from sim2hand.workbench import command_line

    archive = source.with_suffix(".zip")
    source.with_name(source.name + "-unpacked").mkdir()
    dest = source.with_name(source.name + "-unpacked-2")
    assert main(["pack", str(source), "--out", str(archive)]) == 0
    output = capsys.readouterr().out.splitlines()
    assert output[-2] == command_line(
        ["-m", "zipfile", "-e", archive, dest], executable="python"
    )
    assert output[-1] == command_line(["doctor", "--episode", dest])
    assert not dest.exists()


def test_declared_live_data_cannot_disappear_silently(source, tmp_path, monkeypatch):
    meta = metadata(source)
    meta["scene"]["recorded_live"] = ["custom-view"]
    write_json(source / "manifest.json", meta)
    monkeypatch.setattr(
        "sim2hand.render.launch",
        lambda *a, **k: pytest.fail("Never auto-replace a lost live frame"),
    )
    with pytest.raises(ValueError, match="Missing live camera index"):
        pack(source, tmp_path / "archive.zip")
    with pytest.raises(ValueError, match="Missing live camera index"):
        render(source, tmp_path / "rgb")
    with pytest.raises(ValueError, match="Missing live camera index"):
        _host_receipt(dict(out=source, capture_id="session"))
    with pytest.raises(ValueError, match="Missing live camera index"):
        episode_plan(source)


def test_doctor_blocks_incomplete_control_stream(source, monkeypatch):
    import sim2hand.workflow as workflow
    from sim2hand.cli import main

    original = workflow.inspect_episode
    monkeypatch.setattr("sim2hand.doctor.doctor", lambda *a, **kw: {})
    for problem in ("missing_ticks", "missed"):
        monkeypatch.setattr(
            workflow,
            "inspect_episode",
            lambda *a, **kw: dict(original(*a, **kw), **{problem: 1}),
        )
        with pytest.raises(ValueError, match="Incomplete command stream"):
            episode_plan(source)
        assert main(["doctor", "--episode", str(source)]) == 1


def test_transfer_relocates_without_code_or_logs(source, tmp_path):
    (source / "user.py").write_text("raise AssertionError()")
    (source / "kit.log").write_text("local")
    dest = tmp_path / "transfer.zip"
    details = pack(source, dest)
    assert details["archive_sha256"] == digest(dest) and details["files"] == 3
    assert details["output_bytes"] == dest.stat().st_size
    with ZipFile(dest) as z:
        assert sum(f.file_size for f in z.infolist()) == details["bytes"]
        assert all(f.compress_type == ZIP_DEFLATED for f in z.infolist())
        assert set(z.namelist()) == {
            "manifest.json",
            "trajectory.hdf5",
            "scene/scene.usdc",
        }
        z.extractall(tmp_path / "new")
    data, job = episode_plan(tmp_path / "new")
    assert data["frames"] == 3 and data["joints"][0] == "L/x"
    assert job["portable"] and "restorer" not in job
    assert job["source"] == str((tmp_path / "new").resolve())
    folder = tmp_path / "moved"
    copied = pack(source, folder)
    assert copied["output_bytes"] == copied["bytes"] == details["bytes"]
    assert metadata(folder) == metadata(source)
    for out in (dest, source, source / "child"):
        with pytest.raises(ValueError):
            pack(source, out)
    with pytest.raises(ValueError, match="does not need"):
        render(source, tmp_path / "rgb", restorer=source / "user.py")


def test_pack_hashes_source_trajectory_once(source, tmp_path, monkeypatch):
    from sim2hand import episode

    reads = []

    def count(path):
        if path == source / "trajectory.hdf5":
            reads.append(path)
        return digest(path)

    monkeypatch.setattr(episode, "digest", count)
    pack(source, tmp_path / "checked.zip")
    assert len(reads) == 1


def test_pack_rejects_manifest_changed_during_inspection(source, tmp_path, monkeypatch):
    def changed(path, **kwargs):
        report = inspect_episode(path, **kwargs)
        meta = metadata(path)
        meta["episode_id"] = "replacement"
        write_json(path / "manifest.json", meta)
        return report

    monkeypatch.setattr("sim2hand.transfer.inspect_episode", changed)
    with pytest.raises(ValueError, match="Recording changed"):
        pack(source, tmp_path / "changed.zip")
    assert not (tmp_path / "changed.zip").exists()


def test_pack_archive_digest_failure_does_not_publish(source, tmp_path, monkeypatch):
    def fail(path):
        if path.name != "manifest.json":
            raise OSError("digest failure")
        return digest(path)

    out = tmp_path / "interrupted.zip"
    monkeypatch.setattr("sim2hand.transfer.digest", fail)
    with pytest.raises(OSError, match="digest failure"):
        pack(source, out)
    assert not out.exists()
    assert not list(tmp_path.glob(".s2h-pack-*"))


def test_missing_or_tampered_scene_never_starts_kit(source, tmp_path, monkeypatch):
    monkeypatch.setattr("sim2hand.render.launch", lambda *a, **k: pytest.fail("no GPU"))
    (source / "scene" / STAGE).write_bytes(b"tampered")
    before = digest(source / "trajectory.hdf5")
    with pytest.raises(ValueError, match="changed scene"):
        render(source, tmp_path / "rgb")
    with pytest.raises(ValueError, match="changed scene"):
        episode_plan(source)
    assert inspect_episode(source)["frames"] == 3
    assert digest(source / "trajectory.hdf5") == before
    assert not (tmp_path / "rgb").exists()


def test_reject_unregistered_files_and_missing_pose(source):
    m = metadata(source)
    scene = m["scene"]
    scene["asset"]["files"]["../outside.png"] = "f" * 64
    with pytest.raises(ValueError, match="texture path"):
        verified_files(source / "scene", scene["asset"])
    with h5py.File(source / "trajectory.hdf5", "r+") as f:
        del f["samples/other_roots"]
    m["trajectory_sha256"] = digest(source / "trajectory.hdf5")
    write_json(source / "manifest.json", m)
    with pytest.raises(ValueError, match="other_roots"):
        inspect_episode(source)


def test_studio_sees_registered_cameras_and_real_probe_command(source, tmp_path):
    item = catalog(tmp_path)[0]
    assert item["kind"] == "isaac" and [c["id"] for c in item["cameras"]] == [
        "custom-view",
        "eye",
    ]
    cmd = dict(
        schema=SCHEMA,
        operation="render",
        source=source.name,
        out="rgb",
        cameras=["eye"],
    )
    data = plan(cmd, tmp_path)
    assert (
        data["plan"]["images"] == 3
        and "--camera eye" in terminal_command(data, tmp_path)["command"]
    )
    edit = dict(cmd, view_changes={"eye": dict(resolution=[800, 600], fx_px=435.0)})
    preview = plan(edit, tmp_path)
    assert (
        preview["plan"]["sizes"]["eye"] == [800, 600]
        and terminal_command(preview, tmp_path)["needs_file"]
    )
    assert metadata(source)["scene"]["cameras"][1]["resolution"] == [320, 240]
    for invalid in (
        {"consumers": []},
        {"parent": "missing"},
        {"offset": [1, 2]},
        {"id": "renamed"},
    ):
        with pytest.raises(ValueError):
            plan(dict(cmd, view_changes={"eye": invalid}), tmp_path)
    with pytest.raises(ValueError):
        plan(dict(cmd, cameras=["left"]), tmp_path)
    probe_recipe = dict(
        schema=SCHEMA, operation="doctor", source=source.name, out="memory", probe=True
    )
    data = plan(probe_recipe, tmp_path)
    line = terminal_command(data, tmp_path)["command"]
    assert "--episode" in line and "--variant" not in line
    watched = plan(dict(probe_recipe, watch_frames=40, target_hz=24), tmp_path)
    assert (
        "--watch-frames 40 --target-hz 24"
        in terminal_command(watched, tmp_path)["command"]
    )
    with pytest.raises(ValueError):
        plan(dict(probe_recipe, variant="panda"), tmp_path)


def test_host_requires_explicit_binding_and_receipt(source, tmp_path, monkeypatch):
    receipt = {"out": source, "capture_id": "session"}
    assert _host_receipt(receipt)["samples"] == 3
    with pytest.raises(ValueError, match="No matching"):
        _host_receipt(dict(receipt, capture_id="stale"))
    script = tmp_path / "script.py"
    script.write_text("raise AssertionError()")
    binding = host_binding(script)
    recipe = dict(
        schema=SCHEMA,
        operation="collect",
        backend="host",
        out="data",
        host_sha256=binding["host_sha256"],
    )
    with pytest.raises(ValueError):
        plan(recipe, tmp_path)
    runtime = dict(binding=binding)
    data = plan(recipe, tmp_path, runtime=runtime)
    assert str(script) not in str(data["recipe"])
    assert "s2h capture" in terminal_command(data, tmp_path, runtime)["command"]
    with pytest.raises(ValueError):
        plan(dict(recipe, host=str(script)), tmp_path, runtime=runtime)
    script.write_text("changed")
    monkeypatch.setattr(
        "sim2hand.workflow.launch", lambda *a, **k: pytest.fail("no GPU")
    )
    with pytest.raises(ValueError, match="changed"):
        capture_host(binding, tmp_path / "data")
    monkeypatch.delenv("S2H_OUTPUT")
    with pytest.raises(ValueError, match="output"):
        attach(CpuHost())


@pytest.mark.parametrize(
    "ids", [["BAD", "bad"], ["aux"], [".."], ["L", "L"], ["A" * 97]]
)
def test_camera_names_portable(ids):
    with pytest.raises(ValueError, match="IDs"):
        Config().resolve([{"id": name} for name in ids])


@pytest.mark.parametrize(
    "opts",
    [
        {"watch_frames": 0},
        {"watch_frames": True},
        {"watch_frames": 601},
        {"target_hz": -1},
        {"target_hz": float("nan")},
    ],
)
def test_invalid_probe_before_kit(tmp_path, opts):
    with pytest.raises(ValueError):
        probe(tmp_path, **opts)


def test_host_probe_reaches_attach_but_never_enters_loop(tmp_path, monkeypatch):
    from sim2hand.adapters.isaac.setup import read_setup
    from sim2hand.workbench import execute

    script = tmp_path / "setup.py"
    script.write_text("raise AssertionError('must not import')")
    binding = host_binding(script)
    recipe = dict(
        schema=SCHEMA,
        operation="doctor",
        probe=True,
        out="pressure",
        host_sha256=binding["host_sha256"],
    )
    runtime = dict(binding=binding)
    with pytest.raises(ValueError):
        plan(recipe, tmp_path)
    checked = plan(recipe, tmp_path, runtime=runtime)
    assert "--host" in terminal_command(checked, tmp_path, runtime)["command"]
    for other in (
        {"variant": "desk"},
        {"width": 320},
        {"probe": False},
        {"source": "setup.py"},
    ):
        with pytest.raises(ValueError):
            plan(dict(recipe, **other), tmp_path, runtime=runtime)
    seen = []

    def fake_job(job, directory, **kwargs):
        if job["mode"] == "host":
            assert job["setup_only"] and job["host_sha256"] == binding["host_sha256"]
            seen.append(job["out"])
            monkeypatch.setenv("S2H_OUTPUT", job["out"])
            monkeypatch.setenv("S2H_CAPTURE_ID", job["capture_id"])
            monkeypatch.setenv("S2H_SETUP_PID", str(os.getpid()))
            with pytest.raises(SystemExit) as stopped:
                with attach(PortableFixture(), config=Config(record_hz=11)):
                    pytest.fail("Controller loop was entered")
            assert stopped.value.code == 0 and _host_receipt(job)["setup_only"]
            assert not (directory.parent / "manifest.json").exists()
            return dict(duration_s=1.4, device_peak_mib=618)
        assert job["mode"] == "probe" and job["target_hz"] == 11
        assert (
            read_setup(job["setup"], job["setup_id"])["state"]["q"]
            == PortableFixture().q.tolist()
        )
        with pytest.raises(ValueError):
            read_setup(job["setup"], "wrong")
        raise RuntimeError("simulated probe stop")

    monkeypatch.setattr("sim2hand.runtime.launch", fake_job)
    monkeypatch.setattr("sim2hand.doctor.doctor", lambda *a: {})
    with pytest.raises(RuntimeError, match="simulated probe stop"):
        execute(recipe, tmp_path, runtime=runtime)
    assert len(seen) == 1 and not os.path.exists(seen[0])


def test_framing_uses_recorded_pose_and_clipping(source, tmp_path):
    from sim2hand.workbench import framing
    from sim2hand.geometry import camera_pose, project

    recipe = dict(schema=SCHEMA, operation="render", source=source.name, out="rgb")
    view = dict(recipe=recipe, camera="custom-view")
    data = framing(view, tmp_path)
    assert len(data["rows"]) == 3 and data["objects"] == ["cube"]
    spec = metadata(source)["scene"]["cameras"][0]
    with h5py.File(source / "trajectory.hdf5", "r") as f:
        xyz = f["samples/objects"][0, 0, :3]
    expected = project(xyz, camera_pose(spec, {}), spec) / spec["resolution"]
    np.testing.assert_allclose(data["rows"][0]["xy"][0], expected, atol=1e-6)
    for changes in (dict(clip_m=[0.01, 0.1]), dict(look_at=[2, 2, 2])):
        recipe["view_changes"] = {"custom-view": changes}
        assert framing(view, tmp_path)["rows"][0]["xy"][0] is None
    with pytest.raises(ValueError):
        framing(dict(view, camera="foreign"), tmp_path)
    with h5py.File(source / "trajectory.hdf5", "r+") as f:
        del f["samples/mounts"]
        f["samples/mounts"] = h5py.ExternalLink("away.h5", "/m")
    with pytest.raises(ValueError, match="external"):
        framing(view, tmp_path)


def test_pack_failure_and_invalid_config_do_not_leave_staged_assets(
    source, tmp_path, monkeypatch
):
    def fail(*a):
        raise OSError("disk full")

    monkeypatch.setattr("sim2hand.transfer.ZipFile.write", fail)
    with pytest.raises(OSError):
        pack(source, tmp_path / "lost.zip")
    monkeypatch.setattr("sim2hand.transfer.shutil.copyfile", fail)
    with pytest.raises(OSError):
        pack(source, tmp_path / "lost")
    assert not (tmp_path / "lost").exists()
    assert (
        not list(tmp_path.glob(".s2h-pack-*")) and not (tmp_path / "lost.zip").exists()
    )
    with pytest.raises(ValueError, match="record_hz"):
        with attach(
            PortableFixture(), output=tmp_path / "wrong", config=Config(record_hz=61)
        ):
            pytest.fail("should stop before writing the scene")
    assert not (tmp_path / "wrong" / "scene").exists()


def test_zip_needs_no_staged_tree_and_detects_source_changes(
    source, tmp_path, monkeypatch
):
    def forbid(*a, **kw):
        pytest.fail("unnecessary second copy of the episode")

    monkeypatch.setattr("sim2hand.transfer.shutil.copyfile", forbid)
    pack(source, tmp_path / "one-copy.zip")
    original = ZipFile.write

    def changed(z, path, key):
        if key == "scene/scene.usdc":
            path.write_bytes(b"changed")
        return original(z, path, key)

    monkeypatch.setattr(ZipFile, "write", changed)
    with pytest.raises(ValueError, match="Changed recording file"):
        pack(source, tmp_path / "changed.zip")
    assert not (tmp_path / "changed.zip").exists()
    assert not list(tmp_path.glob(".s2h-pack-*"))


def test_reset_rebinds_only_auto_detected_body_views(monkeypatch):
    from types import SimpleNamespace
    from sim2hand.adapters.isaac import portable

    calls = []

    def create(path):
        calls.append(path)
        return SimpleNamespace(count=1)

    world = SimpleNamespace(
        physics_sim_view=SimpleNamespace(create_rigid_body_view=create),
        get_physics_dt=lambda: 1 / 120,
        current_time_step_index=3,
    )
    host = object.__new__(portable.PortableScene)
    host.world, host.dt, host.stage = world, 1 / 120, object()
    host.robots, host.link_paths, host.visuals = [], [], []
    host.desc = dict(actors=[], body_paths={"cube": "/Cube", "host": "/Host"})
    explicit = object()
    observed = portable._ObservedBody(world, "/Cube")
    host.objects = dict(cube=observed, host=explicit)
    paths = {"/Cube", "/Host"}
    monkeypatch.setattr(portable, "_rigid_paths", lambda _: paths)
    host.rebase_clock()
    assert host.objects["cube"].view is not observed.view
    assert host.objects["host"] is explicit and host.origin == 3
    assert calls == ["/Cube", "/Cube"]
    world.get_physics_dt = lambda: 1 / 60
    with pytest.raises(ValueError, match="timestep"):
        host.rebase_clock()
    paths.add("/Extra")
    with pytest.raises(ValueError, match="Rigid bodies changed"):
        host.rebase_clock()


def test_declared_rate_survives_float32_physics_clock():
    from sim2hand.adapters.isaac import IsaacAdapter
    from types import SimpleNamespace
    from sim2hand.clock import Clock

    world = SimpleNamespace(
        get_physics_dt=lambda: np.float32(1 / 120), current_time_step_index=10
    )
    robot = SimpleNamespace(dof_names=["jaw"])
    host = IsaacAdapter(world, robot, {}, [], control_hz=60)
    clock = Clock(host.describe()["clock"]["hz"], 60)
    assert host.stride == 2 and clock.advance(1) is not None
    for rate in (0, True, float("inf"), float("nan"), 47):
        with pytest.raises(ValueError):
            IsaacAdapter(world, robot, {}, [], control_hz=rate)
