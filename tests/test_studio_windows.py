"""Studio plans must preserve training rows, view order and workspace boundaries."""

import shlex

import h5py
import numpy as np
import pytest

from sim2hand import workbench as wb
from sim2hand.demo import cpu_demo
from sim2hand.storage import digest


def recipe(source, **changes):
    return dict(schema=wb.SCHEMA, operation="windows", source=source, **changes)


def command(plan, root):
    return shlex.split(wb.terminal_command(plan, root, powershell=False)["command"])


def test_preview_save_and_reopen_npz(tmp_path):
    src = cpu_demo(tmp_path / "小车 1")
    before = digest(src / "trajectory.hdf5")
    p = wb.plan(recipe(src.name), tmp_path)
    assert command(p, tmp_path) == [
        "s2h",
        "windows",
        str(src),
        "--history",
        "3",
        "--horizon",
        "8",
    ]
    assert {path.name for path in tmp_path.iterdir()} == {src.name}
    preview = wb.execute(p["recipe"], tmp_path)["tool"]
    assert preview["train"] == 171 and preview["files"] == []
    assert {path.name for path in tmp_path.iterdir()} == {src.name}
    wb.execute(
        dict(schema=wb.SCHEMA, operation="extract", source=src.name, out="data"),
        tmp_path,
    )
    entries = {item["name"]: item for item in wb.catalog(tmp_path)}
    source = entries["data"]["window_file"]
    assert source == "data/trajectory.npz"
    r = recipe(source, out="split")
    data = wb.execute(r, tmp_path)["tool"]
    assert data["train"] == preview["train"]
    assert (tmp_path / "split/windows.json").is_file()
    with np.load(tmp_path / "split/windows.npz", allow_pickle=False) as f:
        assert f["action"].shape[:2] == (171, 8)
    with pytest.raises(ValueError):
        wb.execute(r, tmp_path)
    assert digest(src / "trajectory.hdf5") == before


def test_match_example_frames_and_holdout(tmp_path):
    src = cpu_demo(tmp_path / "run/state", steps=40)
    with h5py.File(src / "trajectory.hdf5") as f:
        action = f["commands/action"][:]
    path = src.parent / "transitions.npz"
    raw = dict(
        action=action,
        observation=np.zeros((40, 2)),
        episode=np.zeros(40, dtype=int),
        step=np.arange(40),
        terminated=np.zeros(40, bool),
        truncated=np.zeros(40, bool),
    )
    np.savez(path, **raw)
    (item,) = wb.catalog(tmp_path)
    assert item["window_file"] == "run/transitions.npz"
    r = recipe(item["window_file"], frames=item["name"])
    assert command(wb.plan(r, tmp_path), tmp_path)[-2:] == ["--frames", str(src)]
    assert wb.execute(r, tmp_path)["tool"]["frame_rows"] == 13
    raw["episode"][20:] = 1
    np.savez(path, **raw)
    with pytest.raises(ValueError, match="does not match"):
        wb.execute(r, tmp_path)
    r = recipe(item["window_file"], holdout=0)
    assert command(wb.plan(r, tmp_path), tmp_path)[-2:] == ["--holdout", "0"]
    d = wb.execute(r, tmp_path)["tool"]
    assert d["train"] == d["evaluation"] == 11
    r["holdout"] = "25%"
    assert command(wb.plan(r, tmp_path), tmp_path)[-2:] == ["--holdout", "25%"]
    d = wb.execute(r, tmp_path)["tool"]
    assert len(d["evaluation_episodes"]) == 1 and d["train"] == d["evaluation"] == 11
    r["holdout"] = "3，1"
    assert command(wb.plan(r, tmp_path), tmp_path)[-2:] == ["--holdout", "1,3"]


def test_window_plan_rejects_untrusted_paths_and_invalid_splits(tmp_path):
    src = cpu_demo(tmp_path / "state")
    for source in [
        "../state",
        "./state",
        "state/../state",
        "state/trajectory.hdf5",
        "state/evil.npz",
        "../trajectory.npz",
        "./transitions.npz",
        [],
    ]:
        with pytest.raises(ValueError):
            wb.plan(recipe(source), tmp_path)
    for update in [
        dict(history=True),
        dict(horizon=0),
        dict(holdout=-1),
        dict(holdout=False),
        dict(holdout="1,1"),
        dict(holdout="100%"),
        dict(holdout="1,9007199254740992"),
        dict(holdout="5 --out target"),
        dict(out="sub/output"),
        dict(frames="state"),
        dict(extra=True),
    ]:
        with pytest.raises(ValueError):
            wb.plan(recipe(src.name, **update), tmp_path)


def test_ordered_camera_plan_and_scaled_framing(tmp_path):
    pytest.importorskip("mujoco")
    r = dict(
        schema=wb.SCHEMA,
        operation="collect",
        backend="mujoco",
        out="robot",
        steps=10,
        task="push",
        cameras=["wrist", "top"],
    )
    assert command(wb.plan(r, tmp_path), tmp_path)[-4:-2] == [
        "--camera=wrist",
        "--camera=top",
    ]
    for names in [[], ["wrist", "wrist"], ["not-present"]]:
        with pytest.raises(ValueError):
            wb.plan(dict(r, cameras=names), tmp_path)
    wb.execute(r, tmp_path)
    (item,) = wb.catalog(tmp_path)
    assert [v["id"] for v in item["cameras"]] == r["cameras"]
    r = dict(
        schema=wb.SCHEMA,
        operation="render",
        source="robot",
        out="images",
        render_preset="auto",
        cameras=["top", "wrist"],
        width=160,
    )
    p = wb.plan(r, tmp_path)
    assert p["plan"]["mode"] == "reuse"
    assert p["plan"]["sizes"]["wrist"] == [160, 120]
    assert wb.framing(dict(recipe=r, camera="top"), tmp_path)["resolution"] == [
        160,
        120,
    ]
    args = command(p, tmp_path)
    assert args[-6:] == ["--camera", "top", "--camera", "wrist", "--width", "160"]
    preview = wb.plan(dict(r, render_preset="preview"), tmp_path)
    assert preview["plan"]["mode"] == "preview"
    argv = command(preview, tmp_path)
    assert argv[argv.index("--preset") + 1] == "preview"
    for changes in (dict(cameras=["top", "top"]), dict(width=0), dict(width=4097)):
        with pytest.raises(ValueError):
            wb.plan(dict(r, **changes), tmp_path)
    assert not (tmp_path / "images").exists()


@pytest.mark.parametrize("variant", ["desk", "panda", "bench"])
@pytest.mark.parametrize(
    ("mode", "preset"), [("reuse", "compact"), ("parallel", "batch")]
)
def test_isaac_capture_plan_and_handoff(tmp_path, monkeypatch, variant, mode, preset):
    """Verify the control plane without launching Kit or claiming GPU measurements."""
    from sim2hand import workflow

    config = {"preset": "minimal", "preview_fps": 0}
    r = dict(
        schema=wb.SCHEMA,
        operation="collect",
        backend="isaac",
        variant=variant,
        out="pilot",
        width=640,
        config=config,
        cameras=["right", "high"],
        finish=mode,
    )
    p = wb.plan(r, tmp_path)
    args = command(p, tmp_path)
    assert args[args.index("--preset") + 1] == preset
    assert [args[i + 1] for i, k in enumerate(args) if k == "--camera"] == r["cameras"]
    assert "--live" not in args and "--save-preview" not in args
    assert args.count("--width") == 1
    assert wb.plan(p["recipe"], tmp_path) == p
    for update in (
        dict(config=dict(config, cameras={"high": "live"})),
        dict(config=dict(config, consumers={"right": ["policy"]})),
        dict(config={"preset": "low-vram"}),
        dict(save_preview=True),
        dict(cameras=[]),
        dict(cameras=["left", "left"]),
        dict(finish="bad"),
    ):
        with pytest.raises(ValueError):
            wb.plan(dict(r, **update), tmp_path)
    with pytest.raises(ValueError):
        wb.plan({k: v for k, v in r.items() if k != "finish"}, tmp_path)
    assert not (tmp_path / "pilot").exists()

    def stub(out, **options):
        assert options["finish"] == mode
        assert options["names"] == r["cameras"]
        assert options["width"] == 640 and options["variant"] == variant
        assert (
            options["config"].preset == "minimal" and not options["config"].preview_fps
        )
        cpu_demo(out / "rgb")
        return dict(
            device_peak_mib=None, result=dict(training_products=[], success=True)
        )

    monkeypatch.setattr(workflow, "collect", stub)
    result = wb.execute(r, tmp_path)
    assert result["episode"] == "pilot/rgb"
    assert result["summary"]["frames"] == 60
