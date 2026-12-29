"""The gallery, Studio and CLI should agree without loading a simulator."""

import builtins
import json
from pathlib import Path

import pytest

from sim2hand.cli import main
from sim2hand.pages import page_template
from sim2hand.task_search import find, index


def test_search_uses_one_catalog(monkeypatch):
    original = builtins.__import__

    def no_sim(name, *args, **kwargs):
        if name.split(".")[0] in {
            "gymnasium",
            "gymnasium_robotics",
            "isaacsim",
            "mujoco",
            "robosuite",
            "dm_control",
        }:
            raise AssertionError(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_sim)
    entries = index()
    assert len(entries) == 30
    page = page_template("studio")
    assert json.loads(page.split('id="taskIndex">')[1].split("</script>")[0]) == entries
    series = Path(__file__).resolve().parents[1] / "docs/media/tasks/series.js"
    text = series.read_text(encoding="utf-8")
    videos = json.loads(
        text.removeprefix("const S2H_SERIES = ").strip().removesuffix(";")
    )
    assert {
        ("panda" if k == "Handover" else k): v["search"] for k, v in videos.items()
    } == entries
    assert list(find("无人机")) == ["flight"]
    assert list(find("pAnDA   WRIST")) == ["Stack", "TwoArmLift", "PickPlaceCan"]
    assert list(find("ＤＲＯＮＥ")) == ["flight"]
    assert list(find("dm-control")) == [
        "ball_in_cup-catch",
        "finger-spin",
        "cheetah-run",
        "fish-swim",
    ]
    assert list(find("双臂")) == ["TwoArmLift"]
    assert len(find("mujoco")) == 27 and len(find("built-in")) == 12
    assert find("<script>") == {}
    with pytest.raises(ValueError):
        find("  --  ")


def test_cli_search_lists_only_and_preserves_the_json_schema(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    assert main(["example", "--find", "shadow hand", "--json"]) == 0
    hits = json.loads(capsys.readouterr().out)
    assert list(hits) == ["HandReach-v3"] and hits["HandReach-v3"]["cameras"] == [
        "palm",
        "tips",
    ]
    assert main(["example", "--find", "panda wrist"]) == 0
    assert "s2h example Stack" in capsys.readouterr().out
    assert main(["example", "--find", "no-such-task"]) == 0
    assert "No matching" in capsys.readouterr().out
    assert main(["example", "--find", "no-such-task", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {}
    assert main(["example", "push", "--find", "push"]) != 0
    assert not (tmp_path / "runs").exists()
