"""The website, command line and Studio share the same starter recipes."""

import json
from pathlib import Path
import re

import pytest

from sim2hand.cli import main
from sim2hand.presets import setups
from sim2hand.workbench import plan


def test_presets_are_independent():
    original = setups()["flight-rig"]["recipe"]
    original["cameras"].clear()
    assert setups()["flight-rig"]["recipe"]["cameras"] == ["pilot", "chase", "overview"]


def test_offline_recipes_match_distribution():
    page = Path(__file__).resolve().parents[1] / "docs" / "index.html"
    text = page.read_text(encoding="utf-8")
    data = re.search(r'id="starterPresets">(.*?)</script>', text, re.S)
    assert data and json.loads(data.group(1)) == setups()


@pytest.mark.parametrize("name", setups())
def test_preset_plan_only(name, tmp_path, capsys):
    recipe = setups()[name]["recipe"]
    root = tmp_path / "runs"
    args = ["launch", "--plan-only", "--root", str(root), "--preset", name]
    assert main(args) == 0
    ready = json.loads(capsys.readouterr().out)
    assert ready["recipe"] == plan(recipe, root)["recipe"]
    assert ready["recipe"]["out"] == name
    assert not (root / name).exists()
    assert main([*args, "--out", "custom"]) == 0
    assert json.loads(capsys.readouterr().out)["recipe"]["out"] == "custom"


def test_launch_prevents_collisions_and_escape(tmp_path, capsys):
    assert main(["launch", "--list"]) == 0
    listed = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in listed] == list(setups())
    args = ["launch", "--root", str(tmp_path), "--preset", "cpu-check"]
    assert main([*args, "--out", "../escape"]) == 1
    assert main(args) == 0
    assert (tmp_path / "cpu-check").is_dir()
    assert main(args) == 1
    assert main([*args, "--out", "another"]) == 0
    with pytest.raises(SystemExit):
        main([*args, "also.json"])
