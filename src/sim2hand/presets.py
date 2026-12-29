"""Ready-to-edit Studio recipes. Loading a preset never imports a simulator."""

import json
from pathlib import Path


def setups():
    """Return a fresh set of recipes so callers can edit their own copy."""
    path = Path(__file__).with_name("profiles") / "setups.json"
    return json.loads(path.read_text(encoding="utf-8"))
