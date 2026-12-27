"""Package a compatible scene from explicitly supplied asset roots for local use."""

import argparse
from pathlib import Path
from sim2hand.adapters.isaac.assets import materialize

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("episode", type=Path)
    for key in ("project", "datalib", "vendor", "mdl", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    data = materialize(**vars(p.parse_args()))
    print(data["stage"], len(data["files"]), "verified dependencies")
