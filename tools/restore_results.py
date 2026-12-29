"""Restore the large, optional measurements from a matching GitHub release.

Only the exact archives and players named by this checkout are read. Their
SHA-256 digests come from the checkout, not the archive. No code is extracted.
"""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from release import ROOT, must, package_version, player_page, sources

PREVIOUS_PLAYERS = {
    "docs/results/showcase.html": "c01e2c3317b2d92a9b54b33efae312fb7fb636726aab5b7df5ef7c77aca0a31e",
    "docs/results/panda/showcase.html": "fc1f6cc9ee8462b8c14831e32935c7c9af99223c09363a009e968493621e28d7",
}


def current_player(raw, name):
    """Reuse only a pinned episode's recorded payload with this checkout's player."""
    must(
        sha256(raw).hexdigest() == PREVIOUS_PLAYERS.get(name),
        f"Checksum mismatch for {name}",
    )
    return player_page(raw)


def restore(bundle, root=ROOT):
    checked = set(sources(root, evidence=False))
    pending = {}
    base = root / "docs/results"
    for path in sorted(set(sources(root)) - checked):
        must(
            path.resolve().is_relative_to(base.resolve()) and path.resolve() == path,
            f"Unexpected destination for {path.name}",
        )
        sums = (path.parent / "SHA256SUMS").read_text(encoding="utf-8")
        matches = [
            line.split("  ", 1)[0]
            for line in sums.splitlines()
            if line.endswith("  " + path.name)
        ]
        must(len(matches) == 1, f"No unique checksum for {path.name}")
        if path.exists():
            must(
                sha256(path.read_bytes()).hexdigest() == matches[0],
                f"Local copy differs at {path}. Choose a fresh checkout.",
            )
            continue
        pending[path] = matches[0]
    with ZipFile(bundle) as z:
        prefix = f"Sim2Hand-{package_version()}/"
        # The measured archives are unchanged. The two player templates use
        # the current text, with the original recorded payloads.
        if not any(name.startswith(prefix) for name in z.namelist()):
            prefix = "Sim2Hand-1.2.0/"
        must(len(z.namelist()) == len(set(z.namelist())), "Duplicate member")
        # Validate all requested members before writing the first one.
        checked_data = {}
        for target, expected in pending.items():
            name = target.relative_to(root).as_posix()
            member = prefix + name
            must(z.getinfo(member).file_size < 128 * 1024**2, "Unexpected member size")
            data = z.read(member)
            if prefix == "Sim2Hand-1.2.0/" and name in PREVIOUS_PLAYERS:
                data = current_player(data, name)
            must(
                sha256(data).hexdigest() == expected, f"Checksum mismatch for {member}"
            )
            checked_data[target] = data
        for target, data in checked_data.items():
            with target.open("xb") as stream:
                stream.write(data)
    print("Restored", len(pending), "verified evidence files.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bundle", type=Path, help="Sim2Hand-<version>.zip from Releases")
    restore(p.parse_args().bundle)
