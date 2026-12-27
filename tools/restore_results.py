"""Restore the large, optional measurements from a matching GitHub release.

Only the exact archives and players named by this checkout are read. Their
SHA-256 digests come from the checkout, not the archive. No code is extracted.
"""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from release import ROOT, must, package_version, sources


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
    prefix = f"Sim2Hand-{package_version()}/"
    with ZipFile(bundle) as z:
        must(len(z.namelist()) == len(set(z.namelist())), "Duplicate member")
        # Validate all requested members before writing the first one.
        checked_data = {}
        for target, expected in pending.items():
            member = prefix + target.relative_to(root).as_posix()
            must(z.getinfo(member).file_size < 128 * 1024**2, "Unexpected member size")
            data = z.read(member)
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
