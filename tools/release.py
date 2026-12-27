"""Build a pure Python wheel and a self-contained public source + evidence archive.

Run from a Python environment with pip, wheel and setuptools>=77 available.
Only explicitly allowed source trees and public artifacts enter the build.
"""

from __future__ import annotations

import argparse
import base64
import ast
from email.parser import BytesParser
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_STORED, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    ".gitattributes",
    ".gitignore",
    "README.md",
    "README.zh-CN.md",
    "CITATION.cff",
    "LICENSE",
    "CONTRIBUTING.md",
    "PROJECT_STATUS.md",
    "pyproject.toml",
)
TREES = {
    "src/sim2hand": {".py", ".html", ".js", ".json", ".svg", ".css", ".jpg"},
    "tools": {".py", ".html"},
    "tests": {".py"},
    "examples": {".py", ".json", ".md", ".diff"},
}
GUIDES = (
    "handover.md",
    "research.md",
    "benchmarks.md",
    "integration.md",
    "reuse.md",
    "preflight.md",
    "portable.md",
    "study.md",
)
MEDIA = (
    "mark.svg",
    "logo.svg",
    "logo-dark.svg",
    "preview.gif",
    "preview.png",
    "studio.png",
    "studio.zh-CN.png",
    "performance.svg",
    "performance.zh-CN.svg",
    "Handover.mp4",
    "Wrist.mp4",
    "Stack.mp4",
    "PickPlaceCan.mp4",
    "TwoArmLift.mp4",
    "tasks.json",
)
RESULTS = (
    "SHA256SUMS",
    "measurements.zip",
    "calibration.zip",
    "calibration.json",
    "report.html",
    "summary.json",
    "attempts.csv",
    "cost.svg",
    "control.svg",
    "memory.svg",
)
SHORT = (
    "showcase.html",
    "offline-1280.json",
    "offline-1280.zip",
    "desk-sample.zip",
    "mujoco.json",
    "mujoco.zip",
)
BANNED = re.compile(
    # Allow the two documented launcher examples. Reject other local drive roots.
    rb"(?i)(?:(?<![a-z0-9])(?!(?:[d]:\\isaacsim\\python\.bat|[d]:\\apps\\isaac sim)['\"])"
    rb"[a-z]:[\\/]+[a-z0-9_. -]{1,80}[\\/]|/mnt/[a-z]/[a-z0-9_. -]+/"
    rb"|/(?:home|users)/[a-z0-9_-]+/|[G]PU-[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-"
    rb"|gh[pousr]_[A-Za-z0-9]{32,}|github_pat_[a-z0-9_]{50,}"
    rb"|https?://[^/\s:@]+:[^/\s@]+@|-----BEGIN [A-Z ]*PRIVATE KEY-----|sk-[a-z0-9_-]{40,})"
)


def must(condition, message):
    if not condition:
        raise ValueError(message)


def package_version():
    tree = ast.parse((ROOT / "src/sim2hand/__init__.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__version__" for t in node.targets
        ):
            version = ast.literal_eval(node.value)
            must(bool(re.fullmatch(r"\d+\.\d+\.\d+", version)), "Invalid version")
            return version
    raise ValueError("No package version")


def sources(root, *, evidence=True):
    for name in FILES:
        yield root / name
    for tree, suffixes in TREES.items():
        for file in (root / tree).rglob("*"):
            parts = file.relative_to(root).parts
            if (
                "__pycache__" in parts
                or file.suffix in {".pyc", ".pyo"}
                or file.is_dir()
            ):
                continue
            must(
                file.suffix in suffixes
                and not any(p.startswith(".") for p in parts)
                and ".local." not in file.name,
                f"Unexpected source file {file.name}",
            )
            yield file
    docs = root / "docs"
    yield docs / "demo.html"
    yield from (docs / p for p in GUIDES)
    yield from (docs / "media" / p for p in MEDIA)
    results = docs / "results"
    portable = results / "portable"
    yield from (
        portable / p
        for p in ("summary.json", "SHA256SUMS", "timeline.svg", "acceptance.json")
    )
    reuse = results / "reuse"
    yield from (
        reuse / p
        for p in (
            "summary.json",
            "SHA256SUMS",
            "timeline.svg",
            "comparison.svg",
            "comparison.zh-CN.svg",
            "timing.svg",
            "timing.zh-CN.svg",
            "acceptance.json",
        )
    )
    if evidence:
        yield portable / "measurements.zip"
        yield reuse / "measurements.zip"
    for folder, extra in (
        (results, SHORT),
        (
            results / "panda",
            (
                "showcase.html",
                "panda-sample.zip",
                "loader.json",
                "reserve.html",
                "reserve.json",
                "reserve.zip",
            ),
        ),
    ):
        for subdir, names in (
            (folder, RESULTS + extra + ("probe.zip", "diagnosis.html")),
            (folder / "hires", RESULTS),
        ):
            for name in names:
                if evidence or not (name.endswith(".zip") or name == "showcase.html"):
                    yield subdir / name
    workflow = root / ".github/workflows/test.yml"
    if workflow.is_file():
        yield workflow


def scan(name, body, depth=0):
    """Audit payloads, including the inner members of the sample zips and wheel."""
    path = PurePosixPath(name)
    must(
        not path.is_absolute()
        and ".." not in path.parts
        and "\\" not in name
        and ":" not in name
        and not BANNED.search(name.encode("utf-8"))
        and not any(p.lower() in {".git", ".env", ".work", ".venv"} for p in path.parts)
        and depth <= 3,
        f"Invalid archive member {name}",
    )
    if path.suffix in {".zip", ".whl"}:
        with ZipFile(BytesIO(body)) as z:
            members = z.infolist()
            must(
                len(members) == len(set(z.namelist()))
                and sum(x.file_size for x in members) < 256 * 1024**2,
                f"Unexpected archive size {name}",
            )
            for member in members:
                scan(member.filename, z.read(member), depth + 1)
        return
    must(not BANNED.search(body), f"Private device, path or key pattern in {name}")


def build_wheel(stage, work, version):
    wheel_dir = work / "wheel"
    wheel_dir.mkdir()
    env = os.environ.copy()
    env.update(
        SOURCE_DATE_EPOCH="315532800",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-deps",
            "--no-index",
            "--wheel-dir",
            str(wheel_dir),
            ".",
        ],
        cwd=stage,
        env=env,
        check=True,
    )
    wheel = wheel_dir / f"sim2hand-{version}-py3-none-any.whl"
    scan(wheel.name, wheel.read_bytes())
    with ZipFile(wheel) as z:
        prefix = f"sim2hand-{version}.dist-info/"
        meta = BytesParser().parsebytes(z.read(prefix + "METADATA"))
        must(
            meta["Version"] == version and meta["License-Expression"] == "MIT",
            "Wheel metadata mismatch",
        )
        must(
            z.read(prefix + "licenses/LICENSE") == (stage / "LICENSE").read_bytes(),
            "Wheel license mismatch",
        )
        must(
            b"s2h = sim2hand.cli:main" in z.read(prefix + "entry_points.txt"),
            "Missing CLI",
        )
        expected = {
            p.relative_to(stage / "src").as_posix(): p
            for p in (stage / "src/sim2hand").rglob("*")
            if p.is_file() and p.suffix in TREES["src/sim2hand"]
        }
        must(
            set(expected) == {p for p in z.namelist() if not p.startswith(prefix)},
            "Wheel content differs from src",
        )
        for name, file in expected.items():
            must(z.read(name) == file.read_bytes(), f"Wheel is stale at {name}")
    return wheel


def standalone_demo(docs):
    """Make an offline demo, keeping its media out of the runtime wheel."""
    page = (docs / "demo.html").read_text(encoding="utf8")
    version = package_version()
    must(
        f"/releases/download/v{version}/Sim2Hand-{version}-demo.html" in page
        and f"/blob/v{version}/docs/handover.md#measured-results" in page,
        "Stale gallery links. Regenerate docs/demo.html with tools/make_readme.py.",
    )
    for name in MEDIA:
        if name.endswith(".mp4"):
            marker = f'src="media/{name}"'
            must(page.count(marker) == 1, f"Missing clip {name}")
            encoded = base64.b64encode((docs / "media" / name).read_bytes()).decode(
                "ascii"
            )
            page = page.replace(marker, f'src="data:video/mp4;base64,{encoded}"')
    episode = (docs / "results/panda/showcase.html").read_bytes()
    scan("showcase.html", episode)
    must(page.count("__EPISODE__") == 1, "Missing playback slot")
    return page.replace(
        "__EPISODE__", base64.b64encode(episode).decode("ascii")
    ).encode("utf8")


def _write_archive(archive, payload):
    name = archive.stem
    with ZipFile(archive, "w") as z:
        for rel, p in sorted(payload.items()):
            info = ZipInfo(name + "/" + rel)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = (
                ZIP_STORED
                if p.suffix in {".zip", ".whl", ".png", ".gif"}
                else ZIP_DEFLATED
            )
            z.writestr(info, p.read_bytes())
    with ZipFile(archive) as z:
        must(z.testzip() is None, "CRC failure")
        for path, src in payload.items():
            must(
                sha256(z.read(name + "/" + path)).digest()
                == sha256(src.read_bytes()).digest(),
                f"Packaging mismatch at {path}",
            )


def study_files(payload, wheel):
    """Select CPU reproduction files from the same audited build as the full bundle."""
    files = {
        path: payload[path]
        for path in (
            "CITATION.cff",
            "LICENSE",
            "examples/isaac/mixed.py",
            "examples/isaac/portable.py",
            "tools/portable_chart.py",
            "tools/portable_study.py",
            "tools/verify_portable.py",
            "tools/verify_results.py",
            "wheels/" + wheel.name,
        )
    }
    files["README.md"] = payload["docs/study.md"]
    files.update(
        {
            key: source
            for key, source in payload.items()
            if key.startswith("docs/results/reuse/")
        }
    )
    must("docs/results/reuse/measurements.zip" in files, "Missing compact measurements")
    return files


def release(out):
    out = out.resolve()
    version = package_version()
    must(
        (ROOT / "docs/results/panda/panda-sample.zip").is_file(),
        f"Full release requires the measured artifacts. Run python tools/restore_results.py Sim2Hand-{version}.zip first.",
    )
    out.mkdir(exist_ok=True, parents=True)
    name = f"Sim2Hand-{version}"
    with TemporaryDirectory(dir=out) as td:
        work = Path(td)
        stage = work / name
        payload = {}
        for p in sources(ROOT):
            rel = p.relative_to(ROOT)
            must(
                p.resolve(strict=True) == p and p.is_file(),
                f"Only ordinary project files are allowed at {rel}",
            )
            body = p.read_bytes()
            scan(rel.as_posix(), body)
            payload[rel.as_posix()] = p
            if rel.parts[0] == "src" or rel.as_posix() in (
                "pyproject.toml",
                "README.md",
                "LICENSE",
            ):
                dest = stage / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(body)
        wheel = build_wheel(stage, work, version)
        payload["wheels/" + wheel.name] = wheel
        archive = work / (name + ".zip")
        _write_archive(archive, payload)
        study = work / (name + "-study.zip")
        _write_archive(study, study_files(payload, wheel))
        player = work / (name + "-demo.html")
        player.write_bytes(standalone_demo(ROOT / "docs"))
        scan(player.name, player.read_bytes())
        manifest = work / "SHA256SUMS"
        manifest.write_text(
            "".join(
                sha256(p.read_bytes()).hexdigest() + "  " + p.name + "\n"
                for p in [wheel, archive, study, player]
            ),
            encoding="ascii",
            newline="\n",
        )
        for item in [wheel, archive, study, player, manifest]:
            print(item.name, item.stat().st_size, "bytes")
            os.replace(item, out / item.name)
        print(len(payload), "public files checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    release(**vars(parser.parse_args()))
