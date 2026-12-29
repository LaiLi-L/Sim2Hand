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
import json
import os
from pathlib import Path, PurePosixPath
import re
import runpy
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
MJCF = {"slalom.xml", "flight.xml", "crane.xml"}
TREES = {
    "src/sim2hand": {".py", ".html", ".js", ".json", ".svg", ".css", ".jpg", ".webp"},
    "tools": {".py", ".html"},
    "tests": {".py"},
    "examples": {".py", ".json", ".md", ".diff"},
}
GUIDES = (
    ".nojekyll",
    "index.html",
    "home.js",
    "home.css",
    "windows.md",
    "micrave.md",
    "presets.md",
    "compatibility.md",
    "toolkit.md",
    "toolkit.zh-CN.md",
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
    "hero-isaac.webp",
    "social.jpg",
    "hero-mujoco.webp",
    "micrave.svg",
    "controls.png",
    "controls.zh-CN.png",
    "inspect.png",
    "inspect.zh-CN.png",
    "mark.svg",
    "logo.svg",
    "logo-dark.svg",
    "preview.gif",
    "preview.png",
    "studio.png",
    "studio.zh-CN.png",
    "chooser.png",
    "chooser.zh-CN.png",
    "performance.svg",
    "performance.zh-CN.svg",
    "performance-headless.svg",
    "performance-headless.zh-CN.svg",
    "Handover.mp4",
    "Wrist.mp4",
    "Stack.mp4",
    "PickPlaceCan.mp4",
    "TwoArmLift.mp4",
    "tasks.json",
    "tasks/native.json",
    "tasks/series.js",
    "tasks/measure.html",
    "tasks/paths.html",
    "tasks/contacts.html",
    "tasks/reach-gap.svg",
    "tasks/handover-contacts.svg",
    "tasks/measure-rgb.webp",
    "tasks/measure-depth.webp",
    "tasks/measure-bodies.webp",
    "tasks/gym.json",
    "tasks/Reacher-v5.jpg",
    "tasks/Reacher-v5-top.mp4",
    "tasks/Reacher-v5-detail.mp4",
    "tasks/InvertedDoublePendulum-v5.jpg",
    "tasks/InvertedDoublePendulum-v5-front.mp4",
    "tasks/InvertedDoublePendulum-v5-detail.mp4",
    "tasks/Swimmer-v5.jpg",
    "tasks/Swimmer-v5-overview.mp4",
    "tasks/Swimmer-v5-track.mp4",
    "tasks/robotics.json",
    "tasks/FetchPickAndPlace-v4.jpg",
    "tasks/FetchPickAndPlace-v4-front.mp4",
    "tasks/FetchPickAndPlace-v4-detail.mp4",
    "tasks/FetchReach-v4.jpg",
    "tasks/FetchReach-v4-front.mp4",
    "tasks/FetchReach-v4-detail.mp4",
    "tasks/FetchPush-v4.jpg",
    "tasks/FetchPush-v4-table.mp4",
    "tasks/FetchPush-v4-edge.mp4",
    "tasks/FetchSlide-v4.jpg",
    "tasks/FetchSlide-v4-side.mp4",
    "tasks/FetchSlide-v4-top.mp4",
    "tasks/HandReach-v3.jpg",
    "tasks/HandReach-v3-palm.mp4",
    "tasks/HandReach-v3-tips.mp4",
    "tasks/control.json",
    "tasks/ball_in_cup-catch.jpg",
    "tasks/ball_in_cup-catch-front.mp4",
    "tasks/ball_in_cup-catch-oblique.mp4",
    "tasks/finger-spin.jpg",
    "tasks/finger-spin-front.mp4",
    "tasks/finger-spin-oblique.mp4",
    "tasks/cheetah-run.jpg",
    "tasks/cheetah-run-side.mp4",
    "tasks/cheetah-run-back.mp4",
    "tasks/fish-swim.jpg",
    "tasks/fish-swim-reef.mp4",
    "tasks/fish-swim-above.mp4",
    "tasks/Handover.jpg",
    "tasks/PickPlaceCan.jpg",
    "tasks/Stack.jpg",
    "tasks/TwoArmLift.jpg",
    "tasks/desk.jpg",
    "tasks/desk-high.mp4",
    "tasks/desk-left.mp4",
    "tasks/desk-right.mp4",
    "tasks/Stack-wrist.mp4",
    "tasks/PickPlaceCan-wrist.mp4",
    "tasks/TwoArmLift-wrist.mp4",
    "tasks/tower.jpg",
    "tasks/tower-front.mp4",
    "tasks/tower-detail.mp4",
    "tasks/insert.jpg",
    "tasks/insert-overview.mp4",
    "tasks/insert-wrist.mp4",
    "tasks/catch.jpg",
    "tasks/catch-overview.mp4",
    "tasks/catch-basket.mp4",
    "tasks/orbit.jpg",
    "tasks/orbit-overview.mp4",
    "tasks/orbit-board.mp4",
    "tasks/slalom.jpg",
    "tasks/slalom-overview.mp4",
    "tasks/slalom-chase.mp4",
    "tasks/slalom-bumper.mp4",
    "tasks/flight.jpg",
    "tasks/flight-overview.mp4",
    "tasks/flight-chase.mp4",
    "tasks/flight-pilot.mp4",
    "tasks/crane.jpg",
    "tasks/crane-overview.mp4",
    "tasks/crane-carriage.mp4",
    "tasks/flywheel.jpg",
    "tasks/flywheel-overview.mp4",
    "tasks/flywheel-face.mp4",
    "tasks/dial.jpg",
    "tasks/dial-overview.mp4",
    "tasks/dial-top.mp4",
    "tasks/tilt.jpg",
    "tasks/tilt-overview.mp4",
    "tasks/tilt-board.mp4",
    "tasks/relay.jpg",
    "tasks/relay-overview.mp4",
    "tasks/relay-finish.mp4",
    "tasks/reach.jpg",
    "tasks/reach-overview.mp4",
    "tasks/reach-top.mp4",
    "tasks/push.jpg",
    "tasks/push-overview.mp4",
    "tasks/push-wrist.mp4",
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
                (
                    file.suffix in suffixes
                    or (
                        file.parent == root / "src/sim2hand/mj/assets"
                        and file.name in MJCF
                    )
                )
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
    for study in ("compact", "headless"):
        yield from (
            results / study / name
            for name in ("trials.json", "timings.npz", "frames.csv")
        )
    portable = results / "portable"
    yield from (
        portable / p
        for p in ("summary.json", "SHA256SUMS", "timeline.svg", "acceptance.json")
    )
    reuse = results / "reuse"
    yield reuse / "measurement-source.zip"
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
                if evidence or not name.endswith(".zip"):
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
    if path.suffix in {".zip", ".whl", ".npz"}:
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
            if p.is_file() and (p.suffix in TREES["src/sim2hand"] or p.name in MJCF)
        }
        must(
            set(expected) == {p for p in z.namelist() if not p.startswith(prefix)},
            "Wheel content differs from src",
        )
        for name, file in expected.items():
            must(z.read(name) == file.read_bytes(), f"Wheel is stale at {name}")
    return wheel


def player_page(raw):
    """Rebuild a sample with local assets, reusing only its recorded data."""
    marker = b'<script id="data" type="application/json">'
    must(raw.count(marker) == 1, "Expected one embedded episode")
    payload, end, _ = raw.split(marker, 1)[1].partition(b"</script>")
    must(end and b"<" not in payload, "Invalid embedded episode")
    pages = runpy.run_path(str(ROOT / "src/sim2hand/pages.py"))
    page = pages["page_template"]("showcase")
    return page.replace("__PAYLOAD__", payload.strip().decode("utf-8")).encode()


def standalone_demo(docs):
    """One offline project page, with a single copy of each video."""
    page = (docs / "index.html").read_text(encoding="utf8")
    script = (docs / "home.js").read_text(encoding="utf8")
    script = (docs / "media/tasks/series.js").read_text(encoding="utf8") + "\n" + script
    css = (docs / "home.css").read_text(encoding="utf8")
    study = (docs / "demo.html").read_bytes()
    version = package_version()
    must(f"v{version}</span>" in page, "Update the project page version")
    must(study.count(b"__EPISODE__") == 1, "Missing playback slot")
    must("</script" not in script and "</style" not in css, "Unsafe inline page asset")
    episode = (docs / "results/panda/showcase.html").read_bytes()
    scan("showcase.html", episode)

    def encode(body):
        return base64.b64encode(body).decode("ascii")

    assets = dict(study=encode(study), episode=encode(episode))
    types = {
        ".html": "text/html",
        ".mp4": "video/mp4",
        ".jpg": "image/jpeg",
        ".webp": "image/webp",
        ".png": "image/png",
        ".svg": "image/svg+xml",
    }
    for name in MEDIA:
        suffix = Path(name).suffix
        if (
            suffix not in types
            or name in {"preview.png", "social.jpg", "logo-dark.svg"}
            or name.startswith("performance")
        ):
            continue
        path = "media/" + name
        assets[path] = (
            "data:" + types[suffix] + ";base64," + encode((docs / path).read_bytes())
        )
    page = page.replace(
        'href="media/mark.svg"', 'href="' + assets.pop("media/mark.svg") + '"'
    )
    page = page.replace('<script src="media/tasks/series.js" defer></script>', "")
    page = page.replace('src="media/', 'data-asset="media/')
    page = page.replace(
        '<link rel="stylesheet" href="home.css">', f"<style>{css}</style>"
    )
    page = page.replace('<script src="home.js" defer></script>', "")
    # Keep the initial JSON parse small. Each inert script stores one asset
    # and the player requests only the selected views.
    slots = {name: f"asset-{i}" for i, name in enumerate(assets)}
    packed = (
        '<script id="bundle" type="application/json">'
        + json.dumps(slots, separators=(",", ":"))
        + "</script>"
        + "".join(
            f'<script id="{slots[name]}" type="application/octet-stream">{value}</script>'
            for name, value in assets.items()
        )
    )
    return page.replace("</body>", packed + f"<script>{script}</script></body>").encode(
        "utf8"
    )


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
            "tools/compact_study.py",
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
            if key.startswith(
                (
                    "docs/results/reuse/",
                    "docs/results/compact/",
                    "docs/results/headless/",
                )
            )
        }
    )
    must("docs/results/reuse/measurements.zip" in files, "Missing compact measurements")
    return files


def release(out, *, samples=None):
    out = out.resolve()
    version = package_version()
    must(
        (ROOT / "docs/results/panda/panda-sample.zip").is_file(),
        "Restore the measured artifacts with python tools/restore_results.py Sim2Hand-1.3.1.zip first.",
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
            if rel.parts[0] == "docs" and rel.name == "showcase.html":
                must(player_page(body) == body, f"Stale sample player at {rel}")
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
        assets = [wheel, archive, study, player]
        if samples is not None:
            sys.path.insert(0, str(ROOT / "src"))
            from build_samples import build

            lab = work / (name + "-samples.zip")
            build(samples, lab)
            scan(lab.name, lab.read_bytes())
            assets.append(lab)
        manifest = work / "SHA256SUMS"
        manifest.write_text(
            "".join(
                sha256(p.read_bytes()).hexdigest() + "  " + p.name + "\n"
                for p in assets
            ),
            encoding="ascii",
            newline="\n",
        )
        for item in [*assets, manifest]:
            print(item.name, item.stat().st_size, "bytes")
            os.replace(item, out / item.name)
        print(len(payload), "public files checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    parser.add_argument(
        "--samples",
        type=Path,
        help="Include an offline lab from the extracted sample pack",
    )
    release(**vars(parser.parse_args()))
