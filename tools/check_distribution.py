"""Install a built wheel in a new isolated environment and check the bundled example."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile


def study_root(root, wheel, work):
    """Check the standalone study with the installed wheel and only its own files."""
    if __package__:
        from .release import package_version, sources, study_files
    else:
        from release import package_version, sources, study_files

    archive = wheel.with_name(f"Sim2Hand-{package_version()}-study.zip")
    if not archive.exists():
        return root
    payload = {p.relative_to(root).as_posix(): p for p in sources(root)}
    payload["wheels/" + wheel.name] = wheel
    expected = study_files(payload, wheel)
    dest = work / archive.stem
    with ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(archive.stem + "/" + k for k in expected):
            raise ValueError("Unexpected study archive contents")
        for name, source in expected.items():
            item = z.getinfo(archive.stem + "/" + name)
            expected_bytes = source.read_bytes()
            if item.file_size != len(expected_bytes) or z.read(item) != expected_bytes:
                raise ValueError("Study archive differs at " + name)
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(expected_bytes)
    print("Standalone study contents verified", archive.name, flush=True)
    return dest


def check(wheel, work, wheelhouse=None, uv=False):
    root = Path(__file__).resolve().parents[1]
    wheel = wheel.resolve(strict=True)
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "PYTHONPATH",
            "PYTHONHOME",
            "VIRTUAL_ENV",
            "CONDA_PREFIX",
            "S2H_ISAAC_PYTHON",
            "ISAAC_PATH",
            "S2H_IDLE_DESKTOP_CLIENTS",
            "S2H_GRAPHICS",
        }
    }
    env.update(
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
    )
    venv = work / "isolated"
    bin_dir = venv / ("Scripts" if os.name == "nt" else "bin")
    python = bin_dir / ("python.exe" if os.name == "nt" else "python")
    cli = bin_dir / ("s2h.exe" if os.name == "nt" else "s2h")

    def run(*cmd, quiet=False, extra=None, expected=0):
        p = subprocess.run(
            [str(c) for c in cmd],
            env={**env, **(extra or {})},
            cwd=work,
            stdout=subprocess.PIPE if quiet else None,
        )
        if p.returncode != expected:
            if p.stdout:
                print(p.stdout.decode("utf8", errors="replace")[-1200:])
            raise RuntimeError(
                f"Expected exit {expected}, got {p.returncode} from {cmd[:2]}"
            )
        return p.stdout

    started = perf_counter()
    options = ["--without-pip"] if (uv or wheelhouse) else []
    run(sys.executable, "-m", "venv", "--copies", *options, venv)
    created = perf_counter()

    def install(*packages):
        if uv:
            run("uv", "pip", "install", "--offline", "--python", python, *packages)
        elif wheelhouse:
            wh = wheelhouse.resolve(strict=True)
            run(
                python,
                "-m",
                "pip",
                "install",
                "--no-compile",
                "--no-index",
                "--find-links",
                wh,
                *packages,
                extra={"PYTHONPATH": str(next(wh.glob("pip-*.whl")))},
            )
        else:
            run(python, "-m", "pip", "install", *packages)

    install(wheel)
    installed = perf_counter()
    run(
        python,
        "-c",
        "from pathlib import Path;import sys,sim2hand,importlib.util as u;"
        "assert Path(sim2hand.__file__).resolve().is_relative_to(Path(sys.prefix).resolve());"
        "assert not any(u.find_spec(m) for m in ['PIL','psutil','torch','mujoco','isaacsim','lerobot','robosuite']);"
        "print(sys.version,sim2hand.__file__)",
    )
    name = work / "首次 调试"
    micrave = bin_dir / ("micrave.exe" if os.name == "nt" else "micrave")
    cpu = json.loads(run(micrave, "--json", "--no-gpu", quiet=True))
    if cpu["device_count"] or cpu["gpu_percent"] is not None:
        raise RuntimeError("Micrave unexpectedly sampled a GPU")
    run(cli, "launch", "--list")
    run(cli, "launch", "--preset", "panda-light", "--plan-only", quiet=True)
    run(cli, "demo", "--backend", "cpu", "--out", name)
    split = work / "window-batch"
    run(cli, "windows", name, "--image-history", "--out", split)
    summary = json.loads((split / "windows.json").read_bytes())
    if summary["train"] != 55 or not summary["image_history"]:
        raise RuntimeError("Incorrect sampled history count")
    run(
        cli,
        "inspect",
        name,
        "--html",
        name / "report.html",
        "--json",
        name / "report.json",
        quiet=True,
    )
    summary = json.loads((name / "report.json").read_text(encoding="utf-8"))
    if summary["frames"] != 60 or summary["controls"] != 180:
        raise RuntimeError("Wrong CPU counts")
    print(
        "First run",
        json.dumps(
            dict(
                source="wheelhouse" if wheelhouse else "uv offline" if uv else "pip",
                python=sys.version.split()[0],
                environment_s=round(created - started, 3),
                install_s=round(installed - created, 3),
                verify_import_demo_inspect_s=round(perf_counter() - installed, 3),
            )
        ),
        flush=True,
    )
    run(cli, "validate", name / "counterexample", quiet=True, expected=1)
    starter = work / "新建 项目"
    run(cli, "init", "--out", starter)
    for file in ("isaac.py", "mujoco.py", "README.md", "cameras.json"):
        if not (starter / file).is_file():
            raise RuntimeError(f"Missing starter file {file}")
    cameras = starter / "cameras.json"
    original = cameras.read_bytes()
    plan = json.loads(
        run(
            cli,
            "preflight",
            cameras,
            "--mount",
            "pusher",
            "--input",
            "tool",
            "--json",
            quiet=True,
        )
    )
    if (
        not plan["ok"]
        or plan["deferred"] != ["overview"]
        or plan["host_inputs"] != ["tool"]
        or cameras.read_bytes() != original
    ):
        raise RuntimeError("Starter preflight changed the file or lost a live input")
    run(cli, "preflight", cameras, "--mount", "missing", quiet=True, expected=2)
    results = root / "docs/results"
    run(python, root / "tools/verify_results.py", results)
    run(python, root / "tools/verify_portable.py", quiet=True)
    study = study_root(root, wheel, work)
    run(
        python,
        study / "tools/verify_portable.py",
        "--results",
        study / "docs/results/reuse",
        "--check-source",
        quiet=True,
    )
    for name in ("compact", "headless"):
        run(
            python,
            study / "tools/compact_study.py",
            study / "docs/results" / name,
            "--verify",
        )
    install("pytest>=7", "Pillow>=10")
    run(python, root / "tools/check_reserve.py", results / "panda")

    def norm(file):
        return file.read_text(encoding="utf-8").replace("\r\n", "\n")

    for variant, directory, count in (
        ("desk", results, 35),
        ("panda", results / "panda", 100),
    ):
        for size in (directory, directory / "hires"):
            run(python, root / "tools/check_visual.py", size / "calibration.zip")
        sample = directory / f"{variant}-sample.zip"
        dest = work / ("sample-" + variant)
        with ZipFile(sample) as z:
            if (
                len(z.namelist()) != len(set(z.namelist()))
                or sum(f.file_size for f in z.infolist()) > 128 * 1024**2
            ):
                raise ValueError("Unexpected sample archive")
            for f in z.namelist():
                if (
                    not (dest / f).resolve().is_relative_to(dest)
                    or not f.startswith((variant + "/", "rgb/"))
                    or "\\" in f
                    or ".." in f.split("/")
                    or ":" in f
                ):
                    raise ValueError("Unexpected sample path")
            z.extractall(dest)
        report_path = dest / "validation.json"
        run(
            cli,
            "validate",
            dest / "rgb",
            "--json",
            report_path,
            "--html",
            dest / "inspection.html",
            quiet=True,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["frames"] != count or report["decoded"] != 3 * count:
            raise RuntimeError("Unexpected image counts")
        preview = json.loads(
            run(cli, "export", dest / "rgb", "--check-only", quiet=True)
        )
        if not (
            preview["loader_verified"] is False
            and preview["episode_lengths"] == [count - 1]
            and preview["rgb_images"] == 3 * (count - 1)
            and preview["omitted_terminal"] == 1
        ):
            raise RuntimeError("Unexpected training pair count")
        run(cli, "showcase", dest / variant, dest / "rgb", "--out", dest / "play.html")
        if norm(dest / "play.html") != norm(directory / "showcase.html"):
            raise RuntimeError("Packaged demonstration could not be reproduced")
    run(
        python,
        "-B",
        "-m",
        "pytest",
        root / "tests",
        "-q",
        "--tb=short",
        "-p",
        "no:cacheprovider",
    )
    print(
        "Verified from",
        work,
        "wheel SHA256",
        sha256(wheel.read_bytes()).hexdigest(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wheel", type=Path)
    p.add_argument(
        "work",
        type=Path,
        nargs="?",
        help="Keep the test installation in a NEW directory. Omit to clean up automatically.",
    )
    tools = p.add_mutually_exclusive_group()
    tools.add_argument(
        "--wheelhouse", type=Path, help="Local offline dependencies, including pip"
    )
    tools.add_argument(
        "--uv", action="store_true", help="Use local uv cache in offline mode"
    )
    args = p.parse_args()
    if args.work is None:
        with TemporaryDirectory(prefix="s2h-install-") as tmp:
            args.work = Path(tmp) / "wheel test"
            check(**vars(args))
    else:
        check(**vars(args))
