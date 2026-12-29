"""Cheap preflight. Never import Kit or allocate a GPU for static checks."""

import csv
from importlib.util import find_spec
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


_LAUNCHER = "python.bat" if os.name == "nt" else "python.sh"


def _launcher(entry, *, directory):
    """Inspect one trusted location. Never look on PATH or start Python to test it."""
    try:
        # Resolving bin/python symlinks can silently leave a virtual environment.
        path = Path(entry).expanduser().absolute()
        if not path.exists():
            return None, "missing"
        if directory or path.is_dir():
            path /= _LAUNCHER
            if not path.is_file():
                return None, "launcher_missing"
        name = path.name.lower()
        suffix = path.suffix.lower()
        if (
            not path.is_file()
            or name in ("kit", "kit.exe", "isaacsim", "isaacsim.exe", "isaac-sim")
            or name.startswith("isaac-sim.")
        ):
            return None, "invalid"
        if os.name == "nt":
            if suffix == ".sh":
                return None, "wrong_platform"
            if suffix not in (".bat", ".cmd", ".exe"):
                return None, "invalid"
        elif suffix in (".bat", ".cmd", ".exe"):
            return None, "wrong_platform"
        elif not os.access(path, os.X_OK):
            return None, "not_executable"
        return path, None
    except (OSError, RuntimeError, ValueError):
        return None, "invalid"


def _selection(explicit):
    """A broken user setting must never silently select a different installation."""
    options = (
        ("--isaac-python", explicit),
        ("S2H_ISAAC_PYTHON", os.getenv("S2H_ISAAC_PYTHON") or None),
        ("ISAAC_PATH", os.getenv("ISAAC_PATH") or None),
    )
    for source, value in options:
        if value is not None:
            entry = os.fspath(value)
            if os.name == "nt" and len(entry) >= 2 and entry[0] == entry[-1] == '"':
                entry = entry[1:-1]  # Quotes copied from Windows Explorer.
            if not entry.strip():
                return None, source, entry, "invalid"
            path, error = _launcher(entry, directory=source == "ISAAC_PATH")
            return path, source, entry, error
    return None, None, None, "not_configured"


def interpreter(explicit=None):
    return _selection(explicit)[0]


def check_batch_paths(exe, *paths):
    """Keep static checks and the actual Windows batch invocation in sync."""
    if os.name == "nt" and str(exe).lower().endswith((".bat", ".cmd")):
        for path in (exe, *paths):
            if any(c in str(path) for c in '%!^&|<>\r\n"'):
                raise ValueError(
                    "Batch launch paths cannot contain cmd metacharacters. "
                    f"Move {path} or use a configured Python interpreter."
                )


def _launcher_hint(error):
    if error == "not_executable":
        return "Check execute permission on the trusted Python launcher, then run s2h doctor again."
    return (
        f"Run s2h doctor --isaac-python with the trusted installation folder containing {_LAUNCHER} "
        "or the path to your configured Python."
    )


def _smi(query):
    proc = subprocess.run(
        ["nvidia-smi", "--query-" + query, "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=8,
        check=True,
    )
    lines = (row.strip() for row in proc.stdout.splitlines() if row.strip())
    return list(csv.reader(lines, skipinitialspace=True))


def gpu_info():
    try:
        cards = _smi(
            "gpu=index,uuid,name,driver_version,memory.total,memory.free,memory.used,utilization.gpu"
        )
        devices = []
        for idx, uuid, name, driver, total, free, used, util in cards:
            devices.append(
                dict(
                    index=int(idx),
                    uuid=uuid,
                    name=name,
                    driver=driver,
                    total_mib=int(total),
                    available_mib=int(free),
                    device_used_mib=int(used),
                    utilization=int(util),
                )
            )
        clients = _smi("compute-apps=gpu_uuid,pid,process_name,used_memory")
        for gpu in devices:
            gpu["clients"] = [
                dict(
                    pid=int(pid),
                    name=Path(name).name,
                    process_mib=int(mem) if mem.isdigit() else None,
                )
                for uuid, pid, name, mem in clients
                if uuid == gpu["uuid"]
            ]
        return sorted(devices, key=lambda card: card["index"]), None
    except (OSError, subprocess.SubprocessError, ValueError, csv.Error) as exc:
        return [], str(exc)


def scene_check(scene, roots=()):
    """Enumerate authored local references without opening a USD stage or requesting URLs."""
    if scene is None:
        return dict(status="not supplied")
    path = Path(scene).resolve()
    if not path.is_file():
        return dict(status="missing")
    if path.suffix.lower() not in (".usd", ".usda", ".usdc"):
        return dict(status="unverified", reason="Unsupported file type")
    try:
        from pxr import UsdUtils
    except ImportError:
        return dict(
            status="unverified",
            reason="Optional local dependency scan needs usd-core in this interpreter",
        )
    permitted = [path.parent, *[Path(root).resolve(strict=True) for root in roots]]
    todo = [path]
    seen = set()
    missing = []
    unknown = []
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        if len(seen) > 4096:
            raise ValueError("Too many dependencies for the static preflight")
        if not f.is_file():
            missing.append(str(f))
            continue
        if f.suffix.lower() not in (".usd", ".usda", ".usdc"):
            continue
        try:
            groups = UsdUtils.ExtractExternalReferences(str(f))
        except Exception as exc:
            unknown.append(str(exc))
            continue
        for group in groups:
            for item in group:
                ref = item.replace(chr(92), "/")
                if "://" in ref or ref.startswith("//") or "[" in ref or "<" in ref:
                    unknown.append(item)
                    continue
                child = (f.parent / ref).resolve()
                if any(child.is_relative_to(root) for root in permitted):
                    todo.append(child)
                else:
                    unknown.append(item)
    return dict(
        status="missing references"
        if missing
        else ("unverified" if unknown else "local files present"),
        visited=len(seen),
        missing=sorted(set(missing)),
        unverified=sorted(set(unknown)),
        scope="Authored references only. No stage composition, renderer or resolver validation.",
    )


def _disk_space(root):
    """Check the nearest existing directory without creating any output."""
    while not root.exists():
        if root == root.parent:
            raise FileNotFoundError(f"Output drive or mount is unavailable at {root}")
        root = root.parent
    if not root.is_dir():
        raise NotADirectoryError(f"Choose an output directory. {root} is a file.")
    if not os.access(root, os.W_OK | os.X_OK):
        raise PermissionError(
            f"Choose a writable output directory. Check access to {root}."
        )
    return shutil.disk_usage(root).free // 2**20


def _camera_api(version):
    """Static launcher hints. The running adapter inspects the methods it receives."""
    if not version:
        return "detect at startup"
    if version.startswith("4.5."):
        return "isaacsim.sensors.camera · automatic RGB attachment"
    if version.startswith(("5.0.", "5.1.")):
        return "isaacsim.sensors.camera · CPU RGB"
    if version.startswith("6."):
        return "isaacsim.sensors.camera · compatibility extension required"
    return "detect at startup"


def doctor(backend="isaac", python=None, out=None, scene=None, asset_roots=()):
    root = Path(out or ".").resolve()
    free_disk_mib = _disk_space(root)
    devices, error = [], None
    exe = source = requested = problem = None
    optional = {}
    issues = []
    if backend == "isaac":
        exe, source, requested, problem = _selection(python)
        if exe and os.name == "nt":
            check_batch_paths(exe, Path(__file__).resolve(), root)
        devices, error = gpu_info()
        if find_spec("PIL") is None:
            optional["jpeg_checks"] = 'python -m pip install "Pillow>=10"'
        if find_spec("psutil") is None:
            optional["host_ram_sampling"] = 'python -m pip install "psutil>=5.9"'
        if exe is None:
            issues.append(
                "Pass --isaac-python or set S2H_ISAAC_PYTHON to python.bat, python.sh or a configured Python."
            )
        if not devices:
            issues.append(
                "GPU monitoring unavailable. Check NVIDIA driver and nvidia-smi permissions."
            )
    check = scene_check(scene, asset_roots)
    if check["status"].startswith("missing"):
        issues.append(
            "Missing scene or dependency. Supply the recorded dependency root."
        )
    elif check["status"] == "unverified":
        issues.append(
            check.get(
                "reason",
                "Some references require an explicitly authorized --asset-root or a separate resolver.",
            )
        )
    v = exe.parent / "VERSION" if exe else None
    isaac_version = v.read_text().strip() if v and v.is_file() else None
    if backend == "isaac" and devices and devices[0]["total_mib"] < 16000:
        issues.append(
            (
                "Below the Isaac 5.1 x86-64 published 16 GB minimum. "
                if (isaac_version or "").startswith("5.1.")
                else ""
            )
            + "Start with one small scene. Check camera memory with --probe-scene."
        )
    if problem:
        action = _launcher_hint(problem)
    elif backend == "isaac" and not devices:
        action = "nvidia-smi"
    elif scene is not None:
        action = issues[-1] if check["status"] != "local files present" else None
    elif backend == "isaac":
        action = "s2h doctor --backend isaac --probe-scene"
    else:
        action = "s2h demo --backend cpu --out runs/check"
    return dict(
        backend=backend,
        os=platform.platform(),
        python=sys.version.split()[0],
        isaac_source=source,
        isaac_requested=requested,
        isaac_error=problem,
        isaac_python=str(exe) if exe else None,
        isaac_version=isaac_version,
        **({"camera_api": _camera_api(isaac_version)} if backend == "isaac" else {}),
        gpu=devices,
        monitor_error=error,
        free_disk_mib=free_disk_mib,
        scene=check["status"],
        dependencies=check,
        selected_gpu=0 if devices and devices[0]["index"] == 0 else None,
        issues=issues,
        next=action,
        **({"optional_installs": optional} if optional else {}),
    )


def _blocker(info, reserve_mib, disk_mib, gpu_index, allow_clients):
    if (
        type(reserve_mib) is not int
        or type(disk_mib) is not int
        or min(reserve_mib, disk_mib) < 0
    ):
        raise ValueError("Use nonnegative integer GPU and disk headroom in MiB")
    if not info["isaac_python"]:
        if info.get("isaac_source"):
            return "interpreter", (
                f"{info['isaac_source']} ({info['isaac_error']}) {info['isaac_requested']}. "
                + _launcher_hint(info["isaac_error"])
            )
        return "interpreter", info["issues"][0]
    gpu = next((g for g in info["gpu"] if g["index"] == gpu_index), None)
    if gpu is None:
        return "monitor", "GPU not observable. Check nvidia-smi before starting Kit."
    if info["free_disk_mib"] < disk_mib or gpu["available_mib"] < reserve_mib:
        return "budget", (
            f"Budget stop before launch (not an observed OOM). GPU {gpu_index} has "
            f"{gpu['available_mib']} MiB free (reserve {reserve_mib} MiB). "
            f"Disk has {info['free_disk_mib']} MiB free (reserve {disk_mib} MiB)."
        )
    allowed = {str(n).strip().lower() for n in allow_clients if str(n).strip()}
    busy = [c for c in gpu["clients"] if c["name"].lower() not in allowed]
    if busy or gpu["utilization"] > 15:
        names = ", ".join(f"{c['name']} (PID {c['pid']})" for c in busy)
        return "busy", (
            f"GPU busy. No worker launched. GPU {gpu_index} utilization "
            f"{gpu['utilization']}% (limit 15%)."
            + (f" Active clients: {names}." if names else "")
        )
    return None, None


def assess(info, runtime=None):
    """Apply launch checks to the static snapshot without polling the GPU again."""
    if info.get("backend") != "isaac":
        return info
    runtime = runtime or {}
    reserve, disk = runtime.get("reserve", 1200), runtime.get("disk", 1024)
    allow = os.getenv("S2H_IDLE_DESKTOP_CLIENTS", "").split(",")
    code, message = _blocker(info, reserve, disk, 0, allow)
    result = dict(info, reserve_mib=reserve, disk_mib=disk, status="checked")
    if code:
        result.update(status="blocked", blocked_by=code)
        if code == "monitor":
            result["next"] = "nvidia-smi"
        elif code in ("busy", "budget"):
            result["block_reason"] = message
            result["next"] = (
                "Wait for the GPU to become idle, then repeat the check."
                if code == "busy"
                else "Check available GPU memory and disk space against the requested reserves."
            )
    return result


def budget(
    out, python, *, reserve_mib=1200, disk_mib=1024, gpu_index=0, allow_clients=()
):
    info = doctor("isaac", python, out)
    code, message = _blocker(info, reserve_mib, disk_mib, gpu_index, allow_clients)
    if code:
        raise RuntimeError(message)
    return info
