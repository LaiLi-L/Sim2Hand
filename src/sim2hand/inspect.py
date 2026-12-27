"""CPU-only inspection. Native files are opened read-only, with bounded previews."""

import io
import json
from pathlib import Path

import h5py
import numpy as np

from .contracts import (
    CAMERAS,
    COBOT_RGB,
    COBOT_STATE,
    PANDA_CAMERAS,
    PANDA_MODEL,
    PANDA_RAW,
    panda_indices,
    panda_state,
    swap_osc,
)


def scalar(x):
    return x.decode("utf-8") if isinstance(x, bytes) else str(x)


def require(ok, message):
    if not ok:
        raise ValueError(message)


class RowError(ValueError):
    """Keep the original failure and a file-local row, never an inferred pairing."""

    def __init__(self, message, stream, row, field, camera=None):
        field = field.lstrip("/")
        super().__init__(f"{message} · {stream}/{field} [{row}]")
        self.location = dict(stream=stream, row=int(row), field=field, camera=camera)


def check_rows(valid, message, field, start=0, stream="legacy", camera=None):
    rows = np.asarray(valid, dtype=bool)
    if not rows.all():
        offset = np.flatnonzero(~rows.reshape(len(rows), -1).all(axis=1))[0]
        raise RowError(message, stream, int(start + offset), field, camera)


def dataset(f, key, shape=None):
    current = f
    for part in key.strip("/").split("/"):
        if not isinstance(current, h5py.Group) or not isinstance(
            current.get(part, getlink=True), h5py.HardLink
        ):
            raise ValueError(f"Missing or external dataset /{key}")
        current = current[part]
    require(
        isinstance(current, h5py.Dataset)
        and not current.is_virtual
        and not current.external,
        f"Not a self-contained dataset /{key}",
    )
    if shape is not None:
        require(
            current.shape == shape, f"/{key} shape {current.shape}, expected {shape}"
        )
    return current


def decode(blob, size):
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            'Install JPEG support with python -m pip install "Pillow>=10"'
        ) from exc
    raw = np.asarray(blob, dtype=np.uint8).tobytes()
    require(raw.endswith(b"\xff\xd9"), "Incomplete JPEG")
    with Image.open(io.BytesIO(raw)) as im:
        require(
            im.format == "JPEG" and im.size == size and im.mode == "RGB",
            f"Expected RGB JPEG {size}",
        )
        return np.asarray(im)


def check_rgb(f, n, names, size):
    require(set(f["observations/images"]) == set(names), "Missing or unexpected camera")
    for name in names:
        stream = dataset(f, f"observations/images/{name}", (n,))
        for k in range(n):
            try:
                rgb = decode(stream[k], size)
                require(rgb.max() > 0, "Completely black frame")
            except (OSError, ValueError) as exc:
                raise RowError(
                    f"{name} frame {k}: {exc}", "legacy", k, "jpeg", name
                ) from exc
    return n * len(names)


def legacy_blocks(f, kind, n):
    """Yield pre-step Panda or post-update Cobot states and original command semantics."""
    if kind == "panda":
        demo = f["data/demo_0"]
        layout = panda_indices(demo.attrs["model_file"])
        states = dataset(f, "data/demo_0/states", (n, layout[0]))
        commands = dataset(f, "data/demo_0/actions", (n, 14))
        measured = dataset(f, "data/demo_0/joint_qpos", (n, 14))
    else:
        states = dataset(f, "observations/qpos", (n, 14))
        commands = dataset(f, "action", (n, 14))
    for i in range(0, n, 1024):
        sl = slice(i, min(n, i + 1024))
        raw, u = states[sl], commands[sl]
        check_rows(np.isfinite(raw), "Non-finite state/action", states.name, i)
        check_rows(np.isfinite(u), "Non-finite state/action", commands.name, i)
        if kind == "panda":
            q = panda_state(raw, layout)
            a = swap_osc(u)
            qraw = np.column_stack((q[:, 8:15], q[:, :7]))
            for ref in (measured, f.get("observations/qpos")):
                if ref is not None:
                    require(ref.shape == (n, 14), "Panda pre-step arm order mismatch")
                    check_rows(
                        np.isclose(ref[sl], qraw, atol=1e-5, rtol=0),
                        "Panda pre-step arm order mismatch",
                        ref.name,
                        i,
                    )
            check_rows(
                np.abs(a[:, [6, 13]]) <= 1.001,
                "Invalid normalized Panda gripper",
                commands.name,
                i,
            )
            check_rows(
                (q[:, [7, 15]] >= -0.01) & (q[:, [7, 15]] <= 0.09),
                "Invalid Panda opening in m",
                states.name,
                i,
            )
            t = raw[:, 0]
        else:
            q, a = raw, u
            for x, source in ((q, states), (a, commands)):
                check_rows(
                    (x[:, [6, 13]] >= -1e-5) & (x[:, [6, 13]] <= 0.04001),
                    "Invalid Cobot half-width in m",
                    source.name,
                    i,
                )
            t = f["sim_time"][sl] if "sim_time" in f else None
        yield i, q, a, t


def check_cobot(f, n):
    for key in (
        "timestamps",
        "sim_time",
        "physics_steps",
        "collect",
        "observations/object_valid",
    ):
        dataset(f, key, (n,))
    for key in ("observations/robot_root_pose", "observations/object_pose"):
        dataset(f, key, (n, 7))
    prev = None
    for i in range(0, n, 1024):
        sl = slice(i, i + 1024)
        steps = f["physics_steps"][sl].astype(np.int64)
        check_rows(
            np.r_[prev is None or steps[0] > prev, np.diff(steps) > 0],
            "Non-increasing loop steps",
            "physics_steps",
            i,
        )
        prev = steps[-1]
        check_rows(
            np.isfinite(f["timestamps"][sl]), "Invalid timestamps", "timestamps", i
        )
        check_rows(f["collect"][sl] == 1, "Uncollected row", "collect", i)
        check_rows(
            f["observations/object_valid"][sl] == 1,
            "Missing dynamic object pose",
            "observations/object_valid",
            i,
        )
        for key in ("observations/robot_root_pose", "observations/object_pose"):
            x = f[key][sl]
            check_rows(
                np.isfinite(x).all(axis=1)
                & np.isclose(np.linalg.norm(x[:, 3:], axis=1), 1, atol=0.002),
                f"Invalid xyz/wxyz in {key}",
                key,
                i,
            )
    paths = json.loads(scalar(f.attrs.get("camera_paths", "{}")))
    return all(paths.get(k) for k in CAMERAS) and all(
        f.attrs.get(k)
        for k in ("stage_sha256", "stage_path", "robot_prim_path", "object_prim_path")
    )


def inspect_legacy(path, profile=None, images=True):
    with h5py.File(path, "r") as f:
        fmt = scalar(f.attrs.get("format", ""))
        v1 = fmt.startswith("cobot_magic_native_") and fmt.endswith("_v1")
        if fmt == PANDA_RAW:
            kind = "panda"
        elif fmt in (COBOT_STATE, *COBOT_RGB) or v1:
            kind = "cobot"
        else:
            raise ValueError(
                f"Unknown format {fmt!r}. Shape alone cannot identify a 14D action."
            )
        expected = PANDA_MODEL if kind == "panda" else fmt
        require(
            profile in (None, kind, expected),
            f"Profile {profile} conflicts with {fmt} ({kind})",
        )
        key = "data/demo_0/actions" if kind == "panda" else "action"
        n = len(f[key])
        require(n > 0, "Empty episode")
        fps = float(f.attrs.get("nominal_fps", 0))
        if not v1:
            require(np.isfinite(fps) and fps > 0, "Missing nominal_fps")
        issues = []
        if kind == "panda":
            require(
                scalar(f.attrs.get("robot_type")) == "dual_panda", "Expected dual_panda"
            )
            require(
                json.loads(scalar(f.attrs.get("camera_mapping", "{}")))
                == PANDA_CAMERAS,
                "Panda camera mapping mismatch",
            )
            require(
                scalar(f.attrs.get("rgb_recording_status"))
                == "online_capture_complete",
                "Incomplete online capture",
            )
            semantics = "robot1 (+Y), robot0 | 6 OSC deltas + normalized gripper each"
            phase = "before_step"
            task = scalar(f["data"].attrs.get("task_prompt", "")).strip()
            require(task, "Missing Panda task prompt")
            render = "unknown: native MuJoCo model and recapture not verified"
        else:
            semantics = "left, right | 6 absolute IK joint targets (rad) + gripper half-width (m) each"
            phase = (
                "unknown"
                if v1
                else "post-submit, post-update read; physical effect unknown"
            )
            task = scalar(f.attrs.get("prompt", ""))
            if v1:
                render = "no: v1 lacks a trusted reconstruction contract"
            else:
                complete = check_cobot(f, n)
                render = (
                    "unverified: check recorded USD and dependencies"
                    if complete
                    else "no: missing stage/camera metadata"
                )
            issues.append(
                "Sparse commands. Do not shift a row to manufacture a control target."
            )
        has_rgb = "observations/images" in f
        if fmt in COBOT_RGB or kind == "panda":
            require(has_rgb, "Missing RGB streams")
        if fmt == COBOT_STATE:
            require(not has_rgb, "State-only format with unexpected images")
        rows = []
        selected = set(np.linspace(0, n - 1, min(n, 201), dtype=int).tolist()) | {
            n // 2
        }
        previous = earlier = None
        anomalies = []
        gap_count = 0
        min_dt, max_dt = float("inf"), 0.0
        for i, q, u, t in legacy_blocks(f, kind, n):
            if t is not None:
                dt = np.diff(t if previous is None else np.r_[previous, t])
                check_rows(np.isfinite(t), "Invalid clock", "sim_time", i)
                base = i + int(previous is None)
                check_rows(dt > 0, "Invalid clock", "sim_time", base)
                if fps:
                    gaps = np.flatnonzero(dt > 1.5 / fps)
                    gap_count += len(gaps)
                    for idx in gaps[: 8 - len(anomalies)]:
                        row = int(base + idx)
                        anomalies.append(
                            dict(id=row, code="interval", dt_s=float(dt[idx]))
                        )
                        selected.update((row - 1, row, row + 1))
                    if (
                        i
                        and i - 1 in selected
                        and earlier
                        and (not rows or rows[-1]["id"] != i - 1)
                    ):
                        rows.append(earlier)
                if len(dt):
                    min_dt, max_dt = (
                        min(min_dt, float(dt.min())),
                        max(max_dt, float(dt.max())),
                    )
                previous = t[-1]
            for j in range(len(q)):
                if i + j in selected or j == len(q) - 1:
                    earlier = dict(
                        id=i + j,
                        t=None if t is None else float(t[j]),
                        q=q[j].tolist(),
                        action=u[j].tolist(),
                    )
                    if i + j in selected:
                        rows.append(earlier)
        if max_dt and fps and max_dt > 1.5 / fps:
            issues.append("Time gap exceeds 1.5 nominal periods")
        rgb_count = check_rgb(f, n, CAMERAS, (320, 240)) if images and has_rgb else 0
        if has_rgb:
            issues.append("Visual phase cannot be certified by the legacy file alone.")
        return dict(
            format=fmt,
            profile=kind,
            contract=expected,
            task=task,
            frames=n,
            nominal_fps=fps,
            action_key="/" + key,
            action_semantics=semantics,
            state_dim=len(rows[0]["q"]),
            action_dim=14,
            phase=phase,
            dt_range=[min_dt, max_dt] if max_dt else None,
            decoded=rgb_count,
            cameras=list(CAMERAS) if has_rgb else [],
            samples=rows,
            anomalies=anomalies,
            anomaly_count=gap_count,
            notes=issues,
            capabilities=dict(
                inspectable="yes",
                renderable=render,
                action_replayable="approximate only"
                if kind == "cobot"
                else "unverified: controller state",
                trainable="unverified: no target loader selected",
            ),
        )


def inspect(path, profile=None, images=True):
    path = Path(path)
    if path.is_dir():
        if (path / "compat.json").is_file():
            from .compat import inspect_compat

            return inspect_compat(path, profile, images)
        from .episode import inspect_episode, metadata

        report = inspect_episode(path, profile, images)
        if images and report["backend"] == "isaac" and "render_id" not in report:
            from .render import check_live

            meta = metadata(path, verify=False)
            checks = check_live(path, meta, images=True)
            if checks:
                report.update(
                    image_layout="recording",
                    image_sources=dict.fromkeys(checks, "live"),
                    cameras=list(checks),
                    checks=checks,
                    decoded=sum(c["decoded"] for c in checks.values()),
                )
        return report
    return inspect_legacy(path, profile, images)
