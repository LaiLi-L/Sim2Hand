"""Read-only camera planning. No simulator, GPU probe, host script or scene file."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import re

from .clock import Clock
from .config import Config


def _report():
    return dict(
        scope="declarations",
        ok=False,
        live=[],
        deferred=[],
        conflicts=[],
        cameras={},
        errors=[],
        warnings=[],
        host_inputs=[],
        live_training=[],
    )


def _check_clock(backend, config, control_hz, physics_dt):
    for name, number in (("control_hz", control_hz), ("physics_dt", physics_dt)):
        if number is not None and (
            type(number) not in (float, int) or not math.isfinite(number) or number <= 0
        ):
            raise ValueError(f"Use a positive finite {name}")
    if physics_dt is not None:
        if control_hz is None:
            control_hz = 1 / physics_dt
        else:
            ratio = physics_dt * control_hz
            stride = round(1 / ratio)
            tolerance = 1e-7 if backend == "mujoco" else 1e-6
            if stride < 1 or abs(stride * ratio - 1) > tolerance:
                raise ValueError(
                    "Choose control_hz with an integer number of physics steps per control"
                )
    if control_hz is not None:
        Clock(control_hz, config.record_hz)


def _check_view(view, mounts, warnings):
    from .render import validate_spec

    name = view["id"]
    common = {"id", "mode", "consumers", "resolution"}
    size = view["resolution"]
    if (
        not isinstance(size, (list, tuple))
        or len(size) != 2
        or not all(type(v) is int and 16 <= v <= 8192 for v in size)
    ):
        raise ValueError("Use resolution [width, height] with integers in 16..8192")
    if "prim" in view:
        if set(view) - common - {"prim"}:
            raise ValueError(
                "USD prim supplies pose and lens. Keep only id, prim, resolution, consumers and mode"
            )
        if not isinstance(view["prim"], str) or not re.fullmatch(
            r"(/[^/*?\\.\[\]\s]+)+", view["prim"]
        ):
            raise ValueError("Give an absolute USD prim path such as /World/Camera")
        warnings.append(
            f"{name}: verify the USD prim, centered lens, aspect ratio and mounting link in Kit"
        )
        return
    extra = (
        set(view)
        - common
        - {
            "parent",
            "projection",
            "offset",
            "look_at",
            "fx_px",
            "up",
            "clip_m",
            "axes",
            "source_prim",
        }
    )
    if extra:
        raise ValueError(
            f"Unsupported camera fields: {', '.join(sorted(extra))}. Use pinhole()"
        )
    if view.get("axes", "USD") not in ("USD", "USD -Z forward, +Y up"):
        raise ValueError("Use USD camera axes (-Z forward, +Y up)")
    if "clip_m" in view and (
        not isinstance(view["clip_m"], (list, tuple)) or len(view["clip_m"]) != 2
    ):
        raise ValueError("Give clip_m as [near, far] in metres")
    parent = view["parent"]
    if not isinstance(parent, str) or not parent.strip():
        raise ValueError("Set parent to world or a registered link name")
    if parent != "world":
        if mounts is None:
            warnings.append(
                f"{name}: mount {parent!r} unchecked. Supply the registered mounts"
            )
        elif parent not in mounts:
            raise ValueError(
                f"Unknown mount {parent!r}. Use a registered link or alias, e.g. arm/hand"
            )
    for key in ("offset", "look_at", "up"):
        if key == "up" and key not in view:
            continue
        values = view[key]
        if (
            not isinstance(values, (list, tuple))
            or len(values) != 3
            or not all(
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(v)
                for v in values
            )
        ):
            raise ValueError(f"Give {key} as three finite numbers in the parent frame")
    validate_spec(view, {"mounts": [parent] if mounts is None else mounts})


def _resolve(views, config, inputs):
    if not isinstance(config, Config):
        config = Config(**({} if config is None else config))
    if not isinstance(inputs, (tuple, list)):
        raise ValueError("Supply inputs as a list of camera IDs")
    # PortableScene checks the original declarations before attach sees overrides.
    Config().resolve(views)
    consumers = dict(config.consumers or {})
    unknown = (set(config.cameras or {}) | set(consumers) | set(inputs)) - {
        v["id"] for v in views
    }
    if unknown:
        raise ValueError(
            "Unknown camera override or input: " + ", ".join(sorted(map(str, unknown)))
        )
    plan = config.resolve(views)
    if inputs:
        for name in inputs:
            consumers[name] = consumers.get(name, []) + ["host"]
        config = replace(config, consumers=consumers)
        plan = config.resolve(views)
    return config, plan


def preflight(
    camera_specs,
    *,
    config=None,
    mounts=None,
    backend="isaac",
    control_hz=None,
    physics_dt=None,
    up_axis=None,
    meters_per_unit=None,
    features=(),
    inputs=(),
):
    """Check portable Isaac or native MuJoCo declarations without opening a host.

    Pass the final mount names after aliasing. Omit mounts to leave them unchecked.
    The report contains requested and effective modes, never measured allocations.
    """
    result = _report()
    errors, warnings = result["errors"], result["warnings"]
    try:
        if backend not in ("isaac", "mujoco"):
            raise ValueError("Choose isaac or mujoco")
        result["backend"] = backend
        if not isinstance(camera_specs, (list, tuple)):
            raise ValueError("Supply a list of camera declarations")
        views = camera_specs
        if backend == "isaac":
            if not 1 <= len(views) <= 16:
                errors.append("Portable Isaac capture requires 1 to 16 cameras")
            if up_axis is not None and up_axis != "Z":
                errors.append("Portable Isaac capture requires up_axis Z")
            if meters_per_unit is not None and (
                type(meters_per_unit) not in (float, int)
                or not abs(meters_per_unit - 1) < 1e-7
            ):
                errors.append(
                    "Use a metre stage (meters_per_unit = 1) for portable capture"
                )
            if not isinstance(features, (list, tuple)) or not all(
                isinstance(f, str) for f in features
            ):
                raise ValueError("Supply features as an array of scene feature names")
            for feature in features:
                if feature not in ("rigid", "articulation", "static", "visual"):
                    errors.append(
                        f"Unsupported or unknown portable feature {feature!r}. Check a custom restorer"
                    )
        elif len(views) > 16:
            errors.append("Choose at most 16 cameras")
        if mounts is not None:
            if isinstance(mounts, str):
                raise ValueError("Supply a list of mount names or a mapping")
            mounts = list(mounts)
            if not all(
                isinstance(m, str) and m.strip() and m != "world" for m in mounts
            ) or len(set(mounts)) != len(mounts):
                raise ValueError("Use unique nonempty mount names. world is reserved")
        try:
            config, plan = _resolve(views, config, inputs)
        except ValueError as exc:
            names = [str(v.get("id", "?")) for v in views if isinstance(v, dict)]
            raise ValueError(
                f"{exc}. Check camera IDs, modes and consumers: {', '.join(names)}"
            ) from exc
    except (TypeError, ValueError, OverflowError) as exc:
        errors.append(str(exc))
        return result
    result.update(cameras=plan["cameras"], conflicts=plan["conflicts"])
    try:
        _check_clock(backend, config, control_hz, physics_dt)
    except (TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
        errors.append(f"Clock: {exc}")
    for view in views:
        name = view["id"]
        decision = plan["cameras"][name]
        result[decision["effective"]].append(name)
        if set(decision["consumers"]) - {"training", "offline"}:
            result["host_inputs"].append(name)
        elif decision["effective"] == "live":
            result["live_training"].append(name)
        if backend == "mujoco":
            if decision["effective"] != "deferred":
                errors.append(f"{name}: keep live camera inputs in the MuJoCo host")
            if "prim" in view:
                errors.append(f"{name}: use a world or body pinhole camera for MuJoCo")
        try:
            _check_view(view, mounts, warnings)
            if backend == "mujoco" and max(view["resolution"]) > 4096:
                errors.append(f"{name}: choose a size up to 4096 pixels")
            json.dumps(view, allow_nan=False)
            if "consumers" not in view and not (config.consumers or {}).get(name):
                warnings.append(
                    f"{name}: assuming training only. Declare every online consumer before capture"
                )
        except KeyError as exc:
            errors.append(
                f"{name}: missing {exc}. Use pinhole() or an authored USD prim"
            )
        except (
            ValueError,
            TypeError,
            OverflowError,
            IndexError,
            RecursionError,
        ) as exc:
            errors.append(f"{name}: {exc}")
    if result["host_inputs"]:
        warnings.append(
            "Keep host inputs active at the required rate. Sim2Hand does not supply control images"
        )
    if result["live_training"]:
        warnings.append(
            "For live training RGB on a portable host pass isaac_app=app to attach, or defer these views"
        )
    result["ok"] = not errors
    return result


def _unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"Duplicate JSON key {key!r}")
        data[key] = value
    return data


def _load(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    if isinstance(data, list):
        return data, {}
    if not isinstance(data, dict):
        raise ValueError("Expected a camera array or an object with cameras")
    if data.get("schema") == "s2h.recipe.v1":
        from .adapters.isaac.desk import training_views

        variant = data.get("variant", "desk")
        if (
            data.get("operation") != "collect"
            or data.get("backend") != "isaac"
            or variant not in ("desk", "bench", "panda")
            or "cameras" in data
        ):
            raise ValueError(
                "Use a built-in Isaac collection recipe or a separate camera list"
            )
        views = training_views(variant, data.get("width", 320))
        return views, dict(
            config=data.get("config"),
            control_hz=60,
            mounts=[v["parent"] for v in views if v["parent"] != "world"],
        )
    if "cameras" not in data:
        raise ValueError("Provide cameras, e.g. a JSON array of pinhole views")
    return data.pop("cameras"), data


def add_arguments(parser):
    parser.add_argument(
        "file",
        type=Path,
        help="JSON camera list, scene declaration or built-in Isaac collection recipe",
    )
    parser.add_argument(
        "--mount", action="append", help="Registered mount name (repeatable)"
    )
    parser.add_argument(
        "--input", action="append", help="Camera required by your host (repeatable)"
    )
    parser.add_argument(
        "--json", action="store_true", help="Print the machine-readable report"
    )


def run(args):
    try:
        views, options = _load(args.file)
        if args.mount:
            if "mounts" in options:
                raise ValueError("Declare mounts in the file or with --mount, once")
            options["mounts"] = args.mount
        if args.input:
            options["inputs"] = options.get("inputs", []) + args.input
        report = preflight(views, **options)
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        report = _report()
        report["errors"].append(str(exc))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "PASS" if report["ok"] else "FAIL"
        print(f"{status} - declarations only, no simulator or VRAM measurement")
        for label, key in (
            ("Host inputs", "host_inputs"),
            ("Live training", "live_training"),
            ("Deferred", "deferred"),
        ):
            print(f"{label}: {', '.join(report[key]) or '-'}")
        for key in ("warnings", "errors"):
            for text in report[key]:
                print(f"{key[:-1]}: {text}")
    return 0 if report["ok"] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
