"""A frozen, relocatable USD layer for a local rigid episode. No Kit imports at file scope."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from ...inspect import require
from ...storage import digest

PROFILE = "isaac_portable_v1"
STAGE = "scene.usdc"
RASTER = {".png", ".jpg", ".jpeg", ".exr", ".hdr", ".tif", ".tiff", ".dds", ".bmp"}
BUILTINS = {"OmniPBR.mdl", "OmniGlass.mdl", "OmniSurface.mdl"}


def has_kit_clock(stage):
    """Only Replicator's read-only runtime clock can be dropped on a later attach."""
    graph = stage.GetPrimAtPath("/Orchestrator")
    if not graph or graph.GetTypeName() != "OmniGraph" or graph.GetAppliedSchemas():
        return False
    nodes = list(graph.GetAllChildren())
    if len(nodes) != 1:
        return False
    node = nodes[0]
    kind = node.GetAttribute("node:type")
    return bool(
        node.GetName() == "OgnReadFabricTime"
        and node.GetTypeName() == "OmniGraphNode"
        and not node.GetAppliedSchemas()
        and not list(node.GetAllChildren())
        and kind
        and kind.Get() == "omni.replicator.core.ReadFabricTime"
    )


def validate_registry(scene):
    """Check the stable robot ordering and the one-to-one binding to actual USD paths."""
    from ...config import Config
    from ...render import validate_spec

    actors = scene["actors"]
    require(
        scene["backend"] == "isaac"
        and actors
        and len(actors) == len({a["id"] for a in actors}),
        "Invalid portable robot IDs",
    )
    joints, units, links, paths = [], [], [], []
    for item in actors:
        prefix = item["id"] + "/" if len(actors) > 1 else ""
        require(
            item["joints"]
            and len(item["joints"]) == len(item["units"])
            and item["links"]
            and len(item["links"]) == len(item["link_paths"]),
            "Incomplete portable robot declaration",
        )
        joints.extend(prefix + name for name in item["joints"])
        units.extend(item["units"])
        links.extend(item["link_paths"])
        paths.append(item["path"])
    require(
        joints == scene["joints"]
        and units == scene["units"]
        and set(units) <= {"m", "rad"}
        and len(set(joints)) == len(joints),
        "Inconsistent portable joints or units",
    )
    objects = list(scene["body_paths"].values())
    visuals = scene.get("visuals", [])
    require(
        isinstance(visuals, list)
        and len(visuals) == len(set(visuals))
        and (not visuals or scene["objects"][-len(visuals) :] == visuals)
        and (not scene.get("diagnostic") or "Calibration" in visuals),
        "Invalid portable visual registry",
    )
    require(
        set(scene["mount_paths"]) == set(scene["mounts"])
        and len(scene["mounts"]) == len(links) == len(set(links))
        and set(scene["mount_paths"].values()) == set(links)
        and len(set(links + objects)) == len(links + objects)
        and set(scene["body_paths"]) == set(scene["objects"])
        and len(objects) == len(scene["objects"]),
        "Incomplete portable body registry",
    )
    require(
        all(
            re.fullmatch(r"(/[^/*?\\.\[\]]+)+", name)
            for name in [*links, *paths, *objects]
        ),
        "Invalid absolute USD prim path",
    )
    require(
        type(scene["stride"]) is int
        and scene["stride"] > 0
        and scene["physics_dt"] > 0
        and abs(scene["stride"] * scene["physics_dt"] * scene["clock"]["hz"] - 1)
        < 1e-6,
        "Inconsistent portable control clock",
    )
    require(1 <= len(scene["cameras"]) <= 16, "Expected 1 to 16 portable cameras")
    edges = scene.get("joint_edges", [])
    require(
        isinstance(edges, list)
        and all(
            isinstance(e, list)
            and len(e) == 2
            and all(type(i) is int for i in e)
            and 0 <= e[0] < e[1] < len(links)
            for e in edges
        ),
        "Invalid joint connectivity",
    )
    Config().resolve(scene["cameras"])
    for spec in scene["cameras"]:
        validate_spec(spec, scene)


def verified_files(folder, asset):
    """Integrity checks are also available without USD or a GPU."""
    folder = Path(folder)
    require(asset.get("kind") == "flattened_usd_v1", "Expected a portable USD snapshot")
    files = asset["files"]
    require(
        isinstance(files, dict) and STAGE in files and len(files) <= 4097,
        "Invalid portable file registry",
    )
    require(
        not folder.is_symlink()
        and folder.resolve() == folder.parent.resolve() / folder.name,
        "Scene folder escapes the episode",
    )
    require(
        set(asset.get("kit_materials", [])) <= BUILTINS, "Unknown built-in material"
    )
    for key, sha in files.items():
        require(
            isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha),
            "Invalid scene file digest",
        )
        if key != STAGE:
            ext = Path(key).suffix
            require(
                ext in RASTER and key == f"textures/{sha}{ext}", "Invalid texture path"
            )
        p = folder / key
        require(
            p.resolve() == folder.resolve() / key and p.is_file() and digest(p) == sha,
            "Missing or changed scene file: " + key,
        )
    return folder / STAGE


def verify_references(stage_file, asset):
    """Read the layer's authored paths before Kit composes it."""
    from pxr import UsdUtils

    layers, refs, payloads = UsdUtils.ExtractExternalReferences(str(stage_file))
    require(
        not layers and not payloads,
        "Portable scenes must not contain external layers or payloads",
    )
    allowed = {"./" + key for key in asset["files"] if key != STAGE}
    mdl = set(asset.get("kit_materials", []))
    require(
        mdl <= BUILTINS and set(refs) <= allowed | mdl,
        "Unregistered external USD reference. Use a reviewed scene builder instead.",
    )


def freeze(stage, output, roots=()):
    """Write only to the episode. Composition is resolved once, textures are copied by content."""
    output = Path(output).resolve()
    final = output / "scene"
    require(not final.exists(), "Choose an episode without an existing scene folder")
    with TemporaryDirectory(dir=output, prefix=".s2h-scene-") as work:
        return _freeze(stage, Path(work) / "payload", final, roots)


def _freeze(stage, temp, final, roots):
    from pxr import UsdUtils

    temp.mkdir()
    roots = tuple(Path(p).resolve(strict=True) for p in roots)
    layer = stage.Flatten(False)
    # Runtime render products, viewport cameras and their settings are owned by the host.
    clock = has_kit_clock(stage)
    for prim in list(layer.rootPrims):
        if (
            prim.name == "Render"
            or prim.name.startswith("OmniverseKit_")
            or (clock and prim.name == "Orchestrator")
        ):
            del layer.rootPrims[prim.name]
    require(
        not layer.ListAllTimeSamples(),
        "Time-sampled USD attributes need a custom restorer. Use RigidScene or capture only.",
    )
    files = {}
    materials = set()

    def localize(ref):
        if not ref:
            return ref
        if ref in BUILTINS:
            materials.add(ref)
            return ref
        name = ref.replace(chr(92), "/")
        require(
            "://" not in name and not name.startswith("//"),
            "Resolve remote assets locally before capture: " + ref,
        )
        path = Path(name)
        ext = path.suffix.lower()
        require(
            ext in RASTER and path.is_absolute(),
            "Only local raster textures and built-in MDL are portable: " + ref,
        )
        path = path.resolve(strict=True)
        require(
            path.is_file() and any(path.is_relative_to(r) for r in roots),
            f"Declare the local texture directory in asset_roots: {path.parent}",
        )
        sha = digest(path)
        key = f"textures/{sha}{ext}"
        if key not in files:
            require(len(files) < 4096, "Too many external textures")
            (temp / "textures").mkdir(exist_ok=True)
            shutil.copyfile(path, temp / key)
            files[key] = sha
        return "./" + key

    UsdUtils.ModifyAssetPaths(layer, localize)
    require(layer.Export(str(temp / STAGE)), "Could not write the frozen stage")
    files[STAGE] = digest(temp / STAGE)
    asset = dict(kind="flattened_usd_v1", files=files, kit_materials=sorted(materials))
    verify_references(verified_files(temp, asset), asset)
    require(not final.exists(), "Scene folder already exists")
    os.rename(temp, final)
    return asset


def copy_scene(source, destination, scene):
    if scene.get("profile") != PROFILE:
        return
    folder = Path(source) / "scene"
    verified_files(folder, scene["asset"])
    target = Path(destination) / "scene"
    target.mkdir()
    for name in scene["asset"]["files"]:
        (target / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(folder / name, target / name)
    verified_files(target, scene["asset"])
