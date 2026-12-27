"""Offline USD manifest, remap and verification. No automatic network access."""

from __future__ import annotations
from collections import deque
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from urllib.parse import unquote
from uuid import uuid4

import h5py

from ...contracts import CAMERAS
from ...inspect import inspect_legacy, require, scalar
from ...storage import digest, write_json

NVIDIA = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/"
)
USD = (".usd", ".usda", ".usdc")


def _rooted(base, relative):
    require(not str(relative).startswith(("/", "\\")), "Expected a relative asset path")
    root = Path(base).resolve()
    path = (root / relative).resolve()
    require(path.is_relative_to(root), "Asset escaped its declared root")
    return path


def locate_recording(path, project):
    """Select only the stage named by the signed-off content digest."""
    inspect_legacy(path, "cobot", images=False)
    with h5py.File(path, "r") as f:
        attrs = f.attrs
        required = (
            "stage_sha256",
            "stage_path",
            "camera_paths",
            "robot_prim_path",
            "object_prim_path",
        )
        require(
            all(attrs.get(k) for k in required),
            "No trusted historical reconstruction metadata",
        )
        expected = scalar(attrs["stage_sha256"]).lower()
        require(
            re.fullmatch("[0-9a-f]{64}", expected) is not None, "Missing stage digest"
        )
        ref = PurePosixPath(scalar(attrs["stage_path"]).replace(chr(92), "/"))
        require(
            ref.parent.name == "runtime" and ref.suffix.lower() in USD,
            "Expected an explicit runtime stage",
        )
        canonical = _rooted(project, "runtime/" + ref.name)
        frozen = canonical.with_name(
            f"{canonical.stem}.sha256-{expected}{canonical.suffix}"
        )
        choices = [
            p
            for p in (frozen, canonical)
            if p.is_file() and p.resolve().is_relative_to(Path(project).resolve())
        ]
        stage = next((p for p in choices if digest(p) == expected), None)
        require(
            stage is not None,
            f"Missing exact recorded stage {expected}. Restore the matching snapshot.",
        )
        cameras = json.loads(scalar(attrs["camera_paths"]))
        require(set(cameras) == set(CAMERAS), "Unexpected recorded camera names")
        entities = dict(
            robot=scalar(attrs["robot_prim_path"]),
            object=scalar(attrs["object_prim_path"]),
            cameras=cameras,
        )
        require(
            all(
                str(x).startswith("/") and ".." not in str(x)
                for x in [entities["robot"], entities["object"], *cameras.values()]
            ),
            "Invalid prim paths",
        )
        return stage, str(ref.parent.parent), expected, entities


class Resolver:
    def __init__(self, roots, original):
        self.roots = {
            name: Path(path).resolve(strict=True) for name, path in roots.items()
        }
        self.original = original.rstrip("/") + "/"

    def resolve(self, parent, ref):
        s = ref.replace(chr(92), "/")
        if s.startswith(self.original):
            return "project", _rooted(self.roots["project"], s[len(self.original) :])
        if s.startswith(NVIDIA):
            return "vendor", _rooted(self.roots["vendor"], unquote(s[len(NVIDIA) :]))
        if s in ("OmniPBR.mdl", "OmniGlass.mdl", "OmniSurface.mdl"):
            return "mdl", _rooted(self.roots["mdl"], s)
        if "://" not in s and "/DATALIB/" in s and not s.startswith("//"):
            return "datalib", _rooted(self.roots["datalib"], s.split("/DATALIB/", 1)[1])
        require(
            "://" not in s and not re.match(r"^[A-Za-z]:", s) and not s.startswith("/"),
            "No authorized mapping for " + s,
        )
        candidate = (parent.parent / s).resolve()
        for key, root in self.roots.items():
            if candidate.is_relative_to(root):
                return key, candidate
        raise ValueError("Unmapped resource " + s)

    def key(self, kind, path):
        return kind + "/" + path.resolve().relative_to(self.roots[kind]).as_posix()


def materialize(episode, out, *, project, datalib, vendor, mdl):
    """Rebase a verified local copy; never Save() a layer from an old project."""
    try:
        from pxr import Sdf, UsdUtils
    except ImportError as exc:
        raise RuntimeError(
            "Run the optional USD preflight with usd-core installed"
        ) from exc
    episode = Path(episode).resolve()
    stage, old, expected, entities = locate_recording(episode, project)
    resolver = Resolver(
        dict(project=project, datalib=datalib, vendor=vendor, mdl=mdl), old
    )
    out = Path(out).resolve()
    require(
        not out.exists()
        and all(not out.is_relative_to(x) for x in resolver.roots.values()),
        "Select a separate new folder outside the read-only roots",
    )
    queue = deque([("project", stage)])
    records = {}
    missing = []
    while queue:
        kind, path = queue.popleft()
        key = resolver.key(kind, path)
        if key in records:
            continue
        if not path.is_file():
            missing.append(key)
            continue
        rec = records[key] = dict(
            source_sha256=digest(path), bytes=path.stat().st_size, references={}
        )
        if path.suffix.lower() in USD:
            for category, refs in zip(
                ("sublayer", "asset", "payload"),
                UsdUtils.ExtractExternalReferences(str(path)),
            ):
                for ref in refs:
                    try:
                        tag, dest = resolver.resolve(path, ref)
                        link = resolver.key(tag, dest)
                        queue.append((tag, dest))
                        rec["references"][ref] = dict(kind=category, target=link)
                    except (ValueError, OSError) as exc:
                        missing.append(f"{key}: {exc}")
        require(len(records) <= 4096, "Excessive dependency count")
    staging = out.with_name(out.name + "-" + uuid4().hex[:8] + ".inprogress")
    staging.mkdir(parents=True)
    if missing:
        diagnostic = staging / "missing.json"
        write_json(diagnostic, dict(missing=sorted(set(missing))))
        raise ValueError(f"Unresolved USD references. See {diagnostic}")
    for key, rec in records.items():
        tag, rel = key.split("/", 1)
        src = _rooted(resolver.roots[tag], rel)
        dst = _rooted(staging, key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix.lower() in USD:
            layer = Sdf.Layer.FindOrOpen(str(src))
            require(layer is not None, "Could not open " + key)
            copy = Sdf.Layer.CreateAnonymous("portable.usda")
            copy.TransferContent(layer)
            links = rec["references"]
            unhandled = []

            def remap(asset):
                if not asset:
                    return asset
                if asset not in links:
                    unhandled.append(asset)
                    return asset
                name = links[asset]["target"]
                if name.startswith("mdl/"):
                    return asset
                path = os.path.relpath(staging / name, dst.parent).replace(chr(92), "/")
                return path if path.startswith(".") else "./" + path

            UsdUtils.ModifyAssetPaths(copy, remap)
            require(not unhandled, f"Unlisted references in {key}: {unhandled[:3]}")
            require(copy.Export(str(dst)), "Cannot export " + key)
        elif tag != "mdl":
            shutil.copyfile(src, dst)
        require(
            digest(src) == rec["source_sha256"], "Source changed during staging: " + key
        )
        rec["local_sha256"] = digest(dst) if tag != "mdl" else rec["source_sha256"]
    payload = dict(
        schema="s2h.cobot.usd.v1",
        stage=resolver.key("project", stage),
        stage_sha256=expected,
        entities=entities,
        files=records,
        episode_sha256=digest(episode),
        limits="Top layer digest from recording. Transitive dependencies pinned at migration time. Kit supplies built-in MDL modules.",
    )
    write_json(staging / "assets.json", payload)
    verify(staging, episode, mdl=mdl)
    os.rename(staging, out)
    return payload


def verify(folder, episode, *, mdl):
    folder = Path(folder).resolve()
    data = json.loads((folder / "assets.json").read_text(encoding="utf-8"))
    require(data["schema"] == "s2h.cobot.usd.v1", "Unknown asset manifest")
    require(data["episode_sha256"] == digest(episode), "Changed episode")
    require(
        data["files"][data["stage"]]["source_sha256"] == data["stage_sha256"],
        "Stage digest changed",
    )
    with h5py.File(episode, "r") as f:
        require(
            scalar(f.attrs["stage_sha256"]) == data["stage_sha256"],
            "Wrong scene for episode",
        )
        require(
            json.loads(scalar(f.attrs["camera_paths"])) == data["entities"]["cameras"],
            "Changed camera registry",
        )
        for src, key in (("robot_prim_path", "robot"), ("object_prim_path", "object")):
            require(
                scalar(f.attrs[src]) == data["entities"][key], "Changed entity registry"
            )
    for key, item in data["files"].items():
        target = (
            _rooted(mdl, key[4:]) if key.startswith("mdl/") else _rooted(folder, key)
        )
        require(
            target.is_file() and digest(target) == item["local_sha256"],
            "Missing or changed dependency: " + key,
        )
        require(
            all(
                link["target"] in data["files"] for link in item["references"].values()
            ),
            "Unregistered resource in " + key,
        )
    return _rooted(folder, data["stage"]), data
