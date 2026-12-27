"""Package only audited, built-in Isaac scenes. Preserve local raw records unchanged."""

import argparse
import csv
import io
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

from sim2hand.adapters.isaac.desk import VERSION as DESK, training_views
from sim2hand.adapters.isaac.handover import PROFILE as PANDA
from sim2hand.bench import read
from sim2hand.episode import metadata
from sim2hand.inspect import require
from sim2hand.render import version_path
from sim2hand.showcase import showcase
from sim2hand.storage import digest, write_json


# The exact stock model used to build the release. Meshes stay with Isaac Sim.
STOCK = {
    "kind": "franka_description",
    "version": PANDA,
    "sha256": "0fe9a2966b1e34b601a9607f686e32ad4e2412e42bcfe350a45fe0a4dc24a3a0",
}


def public_profile(profile, asset):
    if profile == PANDA and asset == STOCK:
        return "panda"
    if profile == DESK and asset == {"kind": "procedural", "version": DESK}:
        return "desk"
    raise ValueError("Use an audited public scene and asset")


def anonymous_csv(path):
    with path.open(encoding="utf-8") as f:
        buf = io.StringIO(newline="")
        rows = csv.DictReader(f)
        fields = [k for k in rows.fieldnames if k != "unix_s"]
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, gpu_uuid="device-0"))
        return buf.getvalue()


def pack_snapshot(root, z):
    """Archive the public sources used during measurement, including pre-release code."""
    base = root.resolve() / "snapshot"
    listing = root / "source-hashes.json"
    entries = read(listing)
    require(
        base.resolve() == base and entries and not listing.is_symlink(),
        "Missing source snapshot",
    )
    allowed = {".py", ".html", ".js", ".svg", ".json", ".css", ".jpg"}
    for name, sha in entries.items():
        path = base / name
        require(
            name.startswith("sim2hand/")
            and "\\" not in name
            and ".." not in name.split("/")
            and path.suffix in allowed
            and path.resolve() == path
            and path.resolve().is_relative_to(base)
            and digest(path) == sha,
            "Source snapshot differs from the pre-run manifest",
        )
        z.write(path, "snapshot/" + name)
    z.write(listing, "snapshot/source-hashes.json")


def pack_loader(folder, source, rgb, dst):
    """Keep only the per-window loader evidence for this specific public sample."""
    spec = read(folder / "s2h-source.json")
    proof = read(folder / "s2h-proof.json")
    require(
        spec["contract"] == PANDA
        and spec["sha256"] == metadata(source)["trajectory_sha256"]
        and spec["render_id"] == version_path(rgb).name
        and len(proof["checked"]) == proof["frames"] == 99,
        "The loader must verify every linked command of the public handover",
    )
    write_json(dst / "loader.json", {"source": spec, "proof": proof})


def pack_interrupted(pair, row, archive, base):
    """Keep the original start and partial parent trace separate from the retry."""
    if "prior_chain" in row:
        prior = pair / row["prior_chain"]
        require(
            prior.parent == pair
            and prior.name.startswith("partial-chain-")
            and prior.resolve() == pair.resolve() / prior.name
            and not row["qualified"],
            "Unexpected previous chain",
        )
        if row["group"] == "C-E":
            archive.writestr(
                base + prior.name + "/telemetry.csv",
                anonymous_csv(prior / "C-E-telemetry.csv"),
            )
            return
        if row["status"] == "unpaired":
            folder = prior / row["group"]
            original = read(folder / "attempt.json")
            require(
                original["status"] == "complete"
                and all(row[k] == v for k, v in original.items() if k != "status"),
                "Changed previous capture",
            )
            prefix = base + prior.name + "/"
            archive.write(folder / "attempt.json", prefix + "attempt.json")
            archive.writestr(
                prefix + "telemetry.csv", anonymous_csv(folder / "telemetry.csv")
            )
            if row["group"] == "C":
                job = folder / original["workers"][0]["jobdir"]
                for name in ("controls.csv", "trace.npy"):
                    archive.write(job / name, prefix + name)
            return
    require(
        row["status"] == "incomplete"
        and not row["qualified"]
        and row["group"] in tuple("ABCDEF")
        and type(row["start_ns"]) is int
        and row.get("wall_s") is None,
        "Unexpected unqualified attempt",
    )
    journal = {k: row[k] for k in ("group", "seed", "status", "start_ns")}
    files = (
        [prior / row["group"] / "attempt.json"]
        if "prior_chain" in row
        else pair.glob(row["group"] + "-incomplete-*/attempt.json")
    )
    matches = [p for p in files if read(p) == journal]
    require(len(matches) == 1, "Cannot identify original interrupted attempt")
    folder = matches[0].parent
    prefix = base + f"interrupted-{row['start_ns']}/"
    archive.write(matches[0], prefix + "attempt.json")
    archive.writestr(prefix + "telemetry.csv", anonymous_csv(folder / "telemetry.csv"))
    # A worker may end in the middle of a write. Export only complete, numeric
    # progress checkpoints. Paths, IDs of processes and raw shards stay local.
    events = []
    for log in folder.glob("*/logs/*/events.jsonl"):
        for line in log.read_bytes().splitlines():
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if event.get("stage") in ("capture", "render") and "total" in event:
                key = "sample" if event["stage"] == "render" else "completed"
                events.append(
                    {k: event[k] for k in ("stage", "monotonic_ns", key, "total")}
                )
    archive.writestr(
        prefix + "progress.json",
        json.dumps(sorted(events, key=lambda e: e["monotonic_ns"]), allow_nan=False),
    )


def pack_suite(root, dst):
    data = read(root / "summary.json")
    require(
        data["comparable"]
        and not data["issues"]
        and data["protocol"]["scene"] in (DESK, PANDA),
        "Only verified public measurements can be packaged",
    )
    protocol = data["protocol"]
    if protocol["scene"] == PANDA:
        public_profile(PANDA, protocol["asset"])
    data["protocol"]["machine"]["gpu_uuid"] = "device-0"
    data["privacy"] = (
        "Device UUID pseudonymized. Wall-clock UNIX anchors omitted from public CSV copies."
    )
    write_json(dst / "summary.json", data)
    for name in (
        "attempts.csv",
        "report.html",
        "control.svg",
        "memory.svg",
        "cost.svg",
    ):
        shutil.copyfile(root / name, dst / name)
    with ZipFile(dst / "measurements.zip", "w", compression=ZIP_DEFLATED) as z:
        if protocol["scene"] == PANDA and (root / "source-hashes.json").exists():
            pack_snapshot(root, z)
        for name in ("summary.json", "attempts.csv"):
            z.write(dst / name, name)
        for rec in data["attempts"]:
            pair = f"pair-{rec['pair']:02d}"
            group = rec["group"]
            base = f"{pair}/{group}/"
            if not rec["qualified"]:
                pack_interrupted(root / pair, rec, z, base)
                continue
            folder = root / pair / group
            path = (
                root / pair / "C-E-telemetry.csv"
                if group == "C-E"
                else folder / "telemetry.csv"
            )
            z.writestr(base + "telemetry.csv", anonymous_csv(path))
            if group in ("A", "B", "C", "D"):
                job = folder / rec["workers"][0]["jobdir"]
                for name in ("controls.csv", "trace.npy"):
                    z.write(job / name, base + name)
            if group == "C-E":
                for names in ("A-E", "B-E", "A-B", "E-F"):
                    path = root / pair / ("pixels-" + names + ".csv")
                    z.write(path, pair + "/" + path.name)


def pack_demo(src, rgb, dst):
    meta = metadata(src)
    scene = meta["scene"]
    name = public_profile(scene["profile"], scene["asset"])
    require(
        scene.get("variant") == name
        and not scene["diagnostic"]
        and scene["cameras"]
        == training_views(name, scene["cameras"][0]["resolution"][0]),
        "Use the original built-in demonstration cameras",
    )
    v = version_path(rgb)
    capture = read(src / "capture.json")
    require(
        not capture["result"]["training_products"]
        and read(v / "index.json")["recipe"]["mode"] == "serial",
        "The release sample uses a viewport-only capture and three serial views",
    )
    showcase(src, rgb, dst / "showcase.html")
    job = Path(capture["jobdir"]).name
    capture["jobdir"] = "logs/" + job
    with ZipFile(dst / f"{name}-sample.zip", "w", compression=ZIP_DEFLATED) as z:
        z.writestr(f"{name}/capture.json", json.dumps(capture, indent=2))
        if name == "panda":
            for key in ("trace.npy", "controls.csv"):
                z.write(src / "logs" / job / key, f"{name}/logs/{job}/{key}")
        z.writestr(
            f"{name}/logs/{job}/telemetry.csv",
            anonymous_csv(src / "logs" / job / "telemetry.csv"),
        )
        for key in ("manifest.json", "trajectory.hdf5"):
            z.write(src / key, f"{name}/" + key)
            z.write(v / "episode" / key, "rgb/versions/" + v.name + "/episode/" + key)
        z.write(src / "preview/index.json", f"{name}/preview/index.json")
        for k in range(meta["samples"]):
            key = f"preview/{k:06d}.jpg"
            z.write(src / key, f"{name}/" + key)
        z.write(rgb / "render.json", "rgb/render.json")
        for key in ("images.hdf5", "index.json"):
            z.write(v / key, "rgb/versions/" + v.name + "/" + key)


def pack_offline(root, source, dst):
    data = read(root / "summary.json")
    require(
        data["schema"] == "s2h.offline_study.v1"
        and data["source"] == metadata(source)["trajectory_sha256"],
        "The resolution study must use the included desk recording",
    )
    data["uuid"] = "device-0"
    data["privacy"] = (
        "Device UUID pseudonymized. Wall-clock UNIX anchors omitted from public CSV copies."
    )
    require(
        len(data["attempts"]) == data["repeats"] * 2
        and all(r["ok"] for r in data["attempts"]),
        "Only complete paired studies can be included",
    )
    with ZipFile(dst / "offline-1280.zip", "w", compression=ZIP_DEFLATED) as z:
        for i in range(1, data["repeats"] + 1):
            pair = f"pair-{i:02d}"
            for g in "EF":
                folder = root / pair / g
                z.writestr(
                    pair + "/" + g + "/telemetry.csv",
                    anonymous_csv(folder / "telemetry.csv"),
                )
            for name in ("pixels.csv", "differences.json"):
                z.write(root / pair / name, pair + "/" + name)
        write_json(dst / "offline-1280.json", data)
        z.write(dst / "offline-1280.json", "summary.json")


def pack_calibration(online, serial, dst):
    from check_visual import audit_pair

    scene = metadata(version_path(online) / "episode")["scene"]
    public_profile(scene["profile"], scene["asset"])
    require(
        scene["profile"] == read(dst / "summary.json")["protocol"]["scene"],
        "Calibration scene mismatch",
    )
    report = audit_pair(online, serial)
    require(
        report["settings"]["cameras"]
        == read(dst / "summary.json")["protocol"]["cameras"],
        "Use calibration at the benchmark resolution",
    )
    write_json(dst / "calibration.json", report)
    with ZipFile(dst / "calibration.zip", "w", compression=ZIP_DEFLATED) as z:
        z.write(dst / "calibration.json", "summary.json")
        for mode, path in (("online", online), ("serial", serial)):
            v = version_path(path)
            z.write(path / "render.json", mode + "/render.json")
            for name in (
                "images.hdf5",
                "index.json",
                "episode/manifest.json",
                "episode/trajectory.hdf5",
            ):
                z.write(v / name, f"{mode}/versions/{v.name}/{name}")


def hashes(out):
    files = sorted(x for x in out.iterdir() if x.is_file() and x.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text(
        "".join(digest(x) + "  " + x.name + "\n" for x in files), encoding="utf-8"
    )


def pack_probe(source, out):
    """Distribute device samples and timings without the executable path or device UUID."""
    from sim2hand.diagnosis import payload, write_probe

    run = read(source / "diagnosis.json")
    job = source / "logs" / Path(run["jobdir"]).name
    request = read(job / "request.json")
    variant = request.get("variant", "desk")
    require(
        request["mode"] == "probe"
        and not request.get("restorer")
        and variant in ("desk", "panda")
        and request["specs"] == training_views(variant, request["camera_width"])
        and run["result"]["status"] == "complete"
        and run["result"]["specs"] == request["specs"]
        and run["result"]["scene"] == (PANDA if variant == "panda" else DESK),
        "Only a complete probe of a built-in benchmark scene can be shared",
    )
    data = payload(run)
    require(
        [s["products"] for s in data["stages"]] == [0, 0, 1, 2, 3, 3]
        and (data["stages"][1]["viewport_events"] or 0) >= 5
        and data["stages"][1]["viewport_events"] == data["stages"][1]["events"],
        "Probe must add each camera separately",
    )
    write_probe(run, out / "diagnosis.html")
    events = [
        json.loads(line)
        for line in (job / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    with ZipFile(out / "probe.zip", "w", compression=ZIP_DEFLATED) as z:
        z.writestr("measurements.json", json.dumps(data, ensure_ascii=False))
        z.writestr("telemetry.csv", anonymous_csv(job / "telemetry.csv"))
        z.writestr(
            "timing.json",
            json.dumps(
                dict(
                    start_ns=run["start_ns"],
                    events=[
                        [event["stage"], event["monotonic_ns"]] for event in events
                    ],
                )
            ),
        )


def pack(
    bench,
    source,
    rgb,
    out,
    offline=None,
    calibration=None,
    wide=None,
    probe=None,
    loader=None,
):
    out.mkdir(exist_ok=True, parents=True)
    scene = metadata(source)["scene"]["profile"]
    require(
        read(bench / "summary.json")["protocol"]["scene"] == scene,
        "Sample and benchmark scenes differ",
    )
    if wide:
        require(
            read(wide[0] / "summary.json")["protocol"]["scene"] == scene,
            "Benchmark scenes differ",
        )
    if probe:
        require(
            read(probe / "diagnosis.json")["result"]["scene"] == scene,
            "Probe and sample scenes differ",
        )
    pack_suite(bench, out)
    pack_demo(source, rgb, out)
    if probe:
        pack_probe(probe, out)
    if loader:
        pack_loader(loader, source, rgb, out)
    if offline:
        pack_offline(offline, source, out)
    if calibration:
        pack_calibration(*calibration, out)
    if wide:
        folder = out / "hires"
        folder.mkdir(exist_ok=True)
        pack_suite(wide[0], folder)
        pack_calibration(*wide[1:], folder)
        hashes(folder)
    hashes(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("bench", "source", "rgb", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--calibration", type=Path, nargs=2, metavar=("ONLINE", "SERIAL"))
    p.add_argument(
        "--probe", type=Path, help="A complete public per-camera probe directory"
    )
    p.add_argument(
        "--loader", type=Path, help="Local LeRobot export of the Panda sample"
    )
    p.add_argument("--wide", type=Path, nargs=3, metavar=("SUITE", "ONLINE", "SERIAL"))
    p.add_argument(
        "--offline",
        type=Path,
        help="Optional paired 1280 × 960 study on the included recording",
    )
    pack(**vars(p.parse_args()))
