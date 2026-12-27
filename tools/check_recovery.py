"""An opt-in real worker interruption. Run on a NEW result directory."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from sim2hand import runtime
from sim2hand.episode import metadata
from sim2hand.render import inspect_render, render, version_path
from sim2hand.storage import digest, write_json


def frame_digest(stream):
    h = hashlib.sha256()
    for jpeg in stream["jpeg"]:
        h.update(len(jpeg).to_bytes(8, "big"))
        h.update(jpeg)
    return h.hexdigest()


def compare_jpegs(recovered, clean):
    """Report exact agreement separately from the required frame ID checks."""
    comparison = {}
    for name in recovered["streams"]:
        key = f"streams/{name}/jpeg"
        a, b = recovered[key], clean[key]
        comparison[name] = {
            "frames": len(a),
            "identical": sum(np.array_equal(x, y) for x, y in zip(a, b, strict=True)),
        }
    return comparison


def verify(source, out, clean, preset="serial"):
    assert not out.exists() and not clean.exists()
    meta = metadata(source)
    source_digest = meta["trajectory_sha256"]
    views = [v["id"] for v in meta["scene"]["cameras"]]
    if len(views) < 2 or meta["samples"] < 8:
        raise ValueError(
            "Select a recording with two or more views and at least eight states"
        )
    prior, interrupted = views[:2]
    real_launch = runtime.launch

    def inject(job, *args, **kwargs):
        if interrupted in (c["id"] for c in job["specs"]):
            job = dict(job, test_stop_after=7, test_stop_camera=interrupted)
        return real_launch(job, *args, **kwargs)

    with patch("sim2hand.render.launch", inject):
        try:
            render(source, out, preset=preset)
        except RuntimeError as exc:
            if "Recovery test stopped" not in str(exc):
                raise
        else:
            raise AssertionError("Second camera did not stop")
    assert not (out / "render.json").exists()
    files = list((out / "cache").glob("*.hdf5"))
    partial = list((out / "cache").glob("*.inprogress"))
    assert len(files) == 1 and len(partial) == int(preset == "serial")
    assert not list((out / "cache").glob("*.ready"))
    high = files[0]
    first = digest(high)
    with h5py.File(high, "r") as f:
        assert f.attrs["camera"] == prior
        original_frames = frame_digest(f)
    if partial:
        with h5py.File(partial[0], "r") as f:
            assert not f.attrs.get("complete") and np.array_equal(
                f["sample_id"][:7], np.arange(7)
            )
            assert sum(bool(len(jpg)) for jpg in f["jpeg"]) == 7
    receipt = dict(
        source=source_digest,
        preset=preset,
        after_camera=prior,
        failed_camera=interrupted,
        partial_samples=7,
        prior_sha256=first,
        first_log=json.loads((out / "last-run.json").read_text(encoding="utf-8"))[
            "status"
        ],
    )
    write_json(out / "recovery.json", receipt)
    print(
        "Failure injected, first stream closed and partial stream excluded",
        flush=True,
    )
    recovered = render(source, out, preset=preset)
    reused = [s["camera"] for s in recovered["stages"] if s.get("reused")]
    assert reused == [prior] and recovered["stages"][0]["sha256"] == first
    if preset == "serial":
        assert digest(high) == first
        receipt["first_sha256_after"] = first
    else:
        assert not list((out / "cache").glob("*.hdf5"))
    print("Resumed. Running independent clean comparison", flush=True)
    render(source, clean, preset=preset)
    x, y = inspect_render(out), inspect_render(clean)
    assert x["decoded"] == y["decoded"] and x["cameras"] == y["cameras"]
    with (
        h5py.File(version_path(out) / "images.hdf5") as a,
        h5py.File(version_path(clean) / "images.hdf5") as b,
    ):
        assert frame_digest(a["streams/" + prior]) == original_frames
        receipt["jpeg_comparison"] = compare_jpegs(a, b)
        for cam in x["cameras"]:
            for key in ("sample_id", "segment", "control_id"):
                k = "streams/" + cam + "/" + key
                np.testing.assert_array_equal(a[k][:], b[k][:])
    assert metadata(source)["trajectory_sha256"] == source_digest
    receipt.update(
        reused=reused,
        prior_frames_sha256=original_frames,
        matching_ids=True,
        decoded_each=x["decoded"],
        recovered=x["checks"],
        clean=y["checks"],
    )
    write_json(out / "recovery.json", receipt)
    print(
        "Complete",
        x["decoded"],
        "frames per run with matching IDs, identical source and retained shard",
    )
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("source", "out", "clean"):
        p.add_argument(key, type=Path)
    p.add_argument("--preset", choices=("serial", "reuse"), default="serial")
    verify(**vars(p.parse_args()))
