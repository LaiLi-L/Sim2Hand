"""Cross-check reconstruction against historical image rows, including one-step shifts."""

from pathlib import Path
import argparse
import csv

import h5py
import numpy as np

from sim2hand.compat import compat_version, inspect_compat
from sim2hand.inspect import decode, require
from sim2hand.storage import digest, write_json


def read(ds, i):
    return decode(ds[i], (320, 240)).astype(np.int16)


def compare(reference, output):
    base = compat_version(output)
    inspect_compat(output)
    stats = {}
    with (
        h5py.File(reference) as a,
        h5py.File(base / "native.hdf5") as f,
        h5py.File(base / "images.hdf5") as b,
        (output / "reference.csv").open("w", newline="", encoding="utf-8") as file,
    ):
        for key in (
            "observations/qpos",
            "observations/object_pose",
            "action",
            "physics_steps",
        ):
            np.testing.assert_array_equal(f[key][:], a[key][:])
        writer = csv.writer(file)
        writer.writerow(
            [
                "camera",
                "row",
                "mae_previous",
                "mae_current",
                "mae_next",
                "distinguishable",
            ]
        )
        for key, ds in b["observations/images"].items():
            old = a["observations/images/" + key]
            n = len(ds)
            require(len(old) == n and n > 2, "Expected matching lengths")
            diffs = []
            prev = None
            cur = read(old, 0)
            good = []
            for i in range(n):
                rgb = read(ds, i)
                nxt = read(old, i + 1) if i + 1 < n else None
                values = [
                    round(float(np.mean(np.abs(rgb - x))), 6) if x is not None else None
                    for x in (prev, cur, nxt)
                ]
                different = (
                    prev is not None
                    and nxt is not None
                    and min(float(np.mean(abs(x - cur))) for x in (prev, nxt)) > 1.0
                )
                if different:
                    good.append(values)
                writer.writerow([key, i, *values, int(different)])
                diffs.append(values[1])
                prev, cur = cur, nxt
            stats[key] = dict(
                count=n,
                median=float(np.median(diffs)),
                p95=float(np.percentile(diffs, 95)),
                max=max(diffs),
                row_of_max=int(np.argmax(diffs)),
                examples=[diffs[j] for j in (0, n // 2, n - 1)],
                separated=len(good),
                closest_current=sum(y < min(x, z) for x, y, z in good),
                median_by_lag=np.median(good, axis=0).tolist() if good else None,
            )
    write_json(
        output / "reference.json",
        dict(
            reference_sha256=digest(reference),
            results=stats,
            scope="Agreement with legacy images only. Does not establish independent capture timing. RGB8 MAE.",
        ),
    )
    for k, item in stats.items():
        print(k, item)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("reference", type=Path)
    ap.add_argument("output", type=Path)
    compare(**vars(ap.parse_args()))
