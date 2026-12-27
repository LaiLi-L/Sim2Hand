"""A single camera's private, temporary output. Commit lives in the parent."""

from contextlib import ExitStack

import h5py
import numpy as np

from .adapters.isaac.vision import encode

_REQUIRED = {
    "rgb",
    "frame_id",
    "pose",
    "attempts",
    "elapsed",
    "errors",
    "physics_delta",
    "time_delta",
}


class Shards:
    def __init__(self, job, specs):
        self.paths = job["shards"]
        self.specs = specs
        self.stack = ExitStack()
        self.files = {}
        self.columns = {}
        self.quality = job.get("quality", 90)
        self.rows = 0
        self.pending = False

    def __enter__(self):
        try:
            for spec in self.specs:
                name = spec["id"]
                f = self.stack.enter_context(h5py.File(self.paths[name], "x"))
                f.attrs["camera"] = name
                self.files[name] = f
            return self
        except BaseException:
            self.stack.close()
            raise

    def append(self, sample_id, segment, control, outputs):
        if self.pending:
            raise RuntimeError("Previous camera sample failed")
        # A host may catch a write error inside the context. No camera in
        # this set can be committed if one row was only partially written.
        self.pending = True
        if sample_id != self.rows:
            raise ValueError(f"Expected sample {self.rows}, got {sample_id}")
        if outputs.keys() != self.files.keys():
            raise ValueError(f"Camera set changed at sample {sample_id}")
        for name, f in self.files.items():
            data = dict(
                outputs[name], sample_id=sample_id, segment=segment, control_id=control
            )
            missing = _REQUIRED - data.keys()
            if missing:
                raise ValueError(f"{name} sample {sample_id} missing {sorted(missing)}")
            data["jpeg"] = encode(data.pop("rgb"), self.quality)
            if not self.rows:
                self.columns[name] = {}
                for key, value in data.items():
                    x = np.asarray(value)
                    if key == "jpeg":
                        ds = f.create_dataset(
                            key,
                            (0,),
                            maxshape=(None,),
                            dtype=h5py.vlen_dtype(np.dtype("uint8")),
                            chunks=(64,),
                        )
                    else:
                        ds = f.create_dataset(
                            key,
                            (0, *x.shape),
                            maxshape=(None, *x.shape),
                            dtype=x.dtype,
                            chunks=(128, *x.shape),
                        )
                    self.columns[name][key] = ds
            columns = self.columns[name]
            if columns.keys() != data.keys():
                raise ValueError(f"{name} fields changed at sample {sample_id}")
            for key, value in data.items():
                ds = columns[key]
                if self.rows and key != "jpeg":
                    x = np.asarray(value)
                    if x.shape != ds.shape[1:] or not np.can_cast(
                        x.dtype, ds.dtype, casting="safe"
                    ):
                        raise ValueError(
                            f"{name}/{key} shape or type changed at sample {sample_id}"
                        )
                if self.rows >= len(ds):
                    ds.resize(self.rows + 128, axis=0)
                ds[self.rows] = value
        self.rows += 1
        self.pending = False

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None and not self.pending:
                for columns in self.columns.values():
                    for ds in columns.values():
                        ds.resize(self.rows, axis=0)
                for f in self.files.values():
                    f.attrs["complete"] = True
        finally:
            self.columns.clear()
            self.stack.close()
