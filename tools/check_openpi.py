"""Offline OpenPI data boundary only. No tokenizer, model, weights, optimiser or training."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import runpy

import numpy as np

from sim2hand.contracts import CAMERAS, swap_osc
from sim2hand.export import _source, model_arrays, letterbox, _image, HORIZON
from sim2hand.storage import write_json, digest

OPENPI = "215abfb217dbac7d5f1273282331b9b1866c0479"
LEROBOT = "0cf864870cf29f4738d3ade893e6fd13fbd7cdb5"


def check_one(folder, source, kind, panda_adapter):
    from openpi.training import data_loader, config
    from openpi.models.pi0_config import Pi0Config
    from openpi.policies import aloha_policy
    from openpi import transforms as tr
    import lerobot

    run = folder / kind
    record = json.loads((run / "s2h-source.json").read_text(encoding="utf-8"))
    assert record["sha256"] == digest(source) and record["kind"] == kind
    raw_cfg = config.DataConfig(
        repo_id=kind, action_sequence_keys=("action",), prompt_from_task=True
    )
    model = Pi0Config(action_dim=32, action_horizon=HORIZON, pi05=kind == "panda")
    dataset = data_loader.create_torch_dataset(raw_cfg, HORIZON, model)
    repack = tr.RepackTransform(
        dict(
            state="observation.state",
            actions="action",
            prompt="prompt",
            images={c: "observation.images." + c for c in CAMERAS},
        )
    )
    mask = tr.make_bool_mask(6, -1, 6, -1)
    if kind == "panda":
        adapter = runpy.run_path(str(panda_adapter.resolve(strict=True)))
        ops = [repack, adapter["PandaInputs"]()]
        inverse = [adapter["PandaOutputs"]()]
    else:
        ops = [
            repack,
            aloha_policy.AlohaInputs(adapt_to_pi=False),
            tr.DeltaActions(mask),
        ]
        inverse = [
            tr.AbsoluteActions(mask),
            aloha_policy.AlohaOutputs(adapt_to_pi=False),
        ]
    ops.extend([tr.ResizeImages(224, 224), tr.PadStatesAndActions(32)])
    transformed = data_loader.TransformedDataset(dataset, ops)
    outputs = tr.compose(inverse)
    images = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    observations = []
    with _source(source, kind == "cobot") as (info, q, u, t, streams, native):
        n = len(q)
        assert len(dataset) == len(transformed) == n
        assert np.max(abs(q[0])) > 0.1
        jump = int(np.argmax(np.linalg.norm(np.diff(u, axis=0), axis=1))) + 1
        for k in sorted({0, n // 2, n - HORIZON, n - 2, n - 1, jump}):
            item = dataset[k]
            got = transformed[k]
            assert str(got["prompt"]) == info["task"] == item["prompt"]
            ids = np.arange(k, k + HORIZON)
            valid = ids < n
            np.testing.assert_array_equal(np.asarray(item["action_is_pad"]), ~valid)
            np.testing.assert_allclose(
                float(item["timestamp"]), t[k] - t[0], rtol=0, atol=1e-5
            )
            expected = u[np.minimum(ids, n - 1)]
            np.testing.assert_array_equal(item["action"], expected)
            want_q, want_u = model_arrays(kind, q[k], expected)
            np.testing.assert_allclose(got["state"], want_q, rtol=0, atol=1e-6)
            np.testing.assert_allclose(got["actions"], want_u, rtol=0, atol=1e-6)
            assert set(got["image"]) == set(images) and all(got["image_mask"].values())
            for name, label in zip(CAMERAS, images):
                rgb = _image(streams, name, k, info)
                np.testing.assert_array_equal(got["image"][label], letterbox(rgb))
            restored = outputs(
                dict(state=got["state"].copy(), actions=got["actions"].copy())
            )["actions"]
            if kind == "panda":
                restored = swap_osc(restored)
            delta = float(abs(restored[valid] - native[k : min(n, k + HORIZON)]).max())
            assert delta < 2e-6
            observations.append(
                dict(
                    row=k,
                    valid=int(valid.sum()),
                    padding=(~valid).tolist(),
                    inverse_max=delta,
                    images=3,
                )
            )
    return dict(
        kind=kind,
        openpi=OPENPI,
        lerobot=LEROBOT,
        dataset=record["sha256"],
        frames=n,
        observations=observations,
        camera_keys=images,
        action_horizon=HORIZON,
        resize=[224, 224],
        model_width=32,
        adapt_to_pi=False,
        delta_mask=mask if kind == "cobot" else [False] * 14,
        loader="openpi.training.data_loader.create_torch_dataset + TransformedDataset",
        scope="raw task + image, state and action transforms. No normalization statistics, tokenizer, model, policy or training",
        modules=dict(
            openpi_data_loader=digest(data_loader.__file__),
            lerobot_init=digest(lerobot.__file__),
        ),
        versions={
            k: importlib.metadata.version(k)
            for k in ("numpy", "datasets", "jax", "torch", "flax", "Pillow")
        },
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("runs/lerobot"))
    ap.add_argument("--cobot", type=Path)
    ap.add_argument("--panda", type=Path)
    ap.add_argument(
        "--panda-adapter",
        type=Path,
        help="Trusted Python file defining PandaInputs and PandaOutputs",
    )
    ap.add_argument("--revisions", type=Path, required=True)
    args = ap.parse_args()
    if not args.cobot and not args.panda:
        ap.error("Provide --cobot or --panda")
    if args.panda and not args.panda_adapter:
        ap.error("--panda requires --panda-adapter")
    for package, ref in (("openpi", OPENPI), ("lerobot", LEROBOT)):
        if (args.revisions / package / "revision").read_text().strip() != ref:
            raise ValueError(f"Use {package} revision {ref}")
    os.environ.update(
        HF_LEROBOT_HOME=str(args.root.resolve()),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="-1",
        JAX_PLATFORMS="cpu",
    )
    for kind, src in (("cobot", args.cobot), ("panda", args.panda)):
        if src:
            print("Checking", kind, flush=True)
            result = check_one(args.root, src, kind, args.panda_adapter)
            write_json(args.root / kind / "openpi-proof.json", result)
            print(
                kind, len(result["observations"]), "OpenPI windows passed", flush=True
            )


if __name__ == "__main__":
    main()
