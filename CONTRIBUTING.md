# Contributing

Start with the [examples](examples/README.md) and [dual Panda benchmark](docs/handover.md#reproduce-the-benchmark). Keep the core import usable without a simulator, GPU, web framework or training stack.

## Local checks

```bash
python -m pip install -e ".[test,monitor]"
python -m pytest -q
```

On Windows, an editable install can raise `UnicodeEncodeError` when setuptools writes a checkout path containing characters outside the system code page. Use `python -m pip install ".[test,monitor]"` and reinstall after changes, or use a checkout path the system code page supports.

To check only the new camera study, [download the compact bundle](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0-study.zip) and follow the [CPU instructions](docs/study.md).

The [release bundle](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0.zip) includes the full recordings used for the example and the measured evidence for each benchmark. The Git tree holds summaries and checksums. If working in a Git checkout, download the matching release archive and run the first line below to restore the optional files. A complete release directory can start at line two.

```bash
python tools/restore_results.py Sim2Hand-1.2.0.zip
python tools/verify_results.py
python tools/verify_portable.py
python tools/verify_portable.py --results docs/results/reuse
python tools/check_reserve.py docs/results/panda
python tools/check_visual.py docs/results/panda/hires/calibration.zip
```

For a simulator adapter, include a small host-owned loop, declare the clock and units, and compare a bare run against the recorded one. For a renderer, document scene restoration, camera frames and the test for stale images. Keep real-time camera consumers explicit.

## Interface and media

Use Playwright with a local Chromium browser that can decode H.264. Set `S2H_BROWSER` to its executable if needed. The README preview also needs FFmpeg. The local Markdown checks use `markdown-it-py`. Run these commands in the project environment with the full evidence files restored.

```bash
python tools/check_studio.py --media docs/media
python tools/check_showcase.py docs/results/panda/showcase.html docs/results/panda/report.html docs/results/panda/diagnosis.html docs/results/panda/reserve.html
python tools/make_readme.py
python tools/check_readme.py
```

`make_readme.py` builds the [gallery](docs/demo.html), GitHub preview, benchmark figures and light and dark logos. Edit the source artwork in [mark.svg](src/sim2hand/web/mark.svg) and [lettering.svg](src/sim2hand/web/lettering.svg). Both render without installed fonts. To replace the videos, [record the MuJoCo examples](examples/README.md#record-the-mujoco-examples) and run `python tools/export_clips.py runs/gallery` before rebuilding the preview.

For real Kit acceptance, use an idle GPU and a new output directory for each command. The host test checks the setup probe, capture, optics editor and rendering. The last command checks that repeated recording sessions release their training cameras.

```bash
python tools/check_studio.py --isaac runs/ui-check
python tools/check_studio.py --isaac runs/ui-reuse --reuse
python tools/check_host_studio.py runs/host-check --host examples/isaac/usd_cameras.py
s2h capture tools/check_attach_cycles.py --out runs/cycles
```

## Build a local release

Start with the complete evidence directory. Use Python 3.11 with pip, wheel and setuptools 77 or newer. The builder stages an explicit set of source files, verifies the wheel against the package tree and checks nested archives for local paths and identifiers. The installation check uses a new virtual environment.

```bash
python tools/release.py
python tools/check_demo.py
python tools/check_distribution.py dist/sim2hand-1.2.0-py3-none-any.whl
```

The installation check removes its temporary environment and extracted recordings on exit. To retain them for debugging, supply a new folder as the second argument. An offline wheelhouse can be passed with `--wheelhouse`.

The zip includes the wheel under `wheels/`. The runtime wheel excludes datasets and developer tools. The optional browser check exercises the standalone download, the gallery with restored evidence and a checkout with only the five clips.

The [manual CPU workflow](.github/workflows/test.yml) runs the same build and isolated checks on Windows, Ubuntu and macOS. It downloads the matching private release for verification and runs on CPU. Keep the byte contents of `docs/results/` intact so the published checksums remain reproducible.

## Changes

Describe how to reproduce the issue, the change and what you tested. Share small reproducible examples. Keep private USD files, credentials, personal paths and third-party demonstrations out of patches. Include both peak memory and complete wall time when reporting a performance change.

Contributions to Sim2Hand use the [MIT license](LICENSE).
