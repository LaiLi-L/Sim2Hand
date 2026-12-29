# Contributing

Start with the [examples](examples/README.md) and [dual Panda benchmark](docs/handover.md#reproduce-the-benchmark). Keep the core import usable without a simulator, GPU, web framework or training stack.

## Local checks

```bash
python -m pip install -e ".[test,monitor]"
python -m pytest -q
```

On Windows, an editable install can raise `UnicodeEncodeError` when setuptools writes a checkout path containing characters outside the system code page. Use `python -m pip install ".[test,monitor]"` and reinstall after changes, or use a checkout path the system code page supports.

To verify the camera study, [download the compact bundle](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.3.1/Sim2Hand-1.3.1-study.zip) and follow the [CPU instructions](docs/study.md).

The [release bundle](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.3.1/Sim2Hand-1.3.1.zip) includes the full recordings used for the example and the measured evidence for each benchmark. The Git tree holds summaries and checksums. If working in a Git checkout, download the matching release archive and run the first line below to restore the optional files. A complete release directory can start at line two.

```bash
python tools/restore_results.py Sim2Hand-1.3.1.zip
python tools/verify_results.py
python tools/compact_study.py docs/results/compact --verify
python tools/compact_study.py docs/results/headless --verify
python tools/verify_portable.py
python tools/verify_portable.py --results docs/results/reuse
python tools/check_reserve.py docs/results/panda
python tools/check_visual.py docs/results/panda/hires/calibration.zip
```

For a simulator adapter, include a small host-owned loop, declare the clock and units, and compare a bare run against the recorded one. For a renderer, document scene restoration, camera frames and the test for stale images. Keep real-time camera consumers explicit.

## Interface and media

Use Playwright with a local Chromium browser that can decode H.264. Set `S2H_BROWSER` to its executable if needed. Install the MuJoCo and USD extras for the model checks. The video export and README preview need FFmpeg with H.264 encoding. The local Markdown checks use `markdown-it-py`. Run these commands with the full evidence files restored.

```bash
python -m pip install ".[test,monitor,mujoco,usd,gym]" playwright markdown-it-py
python tools/check_studio.py
python tools/check_cameras.py
python tools/check_toolbox.py --usd --video --media docs/media
python tools/check_recipes.py
python tools/check_suites.py
python tools/check_showcase.py docs/results/panda/showcase.html docs/results/panda/report.html docs/results/panda/diagnosis.html docs/results/panda/reserve.html
python tools/make_readme.py
python tools/check_readme.py
python tools/check_films.py
```

Use `python tools/check_cameras.py --no-images` on a host without OpenGL. On a desktop, run `python tools/check_micrave.py --no-gpu` and `python tools/check_micrave.py` in separate processes to compare one minute of CPU and memory use. The second check needs an NVIDIA device and NVML.

When updating the [camera studies](docs/benchmarks.md), keep each protocol in a separate output directory. Verify the results before copying `trials.json`, `frames.csv` and `timings.npz` from its `evidence/` subdirectory. The figure generator reads the observations directly and updates both SVGs and the interactive chart data. Use `python tools/check_readme.py` to check the accompanying table and percentages.

The [project page](docs/index.html) uses plain HTML, CSS and JavaScript. The filming tools need OpenGL and FFmpeg with an H.264 encoder. Run `python tools/film_tasks.py --out docs/media/tasks` to recreate the native films, posters, plots and task scores. Use `python tools/film_gym.py --out docs/media/tasks` for Gymnasium. Each command updates the corresponding entries in `series.js`. For the dual-arm films, follow the [stacking commands](docs/toolkit.md#dual-arm-tasks) and run `s2h extract runs/tower-rgb --video --out runs/films`.

To render the [Control Suite examples](docs/toolkit.md#deepmind-control-suite), save the four recordings under one directory. Run these commands in the same environment as the example. The views use the recorded states. Rulers, colors and trails are added only to the rendered scenes.

```bash
python examples/mujoco/control.py --task ball_in_cup-catch --out runs/control/ball_in_cup-catch --no-images
python examples/mujoco/control.py --task finger-spin --out runs/control/finger-spin --no-images
python examples/mujoco/control.py --task cheetah-run --out runs/control/cheetah-run --no-images
python examples/mujoco/control.py --task fish-swim --out runs/control/fish-swim --no-images
python tools/film_control.py --runs runs/control
python tools/film_paths.py --control runs/control
```

Rebuild the remaining plots with `python tools/film_series.py --tower runs/tower --desk runs/desk --gallery runs/gallery --handover`. Use the recordings that produced the films. Repeat `--gallery` for separate robosuite runs. After updating the paths and contact timelines, run `python tools/film_previews.py` to regenerate the two charts below Studio.

`check_films.py` verifies both previews and uses ffprobe to decode all views and check frame counts, timestamps and reset boundaries. `check_demo.py` tests chart seeking, paired episode measurements, CSV downloads and view switching on the page and in the standalone file.

`make_readme.py` builds the [handover study](docs/demo.html), GitHub preview, benchmark figures and light and dark logos. Edit the source artwork in [mark.svg](src/sim2hand/web/mark.svg) and [lettering.svg](src/sim2hand/web/lettering.svg). Both render without installed fonts. To replace the videos, [record the MuJoCo examples](examples/README.md#record-the-mujoco-examples) and run `python tools/export_clips.py runs/gallery` before rebuilding the preview.

To exercise every Gymnasium and Control Suite task in Studio, add `"gymnasium-robotics==1.4.3"` and `"dm-control==1.0.50"` to the Python 3.11 test environment. Run `python tools/check_suites.py --all` to open the reports, step through the camera choices and check the 3D paths. Without `--all` the test also checks setup guidance for missing packages.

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
python tools/check_distribution.py dist/sim2hand-1.3.1-py3-none-any.whl
```

The installation check removes its temporary environment and extracted recordings on exit. To retain them for debugging, supply a new folder as the second argument. An offline wheelhouse can be passed with `--wheelhouse`.

The zip includes the wheel under `wheels/`. The runtime wheel excludes datasets and developer tools. The optional browser check exercises the standalone download, the gallery with restored evidence and a checkout without the optional handover episode.

The [manual CPU workflow](.github/workflows/test.yml) runs the same build and isolated checks on Windows, Ubuntu and macOS. It restores the measured data from the v1.2.0 archive before testing the current package. Keep the byte contents of `docs/results/` intact so the published checksums remain reproducible.

## Changes

Describe how to reproduce the issue, the change and what you tested. Share small reproducible examples. Keep private USD files, credentials, personal paths and third-party demonstrations out of patches. Include both peak memory and complete wall time when reporting a performance change.

Contributions to Sim2Hand use the [MIT license](LICENSE).
