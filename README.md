<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/logo-dark.svg">
    <img alt="Sim2Hand" src="docs/media/logo.svg" width="248">
  </picture>
</h1>

<p align="center">
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#isaac-sim">Isaac Sim</a> ·
  <a href="examples/isaac/attach.diff">Minimal diff</a> ·
  <a href="#python">Python</a> ·
  <a href="examples/README.md">Examples</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="LICENSE">MIT</a>
</p>

**Your Isaac scene fits in GPU memory, but three cameras don’t?** [Keep the live inputs](examples/isaac/attach.diff) your policy and operator need. Sim2Hand records commands and state around each control step, then renders training views one at a time.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/preview.png">
  <img src="docs/media/preview.gif" width="100%" alt="Dual Panda handover and wrist camera in Isaac Sim, stacking, lifting and can sorting in MuJoCo">
</picture>

![Dual Panda benchmark of peak GPU memory and time to produce 900 images](docs/media/performance.svg)

[Download the interactive demos](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0-demo.html) · [Download data and code](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0.zip) · [Release notes](https://github.com/LaiLi-L/Sim2Hand/releases/tag/v1.2.0)

## Quick start

Extract the [source bundle](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0.zip) or clone the repository. Open a terminal in the folder containing `pyproject.toml`. Use Python 3.11.

<details>
<summary>Create an isolated environment</summary>

```powershell
# Windows PowerShell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
python3.11 -m venv .venv
source .venv/bin/activate
```

</details>

```bash
python -m pip install ".[images,monitor]"
s2h ui
```

Choose **CPU** and click **Start capture** for a synthetic example. Open the report to step through the episode. Close Studio from the page or press Ctrl+C in the terminal.

<details>
<summary>Studio · Plan cameras, copy a command or export a recipe</summary>

![Sim2Hand Studio showing one live view and two deferred views](docs/media/studio.png)

</details>

Prefer the terminal? The core package uses only NumPy and h5py.

```bash
s2h demo --backend cpu --out runs/check
s2h inspect runs/check --html runs/check/report.html
```

**Real images without a simulator.** Open the [downloaded HTML](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0-demo.html) locally. Select **Inspect handover** and switch between the amber and teal parts, then click **Handover** to inspect both grippers. To validate all 300 JPEGs, run these commands from the extracted [release bundle](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0.zip).

```bash
python -m zipfile -e docs/results/panda/panda-sample.zip runs/sample
s2h export runs/sample/rgb --check-only --html runs/sample/report.html
```

The report checks 300 images and finds **99 training pairs with 297 images**. The last observation has no next command. Click a camera to inspect it at the current sample. This check works without LeRobot.

## Isaac Sim

Set `S2H_ISAAC_PYTHON` to the Isaac Sim 5.1 standalone directory or its launcher. Run `s2h doctor` for a quick check before starting Kit.

```powershell
# Windows PowerShell
$env:S2H_ISAAC_PYTHON = 'D:\isaacsim\python.bat'
```

```bash
# Linux
export S2H_ISAAC_PYTHON="$HOME/isaacsim/python.sh"
```

```bash
s2h doctor --backend isaac --probe-scene --variant panda --width 640 --out runs/probe
s2h demo --backend isaac --variant panda --width 640 --preset low-vram --out runs/handover
s2h render runs/handover --preset serial --out runs/rgb
s2h validate runs/rgb --html runs/report.html
```

Open `runs/probe/diagnosis.html` to see the cost of the viewport and each camera. Two Panda arms pass two free parts across the table in 20 simulated seconds. The recording produces **100 states × 3 views**. Repeat the render command to resume.

- **Need a live view?** Add `--live high` to both the probe and capture commands. Inspect the recording to see the overhead images before filling in the wrist views.
- **Repeated Kit startup taking too long?** Use `--preset reuse` on the render command. Cameras of the same resolution share one worker and take turns on one render product. `serial` starts a fresh worker per view.
- **Want a synchronized player?** Add `--save-preview` to capture. After rendering, run `s2h showcase runs/handover runs/rgb --out runs/play.html`. Studio offers the same option under **Advanced**.
- **Model missing?** Point `S2H_FRANKA_DESCRIPTION` to the [Franka model directory](docs/handover.md#model) included with the URDF importer. Use `--variant desk` for the procedural example and keyboard control.

### Bring your own script

Generate two editable examples. The Isaac Sim pusher needs no robot download. The MuJoCo arm runs independently. Stay in the current directory for all commands.

```bash
s2h init --out quickstart
s2h preflight quickstart/cameras.json --mount pusher
```

[Preflight](docs/preflight.md) reads declarations on CPU. Add `--input tool` to see how a controller changes the plan. Keep those inputs active in your host. Open `s2h ui --host quickstart/isaac.py` or run the commands below. The probe executes the host up to its first `attach`. Use trusted scripts.

```bash
s2h doctor --probe-scene --host quickstart/isaac.py --out runs/setup
s2h capture quickstart/isaac.py --out runs/session
s2h render runs/session --preset reuse --out runs/views
s2h validate runs/views --html runs/views.html
```

Expect 32 states and 64 images. Adapt `record()` to your loop or follow the [dual Panda host](examples/isaac/portable.py). To transfer the scene and state, run `s2h pack runs/session --out runs/session.zip`.

**MuJoCo only** · With `mujoco` installed, run `python quickstart/mujoco.py --out runs/arm`, then `s2h inspect runs/arm --html runs/arm.html` to review 60 states and controls.

[Scene requirements](docs/portable.md) · [One live view](examples/isaac/mixed.py) · [Read USD cameras](examples/isaac/usd_cameras.py) · [MuJoCo](examples/README.md#run-the-mujoco-check) · [Troubleshooting](examples/README.md#troubleshooting)

## Python

Mark policy inputs with `"consumers": ["policy"]` and training views with `"consumers": ["training"]`. This joint-position controller runs at 60 Hz under `s2h capture`. When launching the script yourself, pass `output="runs/session"` to `attach`.

```python
import sim2hand as s2h
from sim2hand.adapters.isaac import IsaacAdapter

cfg = s2h.Config(record_hz=5)
plan = cfg.resolve(camera_specs)
for spec in camera_specs:
    if plan["cameras"][spec["id"]]["effective"] == "live":
        create_camera(spec)

host = IsaacAdapter.from_scene(
    world, robot, None, camera_specs, portable=True, control_hz=60,
    task="Pick up the block",
)
with s2h.attach(host, config=cfg) as rec:
    for k in range(num_controls):
        q = host.q()
        u = policy(q)
        rec.before_step(q, u, control_id=k)
        apply_action(u)
        step_host()
        rec.after_step(control_id=k)
```

[Portable recording](docs/portable.md) discovers rigid bodies and tracks every registered arm, root and link in metre-scale Z-up scenes. If you need a custom scene builder, see the [restorer example](examples/isaac/my_cell.py).

## Benchmarks

The interactive experiment compares three live cameras with `low-vram` capture and `serial` reconstruction. The [headless comparison](#headless-capture) also measures `reuse`.

**RTX 4060 Laptop 8 GB · Windows 11 · Isaac Sim 5.1 · D3D12**

Two Panda arms exchanged parts six times in 60 simulated seconds. Each workflow delivered 900 images across three views at 8 samples per pixel and JPEG quality 90. The table shows median device-wide peaks and end-to-end times for three paired runs. Times include startup, capture, rendering, validation and shutdown.

| Resolution | Preview request | Training images | Peak MiB | Total time |
|---|---:|---|---:|---:|
| 1280×960 | 60 Hz | Live | 3877 | 3007.0 s |
| 1280×960 | 15 Hz | Live | 3854 | 1073.2 s |
| 1280×960 | 15 Hz | Record, then render serially | **2700** | **771.1 s** |
| 320×240 | 60 Hz | Live | 2871 | 541.9 s |
| 320×240 | 15 Hz | Live | 2869 | **226.0 s** |
| 320×240 | 15 Hz | Record, then render serially | **2639** | 242.8 s |

The paired comparison holds the preview schedule at 15 Hz. At 1280×960, serial rendering used **29.55% less peak VRAM** and finished **39.45% sooner**. At 320×240, serial rendering used **6.94% less peak VRAM** and took **7.43% longer**. Percentages are medians of the three paired changes.

[Reproduce](docs/handover.md#reproduce-the-benchmark) · [1280×960 results](docs/results/panda/hires/attempts.csv) · [320×240 results](docs/results/panda/attempts.csv) · [Tested configurations](PROJECT_STATUS.md)

### Headless capture

[Compare three workflows](docs/portable.md#portable-capture-benchmarks) on the same 20-second handover. Each run produced 300 images. Capture peak measures the memory needed while the host runs. Workflow peak includes offline rendering on the same machine.

![Capture peak, workflow peak and elapsed time for three headless workflows](docs/results/reuse/comparison.svg)

At 1280×960, `reuse` reduced capture peak by **77.13%** and workflow peak by **25.55%** compared with three live views. End-to-end time was 7.17% shorter than live and 20.41% shorter than serial. Live finished first in one of the three blocks. At 320×240, reuse took 50.72% longer than live. These are [median paired changes](docs/portable.md#portable-capture-benchmarks).

[Download the CPU verification bundle](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0-study.zip) · [Recompute the figures](docs/study.md)

**When the third camera exceeds your budget.** With 4,608 MiB set aside, the probe stopped before creating the third 1280×960 training camera. With the same reserve, state capture and serial rendering produced all 300 images of a 20-second handover. See the [memory trace and commands](docs/handover.md#a-camera-exceeds-the-memory-budget).

## Development

[Contributing](CONTRIBUTING.md) · [Cite Sim2Hand](CITATION.cff) · [MIT license](LICENSE)
