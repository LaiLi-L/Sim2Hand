<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/logo-dark.svg">
    <img alt="Sim2Hand" src="docs/media/logo.svg" width="248">
  </picture>
</h1>

<p align="center">
  <a href="https://laili-l.github.io/Sim2Hand/">Project page</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#mujoco">MuJoCo</a> ·
  <a href="#isaac-sim">Isaac Sim</a> ·
  <a href="#python">Python</a> ·
  <a href="examples/isaac/attach.diff">Integration diff</a> ·
  <a href="#benchmarks">Benchmarks</a>
</p>

**Sim2Hand is a lightweight robotics toolkit for MuJoCo and Isaac Sim.** Inspect a model, try a trajectory, record a run and turn it into camera views or training data. Work in the local Studio, from a terminal or inside your own simulation loop.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/preview.png">
  <img src="docs/media/preview.gif" width="100%" alt="Dual Panda stacking in Isaac Sim, quadrotor flight, rover slalom, a Gymnasium swimmer and a robosuite lift in MuJoCo">
</picture>

[Task guide](docs/toolkit.md) · [Examples](examples/README.md) · [Offline demos and downloads](https://github.com/LaiLi-L/Sim2Hand/releases) · [GPU memory](#gpu-memory) · [MIT](LICENSE)

## Quick start

**Explore [30 interactive demos](https://laili-l.github.io/Sim2Hand/#demos).** Step through a grasp, measure a distance in 3D or follow a quadrotor through two gates. For offline use, open [docs/index.html](docs/index.html) after downloading the project. The [sample data](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.3.1/Sim2Hand-1.3.1-samples.zip) includes a browser to inspect training windows.

**Run a task.** Open a terminal in the folder containing `pyproject.toml`. We recommend Python 3.11. For Isaac Sim, [start here](#isaac-sim).

Already using [uv](https://docs.astral.sh/uv/)? Try `uv run --isolated --no-project --python 3.11 --with-editable ".[mujoco]" s2h example slalom` and open `runs/slalom/report.html`.

<details>
<summary>Create a Python environment for Studio</summary>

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
python -m pip install ".[mujoco]"
s2h ui
```

1. In **Studio**, select **MuJoCo** and open **Push a puck**.
2. Click **Start capture**. The arm pushes a free puck toward the green ring.
3. Open **Render cameras** from the result, then **Inspect**. Step through the views and compare each joint with its command.

![Sim2Hand Studio with the MuJoCo examples and simulation tools](docs/media/studio.png)

**CPU quickstart** runs a synthetic example with just NumPy and h5py. Install with `python -m pip install .` and run `s2h ui`. To use the terminal alone, run `s2h demo --backend cpu --out runs/cpu`.

### Starter presets

Choose **Starter presets** in Studio or run `s2h launch --list`. Preview a plan before recording. Each preset has a named output folder under `runs/`.

```bash
s2h launch --preset wrist --plan-only
s2h launch --preset wrist
s2h render runs/wrist --preset auto --width 160 --out runs/wrist-rgb
```

[All eight presets](docs/presets.md) · [Simulator versions](docs/compatibility.md) · [CPU, GPU and VRAM monitor](docs/micrave.md)

## MuJoCo

**First run.** Type `s2h example flight` and open `runs/flight/report.html`. Watch from the chase and pilot cameras. Open `runs/flight/path/index.html` to rotate the path and explore the speed curve. Use `--no-images` to get both reports without OpenGL. Type `s2h example` to list the tasks. Use `--out` to keep a second run.

Try a two-axis maze. A marble rolls as the board tilts. The first camera stays in the room and the second moves with the board.

```bash
s2h demo --backend mujoco --task tilt --out runs/maze
s2h replay runs/maze --mode action --out runs/check
s2h render runs/maze --camera overview --camera board --preset reuse --out runs/views
s2h inspect runs/views --html runs/maze.html
```

Open `runs/maze.html`. The four-second run yields 80 samples and 160 images. [Choose from 12 built-in tasks](docs/toolkit.md#tasks) in Studio or at the command line. The [example control loop](examples/mujoco/feedback.py) shows where to plug in your own policy.

**Use your own model.** Start Studio with `s2h ui --model robot.xml` or inspect a trusted MJCF and edit the generated actuator table.

```bash
s2h scene --backend mujoco --model robot.xml --preview --out runs/robot
s2h run --backend mujoco --model robot.xml --controls runs/robot/controls.csv --out runs/trial
s2h replay runs/trial --model robot.xml --mode action --out runs/trial-check
```

**Find a contact.** Run `s2h contacts runs/maze --out runs/contact` and open `runs/contact/index.html`. Click **Next change** to see when the marble loses contact with the board. [Read a contact timeline](docs/toolkit.md#contact-timeline).

**Take the data with you.** Run `s2h extract runs/views --format csv --images --out runs/data` for the full command log, sampled states and JPEGs. For just the moving view, run `s2h extract runs/maze --video --camera board --out runs/clip`. Open `runs/clip/index.html` to step through `board.mp4`. FFmpeg encodes the view directly from recorded states. Use `s2h export runs/views --check-only` to verify observation and action pairs for LeRobot.

[Measure a frame in 3D](docs/toolkit.md#depth-and-3d-measurements) with RGB, depth, body labels and an optional point cloud. [Trace a body or site](docs/toolkit.md#motion-trails) to compare speed, path length and displacement or draw a trail on a video.

**Record a policy**

Press `/` on the demo page or in Studio’s toolbox to search for `Panda wrist`, `drone` or `双臂`. In the terminal, use `s2h example --find wrist` to search MuJoCo tasks or `s2h example --all` to list all 12 built-in and 15 optional tasks. After [installing Gymnasium](docs/toolkit.md#gymnasium), try `s2h example Reacher-v5 --seed 1 --camera top`. Use `--no-images` in place of `--camera top` to [render or measure a frame later](docs/toolkit.md#mujoco).

- [Gymnasium](docs/toolkit.md#gymnasium) pairs observations, actions and rewards with simulator state across resets.
- [Fetch and Shadow Hand](docs/toolkit.md#gymnasium-robotics) add 3D goals and replay Cartesian or normalized actions in a fresh environment.
- [robosuite](docs/toolkit.md#robosuite) stacks blocks, lifts a pot with two arms and sorts a can. Switch between the overview and wrist cameras.
- [DeepMind Control Suite](docs/toolkit.md#deepmind-control-suite) follows a ball into a cup, a spinning rotor, a running cheetah or a swimming fish. Compare each command with the next observation, reward and discount.

### From cameras to policy inputs

Use the run above to prepare a three-frame history and the next eight actions. `--image-history` selects real samples even when cameras run more slowly than the controller.

```bash
s2h windows runs/wrist-rgb --history 3 --horizon 8 --image-history --out runs/train
```

```python
from sim2hand import iter_rgb_windows

for batch in iter_rgb_windows("runs/train", "runs/wrist-rgb"):
    print(batch["rgb"]["wrist"].shape, batch["action"].shape)
    break
```

For multi-episode data, reserve whole episodes with `--holdout 1,3` or `--holdout 20%`. See [Training windows](docs/windows.md) for policy observations with synchronized views.

## Isaac Sim

Install Isaac Sim 5.1 separately. Point Sim2Hand to its launcher, then run the procedural gantry with an editable joint trajectory.

```powershell
# Windows PowerShell
$env:S2H_ISAAC_PYTHON = 'D:\isaacsim\python.bat'
```

```bash
# Linux
export S2H_ISAAC_PYTHON="$HOME/isaacsim/python.sh"
```

```bash
python -m pip install ".[isaac]"
s2h doctor --backend isaac
s2h scene --backend isaac --variant desk --out runs/plan
s2h run --backend isaac --variant desk --controls runs/plan/controls.csv --out runs/desk
s2h render runs/desk --camera high --out runs/desk-rgb
s2h validate runs/desk-rgb --html runs/desk.html
```

To follow the block on a laptop with just the core package, run `s2h trace runs/desk --object Target --out runs/block` and open `runs/block/index.html`. This reads the saved poses without starting Isaac Sim.

For two Panda arms, try [handover and stacking](docs/toolkit.md#dual-arm-tasks). To record your own controller, generate a working host with `s2h init --out quickstart`, then open `s2h ui --host quickstart/isaac.py`. [Bring your own scene](docs/portable.md) · [Read USD cameras](examples/isaac/usd_cameras.py)

### GPU memory

For a headless handover, `s2h launch --preset panda-light` records both arms and renders three cameras before Kit closes. Open `runs/panda-light/rgb` in Studio. In **Diagnose**, open [Micrave](docs/micrave.md) to pin CPU, GPU and VRAM graphs beside your simulator. From a terminal, use `s2h micrave`.

Keep the views needed for control and operator feedback live. To reduce peak memory, record the scene state and render the other views in sequence. Start with a [camera budget probe](docs/preflight.md).

```bash
s2h doctor --backend isaac --probe-scene --variant panda --width 640 --out runs/probe
s2h demo --backend isaac --variant panda --width 640 --preset low-vram --out runs/pass
s2h render runs/pass --preset serial --out runs/pass-rgb
s2h validate runs/pass-rgb --html runs/pass.html
```

Open `runs/probe/diagnosis.html` to review camera costs. The handover produces 100 states and 300 images. Resume by repeating the render command. Use `--preset reuse` to share a worker across equal-sized views. [Compare peak memory and elapsed time](#benchmarks)

## Python

The MuJoCo helpers can run a complete task in a script.

```python
from sim2hand.mj import record, render, replay

result = record("runs/key", task="insert", width=640)
print(result["reached"], result["goal_distance_m"])
check = replay("runs/key", "runs/key-check", mode="action")
print(check["result"]["max_abs_qpos_error"])
render("runs/key", "runs/key-rgb", names=["overview", "wrist"], preset="reuse")
```

For an existing loop, wrap the physics step with `before_step` and `after_step`. Your code owns the simulator and the controller. [MuJoCo adapter](docs/toolkit.md#existing-control-loop) · [Isaac Sim adapter](examples/isaac/attach.diff) · [Portable recording](docs/portable.md)

## Benchmarks

![Dual Panda peak GPU memory and time to produce 900 images](docs/media/performance.svg)

**RTX 4060 Laptop 8 GB · Windows 11 · Isaac Sim 5.1 · D3D12**

Two Panda arms exchange parts six times in 60 simulated seconds. Three cameras deliver 900 images at 8 samples per pixel and JPEG quality 90. The table shows median device peaks and end-to-end times, including startup, capture, rendering, checks and shutdown.

| Resolution | Preview | Training views | Peak MiB | Total time |
|---|---:|---|---:|---:|
| 1280×960 | 15 Hz | Live | 3854 | 1073.2 s |
| 1280×960 | 15 Hz | One worker per view | **2700** | **771.1 s** |
| 320×240 | 15 Hz | Live | 2708 | 257.1 s |
| 320×240 | 15 Hz | One shared worker | **2267** | **198.8 s** |

At 1280×960, deferred rendering used **29.55% less peak VRAM** and finished **39.45% sooner**. At 320×240, deferred rendering used **16.25% less peak VRAM** and finished **27.62% sooner**. Changes are medians of three matched pairs at 1280×960 and four at 320×240.

[Choose a workflow](PROJECT_STATUS.md) · [Run the benchmarks](docs/benchmarks.md#preview) · [Compare camera modes](docs/handover.md#measured-results)

### Headless capture

Each run produces 300 images in 20 simulated seconds. At 1280×960 a single worker renders the three views after capture. At 320×240 [`panda-light`](docs/presets.md) renders all three views before the simulator closes.

![Peak device memory and total time for three headless cameras](docs/media/performance-headless.svg)

At 1280×960, `reuse` reduced capture peak by **77.13%** and workflow peak by **25.55%** compared with three live views. End-to-end time was 7.17% shorter than live and 20.41% shorter than serial. At 320×240, in-session rendering had a **4.50% lower peak** and a **6.01% shorter runtime** than live capture.

[Compare three workflows](docs/portable.md#portable-capture-benchmarks) · [In-session results](docs/benchmarks.md#headless)

[Download the CPU verification bundle](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.3.1/Sim2Hand-1.3.1-study.zip) · [Recompute the figures](docs/study.md)

**When the third camera exceeds your budget.** With 4,608 MiB set aside, the probe stopped before creating the third 1280×960 training camera. With the same reserve, state capture and serial rendering produced all 300 images of a 20-second handover. See the [memory trace and commands](docs/handover.md#a-camera-exceeds-the-memory-budget).

## Development

[Contributing](CONTRIBUTING.md) · [Cite Sim2Hand](CITATION.cff) · [MIT license](LICENSE)
