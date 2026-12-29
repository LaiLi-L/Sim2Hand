# Examples

Run commands from the repository root after [installation](../README.md#quick-start). The Chinese [integration guide](../docs/integration.md) covers camera conventions, input devices and the file formats for both Panda and Cobot.

| Start here | Entry point | What to look for |
|---|---|---|
| Start outside this repository | `s2h init --out quickstart` · [Preflight](../docs/preflight.md) | Generate an Isaac Sim pusher and a MuJoCo arm. Check camera declarations without starting Kit. |
| Explore the tasks | [Project page](../docs/index.html) · [Downloads](https://github.com/LaiLi-L/Sim2Hand/releases) | Open the HTML locally, pick a task and change cameras at the same point in the motion. |
| Run an optional environment | `s2h example --all` · [Controllers](../src/sim2hand/suites) | Choose a seed, save a view and inspect the resulting transitions, replay checks and 3D path. |
| Run a native task | [Twelve MuJoCo tasks](../docs/toolkit.md#tasks) | Preview a model, edit actuator inputs, record and compare the replay. |
| Plot a body path | [Motion trails](../docs/toolkit.md#motion-trails) | Export world coordinates and plot the sampled trajectory in a chosen camera. |
| Record an RL rollout | [Gymnasium](mujoco/gym_tasks.py) · [Installation and usage](../docs/toolkit.md#gymnasium) | Collect four Reacher episodes, balance a double pendulum or drive a swimmer. Match each observation and reward to its command. |
| Inspect a Control Suite episode | [Four controllers](mujoco/control.py) · [Read the time steps](../docs/toolkit.md#deepmind-control-suite) | Catch a ball, spin a rotor, run or swim. Check a new rollout against the saved observations, rewards and discounts. |
| Record a goal-conditioned policy | [Fetch and Shadow Hand](mujoco/robotics.py) · [Gymnasium Robotics](../docs/toolkit.md#gymnasium-robotics) | Capture 3D goals, actions and rewards, then replay them in a fresh environment. |
| Compare feedback policies | [Host loop](mujoco/feedback.py) · [Controller examples](../docs/toolkit.md#feedback-control) | Steer a rover, fly a quadrotor, move a suspended load, swing up a pendulum or follow a circular path. |
| Stack two bars | [Dual-arm task](../docs/toolkit.md#dual-arm-tasks) · [Score a recording](isaac/tower.py) | Check shared grasp, center alignment, release and stability in Isaac Sim. |
| Attach to MuJoCo | [Native MjModel and MjData](mujoco/native.py) | Record two independent tracking trials with the MuJoCo Python package. |
| Record a Panda task | [Studio and CLI](../docs/toolkit.md#robosuite) · [Gallery script](mujoco/gallery.py) | Stack blocks, lift a pot or sort a can at 20 Hz. Try `s2h example Stack --camera wrist`. |
| Run the Isaac handover | [Panda scene and protocol](../docs/handover.md) | Two articulated arms, two free parts, one overhead and two wrist cameras. |
| Try the local UI | `s2h ui` | Select a simulator and an example or use **CPU quickstart** for a synthetic trajectory. |
| Add capture to your loop | [Minimal diff](isaac/attach.diff) · [Full script](isaac/host.py) | The host advances physics. Keep any cameras used by the policy, operator or task live. |
| Record a portable scene | [Panda](isaac/portable.py) · [USD cameras and resets](isaac/usd_cameras.py) | Keep the existing loop and render from a saved rigid scene. |
| Split the training cameras | [Mixed capture](isaac/mixed.py) | Reuse the live image files and render the remaining views offline. |
| Register another scene | [my_cell.py](isaac/my_cell.py) | One robot, two free bodies, fixed and wrist cameras, content-checked restoration. |
| Change camera placement | [alternate.json](isaac/alternate.json) · [desk-cameras.json](isaac/desk-cameras.json) | Render new views from the same state file. |
| Adapt a different backend | [Small CPU host](custom_host.py) · [Dual Panda](../src/sim2hand/adapters/robosuite/__init__.py) | Implement describe, stamp and snapshot. |
| Record human input | [Keyboard and JSONL](inputs.py) · [SpaceMouse](../src/sim2hand/devices/spacemouse.py) | Reuse control intents independently of the simulator. |

## Start with one command

```bash
python examples/custom_host.py --out runs/slider
s2h inspect runs/slider --html runs/slider/report.html
```

The slider is a synthetic host. It needs no Isaac installation. For the two-arm handover, use the [Isaac Sim quick start](../README.md#isaac-sim).

## Record the MuJoCo examples

Install `python -m pip install ".[mujoco]"` from the source directory. To see a working camera pipeline, run

```bash
s2h scene --backend mujoco --task catch --preview --out runs/ramps
s2h demo --backend mujoco --task catch --out runs/catch
s2h render runs/catch --camera overview --camera basket --out runs/catch-rgb
s2h inspect runs/catch-rgb --html runs/catch.html
```

The moving tray catches three balls. [Edit the command table](../docs/toolkit.md#mujoco), [record a custom model](../docs/toolkit.md#your-own-mjcf) or [attach to a loop](../docs/toolkit.md#existing-control-loop).

For a dynamics check using the native MuJoCo API, install the optional engine into your project environment and run the [cart and pendulum script](mujoco/native.py). No viewer, external models or rendering device are required.

```bash
python examples/mujoco/native.py --out runs/cart
s2h validate runs/cart --html runs/cart.html
```

`MuJoCoAdapter(model, data, control_hz=20)` reads native `qpos` and `qvel`. The host submits the actuator targets at each boundary and calls `mj_step`. The example executes 25 physics steps per command and begins a new segment after `mj_resetData`. Expect 80 controls and 80 samples. In a [LeRobot environment](../docs/integration.md#学习接口), `s2h export runs/cart --state-only --out runs/cart-data` produces two episodes of 39 labelled rows. The attachment never opens a viewer. The Panda examples below use the same recorder and camera tools with robosuite controllers.

For the Panda videos, use a fresh Python 3.11 environment with OpenGL. Omit `video` if you already have FFmpeg with H.264 support on PATH.

```bash
python -m pip install ".[images,video]" "robosuite==1.5.1" "mujoco==3.2.3" "numpy<2"
python examples/mujoco/gallery.py --out runs/gallery
s2h inspect runs/gallery/Stack/state --html runs/gallery/stack.html
```

To record a single task, pass `--task Stack`, `--task TwoArmLift` or `--task PickPlaceCan`. Open `Stack/contacts/index.html` to see when the fingers close on the block. Each task also includes its recording under `state/`, a 3D path, and two MP4s (overview and wrist) at the gallery root. `tasks.json` links each pair to its source by SHA-256 and includes replay errors, success frames and contact counts. [Recorded checks](../docs/media/tasks.json) cover one demonstration per task.

## Record a scene with two authored cameras

```bash
s2h doctor --probe-scene --host examples/isaac/usd_cameras.py --out runs/crane-setup
s2h capture examples/isaac/usd_cameras.py --out runs/crane
s2h render runs/crane --out runs/crane-rgb
s2h validate runs/crane-rgb --html runs/crane.html
s2h pack runs/crane --out runs/transfer.zip
```

[Camera calibration, timing and supported assets](../docs/portable.md) · [Integration in Chinese](../docs/integration.md#随录制保存场景)

## Capture with one live camera

```bash
s2h demo --backend isaac --variant panda --live high --save-preview --out runs/mixed
s2h inspect runs/mixed --html runs/live.html
s2h render runs/mixed --preset reuse --out runs/mixed-rgb
s2h validate runs/mixed-rgb --html runs/mixed.html
s2h showcase runs/mixed runs/mixed-rgb --out runs/mixed-play.html
```

Open `runs/live.html` to check the recorded overhead frames. The render command keeps those images and takes turns rendering the two wrist views in one Kit process. The merged report identifies the origin of each view. If your policy reads the overhead camera, declare it in `consumers` and supply it at the original control rate.

## Operate the desk

```bash
s2h demo --backend isaac --variant desk --keyboard --out runs/manual
```

Focus the Kit window. Space starts or saves. Use WASD to move, Q/E for height, H/G to close or open and Tab to switch arms. Release the movement keys when switching. Backspace discards the recording.

For a deterministic input test, generate a sequence and replay it in headless mode.

```bash
python examples/inputs.py --out runs/keys.jsonl
s2h demo --backend isaac --variant desk --preset minimal --intents runs/keys.jsonl --out runs/teleop
```

Generate another view of a desk recording without collecting the episode again.

```bash
s2h render runs/manual --cameras-json examples/isaac/alternate.json --out runs/alternate
```

## Rebuild a custom scene

Use an idle device. First measure the cameras declared by the same Python scene builder you will use for rendering.

```bash
s2h doctor --probe-scene --restorer examples/isaac/my_cell.py --out runs/cell-probe
```

Open `runs/cell-probe/diagnosis.html`. Select a stage to inspect the peak and final reading, active cameras and free memory. The probe starts a new visible Kit process and adds one camera at a time. Use only trusted builders. Match the parent environment to Kit's Python minor version and platform when passing `--site`. If Kit already has NumPy, h5py and Pillow, omit the option.

The commands below run the Kit launcher directly. They accept the installation directory or the full path to the launcher.

```powershell
# Windows PowerShell
$site = python -c "import sysconfig; print(sysconfig.get_path('purelib'))"
$kit = $env:S2H_ISAAC_PYTHON
if (Test-Path -LiteralPath $kit -PathType Container) { $kit = Join-Path $kit 'python.bat' }
& $kit examples/isaac/my_cell.py --site $site --out runs/cell
```

```bash
# Linux
site=$(python -c "import sysconfig; print(sysconfig.get_path('purelib'))")
kit="$S2H_ISAAC_PYTHON"
if [ -d "$kit" ]; then kit="$kit/python.sh"; fi
"$kit" examples/isaac/my_cell.py --site "$site" --out runs/cell
```

```bash
s2h render runs/cell --restorer examples/isaac/my_cell.py --out runs/cell-rgb
s2h validate runs/cell-rgb --html runs/cell.html
```

The restorer is executable Python. Use a trusted file with the same content as the one used for capture. Register every moving body and asset. The generic Isaac read adapter records state without assuming how to rebuild your scene.

## Run the MuJoCo check

Use a separate Python 3.11 or 3.12 environment with robosuite. This example runs two Panda arms in MuJoCo on the CPU, without a viewer or cameras.

```bash
python -m pip install . "numpy==1.26.4" "mujoco==3.2.3" "robosuite==1.5.1" "mink==0.0.13" "opencv-python==4.11.0.86"
s2h demo --backend robosuite --out runs/panda
s2h inspect runs/panda --html runs/panda/report.html
python tools/check_panda_host.py --out runs/panda-pair
```

On headless Linux, set `export PYNPUT_BACKEND=dummy` before running the demo. To repeat the measured runs, set `NUMBA_DISABLE_JIT=1` on both systems. Each command advances 25 physics steps before the post-step sample.

The test checks a bare run, a run with recording enabled and the saved trajectory. It compares 120 commands at 20 Hz, 16 joint and gripper measurements, and six free-body poses. [Windows and Linux results](../docs/results/mujoco.json) are listed separately. From the extracted release, `python tools/check_panda_host.py --verify docs/results/mujoco.zip` checks the traces without MuJoCo.

## Troubleshooting

* **Command missing.** In the environment where you installed the package, run `python -m sim2hand --help`. The module accepts the same arguments as `s2h`.
* **Isaac not found.** Point `S2H_ISAAC_PYTHON` at the executable or launcher file and restart Studio. Run `s2h doctor --backend isaac` to check the path, driver and monitoring access without starting Kit.
* **Missing Franka model.** See the [model check](../docs/handover.md#model). You can use `--variant desk` without a model folder.
* **GPU busy.** Check the listed process IDs and GPU utilization with `nvidia-smi`. Wait for compute jobs to finish. A desktop app can appear in the client list even at 0% utilization. If you have verified it stays idle, set `S2H_IDLE_DESKTOP_CLIENTS` to its executable name in the shell that launches Studio. The utilization and memory checks still apply. Keep this variable unset for other workloads.
* **Budget stop.** Compare the free VRAM and disk space with each reserve. Open `diagnosis.html` if the probe completed a report. Keep views used by the operator, task or policy live. When only training cameras exceed the budget, use `low-vram` for capture and `serial` for rendering.
* **No preview frames.** Keep the Kit viewport visible while the first frame loads. Check the worker's `kit.log` and `events.jsonl` if the probe stops. For a failed probe or capture, Studio can load the same settings with a new output name. Confirm the plan before starting again.
* **Rendering interrupted.** Check the last worker's `run.json` and `kit.log` in the output logs. Repeat the same command and destination to reuse verified camera files. A changed scene builder must match the recorded version before rendering.
* **GPU busy before launch.** Wait for the current workload to finish and repeat the same command. A directory that contains only preflight failures can be used again. When capture has already started, keep its files and choose a new recording name.
* **Exit.** Wait for the current write to finish, then use Studio's exit button or Ctrl+C in the terminal. The local HTML files work without the server.
