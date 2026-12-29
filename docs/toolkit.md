# Simulation tools

[简体中文](toolkit.zh-CN.md) · [Quick start](../README.md#quick-start) · [Local demo page](index.html) · [Python examples](../examples/README.md)

From the source directory, install `".[mujoco]"` or `".[isaac]"` with `python -m pip install`. Use `".[mujoco,isaac]"` for both. Studio runs on the local machine. Select a simulator, then a task or tool. Use the command preview to repeat the operation in a shell. Each new run below gets its own folder.

[Starter presets](presets.md) · [Simulator versions](compatibility.md) · [Training windows](windows.md) · [Micrave monitor](micrave.md)

## Tasks

Open [the demos](index.html) and select a task. Jump to a named moment or use `,` and `.` to step through frames. Switch cameras to see the same instant from another angle. While paused, the address includes the task, camera and zero-based video frame, for example `#demo/insert/wrist/67`. Bookmark the page to return to that view.

Drag across the plot to inspect a measurement and its video frame together. Use the arrow keys while the plot has focus to move by one sample. **CSV** saves frame numbers, video time in seconds, segment IDs and the measured value. A dashed line marks each reset. Try [four reaches](index.html#demo/Reacher-v5/top/49) and step forward to the next target.

Press `/` on the demo page or in the Studio toolbox. Try `Panda wrist` to find wrist cameras or `双臂` to find two-arm tasks. In Studio, Enter selects the first match. Open the example to set the capture options. The command line searches the MuJoCo catalog without importing the simulator.

```bash
s2h example --find "panda wrist"
s2h example --find drone --json
```

### MuJoCo

Run `s2h example` to list the tasks, or `s2h example --json` for camera IDs and rates. Try `s2h example slalom --camera bumper --out runs/rover`. Open `runs/rover/report.html` to step through the drive. The folder also contains the recording in `state`, two checks in `replay`, the rendered frames in `rgb` and the measured goal in `result.json`. Use `--no-images` in place of `--camera bumper` on a machine without OpenGL.

Open `runs/rover/path/index.html` for an interactive 3D path. Start `s2h ui` in the same project and choose `rover/state` to render more views or `rover/rgb` to inspect and export the existing images.

To start from a video, choose **Download Studio recipe** on the demo page. Run `s2h ui` and use **Import recipe**. Review the task, recording rate and output name, then launch the run. Recipes for built-in tasks start at 320 pixels wide. **Step by step** shows the commands for the larger MuJoCo views.

In **MuJoCo → Browse examples**, choose **Built-in** for 12 tasks with editable inputs. Each has a model, a controller, cameras and a physical goal check. Use `s2h scene` to export the model and controls.

The other tabs offer [Gymnasium](#gymnasium), [Gymnasium Robotics](#gymnasium-robotics), [Control Suite](#deepmind-control-suite) and [robosuite](#robosuite). Choose a seed and either camera, both cameras or just the data. The example checks replay and saves `report.html`, `path/index.html` and `transitions.npz` together. To reproduce a trial, keep its package versions, task and first seed. Multi-episode trials increase the seed by one on each reset.

**Add a camera after recording.** The 15 optional tasks save the task settings alongside the state. You can close Python after the first command. Reopen the same environment and render a camera, measure one frame or check the recorded states. Sim2Hand rebuilds the scene from the installed task, checks the compiled model against the recording and restores the samples. It does not run the policy again.

```bash
s2h example Reacher-v5 --seed 3 --no-images --out runs/reach
s2h render runs/reach/state --camera detail --out runs/reach/rgb
s2h snapshot runs/reach/state --camera top --frame 25 --out runs/target
s2h replay runs/reach/state --mode state --out runs/verified
```

In Studio, open **Render cameras** or **Measure a frame** from the result. To return later, choose `reach/state` in the workspace. Use the same MuJoCo and suite versions. For your own environments, pass the original model as described in the Python examples below.

Run `s2h example --all --json` for task IDs, camera names and recording rates. The same examples work from a wheel with the relevant packages installed. Try `s2h example Reacher-v5 --seed 3 --camera detail --out runs/close-up` or call `sim2hand.examples.run_example("Reacher-v5", "runs/overhead", seed=3, cameras=["top"])`.

**Choosing an installation.** The `mujoco` extra installs MuJoCo 3.x. For MuJoCo Core 4.0.1–4.x on Python 3.11 or newer, install `python -m pip install ".[mujoco4]"` in a fresh environment. If you already use MuJoCo, install `".[images]"` alongside your existing simulator and renderer. Use one MuJoCo distribution per environment.

The first seven tasks follow an 80-command trajectory over four seconds. Each includes `overview` and `top` cameras plus the view in the last column.

| `--task` | Action | Final check | Third view |
|---|---|---|---|
| `push` | Push a puck between two guides | Puck center within 24 mm of target | `wrist` |
| `insert` | Lift the key and turn it 90° | Seated within 4 mm, aligned and released | `wrist` |
| `catch` | Release three balls onto separate ramps | All three in their matching pockets | `basket` |
| `dial` | Rotate a free dial by pushing a pin | Pointer within 0.05 radians of target | `wrist` |
| `tilt` | Tilt the maze about two axes | Marble on the board in the end zone | `board` |
| `relay` | Launch one stroke of a pusher | All 23 tiles tilted past 45° | `finish` |
| `reach` | Follow an arc with a two-link arm | Tool tip within 10 mm of target | `wrist` |

```bash
s2h doctor --backend mujoco
s2h scene --backend mujoco --task insert --preview --out runs/fixture
s2h demo --backend mujoco --task insert --width 640 --out runs/insertion
s2h replay runs/insertion --mode action --out runs/action
s2h render runs/insertion --camera overview --camera wrist --preset reuse --out runs/rgb
s2h inspect runs/rgb --html runs/insertion.html
```

`scene.json` lists joints, actuator limits, bodies, sensors, camera types and keyframes. Open the JPEGs to check the first pose. Change a row of `controls.csv` or a joint value in `model.xml` and run the edited scene.

```bash
s2h run --backend mujoco --model runs/fixture/model.xml --keyframe home --controls runs/fixture/controls.csv --out runs/edited
s2h replay runs/edited --mode state --model runs/fixture/model.xml --out runs/restored
s2h render runs/edited --model runs/fixture/model.xml --cameras-json runs/fixture/cameras.json --out runs/edited-rgb
```

For a single motion, replace `--controls` with `--target x=0.18 --target yaw=1.2 --steps 60`. This interpolates each specified actuator from its initial input. Unspecified inputs stay at their starting values. For a scripted task use `demo` to obtain its completion metrics.

### Feedback control

These five controllers read positions and velocities at 50 Hz for five seconds. Sim2Hand saves all 250 commands and samples 125 states at 25 Hz. Each task has an `overview` camera. The rover, quadrotor and crane also check obstacle contacts at every physics step.

| `--task` | Goal | What to check | Other views |
|---|---|---|---|
| [`slalom`](../src/sim2hand/mj/assets/slalom.xml) | Steer around three posts and park | Alternate sides, stop within 20 mm and 5° | `chase`, `bumper` |
| [`flight`](../src/sim2hand/mj/assets/flight.xml) | Fly through two offset rings and land | Both rings crossed, settled within 20 mm of the pad center | `chase`, `pilot` |
| [`crane`](../src/sim2hand/mj/assets/crane.xml) | Lift a load over a stack and lower it | Position error below 10 mm and swing below 1° for the last 0.4 s | `carriage` |
| `flywheel` | Swing up a pendulum using a reaction wheel | Within 1° of upright for the last second | `face` |
| `orbit` | Roll a ball around a circular path | One turn, maximum tracking error below 25 mm | `board` |

```bash
s2h demo --backend mujoco --task flight --out runs/flight
s2h replay runs/flight --mode action --out runs/flight-check
s2h render runs/flight --camera chase --camera pilot --preset reuse --out runs/flight-rgb
s2h inspect runs/flight-rgb --html runs/flight.html
```

**Try a new controller.** Run `python examples/mujoco/feedback.py --task crane --out runs/lift`. The [example loop](../examples/mujoco/feedback.py) accepts a `policy(qpos, qvel, time)` that returns one command per actuator. It passes copies of the measured state and saves the model, recording, action replay and `result.json`. Compare your policy with the [reference controllers](../src/sim2hand/mj/feedback.py). The CSV from `s2h scene` contains the commands from a reference run. After editing a model, use the Python controller for fresh feedback or `s2h run` with `--control-hz 50` to repeat the recorded commands.

### Motion trails

Open the [3D path viewer](media/tasks/paths.html) or choose **3D path** in any [demo video](index.html#demos). Drag to rotate the path. Choose a sample on the speed curve, click **Set reference**, then choose another sample. Compare the straight-line distance with the length of the path between them. **Show in video** returns to the selected sample.

**Compare two reaches.** Open [Reacher episodes 0 and 1](media/tasks/paths.html#en/18/Reacher-v5/1). The dashed line shows the second path. Click **Peak gap** to see where the two fingertip positions are farthest apart, then select the **Other sample** number to switch episodes. **Comparison CSV** saves both sample IDs, elapsed seconds, per-axis differences (current minus other) and 3D separation in metres.

Each clock starts at its first sample. The viewer pairs measured positions at equal elapsed times within `1e-7` seconds and computes the root mean square of the paired 3D distances. Targets may change between episodes, so this measures how the paths differ. Only episodes with every sample in the preview are available for comparison.

For your own run, choose **Motion path** after recording in Studio. You can also open **Inspect data** and select a recording. To try the commands below, use the flight recording above. For the one-command example, replace `runs/flight` with `runs/flight/state`.

```bash
s2h trace runs/flight --list
s2h trace runs/flight --object flight --out runs/flight-path
s2h trace runs/flight --site front_left --camera overview --tail 32 --out runs/rotor
```

Open `runs/flight-path/index.html`. The recorded object gives the position of the quadrotor. Compare it to the site on the front left rotor.

| Target | What you need |
|---|---|
| `--object` or `--mount` | A recording with the requested pose. The core package reads these directly for Isaac Sim, MuJoCo and robosuite. |
| `--body` or `--site` | MuJoCo replay state and the matching model. Pass `--model robot.xml` for your own MJCF. In Python use `sim2hand.motion.trace(source, out, model=env.unwrapped.model, site="tip")` for a Gymnasium double pendulum. |

`path.csv` keeps every sample, its source command row, simulation time, world coordinates and cumulative distance in metres. Speed in m/s uses consecutive positions and their timestamps. Each episode starts at zero distance with a blank speed. `trace.json` gives the distance, displacement, duration and peak sampled speed per episode. The viewer plots up to 8,192 samples across the first 256 nonempty episodes. Select `--segment 1` to isolate the second episode.

Add `--camera` to a body or site trace for `trace.mp4`. Use OpenGL, Pillow and FFmpeg with H.264 support. Pick one `--segment` for a multi-episode recording. `--tail` adjusts the number of samples visible behind the target.

### Contact timeline

Open [Handover and stack](index.html#demo/tower/detail/78) and choose **Contacts**. The two left fingers (L1 and L2) still hold the amber bar when the right pair (R1 and R2) close. Select a row and click **Next change** to locate the transfer. **Go to frame** returns to the closest video sample. The signed offset shows how far that frame is from the selected reading.

In Studio, choose **Contact timeline** after recording or open it from **Inspect data**. For the insertion example above, try the following command.

```bash
s2h contacts runs/insertion --min-force 0.05 --out runs/grip
```

Open `runs/grip/index.html`. Choose a row, drag across the plot or step with the arrow keys. **Peak** finds the largest saved load on that row. In Python use `from sim2hand.contacts import contacts` followed by `contacts("runs/insertion", "runs/grip", min_force=0.05)`.

| Recording | Reading |
|---|---|
| MuJoCo with replay state | At each saved sample the matching model recomputes contacts. Each row sums compressive normal forces in newtons over the pair’s active contact points. `--min-force` keeps sums strictly above the threshold, which defaults to zero. Impacts between samples may be missed. |
| Isaac Sim dual Panda | A flag per finger or table contact above 0.01 N at each of two 120 Hz physics steps per command. |
| Isaac Sim desk | One flag per pair for each 60 Hz command. It is active if either physics step exceeded 0.01 N. |

Use `--model robot.xml` for a custom MJCF or pass the compiled model in Python. The Isaac Sim recordings carry their flags in the commands, so the core package can open them. Try `s2h contacts runs/tower --out runs/hands` after the [dual-arm example](#dual-arm-tasks).

`windows.csv` lists the first and last active readings for each pair, inclusive. `ticks.csv` includes every reading, including those with zero contacts. `contacts.csv` lists active pairs. `source` is the zero-based command row and `tick` restarts at each reset. `contacts.json` contains the channel names and totals. The [interactive viewer](media/tasks/contacts.html) groups long runs into up to 8,192 time bins across 256 episodes and shows up to 64 pairs per episode. The CSV files keep every reading. Use `--segment 1` to isolate the second episode.

### Depth and 3D measurements

Try the [pixel inspector](media/tasks/measure.html) on the insertion task. Switch between **RGB**, **Depth** and **Body**, then select two points on visible surfaces to measure their 3D separation. Use the arrow keys to move the cursor and Enter to place each point.

In Studio, select **Measure a frame** after recording a MuJoCo task, or open **Render cameras** and choose a recording. Select the camera and sample number. From a terminal, use the insertion recording above.

```bash
s2h snapshot runs/insertion --camera overview --frame 43 --cloud --out runs/part
```

Open `runs/part/index.html`. Frame numbers start at zero and count saved samples across resets. `frame.json` maps the frame to its segment, command row, simulation time, camera calibration and visible geometry. For an external recording, pass its original `--model robot.xml`. The optional `--cloud` flag writes a colored `cloud.ply` in world coordinates.

Use `frame.npz` for the full-resolution arrays. `depth_m` is distance along the optical axis, with zero for background. `geom_id` and `body_id` are signed integers, with −1 for non-geometry pixels. `object_type` and `object_id` keep the native MuJoCo labels. The three PNGs are visual previews. The interactive viewer samples up to 720 × 540 original pixel centers.

```python
import numpy as np

with np.load("runs/part/frame.npz", allow_pickle=False) as frame:
    depth = frame["depth_m"]
    v, u = (n // 2 for n in depth.shape)
    z = depth[v, u]
    if z > 0:
        xyz = np.linalg.solve(frame["K"], [u, v, 1]) * z
        world = frame["T_world_camera"] @ np.r_[xyz, 1]
        print(world[:3])  # meters
```

The top-left pixel center is (0, 0). Camera X points right, Y down and Z forward. Depth and labels use one sample per pixel to keep object edges aligned.

### Your own MJCF

Open `s2h ui --model robot.xml` or use `--model robot.xml` instead of `--task` in `scene`. Keep meshes and included files in their original relative locations. Use trusted local scenes and scripts.

In Studio, select a starting keyframe if one is available. Run **Scene & cameras**, then choose **Set actuator targets**. Select a drive from the list and enter a target within its displayed range. You can also edit the CSV and choose **Use control table**.

- **Starting pose.** `--keyframe home` selects a named keyframe if the model has one. Omit it to start at the model defaults. A model with actuators gets an editable 20-row hold trajectory.
- **Actuation.** Use one CSV column per actuator, named as in `scene.json`. Column order can change. Each row is one command in the actuator's own units. Use `--control-hz` for the command clock and `--record-hz` for sampling. The control period must span a whole number of physics steps.
- **Views.** Centered perspective cameras can stay fixed in the world, ride on a body or use `track`, `trackcom`, `targetbody` and `targetbodycom`. Sim2Hand records the moving camera poses. See `native_cameras` for lens details. With no compatible views, use the generated overview or edit `cameras.json`. Keep cameras required for control in your simulator.
- **Playback.** Use the same MuJoCo version, compiled model and assets. Pass the trusted model again for external scenes. State replay restores individual samples. Action replay applies the logged controls from each segment start and measures drift. Hidden policy state or external forces can change the outcome.
- **Graphics.** The recorder runs without a viewer. Preview and rendering require a working OpenGL backend. On a headless Linux host with EGL support, set `MUJOCO_GL=egl` before starting Studio or Python.

### Existing control loop

Use `MuJoCoAdapter` with an existing `MjModel` and `MjData`. Enabling `replay` stores the integration state for later playback and camera rendering. Without it the adapter records a smaller state trace. This complete example uses the controls from `runs/fixture` above.

```python
import mujoco
import sim2hand as s2h
from sim2hand.adapters.mujoco import MuJoCoAdapter
from sim2hand.controls import read_csv
from sim2hand.mj import load_model

model = load_model("runs/fixture/model.xml")
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
mujoco.mj_forward(model, data)
host = MuJoCoAdapter(model, data, control_hz=20, replay=True)
names = [model.actuator(i).name for i in range(model.nu)]
config = s2h.Config(record_hz=10, preset="minimal")
with s2h.attach(host, output="runs/attached", config=config) as log:
    for k, u in enumerate(read_csv("runs/fixture/controls.csv", names)):
        data.ctrl[:] = u
        log.before_step(host.q(), data.ctrl, control_id=k)
        mujoco.mj_step(model, data, nstep=host.stride)
        log.after_step(control_id=k)
```

The [cart example](../examples/mujoco/native.py) shows how to start another segment after resetting the simulation. [Panda manipulation examples](../examples/mujoco/gallery.py) use the optional robosuite controllers.

### Gymnasium

From the repository root, start with a fresh Python 3.11 environment. For an existing MuJoCo installation, use `".[gym,images]"`.

```bash
python -m pip install ".[mujoco,gym]"
s2h example Reacher-v5 --out runs/targets
```

Open `runs/targets/report.html`. The [example](../src/sim2hand/suites/gym_tasks.py) records both camera views and the original control stream. Add `--no-images` for a state report without OpenGL.

| `--task` | Controller | Measurement |
|---|---|---|
| [Reacher-v5](https://gymnasium.farama.org/environments/mujoco/reacher/) | Inverse kinematics and a minimum-jerk joint trajectory | Final fingertip distance for each of four one-second episodes |
| [Swimmer-v5](https://gymnasium.farama.org/environments/mujoco/swimmer/) | Two sinusoidal motor signals with a phase offset | Forward displacement after five seconds |
| [InvertedDoublePendulum-v5](https://gymnasium.farama.org/environments/mujoco/inverted_double_pendulum/) | Linear quadratic regulator computed from the simulator | Cart travel range and peak joint angle over the last half second |

`transitions.npz` contains `observation`, `action`, `reward`, `next_observation`, `terminated`, `truncated`, `episode` and `step`. Rows follow the control stream. Read them with `np.load(path, allow_pickle=False)`. To join a simulator sample to a transition, use its `samples/source` row from `state/trajectory.hdf5`. The [films](index.html) add rulers and paths during playback. Use `python tools/film_gym.py --out runs/films` to recreate those views.

For your own policy, wrap a single MuJoCo environment with a fixed `frame_skip`. Put action transforms outside the recording wrapper so it sees the commands applied to the actuators. Each explicit reset starts a new segment on the next step.

```python
import gymnasium as gym
from sim2hand.adapters.gymnasium import record_env

with gym.make("Reacher-v5") as env:
    with record_env(env, "runs/my-policy", record_hz=25) as trial:
        obs, info = trial.reset(seed=1)
        for _ in range(50):
            action = trial.action_space.sample()
            obs, reward, terminated, truncated, info = trial.step(action)
            if terminated or truncated:
                break
```

`record_env` captures simulation state and actuator commands. The example also saves the Gymnasium transitions. Use the same environment's `env.unwrapped.model` for replay or deferred rendering in Python.

### Gymnasium Robotics

Start with [Fetch and Shadow Hand](../src/sim2hand/suites/robotics.py) in a Python 3.11 environment. The default run records two 50-step episodes at 25 Hz. It saves two views, restores the sampled states and checks the recorded actions, observations and rewards in a new environment.

```bash
python -m pip install ".[mujoco]" "gymnasium-robotics==1.4.3"
s2h example FetchPickAndPlace-v4 --out runs/fetch
```

Open `runs/fetch/report.html` and check the final distance and success flag for each seed in `result.json`. Use `--seed 7 --episodes 1` to try placing the cube on the table, or `--no-images` to skip OpenGL.

| `--task` | What to try |
|---|---|
| `FetchReach-v4` | Track a smooth path using Cartesian increments. Compare the requested motion with the gripper position. |
| `FetchPickAndPlace-v4` | Close the fingers, lift and correct the object position during transport. |
| `FetchPush-v4` | Preview contact offsets in a second environment and slow down near the target. |
| `FetchSlide-v4` | Vary impact speed and direction. Follow the puck after contact ends. |
| `HandReach-v3` | Use a two-step prediction to move 20 normalized controls toward five fingertip targets. |

Load one measurement per control, including the last observation before each reset.

```python
import numpy as np

with np.load("runs/fetch/transitions.npz", allow_pickle=False) as data:
    error = data["next_achieved_goal"] - data["next_desired_goal"]
    distance_mm = 1000 * np.linalg.norm(error, axis=1)
    print(distance_mm[data["terminated"] | data["truncated"]])
```

For a host that transforms actions internally, pass `action_names` to `record_env`. For example, use `action_names=["dx", "dy", "dz", "grip"]` for Fetch pick and place. The recorder saves the vector sent to `env.step` and marks it as `gymnasium.step`. Each call must advance a fixed `frame_skip` or `n_substeps`. Replay these actions through Gymnasium with the original seeds. Use `mode="state"` with the same MuJoCo model for state replay.

The [recorded runs](media/tasks/robotics.json) use [Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics) and its [Fetch and Shadow Hand models](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/main/gymnasium_robotics/envs/assets/LICENSE.md). To recreate the [gallery](index.html) with goal markers, trails and measured errors, install FFmpeg or `".[video]"` and run `python tools/film_robotics.py --out runs/films`.

### robosuite

Use a separate Python 3.11 environment for the [Panda tasks](../src/sim2hand/suites/panda.py). These controllers use MuJoCo 3.2.3. In Studio choose **MuJoCo → Browse examples → robosuite**, or run a task by name.

```bash
python -m pip install ".[images]" "robosuite==1.5.1" "mujoco==3.2.3" "numpy<2"
s2h example Stack --camera wrist --out runs/stack
s2h example TwoArmLift --out runs/lift
s2h example PickPlaceCan --no-images --out runs/can
```

For a wrist video of the can, run `s2h extract runs/can/state --video --camera wrist --out runs/can-film` with FFmpeg installed. For the complete set of paired videos, paths and contact timelines, run the [Panda gallery](../examples/README.md#record-the-mujoco-examples) in the same environment.

Open `runs/lift/report.html` and compare the wrist and overview cameras as both grippers close. Use `path/index.html` to measure the pot's rise. Seed 1 uses the standard layout. Other seeds shift the initial reach by up to 1 cm along x.

| Task | Controls at 20 Hz | Goal for the last 10 steps |
| --- | ---: | --- |
| `Stack` | 137 | Release the orange cube on the second cube |
| `TwoArmLift` | 92 | Lift the pot by both handles |
| `PickPlaceCan` | 171 | Release the can in its assigned bin |

In `transitions.npz` each `obs_*` array begins with the placed scene. Command `action[i]` produces observation `i+1` and entries `reward[i]`, `done[i]` and `success[i]`. The example checks its saved actions in a fresh controller and renders from the saved MuJoCo states. `result.json` reports the two replay checks separately.

To save your own trial, call `record_env` after resetting a single environment. Keep the host's original action order and use a fresh folder for each episode.

```python
from sim2hand.adapters.robosuite import record_env
from sim2hand.mj import render

obs = env.reset()
with record_env(env, "runs/policy", record_hz=10) as trial:
    for _ in range(100):
        obs, reward, done, info = trial.step(policy(obs))
        if done:
            break
```

For a preview, call `render("runs/policy", "runs/views", model=env.sim.model._model)` before resetting or closing the environment. The wrapper saves the inputs to `env.step`. Use state replay for these controller commands.

### DeepMind Control Suite

Use Python 3.11 in a separate environment for the [four Control Suite examples](../src/sim2hand/suites/control.py). Each example runs a controller, checks its commands in MuJoCo and repeats the episode in a fresh environment. Open `runs/cup/report.html` to inspect both views or `runs/cup/path/index.html` to rotate the ball's path. Add `--no-images` to skip rendering.

```bash
python -m pip install ".[mujoco]" "dm-control==1.0.50"
s2h example ball_in_cup-catch --out runs/cup
```

| Task | Control / recording | Inspect |
| --- | --- | --- |
| `ball_in_cup-catch` | 50 / 50 Hz | Find the highest point of the throw and the first reward inside the cup. |
| `finger-spin` | 50 / 50 Hz | Compare contact at the fingertip with the rotor speed. |
| `cheetah-run` | 100 / 50 Hz | Follow the front foot. Each pair of commands produces one camera sample. |
| `fish-swim` | 25 / 25 Hz | Inspect the distance from the fish's mouth to the randomized target. |

To record your own policy, keep the [Control Suite](https://github.com/google-deepmind/dm_control) loop and step through the recorder. Use one directory per episode. The recorder binds the model after `reset()` so a randomized target is part of the scene. Use direct, bounded actuator inputs and stop at the last time step.

```python
from contextlib import closing
import numpy as np
from dm_control import suite
from sim2hand.adapters.dm_control import record_env

def policy(obs):
    return np.clip(-0.7 * obs["position"][:2], -1, 1)

options = {"random": 1, "time_limit": 2}
with closing(suite.load("finger", "spin", task_kwargs=options)) as env:
    with record_env(env, "runs/spin", record_hz=25) as trial:
        step = trial.reset()
        while not step.last():
            step = trial.step(policy(step.observation))
```

Replace `policy` with your controller. Pass `model=env.physics.model.ptr` to `sim2hand.mj.replay` or `render` before the next reset. The host owns the environment and can keep using it after recording.

The example script also saves `transitions.npz`. An episode with `N` actions has `N+1` observations and step types. Row `0` is the reset. Action `i` links observation `i` to observation `i+1`, with reward and discount at index `i`. For the cup, find the first catch with

```python
import numpy as np

with np.load("runs/cup/transitions.npz", allow_pickle=False) as rows:
    hits = np.flatnonzero(rows["reward"] > 0)
    if len(hits):
        i = hits[0]
        print(i, rows["action"][i], rows["obs_position"][i + 1])
```

[Recorded runs](media/tasks/control.json) · [Film the paths](../tools/film_control.py) · [Play the demos](index.html#demo/ball_in_cup-catch/front/38)

## Isaac Sim

Configure [Isaac Sim 5.1](../README.md#isaac-sim) before capture. You can prepare command tables and inspect local camera plans without starting Kit.

### Dual-arm tasks

`panda` exchanges two bars. `tower` uses the same two arms to stack the second bar on the first after the exchange. The positions and contacts are read from the physics run. The [model guide](handover.md#model) shows how to select the Franka description. For a smaller procedural scene choose `desk`.

```bash
s2h demo --backend isaac --variant tower --width 960 --record-hz 15 --out runs/tower
s2h render runs/tower --cameras-json examples/isaac/tower-cameras.json --preset reuse --timeout 1200 --out runs/tower-rgb
s2h validate runs/tower-rgb --html runs/tower.html
python examples/isaac/tower.py --check runs/tower
```

To edit the trajectory, run `s2h scene --backend isaac --variant tower --out runs/tower-plan`. Keep all 18 joint columns. Each row holds absolute joint targets for two physics steps at 120 Hz. Use `s2h run --backend isaac --variant tower --controls runs/tower-plan/controls.csv --out runs/second`. The generated table has 1,200 rows. Use the check script on the edited recording to assess the stack.

To compare the viewport with the three cameras, record a short `panda` or `desk` task with **Save the viewport for replay** (up to 180 samples). Render `high`, `left` and `right`. Keep the recording and RGB folders together in the Studio workspace. When you return, choose **Inspect**, select the RGB folder, run the check and choose **Play all views**.

### Local USD and Python hosts

```bash
python -m pip install ".[usd]"
s2h scene --backend isaac --scene lab.usda --out runs/inventory
s2h ui --scene lab.usda
```

OpenUSD lists stage units, up axis, joints, articulation roots, rigid bodies and cameras. The inventory keeps the USD angle and distance units. For recording your own controller, start with a [Python host](portable.md) and review its camera declarations. Scene inspection alone does not define an action space.

```bash
s2h init --out quickstart
s2h preflight quickstart/cameras.json --mount pusher
s2h doctor --probe-scene --host quickstart/isaac.py --out runs/setup
s2h capture quickstart/isaac.py --out runs/session
s2h render runs/session --preset reuse --out runs/views-host
s2h validate runs/views-host --html runs/host.html
```

The probe executes the host up to its first `attach`. The generated pusher yields 32 states and 64 images. For live camera inputs see [mixed capture](../examples/isaac/mixed.py). For memory limits see [GPU memory](../README.md#gpu-memory).

## Data

Both simulators use the same inspection and extraction commands. Run these on the rendered insertion above.

```bash
s2h extract runs/rgb --out runs/arrays
s2h extract runs/rgb --format csv --images --out runs/tables
s2h export runs/rgb --check-only --html runs/pairs.html
```

- `trajectory.npz` contains arrays for all commands and sampled states. `columns.json` records their shapes, names and units where provided. CSV mode writes `commands.csv` and `samples.csv`. `samples.source` indexes the command that just finished.
- `--images` saves JPEGs in per-camera directories. `--video` writes a silent MP4 per camera at the sampling rate. Use FFmpeg with H.264 support on PATH or install `python -m pip install ".[video]"`. Each reset starts a separate file, such as `front.part-000001.mp4`. `columns.json` lists the first sample and length of each clip.
- `extract` preserves terminal samples. For [LeRobot](handover.md), `export` instead pairs each observation with the next command in its segment. The 80-sample insertion yields 79 training pairs.
- To move a built-in recording to another machine use `s2h pack runs/insertion --out runs/insertion.zip`. Keep external MJCF files and their assets separately.

### Export a video

In Studio, choose **Extract data**, select a recording, turn on **MP4** and check the views you want. For this insertion, the wrist camera follows the key as it turns. The command below writes `wrist.mp4` and the numeric tables directly from the saved MuJoCo states.

```bash
s2h extract runs/insertion --video --camera wrist --out runs/key-film
```

Open `runs/key-film/index.html` in a browser. Step through the video, type a zero-based sample row to jump between episodes, or switch cameras at the same row. The time counter starts at zero in each clip. Keep the MP4s next to the HTML file when moving it.

- Repeat `--camera` for another view, or omit it to export all views. Combine `--images` and `--video` to save JPEGs in the same pass.
- For a MuJoCo recording with replay state and cameras, Sim2Hand restores one camera at a time and streams the frames to FFmpeg. This needs the matching simulator, OpenGL and Pillow. For your own model, supply the original `--model robot.xml`.
- For a rendered MuJoCo or Isaac Sim run, select the render folder, such as `runs/rgb`. Sim2Hand reuses the saved images and needs no simulator. To extract only the numeric tables, omit both media flags.

### Inspect a recorded handover

The [full source and data bundle](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.3.1/Sim2Hand-1.3.1.zip) contains a three-camera handover. From the extracted bundle, run

```bash
python -m zipfile -e docs/results/panda/panda-sample.zip runs/sample
s2h export runs/sample/rgb --check-only --html runs/sample/report.html
```

The report decodes all 300 JPEGs. The final sample has no following command, leaving 99 training pairs with 297 images.
