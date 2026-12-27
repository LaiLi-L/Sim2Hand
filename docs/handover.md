# Dual Panda handover and sorting

[Offline player](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0-demo.html) · [Release bundle](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0.zip) · [Camera probe](results/panda/diagnosis.html) · [Loader checks](results/panda/loader.json) · [中文实验记录](research.md)

Choose **Inspect handover** in the offline demo. In the first ten seconds the left arm picks up the amber part, offers it to the right gripper and lets go. The right arm lowers it into the front bay. The second pass sends the teal part to the rear bay. Watch the two wrists at samples **26** and **76**. The 60-second experiment also reverses the direction of transfer.

The example uses the same state capture and camera rendering interfaces as an existing host. The Panda-specific parts are a [scene builder](../src/sim2hand/adapters/isaac/panda.py), a [local model reader](../src/sim2hand/adapters/isaac/panda_model.py) and a [controller and task check](../src/sim2hand/adapters/isaac/handover.py).

## Inspect without a GPU

The Git tree keeps the source, preview, summaries and checksums. Extract the [release bundle](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0.zip) to get the JPEGs, raw traces, calibration runs and full players. Alternatively, run `python tools/restore_results.py Sim2Hand-1.2.0.zip` in a matching Git checkout. The helper reads only the expected evidence files, checks them against the checkout and leaves code untouched.

```bash
python -m pip install ".[images]"
python -m zipfile -e docs/results/panda/panda-sample.zip runs/sample
s2h validate runs/sample/rgb --html runs/sample/report.html
s2h showcase runs/sample/panda runs/sample/rgb --out runs/sample/play.html
python tools/verify_results.py
python tools/check_reserve.py docs/results/panda
python tools/check_visual.py docs/results/panda/calibration.zip
python tools/check_visual.py docs/results/panda/hires/calibration.zip
```

The player reads the actual Kit viewport alongside the overhead and wrist JPEGs. Each frame links to the nearest device memory sample using a monotonic clock. The viewport readback adds work to the demonstration. Performance trials omit this extra readback.

## Model

Use an existing **Isaac Sim 5.1 standalone** installation. The reader looks for `data/urdf/robots/franka_description` in the URDF importer extension. If needed, set `S2H_FRANKA_DESCRIPTION` to the directory containing `robots/panda_arm_hand.urdf`, `meshes/visual` and `meshes/collision`. The loader reads the files in place and builds both articulations in memory. It does not download assets or change the installation. An asset digest travels with the recording so a changed robot cannot silently replace the original.

The tested package identifies [Franka Emika GmbH, franka_description 0.7.1](https://github.com/frankarobotics/franka_ros/blob/0.7.1/franka_description/package.xml) and Apache 2.0. The model files and simulator are separate from this MIT-licensed toolkit. The release contains simulator output, with no URDF, DAE, STL or proprietary scene files.

The importer targets this specific model. It reads the joint frames, masses, diagonal inertias, drive limits and visual meshes. Physics uses a fixed base for each arm, convex hulls for the links and hand, and a 20 × 16 × 18 mm flat collision pad on each finger. The slender finger shanks have no separate collision shape. Self-collision within each arm is disabled. The links use gravity compensation, while each 35 g part is a free rigid body under gravity. Both fingers receive the same opening target and are measured independently. Contact materials use static and dynamic friction coefficients of 2.0 and 1.8. This is a controlled simulation workload. It provides no hardware transfer or learned-policy score.

## Run the example

Set the [Isaac interpreter](../README.md#isaac-sim) first. Use an idle GPU and a new capture directory. The default Studio scene under **Isaac Sim** is the dual Panda. Choose **Advanced** and **Save the viewport for replay** to build the interactive player after serial rendering.

```bash
s2h doctor --backend isaac --probe-scene --variant panda --width 640 --out runs/probe
s2h demo --backend isaac --variant panda --width 640 --save-preview --out runs/pass
s2h render runs/pass --preset serial --out runs/pass-rgb
s2h validate runs/pass-rgb --html runs/pass-report.html
s2h showcase runs/pass runs/pass-rgb --out runs/pass-play.html
```

- For scripted state capture without a window, omit `--save-preview` and pass `--preset minimal`.
- Use `s2h inspect runs/pass --html runs/live.html` to examine recorded views. To cut repeated Kit startup, add `--preset reuse` to the render command in place of `--preset serial`. See [offline modes](portable.md#choose-an-offline-mode).
- The synchronized player accepts up to 180 samples from a non-diagnostic run. For a longer task, omit `--save-preview` to save disk space. The ordinary report still works on long episodes.
- To keep an overhead view live, add `--live high`. Rendering reuses this verified stream and supplies the two wrists. With `--save-preview` the four-view player labels the source of each camera and checks the live JPEGs against the original capture.
- Use `--variant desk` for the procedural Cartesian example or [keyboard input](../examples/README.md#operate-the-desk). An explicit scene choice in scripts keeps the data contracts separate.
- Use `s2h replay runs/pass --mode action --out runs/pass-action` to drive the simulation again from a single initial restore. Inspect `action-replay.json` and the worker's `drift.csv`. The RGB reconstruction path restores each scheduled state without simulating the intervening commands.

## A camera exceeds the memory budget

The memory probe adds training cameras one at a time. Before adding the next camera it checks the device's current free memory against the requested reserve plus the last measured increase. It also checks available disk space. A budget stop returns code 2 and saves the measurements and suggested next step in the probe directory.

In [this run](results/panda/reserve.json), two 1280×960 views were active. The second added 413.94 MiB. Available memory was 4,949.18 MiB, below the 5,021.94 MiB needed to keep a 4,608 MiB reserve under that estimate. The probe stopped before creating the right wrist. Both wrists and the overhead view served only as training data, so we could defer all three.

| Stage | Training cameras allocated | Peak used | Lowest free |
|---|---:|---:|---:|
| Visible capture | 0 | 2,431 MiB | 5,757 MiB |
| Overhead | 1 | 2,722 MiB | 5,466 MiB |
| Left wrist | 1 | 2,706 MiB | 5,482 MiB |
| Right wrist | 1 | 2,711 MiB | 5,477 MiB |

The 20-second handover produced all 300 JPEGs at the requested resolution, with the same 4,608 MiB setting throughout. These are device samples during four separate worker lifetimes. Use the continuous C→E trials below for end-to-end measurements. The reserve guides preflight decisions. It cannot constrain driver allocations. No allocation failure occurred. A separate [probe with a smaller reserve](results/panda/diagnosis.html) completed all three views on the same device.

```bash
s2h doctor --backend isaac --probe-scene --variant panda --width 1280 --reserve-mib 4608 --disk-mib 8192 --out runs/limited
```

Review `runs/limited/diagnosis.html`. Available memory and the stopping point depend on the device and other applications. If the scene and one camera fit, and no live consumer needs the deferred images, use the same budget for capture and rendering.

```bash
s2h demo --backend isaac --variant panda --preset low-vram --width 1280 --reserve-mib 4608 --disk-mib 8192 --out runs/budget
s2h render runs/budget --preset serial --reserve-mib 4608 --disk-mib 8192 --out runs/budget-rgb
s2h validate runs/budget-rgb --html runs/budget/report.html
```

Studio offers the same switch after the probe stops. Keep any camera needed for control, task logic or observation live. If the base scene or a required live view already exceeds the budget, deferring training images alone cannot resolve it.

### Check the effect of recording

Using the state-only run above, repeat the same scripted scene without the recorder.

```bash
python tools/verify_host.py runs/budget runs/bare --run
```

The check reuses the seed, camera definitions and preview settings. It compares all commands, physical step counts, joint angles, finger positions, free-body poses and contact flags. Run it without `--run` to compare an existing pair. Captures with keyboard input, live images or an extra viewport readback need their own matched control.

With recording enabled and disabled, the host issued the same 1,200 commands and advanced exactly 2,400 physics steps. Joint and object positions matched, as did the contact flags. The [reserve evidence](results/panda/reserve.json) includes the comparison. `python tools/check_reserve.py docs/results/panda` recomputes it from the two traces in the release bundle.

## Read the trajectory

| Stream | Rate | Contents |
|---|---:|---|
| Physics | 120 Hz | Two substeps per command, including a contact test after each substep |
| Control | 60 Hz | 1,200 pre-states, targets, post-states and event rows in the 20 s example |
| Sample | 5 Hz | 100 states with object poses and both wrist frames |
| Image | 5 Hz per view | 300 RGB JPEGs linked by sample, control and physics indices |

The Isaac profile is `panda_handover_1`. The first nine entries belong to the left arm and the last nine to the right. Each block stores seven joint angles in radians and two finger positions in metres. Actions are absolute targets in the same order. Positions are in metres and quaternions are scalar-first. The separate MuJoCo adapter retains its original joint and OSC conventions.

The raw trace has 70 columns per control interval.

| Python slice | Meaning |
|---|---|
| `0:18` | Command sent to the drives |
| `18:36` | Measured post-step joints |
| `36:50` | Amber and teal poses, each xyz + wxyz |
| `50:70` | Reshape to `(2, 2, 5)` for substep, part, contact. Contact order is two left fingers, two right fingers, then the table |

A contact flag requires more than 0.01 N. A grasp requires both fingers of one hand. During the high part of the transfer, the giver must hold alone, both grippers must overlap for at least six consecutive ticks and then the receiver must hold alone. The height threshold is 110 mm at the end of a control interval. The part must stay supported throughout, leave the table once, and return to it with 30 final ticks free of finger contact. Final XY error must be below 19 mm. The last 15 measured positions must span less than 1 mm on each axis, with the final centre within 2 mm of the expected 22 mm height. The verifier also checks the starting bay and motion of the other part.

In the bundled demonstration each overlap lasted 42 physics steps, or 0.35 s. Both passes had zero unsupported ticks. Final XY offsets were 0.042 and 0.060 mm. These checks use the full trace. The player displays the last substep of the currently selected observation.

Replaying the 20-second example from one initial restore reproduced the contact flags across all 2,400 physics steps. The largest object discrepancies at the 100 scheduled samples were 0.0788 mm and 0.0527°. Final position error was 0.0031 mm. This check covers open-loop commands with the same drives. The saved state omits internal solver caches.

## Verify camera timing

Use a separate moving marker to check what the renderer returned. The handover episodes have no marker. For each resolution, the three live streams and the three independently rendered streams refer to the same trajectory. Each stream contains 57 images. The checker compares detected centres with projections from the recorded object and camera poses.

| Size | Source | Overhead P95 | Left wrist P95 | Right wrist P95 | Limit |
|---|---|---:|---:|---:|---:|
| [320×240](results/panda/calibration.json) | Live | 0.265 px | 0.798 px | 0.649 px | 2 px |
| 320×240 | Serial | 0.277 px | 0.801 px | 0.603 px | 2 px |
| [1280×960](results/panda/hires/calibration.json) | Live | 0.414 px | 2.919 px | 1.802 px | 8 px |
| 1280×960 | Serial | 0.421 px | 2.898 px | 1.867 px | 8 px |

The overhead, left and right views had 29, 31 and 31 motion samples with enough displacement to distinguish neighbouring frames. The best shift was zero throughout. Each resolution rejected all 16 negative controls, including both directions of a one-frame shift and exchanged wrist images. An earlier course for the marker gave a 3.325 px left-wrist P95 at 320×240. We moved the marker path away from occlusion and repeated the calibration with the same cameras and limits.

```bash
s2h demo --backend isaac --variant panda --preset minimal --width 320 --steps 690 --diagnostic --live high --live left --live right --out runs/cal
s2h render runs/cal --out runs/cal-live
s2h render runs/cal --preset serial --rerender-live --out runs/cal-serial
python tools/check_visual.py runs/cal-live
python tools/check_visual.py runs/cal-serial
```

Use new output directories and `--width 1280` for the larger images. The release also contains both paired calibration archives for offline checking.

## Export to LeRobot

Use a separate environment with [LeRobot 0.3.3 and its tested dependencies](integration.md#学习接口).

```bash
s2h export runs/sample/rgb --out runs/lerobot/handover
```

An observation after control 11 is paired with control 12, and so on through control 1188. Time and joint state must agree at the boundary. The last observation has no next command, leaving 99 rows. Each row contains the next full-rate control target. The original trajectory retains all commands between these rows. The loader read back all 99 windows of length 16 with boundary masks and all 297 RGB images at 640 × 480. The [per-window record](results/panda/loader.json) contains the image counts and timing errors.

## Measured results

One RTX 4060 Laptop GPU with 8 GB ran the same six handovers on Windows 11 with Isaac Sim 5.1 and D3D12. The three trial orders were ABCEFD, DCEFBA and BADCEF. Each capture had 3,600 control intervals and 7,200 physics steps. The four groups that produce training images each saved 900 JPEGs per trial, with 8 samples per pixel and JPEG quality 90.

Compare **B with C→E** to keep the requested preview rate at 15 Hz. C→E includes the time from launching state capture through the final check of all three views, with a continuous device memory trace across worker changes. A also changes preview frequency. E and F start from the same saved states and measure only the rendering phase.

The tables give the median of three complete trials with the observed range in parentheses. The last column shows the median of each run's 95th percentile. Percentage changes use the three paired ratios. Independent medians of C and E need not add up to the median for C→E.

### 1280×960

[Per-run CSV](results/panda/hires/attempts.csv) · [Summary](results/panda/hires/summary.json) · [Memory](results/panda/hires/memory.svg) · [Control intervals](results/panda/hires/control.svg) · [Time breakdown](results/panda/hires/cost.svg)

|Group|Camera schedule|Device peak, MiB|Wall time, s|Control interval P95, ms|
|---|---|---:|---:|---:|
|A|60 Hz preview, three live|3877 (3707–3977)|3006.98 (2983.68–3143.86)|3797.53|
|B|15 Hz preview, three live|3854 (3699–3975)|1073.19 (953.35–1273.54)|3123.87|
|C|15 Hz preview, state only|2511 (2396–2524)|93.73 (49.77–95.19)|34.22|
|D|Headless, state only|651 (650–652)|60.80 (49.97–109.47)|11.17|
|E|From C, one view at a time|2700 (2677–2802)|676.47 (446.38–687.04)|—|
|F|From C, three views at once|3485 (3483–3486)|446.56 (407.14–498.36)|—|
|C→E|Full capture and serial rendering|2700 (2687–2800)|771.14 (496.36–782.37)|See C|

At the same 15 Hz preview request, recording state and rendering one camera at a time reduced peak device memory by **29.55%** (27.00–30.28%) and total time by **39.45%** (27.10–47.94%). In the rendering phase alone, serial E used **22.47%** less peak memory than simultaneous F but took **35.74%** longer. The full workflow saved time by moving image capture out of the interactive loop.

A reboot interrupted F in trial 1 after at least 437.852 seconds of telemetry. F restarted from the same saved states. A session interruption stopped E in trial 2 after 151.384 seconds of continuous C→E telemetry. To preserve continuous timing, we repeated C and E. The two C traces match in all 3,600 rows. The per-run CSV retains the original C as `unpaired` and the interrupted attempts as `incomplete`. We omit cost per successful episode where an interrupted attempt has no end time. The first trial's online measurements preceded the reboot and the other two followed it.

Across A–D, commands and contact flags agreed exactly. Against each live baseline, all 2,114 distinguishable frames in E were closest to their own indices. For B versus E the median RGB errors were 0.3989 for overhead, 0.3382 for left wrist and 0.5456 for right wrist on a 0–255 scale.

### 320×240

[Per-run CSV](results/panda/attempts.csv) · [Summary](results/panda/summary.json) · [Memory](results/panda/memory.svg) · [Control intervals](results/panda/control.svg) · [Time breakdown](results/panda/cost.svg)

|Group|Camera schedule|Device peak, MiB|Wall time, s|Control interval P95, ms|
|---|---|---:|---:|---:|
|A|60 Hz preview, three live|2871 (2835–3035)|541.86 (526.86–553.20)|646.77|
|B|15 Hz preview, three live|2869 (2836–2900)|225.97 (213.21–259.17)|472.14|
|C|15 Hz preview, state only|2639 (2605–2766)|86.80 (83.38–93.10)|33.45|
|D|Headless, state only|860 (859–861)|68.38 (59.09–127.12)|19.68|
|E|From C, one view at a time|2322 (2322–2324)|149.51 (148.29–157.44)|—|
|F|From C, three views at once|2442 (2432–2445)|85.22 (81.96–86.89)|—|
|C→E|Full capture and serial rendering|2639 (2605–2766)|242.76 (231.84–244.39)|See C|

With a 15 Hz preview request, serial rendering lowered peak memory by **6.94%** and increased total time by **7.43%**. The capture loop in C ran at 1.006 times real time, but the P95 control interval was still 33.45 ms against a target of 16.67 ms. The slow headless startup in the third trial remains in the range for D.

Commands and contact flags matched across A–D. For both online baselines, all 2,186 images distinguishable from their neighbours were closest to the same index in E. In the separate E–F comparison, one right wrist image in the first trial was fractionally closer to the preceding image. Sample 212 had mean absolute RGB errors of 1.7503, 1.7522 and 4.7380 against the previous, same and next frames on the 0–255 scale. We retained the original indices. See the [frame comparison](research.md#320240) and the per-frame CSVs in `measurements.zip`.

## Reproduce the benchmark

The [six groups](benchmarks.md#protocol) separate preview frequency, training camera allocation, headless operation, serial rendering and simultaneous rendering. Each 60-second capture must finish six handovers. Timing includes worker startup, checks, encoding, merge and shutdown. Use a new directory for each resolution.

```bash
s2h benchmark --backend isaac --suite panda --width 320 --repeat 3 --reserve-mib 2304 --disk-mib 8192 --timeout 5400 --out benchmarks/panda-small
s2h summarize benchmarks/panda-small
s2h benchmark --backend isaac --suite panda --width 1280 --repeat 3 --reserve-mib 2304 --disk-mib 8192 --timeout 5400 --out benchmarks/panda-large
s2h summarize benchmarks/panda-large
```

For a quick functional run, pass `--smoke --repeat 1` in a different directory. The shorter protocol exercises one handover. The release archives include the measured Panda worker sources in `measurements.zip` under `snapshot/`, with per-file hashes. Each run uses an empty output cache and a pre-existing Kit and driver cache.

If a benchmark stops, repeat the exact command in the same directory. A completed C→E observation stays intact. If the observation stopped during capture or rendering, Sim2Hand archives the partial files and starts the timer again at C. The regular `s2h render` command can reuse finished views, since it has no continuous benchmark timer.

The [NVIDIA requirements for Isaac Sim 5.1](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html) list 16 GB of VRAM for x86-64. Results on the 8 GB laptop are specific to the documented scene, software and GPU. Device measurements include the desktop and other processes. Sampling can miss short-lived peaks.
