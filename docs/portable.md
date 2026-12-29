# Record an existing Isaac Sim scene

When the control loop fits on the GPU, keep the inputs it needs online. Sim2Hand saves a flattened copy of the rigid scene, commands and state. After the host exits, the renderer reconstructs each training view. You can render on the same machine or pack the recording for a compatible installation.

[Install and set the Kit interpreter](../README.md#isaac-sim) · [Dual Panda](../examples/isaac/portable.py) · [Authored USD cameras](../examples/isaac/usd_cameras.py) · [Mixed recording](../examples/isaac/mixed.py) · [中文](integration.md#随录制保存场景)

## Try the full path

Run from the repository root with Isaac Sim 5.1 standalone, Python 3.11 and the image extra. The two-arm example uses the [URDF importer's Franka model](handover.md#model). The crane example below builds its geometry locally.

```bash
s2h doctor --probe-scene --host examples/isaac/usd_cameras.py --out runs/setup
s2h capture examples/isaac/usd_cameras.py --out runs/crane
s2h doctor --episode runs/crane
s2h render runs/crane --preset reuse --camera table-eye --out runs/both
s2h render runs/crane --preset reuse --out runs/both
s2h validate runs/both --html runs/inspection.html
```

Expect 96 controls, 32 samples and 64 decoded images in the two-view output. The first render is optional. The script creates a temporary dome texture and removes the original before rendering. The renderer uses the copy stored with the episode.

For a visual workflow, run `s2h ui --host examples/isaac/usd_cameras.py`. Use a new folder per recording. Open the recorded episode to edit camera placement or scale resolution at constant field of view. Press **Play** to preview the joint and object tracks. **Out of frame** jumps to a sampled state with at least one object origin outside the image or clipping range. The preview covers up to 121 sampled states and uses approximate playback timing. Render one view to check occlusions, materials and lighting.

## Make the change in your host

1. Keep your existing app, world, robot initialization, inference and stepping code. Import Kit-dependent modules after starting `SimulationApp`. Initialize the robot before registration.
2. Assign camera consumers **before** creating sensors or RenderProducts. Only a view used exclusively for `training` or `offline` may be deferred. Your host continues to provide the full-rate images needed by a policy, operator, safety monitor or task.
3. Register the scene once. Wrap the original action and control interval with the two recording hooks in the [minimal diff](../examples/isaac/attach.diff).

```python
import sim2hand as s2h
from sim2hand.adapters.isaac import IsaacAdapter, pinhole

views = [
    pinhole("table", [0.7, -0.5, 0.8], [0, 0, 0.1], fx_px=280),
    {"id": "wrist", "prim": "/Cell/Arm/Tool/Camera", "resolution": [320, 240]},
]
adapter = IsaacAdapter.from_scene(
    world, robot, None, views, portable=True, control_hz=60,
    task="Lift the part", controller="Absolute joint positions",
)
with s2h.attach(adapter, preset="minimal") as rec:
    for k in range(num_controls):
        q = adapter.q()
        action = policy(q)
        rec.before_step(q, action, control_id=k)
        apply_action(action)
        step_host()
        rec.after_step(control_id=k)
```

Use your own camera path. A `prim` declaration reads an existing centred perspective lens and pose without allocating pixels. A manual `pinhole` takes eye and target in the parent frame, optional `up`, pixel focal length and `(width, height)`. The default parent is `world`. A wrist camera can use a link name. The optical axis is USD −Z, with +Y up. Use unique camera IDs with letters, digits, hyphens or underscores, ignoring case. Declare 1–16 views.

Use an initialized single articulation or an ordered dictionary such as `{"left": arm_l, "right": arm_r}`. Multiple arms use qualified names, e.g. `left/panda_hand`. Set `mounts={"tool": "left/panda_hand"}` to rename that link for a camera. Joint and link order come from PhysX. For non-position commands supply ordered `action_names` and a `controller` description. Actions are stored as submitted.

The third argument, `None`, discovers rigid bodies outside the registered robots. A complete dictionary of named bodies gives stable application labels. A separately animated visual prop needs an explicit `visuals={"marker": prim}` binding. Use `asset_roots=[texture_folder]` for local raster files. Unregistered moving geometry can produce incorrect offline images even if the joint checks pass.

The launcher supplies the recording folder. A directly launched host must pass `output=...` to `attach` and have access to the package and compatible Python libraries. Call `rec.new_segment()` immediately after a host reset. Never call the hooks while paused. The host owns `app.close()`.

## Measure first

```bash
s2h doctor --probe-scene --host examples/isaac/portable.py --out runs/pilot -- --steps 0
s2h doctor --probe-scene --episode runs/crane --watch-frames 120 --target-hz 20 --out runs/pressure
```

For the built-in Panda probe, use `s2h doctor --probe-scene --variant panda --live high --target-hz 20 --out runs/budget` to mark a required camera and check a 50 ms target. The probe reports the cost of each additional view.

The host probe runs trusted setup code up to the first portable `attach`, saves a temporary initial state and exits through the host's cleanup. Initialization side effects still occur. A separate worker measures a reconstruction. The episode probe instead uses the first recorded sample. Open `diagnosis.html` in the selected directory.

The probe adds cameras one at a time, checks device headroom and times complete frozen groups. The probe stops before adding a view that would breach the estimated reserve. Lowering the reserve may cause an allocation failure. A sustained rise compares four consecutive medians over at least 16 groups, requiring a rise of at least 64 MiB or 3% of the first median, whichever is larger, and increases in each interval. Other GPU clients and cache changes also affect the result. Compare readback, JPEG encoding and buffered file writes with your target rate. Use the recording report to check how long the writer blocked the host.

## Choose an offline mode

| Render option | What Kit does | When to use it |
|---|---|---|
| `--preset serial` | Starts a process for each camera. This is the default. | Use a fresh renderer for each view or diagnose a memory increase. |
| `--preset reuse` | Starts one process per resolution. Repositions one camera, restores its lens and clipping range, then warms it before each pass. | Save startup time when several views have the same size. |
| `--preset parallel` | Allocates all requested offline views together. | Only use this after measuring enough headroom. |
| `--preset auto` | Selects `parallel` for two or three deferred views totalling at most 230,400 pixels. Otherwise selects `reuse`. | Batch small views when memory permits. Choose `reuse` to keep one training render product active. |

With `reuse`, the offline cameras take turns. A live frame matching the requested settings is copied without re-encoding. Repeating a completed render checks the published image file and decodes every frame without loading Kit. After an interruption, repeat the command in the same folder. Each fully closed and verified view can be reused. A partial view starts again at its first sample.

Until publication succeeds, plan for both camera checkpoints and the merged file on disk. After verification, `reuse` replaces redundant checkpoints with small references to the published image file. Older published versions remain available. The render identity includes the resolved mode, so `auto` can reuse a matching explicit render.

### Finish in the capture process

In a standalone job, you can finish the images while Kit is still open. The [dual Panda example](../examples/isaac/mixed.py) shows where to call `render_before_close` after the recording context exits. This restores recorded poses and clears velocities. Make it the last operation on that world. Use a separate worker if you need to keep stepping.

```bash
s2h capture examples/isaac/mixed.py --out runs/pass -- --finish reuse --camera left --camera high
s2h validate runs/pass/rgb --html runs/pass/rgb/report.html
s2h windows runs/pass/rgb --image-history --out runs/pass-train
```

## Keep one live training view

```bash
s2h capture examples/isaac/mixed.py --out runs/high -- --live high
s2h inspect runs/high --html runs/live.html
s2h render runs/high --preset reuse --out runs/full
s2h validate runs/full --html runs/full.html
```

Use `cfg = s2h.Config(cameras={"high": "live"})` and `with s2h.attach(adapter, config=cfg, isaac_app=app) as rec:` to enable synchronous **training** views. The optional camera writer reads after a selected control step. Leave these sensors for Sim2Hand to allocate. Keep non-training sensors in the host. The sample uses PathTracing, 8 samples per pixel, denoising and JPEG quality 90. For a controlled comparison use the same camera, render settings and driver.

The first report shows recorded training images. The merged report labels each camera as live or offline. On a subsequent render, matching live images are checked and reused. Changing the camera definition requires new pixels. Use `--rerender-live` to explicitly regenerate every requested view from state. A missing declared live index stops automatic reuse. An interrupted offline job can resume with the same output and settings. A render in a different folder uses a separate cache.

## Move or export a recording

```bash
s2h pack runs/crane --out runs/crane.zip
python -m zipfile -e runs/crane.zip runs/relocated
s2h doctor --episode runs/relocated
s2h render runs/relocated --out runs/relocated-rgb
```

The bundle contains `manifest.json`, `trajectory.hdf5`, `scene/scene.usdc`, textures stored once per content hash and extension, and verified live camera files. ZIP creation streams directly from the recording, checks each member and reports input and output bytes. Use a folder as the destination to skip extraction. For a local render, use the recording directly.

Share only trusted data you have rights to distribute. A snapshot contains model geometry and may contain identifying metadata. Host scripts and launch logs are omitted. Verify the source of USD files and scripts before opening them. Use the file digests to detect changes. Select trusted Python files explicitly with `--host` or `--restorer` when launching Studio.

### Check training pairs before installing LeRobot

In Studio, select **Inspect** and enable **Check LeRobot pairs**. Select a recording for state and action checks, or a merged render for RGB. To run the same checks from a terminal, choose one of the following commands.

```bash
s2h export runs/both --check-only --html runs/pairs.html
s2h export runs/crane --check-only --state-only
```

The check reads the original data without writing a dataset. It verifies timestamp spacing within each segment. Before casting to float32 it checks that each observation matches the state preceding the next command. The HTML lists rows per episode and discarded terminal observations. Click an image to focus on one view, step with ← and →, then press Escape to return to all cameras. To confirm compatibility with a specific loader, run the full export.

A failed check returns a nonzero exit code. When a command starts from the wrong observation, the HTML identifies the sample, the command source row and the state dimension. Compare the previous command’s final state with the next command’s initial state. Keep resets in separate segments. The check also tests timing precision after conversion to the loader’s float32 seconds. Very long episodes can lose the required spacing even with a uniform source clock.

In a separate [LeRobot environment](handover.md), use `s2h export runs/both --out runs/datasets/crane`. To export state without rendering use `s2h export runs/crane --state-only --out runs/datasets/crane-state`. Supply `--task` if needed. On regular fixed-rate recordings, each observation is paired with the next full-rate command in the same segment. The final crane observation has no following command, leaving 31 rows. The exporter checks times, joint values, source rows, camera IDs and decoded counts.

With `--state-only`, the original recording may be stored separately from its live camera files. Sim2Hand still verifies the trajectory digest, control clock and source IDs. For RGB, pass the completed render.

LeRobot embeds images in the output Parquet files. Sim2Hand removes its staging PNGs, then uses the loader to verify the embedded images before publishing the dataset. The CLI uses a temporary datasets cache for this check. The Python API respects your host’s cache settings. Allow extra free space during export.

To record multiple episodes, run `s2h capture examples/isaac/usd_cameras.py --out runs/repeats -- --episodes 2`. A host reset followed by `rec.new_segment()` starts a separate LeRobot episode. The exporter retains the original sample rows and checks padding at each boundary. Each segment needs at least one observation with a following command.

## Portable capture benchmarks

### Live, serial and reuse

Each run of the [dual Panda host](../examples/isaac/mixed.py) starts a new headless Isaac Sim process. It makes two handovers in 20 simulated seconds. The task uses scripted joint control and can run without training images. Keep the views online if your controller or operator uses them.

- **Live** adds three training render products during capture.
- **Serial** records state, closes the host and launches a new worker for each camera.
- **Reuse** closes the host, then launches one worker to render the three views with a shared render product.

If the host can finish all three views before closing, use [`panda-light`](presets.md) or [`render_before_close`](#finish-in-the-capture-process). The [320×240 headless comparison](benchmarks.md#headless) measures that workflow.

All modes disable viewport updates. Kit still registers one default product. Each trial includes 1,200 controls, 2,400 physics steps and 100 images per camera at 5 Hz, using path tracing, eight samples per pixel, denoising and JPEG quality 90.

![Three trials per mode showing capture peak, whole-workflow peak and elapsed time](results/reuse/comparison.svg)

| Size | Mode | Capture MiB | Overall MiB | Capture s | Total s | Images/s | Retained MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 1280×960 | Live | 3675 | 3675 | 302.0 | 313.3 | 0.96 | 97.1 |
| 1280×960 | Serial | 840 | 2742 | 57.9 | 372.2 | 0.81 | 70.8 |
| 1280×960 | Reuse | 841 | 2736 | 59.5 | 302.2 | 0.99 | 42.9 |
| 320×240 | Live | 2453 | 2453 | 106.4 | 108.0 | 2.78 | 26.7 |
| 320×240 | Serial | 872 | 2396 | 71.2 | 263.9 | 1.14 | 23.4 |
| 320×240 | Reuse | 872 | 2364 | 74.7 | 162.7 | 1.84 | 18.9 |

Each cell is the median of three completed runs. Images/s counts all 300 JPEGs over the full workflow. Retained size sums file lengths after validation, including the source, logs, telemetry, merged data and any checkpoints. During the merge, temporary space is also needed for both the per-camera files and the merged result.

<details>
<summary>Compare peak memory, elapsed time and storage across paired runs</summary>

Each entry gives the median and range of three paired changes. Negative values indicate less memory, time or storage.

| Size | Pair | Capture peak | Overall peak | Elapsed | Retained bytes |
|---|---|---:|---:|---:|---:|
| 1280×960 | Reuse vs live | −77.13% (−77.14% … −77.05%) | −25.55% (−25.56% … −25.07%) | −7.17% (−24.20% … +18.66%) | −55.85% (−55.94% … −55.73%) |
| 1280×960 | Reuse vs serial | +0.07% (+0.00% … +0.15%) | −0.22% (−4.57% … +0.30%) | −20.41% (−30.71% … −15.74%) | −39.44% (−39.54% … −39.35%) |
| 320×240 | Reuse vs live | −64.45% (−66.26% … −64.43%) | −3.64% (−7.20% … −3.60%) | +50.72% (+27.98% … +64.35%) | −29.07% (−29.39% … −28.82%) |
| 320×240 | Reuse vs serial | −0.01% (−0.15% … +0.21%) | −0.09% (−5.17% … −0.02%) | −36.14% (−41.74% … −34.85%) | −19.15% (−19.38% … −19.10%) |

</details>

At 1280×960, reuse reduced the post-capture interval by **24.80%** relative to serial. At 320×240 the mean time spent in the three camera passes was 30.9 s for serial and 30.8 s for reuse. The larger difference was in other work after capture, including startup, shutdown, assembly and validation. Of these three 320×240 workflows, live capture finished first.

![Mean seconds per successful run and control interval percentiles on a logarithmic axis](results/reuse/timing.svg)

The stacked bars use arithmetic means so that phases add up to the mean cost per completed run. The right panel uses medians of the per-run control interval percentiles and late fractions. An interval is late if it exceeds 1/60 s by more than 1 ms. Intervals measure wall time between loop starts in an unpaced script.

**Image and trajectory checks.** Across all six blocks, commands, joint and part traces, physical ticks, contacts and image IDs matched. Each offline mode was compared with the live run in its block, giving 3,600 image pairs. The largest single-frame mean absolute RGB difference on a 0–255 scale was at most 0.6820 at 1280×960 and 1.9585 at 320×240, rounded up. [Check camera alignment](#check-camera-alignment-and-recovery) on a moving target.

**Measurement scope.** Windows 11, D3D12, Isaac Sim 5.1, RTX 4060 Laptop 8 GB, driver 617.71. The 18 timed runs shared caches and a desktop with other CPU workloads. The prelaunch samples ranged from 22.1%–55.3% CPU and 10.0–13.6 GiB available RAM. Capture runs from host launch through exit. Total time includes rendering, merging and the checks required to publish the output. Independent comparisons run after the timer stops.

![Whole-device GPU memory over elapsed time, split at the recorded host exit](results/reuse/timeline.svg)

NVML sampled the whole device at a target interval of 75 ms. Peaks include other processes and represent lower bounds. [Inspect the paired runs](results/reuse/summary.json) or [recompute the charts on CPU](study.md).

### Reproduce the comparison

From the extracted release bundle, verify both studies on the CPU with the base package installed. The first command checks the original two-mode study. The second also verifies the rotating three-mode order, per-camera passes, writer limits and storage totals.

```bash
python tools/verify_portable.py
python tools/verify_portable.py --results docs/results/reuse --check-source
```

The archives include per-frame differences and IDs. To recompute the pixel differences from fresh renders, install the `images` and `monitor` extras and run the three-mode study on an idle Isaac machine.

```bash
python tools/portable_study.py --width 320 --repeat 3 --out benchmarks/host-small
python tools/portable_study.py --width 1280 --repeat 3 --out benchmarks/host-large
python tools/verify_portable.py --build benchmarks/host-small benchmarks/host-large --results benchmarks/host-results
```

Choose new directories. The study keeps images for one group of three runs at a time and removes the scratch directory after comparison. `--resume` continues between completed groups under the same protocol. Use a separate output directory for each device and resolution.

### Check camera alignment and recovery

Use fresh directories on the same machine as the capture. The first two tests reuse one worker at each resolution. The mixed test changes the first clipping range and makes one wrist view larger, which requires two workers. Each test compares the projected marker to the decoded image, injects one-frame offsets and crossed wrists, and repeats the render with the same options to check cache reuse.

```bash
s2h capture examples/isaac/portable.py --out runs/check-small -- --diagnostic
s2h capture examples/isaac/portable.py --out runs/check-wide -- --diagnostic --width 1280
python tools/check_reuse.py runs/check-small --out runs/check-small-rgb
python tools/check_reuse.py runs/check-wide --out runs/check-wide-rgb
python tools/check_reuse.py runs/check-small --mixed --out runs/check-two-sizes
```

To test recovery, interrupt the second camera after seven images. The test checks that the first stream survives byte for byte, resumes the second view and compares frame, segment and control IDs with a separate uninterrupted render.

```bash
s2h capture examples/isaac/usd_cameras.py --out runs/recovery-source -- --episodes 2
python tools/check_recovery.py runs/recovery-source runs/resumed runs/uninterrupted --preset reuse
```

## Compatibility

- This route targets Isaac Sim 5.1 on metre-scale Z-up stages, single-instance articulations, rigid transforms and centred pinhole cameras with square pixels. The physics rate must be an integer multiple of the control rate. Kit-specific tensor and camera cleanup calls are isolated in the Isaac adapter.
- Resolve remote assets locally before capture. The snapshot supports local raster textures under declared roots and the built-in OmniPBR, OmniGlass and OmniSurface materials. Distorted lenses, other material libraries, active simulation graphs, time-sampled attributes, deformables, particles and unrecorded changing appearance need separate handling.
- For an explicit procedural reconstruction see [the factory example](../examples/README.md#rebuild-a-custom-scene). For state-only instrumentation omit `portable=True` and register objects, joint units and action names. State reconstruction does not reproduce hidden controller or solver state.
- On Windows, a standalone worker uses a private process job so its own helpers cannot keep recording folders open after exit. Set `S2H_KEEP_CHILDREN=1` before launching only if your host intentionally leaves child programs running. An existing host using `attach` directly keeps its normal process lifecycle.
