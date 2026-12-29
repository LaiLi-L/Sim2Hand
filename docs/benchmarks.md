# Isaac Sim benchmark protocol

The homepage compares two ways to collect a dual Panda handover. The live run renders all three training views during control. The deferred run records poses and contacts, then reconstructs the same views. Use live cameras for any input your policy needs at the current step.

## Preview

The viewport receives 15 refresh requests per simulated second. Each run contains 3,600 controls, 7,200 physics steps and 900 images. At 1280×960 the [three pairs](handover.md#measured-results) compare live capture with a fresh worker for each deferred view. At 320×240 the [four pairs](results/compact/trials.json) reuse one render product for the overhead, left and right passes in a single separate worker.

## Headless

There is no viewport. Each run contains 1,200 controls, 2,400 physics steps and 300 images. At 1280×960 the [three pairs](portable.md#portable-capture-benchmarks) compare live capture with a shared worker after the capture process exits. At 320×240 the [four pairs](results/headless/trials.json) render the three passes before the capture process exits. This is the `panda-light` preset.

## Reading the plots

**Peak GPU memory** covers the whole workflow. **End-to-end time** includes simulator startup and all camera passes. **P95 control interval** describes the recording phase alone. We time the gap between the start of each control step and the next, take the 95th percentile in each run, then show the median across runs. For the 1280×960 preview, the deferred interval comes from state capture (C) and the total time and peak come from capture through serial rendering (C→E).

### Results at 320×240

RTX 4060 Laptop 8 GB · Windows 11 · Isaac Sim 5.1 · D3D12 · Four pairs per protocol. Values are medians. The range shows the smallest and largest paired changes.

| Mode | Metric | Live | Deferred | Paired change | Range |
|---|---|---:|---:|---:|---:|
| 15 Hz preview | Peak VRAM | 2,708 MiB | 2,267 MiB | −16.25% | −17.74% … −0.99% |
| 15 Hz preview | End-to-end time | 257.1 s | 198.8 s | −27.62% | −34.40% … −1.52% |
| 15 Hz preview | P95 control interval | 453.18 ms | 33.79 ms | −93.14% | −93.47% … −91.85% |
| Headless | Peak VRAM | 2,228 MiB | 2,127 MiB | −4.50% | −6.38% … −3.63% |
| Headless | End-to-end time | 72.1 s | 69.7 s | −6.01% | −8.38% … +2.72% |
| Headless | P95 control interval | 200.91 ms | 33.42 ms | −83.26% | −84.73% … −82.15% |

Full-rate commands, poses and contacts matched in all eight pairs. Mean absolute RGB error on a 0–255 scale was 1.030 across 3,600 preview frame pairs and 0.877 across 1,200 headless frame pairs. The largest single-frame means were 1.906 and 1.938, respectively.

## Reproduce both protocols

Configure the [Isaac environment](presets.md) and use an idle GPU. Run these 320×240 experiments one at a time in fresh output directories. The second command runs without a window.

```bash
python tools/compact_study.py runs/preview --pairs 4
python tools/compact_study.py runs/headless --headless --pairs 4
```

The timer starts before the simulator launches and ends after the output has been published and the worker has exited. It includes the checks performed by the capture and render commands. Frame comparisons run afterward. Device memory includes other GPU clients and is sampled at a target interval of 75 ms. The bars show medians. The signed change is the median of `100 × (deferred / live − 1)` over matched pairs. Negative numbers mean less memory or less time. Compare workflows within the same resolution and preview mode.

Both workflows use three 5 Hz views, 8 samples per pixel and JPEG quality 90. The four pairs repeat a fixed motion to measure runtime variation. Both runs in a pair share the same seed. Live capture goes first in pairs 1 and 3. The checker compares full-rate command, pose and contact traces, verifies state and image IDs and decodes every image. [Preview errors](results/compact/frames.csv) and [headless errors](results/headless/frames.csv) give mean and maximum absolute RGB differences for every matched frame. The [CPU study](study.md) explains how to verify the bundled measurements.

## 交互预览

整卡峰值显存和端到端耗时覆盖完整流程。控制周期 P95 只统计采集阶段，先计算每次运行中相邻控制循环启动间隔的第 95 百分位，再取各次运行的中位数。例如，1280×960 预览下，补图模式的控制周期取自状态采集阶段 C，显存和耗时取自采集到补图的完整流程 C→E。

双 Panda 交接运行 60 仿真秒，每秒请求 15 次预览，三个训练视角各输出 300 张图像。1280×960 的三组配对实验为每路补图单独启动进程。320×240 的四组配对实验在同一个补图进程中依次渲染高位、左腕和右腕视角。[交互预览的逐次记录](results/compact/trials.json)

## 无窗口

双臂运行 20 仿真秒，三路合计输出 300 张图像。1280×960 的三组配对实验在采集结束后启动一个补图进程。320×240 的四组配对实验在采集进程退出前完成补图，对应 `panda-light`。四组测试重复同一段运动以测量耗时波动。组内使用相同种子，第一、三组先运行在线采集，第二、四组先运行补图方案。计时包含启动、采集、渲染、输出检查和进程退出。显存取整卡采样峰值，条形表示中位数，百分比按每对实验分别计算后取中位数。负值表示显存或耗时下降。[无窗口的逐次记录](results/headless/trials.json) · [用 CPU 复核](study.md#中文复核说明)

## 320×240 实测

RTX 4060 Laptop 8 GB · Windows 11 · Isaac Sim 5.1 · D3D12。每种模式四组配对，数值均为中位数，范围列给出各组变化的最小值和最大值。

| 模式 | 指标 | 三路在线 | 逐路补图 | 配对变化率 | 变化范围 |
|---|---|---:|---:|---:|---:|
| 15 Hz 预览 | 整卡峰值显存 | 2,708 MiB | 2,267 MiB | −16.25% | −17.74% … −0.99% |
| 15 Hz 预览 | 端到端耗时 | 257.1 s | 198.8 s | −27.62% | −34.40% … −1.52% |
| 15 Hz 预览 | 控制周期 P95 | 453.18 ms | 33.79 ms | −93.14% | −93.47% … −91.85% |
| 无窗口 | 整卡峰值显存 | 2,228 MiB | 2,127 MiB | −4.50% | −6.38% … −3.63% |
| 无窗口 | 端到端耗时 | 72.1 s | 69.7 s | −6.01% | −8.38% … +2.72% |
| 无窗口 | 控制周期 P95 | 200.91 ms | 33.42 ms | −83.26% | −84.73% … −82.15% |

八组实验中，每组两次运行在每个控制步的指令、位姿和接触记录均一致。按 0–255 色阶计算，交互预览 3,600 对图像的平均绝对 RGB 误差为 1.030，无窗口 1,200 对为 0.877。两者最大的单帧平均误差分别为 1.906 和 1.938。

## Desk camera measurements

The A–F experiments below use a Cartesian gripper. For dual Panda runs, see [Handover and sorting](handover.md).

[中文采集指南](research.md) · [Per-run CSV](results/attempts.csv) · [Build the desk replay](#cpu-verification) · [Full report](results/report.html)

## CPU verification

Use the extracted [release bundle](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.3.1/Sim2Hand-1.3.1.zip) with Sim2Hand installed. A Git checkout keeps only the smaller reports. To restore the raw files there, run `python tools/restore_results.py Sim2Hand-1.3.1.zip` first.

```bash
python tools/verify_results.py
python tools/check_visual.py docs/results/calibration.zip
python tools/check_visual.py docs/results/hires/calibration.zip
python -m zipfile -e docs/results/desk-sample.zip runs/short
s2h validate runs/short/rgb --html runs/short/check.html
s2h showcase runs/short/desk runs/short/rgb --out runs/short/play.html
```

The verifier reads the two measurement archives, short offline trials and probe telemetry from the bundle. It checks file hashes, device peaks, control timing, commands, pose tolerances, contact events, per-frame pixel statistics and paired reductions. Both live baselines are compared directly with the reconstructed images. Switch between A and B in the report to inspect each pair of original JPEGs with the largest mean absolute error. The per-frame CSV records distances to both neighbours, including the within-stream changes used to determine which frames are distinguishable. The short recording includes every JPEG. Recomputing the full 60-second RGB differences requires the raw outputs from a benchmark run.

## Protocol

Use [Isaac Sim 5.1 standalone](../README.md#isaac-sim) with an idle GPU. The public task uses two grippers and a free rigid cube. Each trial performs nine transfers over 60 simulated seconds with 7,200 physics steps, 3,600 commands, 300 sampled states and three cameras at either 320×240 or 1280×960. All groups share the same command sequence and initial conditions. Training views use path tracing, 8 samples per pixel, two subframes, denoising and JPEG quality 90.

### 320×240

| Group | Preview requests per simulated second | Training cameras | Peak MiB | Wall time |
|---|---:|---|---:|---:|
| A | 60 | Three live | 2676 | 357.06 s |
| B | 15 | Three live | 2680 | 200.87 s |
| C | 15 | State only | 2380 | 66.33 s |
| D | 0 | Headless state only | 771 | 56.96 s |
| E | 0 | One process per camera, from C | 2229 | 144.63 s |
| F | 0 | Three in one process, from C | 2282 | 75.67 s |
| C→E | 15 during capture | Complete serial pipeline | 2380 | 215.62 s |

Numbers are medians of three runs on a GeForce RTX 4060 Laptop 8 GB, driver 617.71, Windows 11, D3D12. The group orders were ABCEFD, DCEFBA and BADCEF. Every job used a fresh process with existing driver and Kit caches. The parent sampled device-wide NVML memory every 75 ms including process handoff. Device peaks include the desktop and can miss short spikes. Wall time includes startup, warmup, writing, merging and shutdown.

A, B and C→E each produced 900 valid images. Compute `100 × (1 − candidate / baseline)` per pair, then take the median. At the same 15 Hz preview schedule (B vs C→E), peak memory fell **11.22%** (11.17–11.54%) and wall time increased **8.58%** (7.34–15.35%). Relative to the 60 Hz baseline (A vs C→E), peak memory fell 11.04% (10.32–12.34%) and wall time fell 38.08% (34.05–41.33%).

### 1280×960 with the same 60-second task

Each camera has 16 times as many pixels at the same field of view. All 18 runs passed, including 10,800 decoded output images. The continuous C→E measurement spans capture, handoff and all three serial camera processes. Its sampler runs independently of the C and E samplers. In the first repeat, E registered 2,671.72 MiB and C→E registered 2,661.72 MiB. We use the continuous trace for every end-to-end comparison.

| Group | Peak MiB | Wall time |
|---|---:|---:|
| A | 3948.09 | 1738.21 s |
| B | 3989.66 | 751.54 s |
| C | 2358.76 | 75.39 s |
| D | 770.51 | 56.80 s |
| E | 2661.43 | 416.64 s |
| F | 3597.29 | 371.75 s |
| C→E | 2661.72 | 480.58 s |

At matched preview frequency (B vs C→E), peak memory fell **33.28%** (33.08–33.89%) and total wall time fell **33.08%** (29.98–36.05%). Against A, peak memory fell 33.09% and wall time fell 72.37%. For offline rendering alone, E used 25.97% less peak memory than F and took 16.95% longer. These measurements describe one device and scene. All live runs fit in memory.

The median 95th percentile control interval was 1,976 ms for B and 22.53 ms for C. At a 17.67 ms deadline, 22.56% of C intervals still ran late. For both live baselines vs E, the median mean absolute RGB differences were 0.0407, 0.0469 and 0.1942 on a 0–255 scale. For each repeat, all 133 overhead, 206 left and 100 right distinguishable samples matched best at zero shift.

[Interactive report](results/hires/report.html) · [Per-run CSV](results/hires/attempts.csv) · [Measurements](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.3.1/Sim2Hand-1.3.1.zip) · [Calibration](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.3.1/Sim2Hand-1.3.1.zip)

### Seven-second offline comparison

For the separate 1280×960 experiment, both E and F used the same seven-second recording and field of view, with 105 images per run. Serial rendering reduced median paired peak memory by 25.65% while increasing wall time by 67.05%. [Raw summary](results/offline-1280.json).

### Where memory goes

Open the [offline probe](results/diagnosis.html) to inspect one 1280×960 run. The device used 748 MiB after scene setup and 2,202 MiB after the viewport started. The three cameras brought it to 2,715, 3,127 and 3,575 MiB. The sampled peak was 3,731 MiB while adding the third camera. All readings were taken at the same physics step. The probe waits for at least five new frames from the active viewport before adding a camera.

## Run on your machine

Use a new destination for each protocol or device.

```bash
s2h doctor --backend isaac --probe-scene --variant desk --out runs/probe
s2h benchmark --backend isaac --suite desk --repeat 3 --out benchmarks/local
s2h summarize benchmarks/local
s2h benchmark --backend isaac --suite desk --width 1280 --repeat 3 --reserve-mib 2304 --disk-mib 8192 --timeout 3300 --out benchmarks/local-wide
s2h summarize benchmarks/local-wide
python tools/resolution_study.py runs/short/desk benchmarks/hires --width 1280 --repeat 3 --reserve 2048
```

Open `report.html` in each output directory. The 1280×960 suite can take hours. The benchmark timeout applies per worker, with a default of 5,400 seconds. Increase `--timeout` for slower hardware. For a seven-second installation check, use `--smoke --repeat 1` in a fresh directory. A budget stop means the run was not measured.

## Alignment and recovery

The [calibration archive](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.3.1/Sim2Hand-1.3.1.zip) includes the exact same trajectory rendered live and independently reconstructed from state. Each contains 57 samples from each of three cameras. The checker decodes the JPEGs, finds the coloured marker and projects its position from the recorded camera mounts. It requires ten or more visible motion samples per camera, over six pixels of neighbour displacement, zero best time shift, and a 95th percentile reprojection error of at most two pixels at 320×240. It checks both one-frame shifts and exchanges the wrist views. All 16 negative controls were rejected. [Per-camera results](results/calibration.json).

At 1280×960 the fixed-field-of-view thresholds scale by four, to over 24 pixels of displacement and at most 8 pixels of P95 error. P95 was 0.259, 5.785 and 4.936 pixels live and 0.260, 5.781 and 4.910 pixels offline. All three cameras matched at zero shift with 36, 22 and 16 usable samples. All 16 negative controls were rejected again. [High-resolution results](results/hires/calibration.json).

```bash
s2h demo --backend isaac --diagnostic --live high --live left --live right --out runs/cal
s2h render runs/cal --out runs/cal-live
s2h render runs/cal --rerender-live --out runs/cal-serial
python tools/check_visual.py runs/cal-live --out runs/cal-live/negative.json
python tools/check_visual.py runs/cal-serial --out runs/cal-serial/negative.json
python tools/check_recovery.py runs/short/desk runs/restarted runs/clean
```

The recovery test interrupts the second camera after seven images, verifies that the first stream remains unchanged, and compares the resumed sample IDs against a clean render. Use new paths for both outputs.
