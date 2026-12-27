# Isaac Sim benchmark protocol

This page covers the interactive and offline A–F experiments. For a headless host, see the [three-mode comparison](portable.md#portable-capture-benchmarks) with live cameras, isolated workers and a reused worker. The two protocols have different recording lengths and preview settings.

For the dual Franka Panda experiment, see [Handover and sorting](handover.md). This page documents the earlier Cartesian desk control. Its timings and task scores stay separate.

[中文实验记录](research.md) · [Per-run CSV](results/attempts.csv) · [Build the desk replay](#cpu-verification) · [Full report](results/report.html)

## CPU verification

Use the extracted [release bundle](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0.zip) with Sim2Hand installed. A Git checkout keeps only the smaller reports. To restore the raw files there, run `python tools/restore_results.py Sim2Hand-1.2.0.zip` first.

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

A, B and C→E each produced 900 valid images. Compute `100 × (1 − candidate / baseline)` per pair, then take the median. At the same 15 Hz preview schedule (B vs C→E), peak memory fell **11.22%** (11.17–11.54%) and wall time increased **8.58%** (7.34–15.35%). Relative to the 60 Hz baseline (A vs C→E), peak memory fell 11.04% (10.32–12.34%) and wall time fell 38.08% (34.05–41.33%). A completed on this device, so an out-of-memory recovery remains untested.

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

[Interactive report](results/hires/report.html) · [Attempts](results/hires/attempts.csv) · [Measurements](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0.zip) · [Calibration](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0.zip)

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

The [calibration archive](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0.zip) includes the exact same trajectory rendered live and independently reconstructed from state. Each contains 57 samples from each of three cameras. The checker decodes the JPEGs, finds the coloured marker and projects its position from the recorded camera mounts. It requires ten or more visible motion samples per camera, over six pixels of neighbour displacement, zero best time shift, and a 95th percentile reprojection error of at most two pixels at 320×240. It checks both one-frame shifts and exchanges the wrist views. All 16 negative controls were rejected. [Per-camera results](results/calibration.json).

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
