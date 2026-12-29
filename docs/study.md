# Sim2Hand 1.3.1 · Dual Panda camera study

Verify the [compact study download](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.3.1/Sim2Hand-1.3.1-study.zip) on a CPU. Use Python 3.10 or later in a fresh environment. From the extracted directory containing `wheels/`, run

```bash
python -m pip install wheels/sim2hand-1.3.1-py3-none-any.whl
python tools/compact_study.py docs/results/compact --verify
python tools/compact_study.py docs/results/headless --verify
python tools/verify_portable.py --results docs/results/reuse --check-source
```

The wheel uses NumPy and h5py. If you already have both dependencies, add `--no-index` to the install command for an offline run. Isaac Sim and a GPU are only needed to generate new recordings.

`--check-source` checks each of the 37 files in `measurement-source.zip` against the hashes saved at measurement time in `acceptance.json`. The verifier reads the source as bytes. The v1.3.1 wheel runs the verification.

## What to inspect

Each `compact_study.py --verify` run prints the live and deferred medians, the median percentage change across pairs and the smallest and largest paired changes. Negative values indicate lower memory use or shorter times. The control interval is measured between consecutive loop starts.

The compact camera runs cover 320×240, with and without the viewport. Each directory holds three files.

- `trials.json` records eight runs, the medians for each workflow and the median of the four paired percentage changes. Each pair uses the same seed. The live workflow goes first in pairs 1 and 3.
- `timings.npz` contains relative control timestamps, relative device sample timestamps and device memory in MiB. Each distinct `motion_<sha256>` array stores 18 commanded values, 18 joint positions, two object poses and 20 contact flags per control. The verifier rechecks the handovers, peak memory and 95th percentile control interval for every run.
- `frames.csv` lists the view, sample, control ID and absolute RGB errors on the 0–255 scale. Inspect the mean and maximum separately. A small mean can coexist with larger errors on edges.

For the [three-workflow experiment](https://github.com/LaiLi-L/Sim2Hand/blob/v1.3.1/docs/portable.md#portable-capture-benchmarks), open `docs/results/reuse/`.

- `comparison.svg` shows every run alongside the medians for capture memory, workflow memory and time to 300 images.
- `timeline.svg` marks when the host exits and processing continues. Device peaks include background GPU use.
- `timing.svg` separates capture, offline passes and other work. It shows control intervals from an unpaced script. A late interval exceeds 1/60 s plus 1 ms.
- `summary.json` contains individual runs, paired changes and ranges. Each block rotates the order of three modes. `deferred` starts three separate workers in sequence. `reuse` renders the same views in one worker.
- `measurements.zip` holds device samples, full-rate command and contact traces, camera comparisons and worker records. The verifier checks file digests, handovers, trace equality, sampling, timing, camera IDs and render configuration. It recomputes the statistics and figures.
- `acceptance.json` records separate checks for calibration, recovery and dataset export. These checks are outside the timed trials.

The compact download includes numerical image differences. To recompute them from pixels, render a new set of images with the [320×240 preview and headless commands](https://github.com/LaiLi-L/Sim2Hand/blob/v1.3.1/docs/benchmarks.md#reproduce-both-protocols) or the [three-workflow protocol](https://github.com/LaiLi-L/Sim2Hand/blob/v1.3.1/docs/portable.md#portable-capture-benchmarks).

## 中文复核说明

`compact_study.py --verify` 会列出三路在线与补图的中位数、配对变化率中位数和各组变化范围。负值表示显存减少或用时缩短。控制周期按相邻两次循环开始的时间间隔计算。

`compact` 和 `headless` 分别是 320×240 交互预览和无窗口实验。每种模式有四组配对，相同种子下交替运行三路在线与逐路补图。`trials.json` 存放各次结果和配对变化率中位数。`timings.npz` 存放相对时间戳、整卡显存和去重后的动作、关节、物体位姿与接触记录。`frames.csv` 可按视角检查每帧平均及最大绝对像素误差。

解压后，在含 `wheels/` 的目录执行上方四条命令。已有 NumPy 和 h5py 的环境可在安装命令末尾添加 `--no-index`，全程离线复核。

`--check-source` 逐项核对 `measurement-source.zip` 中 37 个源文件与计时当时保存在 `acceptance.json` 的校验值，文件只作为数据读取。上方安装的 v1.3.1 用于运行复核工具。

核验脚本会读取 `docs/results/reuse/measurements.zip`，检查每组的控制指令、接触与交接、相机帧号、运行顺序、时间和整卡采样记录，再复算统计量与图表。优先查看 `comparison.zh-CN.svg` 和 `timing.zh-CN.svg`。单次数据与组内配对变化见 `summary.json`。

压缩包保留逐帧像素差统计。若要从原图重新计算差异，请按 [320×240 交互与无窗口实验](https://github.com/LaiLi-L/Sim2Hand/blob/v1.3.1/docs/benchmarks.md#reproduce-both-protocols)或[三种工作流对照](https://github.com/LaiLi-L/Sim2Hand/blob/v1.3.1/docs/research.md#自有宿主对照)在 Isaac Sim 上重新生成图像。标定、续跑和导出结果见 `acceptance.json`。
