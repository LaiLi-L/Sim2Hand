# Sim2Hand 1.2.0 · Dual Panda camera study

Verify the [compact study download](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0-study.zip) on a CPU. Use Python 3.10 or later in a fresh environment. From the extracted directory containing `wheels/`, run

```bash
python -m pip install wheels/sim2hand-1.2.0-py3-none-any.whl
python tools/verify_portable.py --results docs/results/reuse --check-source
```

The wheel uses NumPy and h5py. If you already have both dependencies, add `--no-index` to the install command for an offline run. Isaac Sim and a GPU are only needed to generate new recordings.

`--check-source` verifies 37 source files against the hashes recorded before timing. Of these, 36 are unchanged apart from line endings. The released `render.py` adds support for older online recordings. The verifier checks the released file, removes the exact insertion listed in `acceptance.json` in memory and checks the original hash. No files are modified. The portable trials never enter this legacy branch.

## What to inspect

Start in `docs/results/reuse/`.

- `comparison.svg` shows every run alongside the medians for capture memory, workflow memory and time to 300 images.
- `timeline.svg` marks when the host exits and processing continues. Device peaks include background GPU use.
- `timing.svg` separates capture, offline passes and other work. It shows control intervals from an unpaced script. A late interval exceeds 1/60 s plus 1 ms.
- `summary.json` contains individual runs, paired changes and ranges. Each block rotates the order of three modes. `deferred` starts three separate workers in sequence. `reuse` renders the same views in one worker.
- `measurements.zip` holds device samples, full-rate command and contact traces, camera comparisons and worker records. The verifier checks file digests, handovers, trace equality, sampling, timing, camera IDs and render configuration. It recomputes the statistics and figures.
- `acceptance.json` records separate checks for calibration, recovery and dataset export. These checks are outside the timed trials.

The compact download includes numerical image differences. Recomputing the differences from pixels requires new renders. See the [experiment protocol](https://github.com/LaiLi-L/Sim2Hand/blob/v1.2.0/docs/portable.md#portable-capture-benchmarks) for hardware, versions, limitations and commands.

## 中文复核说明

解压后，在含 `wheels/` 的目录执行上方两条命令。已有 NumPy 和 h5py 的环境可在安装命令末尾添加 `--no-index`，全程离线复核。

`--check-source` 按计时前保存的摘要核对 37 个文件。统一换行符后，36 个文件原样保留。发布版 `render.py` 增加了对早期在线录制的兼容读取。工具先校验发布版摘要，再仅在内存中移除 `acceptance.json` 列出的新增代码，核对实验时的完整文件摘要。三种工作流都不进入这条旧格式分支。

核验脚本会读取 `docs/results/reuse/measurements.zip`，检查每组的控制指令、接触与交接、相机帧号、运行顺序、时间和整卡采样记录，再复算统计量与图表。优先查看 `comparison.zh-CN.svg` 和 `timing.zh-CN.svg`。单次数据与组内配对变化见 `summary.json`。

压缩包保留逐帧像素差统计。若要从原图重新计算差异，请按[实验说明](https://github.com/LaiLi-L/Sim2Hand/blob/v1.2.0/docs/research.md#自有宿主对照)在 Isaac Sim 上重新生成图像。标定、故障恢复和导出验收另列于 `acceptance.json`。
