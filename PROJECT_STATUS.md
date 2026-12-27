# Sim2Hand 1.2.0 · Tested configurations

[Quick start](README.md#quick-start) · [中文快速上手](README.zh-CN.md) · [Preflight](docs/preflight.md) · [Data and assets](docs/reuse.md)

## What has been tested

| Path | Environment | Check |
| --- | --- | --- |
| Core | Python 3.11 on Windows | A clean wheel installation can generate scripts, check camera declarations and inspect a CPU recording with only NumPy and h5py. |
| Isaac Sim pusher | Standalone 5.1 on Windows 11, RTX 4060 Laptop 8 GB | 96 commands, 32 recorded states, 64 decoded 320×240 images from a fixed camera and a moving camera. 31 next-command pairs, with the terminal sample excluded. |
| Dual Panda | Same GPU and simulator | Studio probe, capture and offline rendering. 1,200 controls yield 100 samples and 300 decoded images. |
| MuJoCo | Windows and Ubuntu 24.04 under WSL | The generated two-joint arm reaches its target. The recorded positions match all 60 steps of a reference simulation driven by the same commands. |
| Studio | Edge, local server | Chinese and English controls, copyable scripts, host selection, camera planning, report navigation and failure messages. |

Run `python -m pytest -q` with the [test dependencies](CONTRIBUTING.md). Some tests require optional packages. The simulator checks above require separate runs. The [installation check](tools/check_distribution.py) uses an isolated environment and verifies bundled results on CPU.

## Choosing a workflow

- **Control needs every frame.** Keep required sensors in the host. Deferring a view that feeds the controller would change the task.
- **Training needs extra views.** Run the [declaration check](docs/preflight.md) before creating cameras, then probe the actual host. Record state first. Try `--preset reuse` when views share a resolution.
- **The scene changes during replay.** Verify camera extrinsics, task objects and control timing on a short episode. Rigid scene restoration does not reproduce cloth, fluids, animated material state or hidden solver state. Native MuJoCo capture records state and commands. Its host owns rendering.
- **GPU limits.** The measurements below describe one laptop. A second GPU, native Linux Isaac GPU runs, cross-machine pixel equivalence, physical teleoperation and recovery after a real GPU out-of-memory event remain unverified.

## 1.2.0 验收范围

在 Windows 的 8 GB 显卡上，使用 Isaac Sim 5.1 运行推块和双 Panda 交接。推块任务不依赖机械臂模型，96 条指令生成 32 个状态、64 张图和 31 组可配对的下一步命令。MuJoCo 双关节臂在 Windows 和 WSL 中逐点对照了 60 个状态。Studio 使用 Edge 验证了中英文操作。

如任务依赖实时图像，请在宿主中保持相机在线。预检只分析已声明的用途、机位和时钟。实际场景是否完整、显存是否足够，仍需探测和短录制。第二块显卡、原生 Linux 下的 Isaac GPU、跨主机渲染、实体遥操作和真实显存耗尽后的恢复仍待验证。

## Measured camera study · 1.1.0

The published timings come from the 1.1.0 study. Use the [protocol](docs/portable.md#portable-capture-benchmarks) and [CPU reproduction instructions](docs/study.md) to inspect trial-level results. The 1.2.0 package retains the measured data and checks the workload source hashes.

[三种工作流对照](docs/research.md#自有宿主对照) · [逐次数据](docs/results/reuse/summary.json) · [补图、标定与导出记录](docs/results/reuse/acceptance.json) · [CPU 复核包](docs/study.md#中文复核说明)

本次主实验在 Windows 11、RTX 4060 Laptop 8 GB、Isaac Sim 5.1、D3D12 上运行。两档分辨率各 3 组，每组按轮换顺序执行三路在线、逐路独立启动、复用进程。18 次均完成两次交接，各产出 300 张图像。百分比取同组相对变化的中位数。

计时后新增的旧版 Panda 标定包读取逻辑位于三种计时路径之外。[源码复核](docs/study.md#中文复核说明)可对照实验源码与发布版本的差异。

* 1280×960 下，复用相对在线的采集峰值降低 77.13%，全程峰值降低 25.55%，总用时缩短 7.17%。其中有一组在线更快。相对逐路独立启动，复用的总用时缩短 20.41%，最终保留文件的总大小减少 39.44%。
* 320×240 下，复用相对在线的采集峰值降低 64.45%，全程峰值降低 3.64%，总用时增加 50.72%。显存足够时，三路小图在线采集更快。带预览的 60 秒 A–F 对照沿用已有实验，单独报告。
