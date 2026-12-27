# Choose a workflow

[Quick start](README.md#quick-start) · [中文](#选择工作流) · [Examples](examples/README.md) · [Troubleshooting](examples/README.md#troubleshooting)

| Goal | Start here | Expected output |
| --- | --- | --- |
| Explore Studio on CPU | Run `s2h ui` and choose **CPU** | A synthetic recording with a timeline and state plots |
| Plan cameras before running a simulator | Run `s2h init --out quickstart` and [check the camera file](docs/preflight.md) | A list of live and deferred views |
| Record your first Isaac Sim task | [Two-camera pusher](docs/portable.md#try-the-full-path) | 32 sampled states and 64 images |
| Work within a GPU budget | [Probe a dual Panda scene](docs/handover.md#a-camera-exceeds-the-memory-budget) | Per-camera memory use and a capture plan |
| Add Sim2Hand to an existing loop | [Python example](README.md#python) · [Minimal diff](examples/isaac/attach.diff) | State and command traces with control IDs |
| Record a MuJoCo arm | [Run the arm example](examples/README.md#run-the-mujoco-check) | 60 states and commands, with an HTML report |
| Prepare a training dataset | [Check pairs and export to LeRobot](docs/handover.md#export-to-lerobot) | 99 pairs and 297 images from the handover sample |

## Environment

Use Python 3.11 for the examples. The core package depends on NumPy and h5py. Install `.[images,monitor]` for image processing and resource monitoring. Install your simulator separately.

The Isaac Sim examples use standalone 5.1 on Windows 11 with D3D12. The [camera benchmarks](docs/portable.md#portable-capture-benchmarks) use an RTX 4060 Laptop GPU with 8 GB. The MuJoCo example runs on Windows and Ubuntu 24.04 under WSL.

## 选择工作流

| 目标 | 操作 | 输出 |
| --- | --- | --- |
| 熟悉工作台 | 启动 `s2h ui`，选择 CPU | 合成轨迹、时间轴和状态曲线 |
| 规划相机 | 运行 `s2h init --out quickstart`，再做[相机预检](docs/preflight.md#在启动前检查相机) | 实时视角与可延后视角清单 |
| 在 Isaac Sim 中录制 | 运行[双视角推块示例](README.zh-CN.md#从自己的场景开始) | 32 个采样状态和 64 张图像 |
| 控制显存占用 | [逐路探测相机](docs/research.md#预留显存不足时如何继续) | 各路相机的显存开销与采集方案 |
| 接入现有控制循环 | [Python 示例](README.zh-CN.md#python) · [最小改动](examples/isaac/attach.diff) | 带控制编号的状态和命令 |
| 录制 MuJoCo 机械臂 | [运行双关节臂示例](examples/README.md#run-the-mujoco-check) | 60 组状态与命令以及 HTML 报告 |
| 准备训练数据 | [检查配对并导出](docs/integration.md) | 双臂交接示例可导出 99 组样本、297 张图像 |

示例使用 Python 3.11。核心包依赖 NumPy 和 h5py，安装 `.[images,monitor]` 可增加图像处理与资源监测功能。仿真器需单独安装。
