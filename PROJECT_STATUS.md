# Choose a workflow

[Quick start](README.md#quick-start) · [中文](#选择工作流) · [Examples](examples/README.md) · [Troubleshooting](examples/README.md#troubleshooting)

| Goal | Start here | Expected output |
| --- | --- | --- |
| Try a task in Studio | Run `s2h ui` and choose MuJoCo or Isaac Sim | A task preview, editable settings and a matching command |
| Start from a preset | [Choose a task](docs/presets.md) or run `s2h launch --list` | Eight configurations shared with Studio |
| Watch CPU and GPU use | [Run Micrave](docs/micrave.md) | A floating one-minute history or a JSON snapshot |
| Inspect a robot model | [Open an MJCF](docs/toolkit.md#your-own-mjcf) · [Read a USD stage](docs/toolkit.md#local-usd-and-python-hosts) | Units, joints, cameras and a scene inventory |
| Record and replay MuJoCo | [Run an insertion](docs/toolkit.md#tasks) | 80 samples, an action replay and two views of the grasp |
| Capture goals and rewards | [Fetch or Shadow Hand](docs/toolkit.md#gymnasium-robotics) | Two episodes, 100 control transitions and 200 camera frames |
| Replay a Control Suite policy | [Ball in cup](docs/toolkit.md#deepmind-control-suite) | 100 commands, 101 observations, two views and the path of the ball |
| Find when a gripper releases | [Contact timeline](docs/toolkit.md#contact-timeline) | Contact windows by pair, linked to command rows |
| Extract data | [Save arrays, tables or video](docs/toolkit.md#data) | NPZ, CSV, JPEG or MP4 files |
| Explore Studio on CPU | Run `s2h ui` and choose **CPU quickstart** | A synthetic recording with a timeline and state plots |
| Plan cameras before running a simulator | Run `s2h init --out quickstart` and [check the camera file](docs/preflight.md) | A list of live and deferred views |
| Record your first Isaac Sim task | [Two-camera pusher](docs/portable.md#try-the-full-path) | 32 sampled states and 64 images |
| Work within a GPU budget | [Probe a dual Panda scene](docs/handover.md#a-camera-exceeds-the-memory-budget) | Per-camera memory use and a capture plan |
| Add Sim2Hand to an existing loop | [Python example](README.md#python) · [Minimal diff](examples/isaac/attach.diff) | State and command traces with control IDs |
| Check a dual-arm grasp | [Run the Isaac Sim stacking example](docs/toolkit.md#dual-arm-tasks) | Grasp contacts, placement error and a release check |
| Prepare a training dataset | [Check pairs and export to LeRobot](docs/handover.md#export-to-lerobot) | 99 pairs and 297 images from the handover sample |
| Train with multiple cameras | [Build a window of past frames](docs/windows.md) | Three aligned views of the handover or a Reacher split with 120 training and 40 evaluation windows |

## Environment

Use Python 3.11 for the examples. The core depends on NumPy and h5py. From the source folder, install `".[mujoco]"` for MuJoCo or `".[isaac]"` to connect to an existing Isaac Sim installation.

See [simulator versions](docs/compatibility.md) to pick an environment. The [camera benchmarks](docs/portable.md#portable-capture-benchmarks) use Isaac Sim 5.1, Windows 11, D3D12 and an RTX 4060 Laptop GPU with 8 GB.

## 选择工作流

| 目标 | 操作 | 输出 |
| --- | --- | --- |
| 熟悉工作台 | 启动 `s2h ui`，选择仿真器或 CPU 快速体验 | 任务预览、可编辑设置和对应命令 |
| 直接套用方案 | [选择任务](docs/presets.md#预设方案) 或运行 `s2h launch --list` | 与 Studio 共用的八套配置 |
| 观察资源占用 | [启动 Micrave](docs/micrave.md) | 显示最近一分钟曲线的悬浮窗或 JSON 快照 |
| 检查模型 | [打开 MJCF](docs/toolkit.zh-CN.md#自己的-mjcf) · [读取 USD 场景](docs/toolkit.zh-CN.md#本地-usd-和-python-宿主) | 单位、关节、相机与场景清单 |
| 在 MuJoCo 中录制和回放 | [运行插装](docs/toolkit.zh-CN.md#内置任务) | 80 个采样点、动作回放和两个抓取视角 |
| 记录目标和奖励 | [Fetch 或 Shadow Hand](docs/toolkit.zh-CN.md#gymnasium-robotics) | 两个回合、100 步交互数据和 200 帧图像 |
| 定位夹爪松开时刻 | [接触时间线](docs/toolkit.zh-CN.md#接触时间线) | 每对物体的接触区间和对应指令行 |
| 提取数据 | [导出数组、表格和视频](docs/toolkit.zh-CN.md#数据) | NPZ、CSV、JPEG 或 MP4 文件 |
| 规划相机 | 运行 `s2h init --out quickstart`，再做[相机预检](docs/preflight.md#在启动前检查相机) | 实时视角与可延后视角清单 |
| 在 Isaac Sim 中录制 | 运行[双视角推块示例](docs/toolkit.zh-CN.md#本地-usd-和-python-宿主) | 32 个采样状态和 64 张图像 |
| 控制显存占用 | [逐路探测相机](docs/research.md#预留显存不足时如何继续) | 各路相机的显存开销与采集方案 |
| 接入现有控制循环 | [Python 示例](README.zh-CN.md#python) · [最小改动](examples/isaac/attach.diff) | 带控制编号的状态和命令 |
| 检查双臂抓取 | [运行交接与叠放](docs/toolkit.zh-CN.md#双臂任务) | 抓取接触、放置误差与松爪检查 |
| 准备训练数据 | [检查配对并导出](docs/integration.md) | 双臂交接示例可导出 99 组样本、297 张图像 |
| 用多路图像训练 | [按相机帧切分窗口](docs/windows.md) | 双臂交接的三路同步画面，或 Reacher 的 120 个训练窗口和 40 个验证窗口 |

示例使用 Python 3.11。核心依赖为 NumPy 和 h5py。在源码根目录按需安装 `".[mujoco]"` 或 `".[isaac]"`，后者连接已有的 Isaac Sim。选择环境时可查阅[仿真器版本](docs/compatibility.md)。
