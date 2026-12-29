<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/logo-dark.svg">
    <img alt="Sim2Hand" src="docs/media/logo.svg" width="248">
  </picture>
</h1>

<p align="center">
  <a href="https://laili-l.github.io/Sim2Hand/">项目主页</a> ·
  <a href="README.md">English</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#mujoco">MuJoCo</a> ·
  <a href="#isaac-sim">Isaac Sim</a> ·
  <a href="#python">Python</a> ·
  <a href="examples/isaac/attach.diff">接入示例</a> ·
  <a href="#性能">性能</a>
</p>

**Sim2Hand 是面向 MuJoCo 和 Isaac Sim 的轻量机器人仿真工具箱。** 检查模型、试跑轨迹、录制动作，再生成相机画面或训练数据。可以用本地 Studio 操作，也可以在终端或自己的仿真循环中调用。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/preview.png">
  <img src="docs/media/preview.gif" width="100%" alt="Isaac Sim 双臂交接叠放，以及 MuJoCo 穿环飞行、小车绕桩、Gymnasium 三节游泳器和 robosuite 协同抬升">
</picture>

[工具手册](docs/toolkit.zh-CN.md) · [示例代码](examples/README.md) · [离线演示和下载](https://github.com/LaiLi-L/Sim2Hand/releases) · [显存优化](#显存优化) · [MIT 许可](LICENSE)

## 快速开始

**在浏览器里试试[30 个交互演示](https://laili-l.github.io/Sim2Hand/#demos)。** 逐帧检查夹取动作、在三维空间测距，或者切到驾驶舱看无人机穿环。下载源码后可双击 [docs/index.html](docs/index.html) 离线浏览。[示例数据包](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.3.1/Sim2Hand-1.3.1-samples.zip)附带训练样本浏览器。

**运行自己的任务。** 在包含 `pyproject.toml` 的目录打开终端，推荐使用 Python 3.11。使用 Isaac Sim 可[直接从这里开始](#isaac-sim)。

已安装 [uv](https://docs.astral.sh/uv/) 时，可以直接运行 `uv run --isolated --no-project --python 3.11 --with-editable ".[mujoco]" s2h example slalom`，打开 `runs/slalom/report.html` 查看小车绕桩。

<details>
<summary>为 Studio 创建 Python 虚拟环境</summary>

```powershell
# Windows PowerShell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
python3.11 -m venv .venv
source .venv/bin/activate
```

</details>

```bash
python -m pip install ".[mujoco]"
s2h ui
```

1. 在 **Studio** 里选择 **MuJoCo**，打开「推物入圈」示例。
2. 点击「开始采集」，让机械臂把圆块推向绿色目标圈。
3. 在结果页选择「相机渲染」，完成后打开「检查数据」，逐帧对照各个视角、关节状态和控制指令。

![Sim2Hand 工作台中的 MuJoCo 任务与仿真工具](docs/media/studio.zh-CN.png)

**CPU 快速体验** 只依赖 NumPy 和 h5py。运行 `python -m pip install .` 和 `s2h ui` 即可打开合成示例。也可以直接执行 `s2h demo --backend cpu --out runs/cpu`。

### 预设方案

在 Studio 首页打开「预设方案」，或在终端运行 `s2h launch --list`。可以先检查参数，再开始录制。结果默认保存在 `runs/方案名`。

```bash
s2h launch --preset wrist --plan-only
s2h launch --preset wrist
s2h render runs/wrist --preset auto --width 160 --out runs/wrist-rgb
```

[全部 8 套方案](docs/presets.md#预设方案) · [仿真器版本](docs/compatibility.md#仿真器版本) · [CPU、GPU 和显存监控](docs/micrave.md#桌面监控)

## MuJoCo

**第一次运行。** 输入 `s2h example flight`，打开 `runs/flight/report.html` 查看跟拍和机载相机记录的穿环过程。打开 `runs/flight/path/index.html` 可以旋转三维轨迹、查看速度曲线。没有 OpenGL 时加 `--no-images` 也能得到状态报告和轨迹图。用 `s2h example` 浏览任务，重复运行时用 `--out` 指定新目录。

试试双轴迷宫。调整面板的横滚和俯仰，让小球绕过隔板。全景相机固定在场景中，第二个机位跟着面板倾斜。

```bash
s2h demo --backend mujoco --task tilt --out runs/maze
s2h replay runs/maze --mode action --out runs/check
s2h render runs/maze --camera overview --camera board --preset reuse --out runs/views
s2h inspect runs/views --html runs/maze.html
```

打开 `runs/maze.html` 查看结果。4 秒轨迹包含 80 个采样点和 160 张图。Studio 和命令行都可以运行 [12 个内置任务](docs/toolkit.zh-CN.md#内置任务)。要换成自己的控制策略，可参考[闭环示例](examples/mujoco/feedback.py)。

**使用自己的模型。** 可以用 `s2h ui --model robot.xml` 启动工作台，也可以在终端检查可信的 MJCF，编辑生成的驱动输入表后再运行。

```bash
s2h scene --backend mujoco --model robot.xml --preview --out runs/robot
s2h run --backend mujoco --model robot.xml --controls runs/robot/controls.csv --out runs/trial
s2h replay runs/trial --model robot.xml --mode action --out runs/trial-check
```

**查看接触。** 运行 `s2h contacts runs/maze --out runs/contact`，打开 `runs/contact/index.html`。点击「下一处变化」，查看小球什么时候离开板面。[接触时间线使用方法](docs/toolkit.zh-CN.md#接触时间线)。

**取出数据。** 运行 `s2h extract runs/views --format csv --images --out runs/data` 导出全部指令、采样状态和 JPEG。只想看随迷宫倾斜的视角时，用 `s2h extract runs/maze --video --camera board --out runs/clip`。用 FFmpeg 从录制状态生成视频后，打开 `runs/clip/index.html` 可逐帧查看 `board.mp4`。执行 `s2h export runs/views --check-only` 检查用于 LeRobot 的观测和动作配对。

用[单帧测量工具](docs/toolkit.zh-CN.md#深度与三维测量)查看彩色图、深度与刚体标注，测量三维距离并导出点云。用[运动轨迹工具](docs/toolkit.zh-CN.md#运动轨迹)查看速度、路程和位移，也可把轨迹画进视频。

**录制策略**

在演示页或 Studio 工具箱按 `/`，输入「双臂」「无人机」或 `Panda wrist`。命令行用 `s2h example --find 抓取` 搜索 MuJoCo 任务，`s2h example --all` 列出 12 个内置任务和 15 个可选任务。[安装 Gymnasium](docs/toolkit.zh-CN.md#gymnasium) 后，试试 `s2h example Reacher-v5 --seed 1 --camera top`。也可以把 `--camera top` 换成 `--no-images`，[稍后再渲染或测量](docs/toolkit.zh-CN.md#mujoco)。

- [Gymnasium](docs/toolkit.zh-CN.md#gymnasium) 将每一步的观测、动作和奖励与仿真状态对齐，保留各回合的边界。
- [Fetch 与 Shadow Hand](docs/toolkit.zh-CN.md#gymnasium-robotics) 记录三维目标，在新环境中回放笛卡尔动作或归一化控制量。
- [robosuite](docs/toolkit.zh-CN.md#robosuite) 包含方块堆叠、双臂抬锅和易拉罐分拣。切换全景与腕部相机，查看接触和松爪过程。
- [DeepMind Control Suite](docs/toolkit.zh-CN.md#deepmind-control-suite) 包含绳球入杯、指尖拨轮、猎豹步态和游鱼追踪。可逐步对照动作、下一次观测、奖励和折扣。

### 从相机画面到策略输入

使用上面的双机位录制，取连续 3 帧观测和接下来的 8 步动作。相机采样慢于控制器时，`--image-history` 按实际采样帧取历史。

```bash
s2h windows runs/wrist-rgb --history 3 --horizon 8 --image-history --out runs/train
```

```python
from sim2hand import iter_rgb_windows

for batch in iter_rgb_windows("runs/train", "runs/wrist-rgb"):
    print(batch["rgb"]["wrist"].shape, batch["action"].shape)
    break
```

多回合录制可以用 `--holdout 1,3` 或 `--holdout 20%` 按完整回合划分验证集。策略观测与多机位画面的对齐方法见[训练窗口](docs/windows.md)。

## Isaac Sim

单独安装 Isaac Sim 5.1，指定它的启动脚本。先用可编辑的关节控制表，驱动由基础几何体搭建的龙门机构。

```powershell
# Windows PowerShell
$env:S2H_ISAAC_PYTHON = 'D:\isaacsim\python.bat'
```

```bash
# Linux
export S2H_ISAAC_PYTHON="$HOME/isaacsim/python.sh"
```

```bash
python -m pip install ".[isaac]"
s2h doctor --backend isaac
s2h scene --backend isaac --variant desk --out runs/plan
s2h run --backend isaac --variant desk --controls runs/plan/controls.csv --out runs/desk
s2h render runs/desk --camera high --out runs/desk-rgb
s2h validate runs/desk-rgb --html runs/desk.html
```

在只装了基础包的电脑上，运行 `s2h trace runs/desk --object Target --out runs/block`，打开 `runs/block/index.html` 即可查看方块的运动轨迹。此操作直接读取录制中的位姿，无需启动 Isaac Sim。

双 Panda 可以尝试[交接与叠放](docs/toolkit.zh-CN.md#双臂任务)。接入自己的控制器时，先执行 `s2h init --out quickstart` 生成可运行示例，再用 `s2h ui --host quickstart/isaac.py` 打开工作台。[接入自有场景](docs/integration.md#随录制保存场景) · [读取 USD 相机](examples/isaac/usd_cameras.py)

### 显存优化

用 `s2h launch --preset panda-light` 无窗口录制双臂交接，在关闭 Kit 前逐路渲染三台相机。用 Studio 打开 `runs/panda-light/rgb` 检查结果。在「显存诊断」中打开 [Micrave](docs/micrave.md#桌面监控)，可在桌面置顶 CPU、GPU 和显存曲线。也可以在终端运行 `s2h micrave`。

控制器和操作者用到的画面保持实时。其他视角可以先记录场景状态，等采集结束后逐路渲染，降低显存峰值。先用[相机预检工具](docs/preflight.md#在启动前检查相机)了解相机需求。

```bash
s2h doctor --backend isaac --probe-scene --variant panda --width 640 --out runs/probe
s2h demo --backend isaac --variant panda --width 640 --preset low-vram --out runs/pass
s2h render runs/pass --preset serial --out runs/pass-rgb
s2h validate runs/pass-rgb --html runs/pass.html
```

在 `runs/probe/diagnosis.html` 查看各机位的显存开销。双臂交接会生成 100 个状态样本和 300 张图。重复渲染命令即可续跑。相同分辨率的机位还可以用 `--preset reuse` 复用进程。[查看峰值显存和总耗时对照](#性能)

## Python

用 MuJoCo 的 Python 接口直接运行抓取、转向和插装。

```python
from sim2hand.mj import record, render, replay

result = record("runs/key", task="insert", width=640)
print(result["reached"], result["goal_distance_m"])
check = replay("runs/key", "runs/key-check", mode="action")
print(check["result"]["max_abs_qpos_error"])
render("runs/key", "runs/key-rgb", names=["overview", "wrist"], preset="reuse")
```

在已有控制循环中，可以把 `before_step` 和 `after_step` 放在物理步进前后，由原有代码继续管理仿真和控制。[MuJoCo 适配器](docs/toolkit.zh-CN.md#接入现有控制循环) · [Isaac Sim 适配器](examples/isaac/attach.diff) · [随录制保存场景](docs/integration.md#随录制保存场景)

## 性能

![双 Panda 生成 900 张图像时的显存峰值与全流程用时](docs/media/performance.zh-CN.svg)

**RTX 4060 Laptop 8 GB · Windows 11 · Isaac Sim 5.1 · D3D12**

双 Panda 在 60 仿真秒内完成 6 次交接。三路相机共输出 900 张图，每像素采样 8 次，JPEG 质量 90。表中为整卡峰值显存和端到端耗时中位数，计时包括启动、采集、渲染、检查和退出。

| 分辨率 | 预览请求 | 训练视角 | 峰值 MiB | 总耗时 |
|---|---:|---|---:|---:|
| 1280×960 | 15 Hz | 在线同步 | 3854 | 1073.2 s |
| 1280×960 | 15 Hz | 每路独立进程补图 | **2700** | **771.1 s** |
| 320×240 | 15 Hz | 在线同步 | 2708 | 257.1 s |
| 320×240 | 15 Hz | 共用一个进程补图 | **2267** | **198.8 s** |

1280×960 下，整卡峰值降低 **29.55%**，总耗时缩短 **39.45%**。320×240 下，整卡峰值降低 **16.25%**，总耗时缩短 **27.62%**。两个分辨率分别测了三组和四组，百分比取各组配对变化率的中位数。

[选择工作流](PROJECT_STATUS.md#选择工作流) · [运行基准测试](docs/benchmarks.md#交互预览) · [对比相机模式](docs/research.md#双-panda-交接)

### 无窗口采集

每次运行 20 仿真秒，三路共输出 300 张图。1280×960 采集结束后启动一个进程补齐三路视角。320×240 使用 [`panda-light`](docs/presets.md) 在仿真器关闭前完成补图。

![无窗口三路相机的整卡显存峰值和全流程耗时](docs/media/performance-headless.zh-CN.svg)

1280×960 下，`reuse` 相对三路在线的采集峰值降低 **77.13%**，全程峰值降低 **25.55%**。总用时比在线缩短 7.17%，比逐路独立启动缩短 20.41%。320×240 下，整卡峰值降低 **4.50%**，总耗时缩短 **6.01%**。

[分进程实测](docs/research.md#自有宿主对照) · [同进程实测](docs/benchmarks.md#无窗口)

[下载轻量复核包](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.3.1/Sim2Hand-1.3.1-study.zip) · [用 CPU 复算图表](docs/study.md#中文复核说明)

**第三路相机超出预算时怎么办？** 设定预留 4,608 MiB 显存后，探针在创建第三路 1280×960 训练相机前停止。沿用相同预留值，先采状态再逐路补图，20 秒双臂交接的 300 张图全部生成并通过检查。[查看显存记录和操作步骤](docs/research.md#预留显存不足时如何继续)

## 开发

[参与开发](CONTRIBUTING.md) · [引用](CITATION.cff) · [MIT 许可](LICENSE)
