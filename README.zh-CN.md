<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/logo-dark.svg">
    <img alt="Sim2Hand" src="docs/media/logo.svg" width="248">
  </picture>
</h1>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#isaac-sim">Isaac Sim</a> ·
  <a href="examples/isaac/attach.diff">最小改动</a> ·
  <a href="#python">Python</a> ·
  <a href="examples/README.md">示例</a> ·
  <a href="#性能">性能</a> ·
  <a href="LICENSE">MIT</a>
</p>

**场景能开，三路相机一起开就超显存？** 在[创建相机前](examples/isaac/attach.diff)保留视口和策略必需的实时输入。用 Sim2Hand 在原控制步前后记录动作和状态，结束后逐路生成训练图像。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/preview.png">
  <img src="docs/media/preview.gif" width="100%" alt="Isaac Sim 双臂交接与腕部视角，MuJoCo 积木堆叠、双臂搬运和易拉罐分拣">
</picture>

![双 Panda 三路在线与逐路补图的整卡峰值显存和 900 张图像总耗时](docs/media/performance.zh-CN.svg)

[下载四任务演示](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0-demo.html) · [源码与实测数据](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0.zip) · [版本说明](https://github.com/LaiLi-L/Sim2Hand/releases/tag/v1.2.0)

## 快速开始

下载并解压[源码包](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0.zip)，或克隆仓库。进入含 `pyproject.toml` 的目录，使用 Python 3.11。

<details>
<summary>创建独立环境</summary>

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
python -m pip install ".[images,monitor]"
s2h ui
```

选择 **CPU 入门**，点击「开始采集」，在合成示例中逐帧检查时序。可在工作台退出，或在终端按 Ctrl+C。

<details>
<summary>工作台 · 分配相机、复制命令、导出配置</summary>

![Sim2Hand 工作台保留俯视相机实时输入，双腕相机稍后补图](docs/media/studio.zh-CN.png)

</details>

也可以直接运行命令。核心包只依赖 NumPy 和 h5py。

```bash
s2h demo --backend cpu --out runs/check
s2h inspect runs/check --html runs/check/report.html
```

**没有仿真器也能检查真实图像。** 下载并打开 [HTML 回放](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0-demo.html)，点击「双臂同步回放」，切换橙色和青色工件，点击「交接」查看两侧夹持。解压[完整发行包](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0.zip)后，在包内根目录可检查全部 300 张 JPEG。

```bash
python -m zipfile -e docs/results/panda/panda-sample.zip runs/sample
s2h export runs/sample/rgb --check-only --html runs/sample/report.html
```

报告会核验 300 张图像。最后一个观测没有后续命令，最终有 **99 组训练配对、297 张图像**。点击画面可在当前采样点单独查看任一视角。预检无需安装 LeRobot。

## Isaac Sim

将 `S2H_ISAAC_PYTHON` 设为 Isaac Sim 5.1 standalone 的安装目录或启动脚本。先运行 `s2h doctor` 检查环境。

```powershell
# Windows PowerShell
$env:S2H_ISAAC_PYTHON = 'D:\isaacsim\python.bat'
```

```bash
# Linux
export S2H_ISAAC_PYTHON="$HOME/isaacsim/python.sh"
```

```bash
s2h doctor --backend isaac --probe-scene --variant panda --width 640 --out runs/probe
s2h demo --backend isaac --variant panda --width 640 --preset low-vram --out runs/handover
s2h render runs/handover --preset serial --out runs/rgb
s2h validate runs/rgb --html runs/report.html
```

打开 `runs/probe/diagnosis.html`，查看视口和逐路加相机的显存变化。双 Panda 在 20 仿真秒内交接两个自由工件，得到 **100 个采样点 × 3 个视角**。重复执行相同的补图命令即可续跑。

- **需要在线图像**时，在探针和采集命令中都加 `--live high`。补图前打开录制报告，就能查看俯视图。
- **重复启动 Kit 太慢**时，将补图命令改为 `--preset reuse`。相同分辨率的视角在一个进程里依次渲染，共用一个训练渲染产品。`serial` 则逐路启动独立进程。
- **要生成同步回放**，在采集时加 `--save-preview`，补图后运行 `s2h showcase runs/handover runs/rgb --out runs/play.html`。工作台也可在「高级设置」勾选「录制视口用于回放」。
- **找不到模型**，将 `S2H_FRANKA_DESCRIPTION` 指向 URDF 导入器附带的 [Franka 模型目录](docs/handover.md#model)。`--variant desk` 可运行无需模型的桌面示例，支持键盘控制。

### 从自己的场景开始

先生成可编辑的脚本。新目录包含一个无需下载机器人模型的 Isaac Sim 推块任务和一个独立的 MuJoCo 双关节臂任务。以下命令都在当前目录运行。

```bash
s2h init --out quickstart
s2h preflight quickstart/cameras.json --mount pusher
```

[预检](docs/preflight.md#在启动前检查相机)只读取声明，不启动仿真器。加上 `--input tool` 可查看工具相机被控制器占用时的方案。请在宿主中保留实际控制输入。用 `s2h ui --host quickstart/isaac.py` 打开工作台，或执行以下命令。场景探测会运行脚本至首次 `attach`，只使用可信代码。

```bash
s2h doctor --probe-scene --host quickstart/isaac.py --out runs/setup
s2h capture quickstart/isaac.py --out runs/session
s2h render runs/session --preset reuse --out runs/views
s2h validate runs/views --html runs/views.html
```

预期得到 32 个状态和 64 张图像。要接入自己的任务，可从生成脚本的 `record()` 开始，或参考[双 Panda 实现](examples/isaac/portable.py)。`s2h pack runs/session --out runs/session.zip` 可打包场景和状态。

**只用 MuJoCo** 时，在安装了 `mujoco` 的环境运行 `python quickstart/mujoco.py --out runs/arm`，再用 `s2h inspect runs/arm --html runs/arm.html` 查看 60 组状态与指令。

[相机与场景要求](docs/integration.md#随录制保存场景) · [在线录一路](examples/isaac/mixed.py) · [从 USD 读取镜头](examples/isaac/usd_cameras.py) · [MuJoCo](examples/README.md#run-the-mujoco-check) · [排错](examples/README.md#troubleshooting)

## Python

在已有的 60 Hz 控制循环中，为策略输入声明 `"consumers": ["policy"]`，为只用于训练的视角声明 `"consumers": ["training"]`。示例由 `s2h capture` 启动，控制器输出关节位置。直接运行时，给 `attach` 加上 `output="runs/session"`。

```python
import sim2hand as s2h
from sim2hand.adapters.isaac import IsaacAdapter

cfg = s2h.Config(record_hz=5)
plan = cfg.resolve(camera_specs)
for spec in camera_specs:
    if plan["cameras"][spec["id"]]["effective"] == "live":
        create_camera(spec)

host = IsaacAdapter.from_scene(
    world, robot, None, camera_specs, portable=True, control_hz=60,
    task="Pick up the block",
)
with s2h.attach(host, config=cfg) as rec:
    for k in range(num_controls):
        q = host.q()
        u = policy(q)
        rec.before_step(q, u, control_id=k)
        apply_action(u)
        step_host()
        rec.after_step(control_id=k)
```

[可移植录制](docs/integration.md#随录制保存场景)适用于米制、Z 轴向上的刚体场景，可自动发现活动刚体并记录每个机械臂的根与连杆。需要自定义场景构建时，参见[恢复器示例](examples/isaac/my_cell.py)。

## 性能

交互预览实验比较三路在线与 `low-vram` 采集后用 `serial` 逐路补图的开销。下方的[无窗口实验](#无窗口采集)还测了 `reuse`。

**RTX 4060 Laptop 8 GB · Windows 11 · Isaac Sim 5.1 · D3D12**

双 Panda 在 60 仿真秒内完成 6 次交接。每条轨迹 3 路共 900 张图，每像素采样 8 次，JPEG 质量 90。表中为三次配对实验的整卡峰值和总耗时中位数，计时包含启动、采集、渲染、检查和退出。

|分辨率|预览请求|训练图像|峰值 MiB|总耗时|
|---|---:|---|---:|---:|
|1280×960|60 Hz|在线同步|3877|3007.0 s|
|1280×960|15 Hz|在线同步|3854|1073.2 s|
|1280×960|15 Hz|先采状态，再逐路补图|**2700**|**771.1 s**|
|320×240|60 Hz|在线同步|2871|541.9 s|
|320×240|15 Hz|在线同步|2869|**226.0 s**|
|320×240|15 Hz|先采状态，再逐路补图|**2639**|242.8 s|

同为 15 Hz 预览请求，比较在线同步和先采状态再逐路补图。1280×960 下，整卡峰值降低 **29.55%**，总耗时缩短 **39.45%**。320×240 下，整卡峰值降低 **6.94%**，总耗时增加 **7.43%**。百分比按每对实验计算后取中位数。

[复现实验](docs/research.md) · [1280×960 逐次结果](docs/results/panda/hires/attempts.csv) · [320×240 逐次结果](docs/results/panda/attempts.csv) · [平台与验证记录](PROJECT_STATUS.md)

### 无窗口采集

在同一段 20 仿真秒的双臂交接任务中[比较三种工作流](docs/research.md#自有宿主对照)。每次生成 300 张图像。采集峰值对应宿主运行期间的显存需求，全流程峰值还包括在同一台机器上补图的开销。

![三种无窗口工作流的采集显存、全流程峰值与总时间](docs/results/reuse/comparison.zh-CN.svg)

1280×960 下，`reuse` 相对三路在线的采集峰值降低 **77.13%**，全程峰值降低 **25.55%**。总用时比在线缩短 7.17%，比逐路独立启动缩短 20.41%。三组中有一组在线更快。320×240 下，复用进程的总用时比在线增加 50.72%。以上均为组内变化的中位数。[查看逐次结果与范围](docs/research.md#自有宿主对照)。

[下载轻量复核包](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.2.0/Sim2Hand-1.2.0-study.zip) · [用 CPU 复算图表](docs/study.md#中文复核说明)

**第三路相机超出预算时怎么办？** 设定预留 4,608 MiB 显存后，探针在创建第三路 1280×960 训练相机前停止。沿用相同预留值，先采状态再逐路补图，20 秒双臂交接的 300 张图全部生成并通过检查。[查看显存记录和操作步骤](docs/research.md#预留显存不足时如何继续)

## 开发

[参与开发](CONTRIBUTING.md) · [引用](CITATION.cff) · [MIT 许可](LICENSE)
