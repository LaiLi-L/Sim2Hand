"""Installable starter scripts. Creating a project needs neither simulator."""

from importlib.resources import files
import json
from pathlib import Path


def create(folder):
    from ..adapters.isaac import pinhole

    cameras = [
        pinhole("overview", [0.20, -0.56, 0.45], [0, 0, 0.03], fx_px=275),
        pinhole(
            "tool",
            [-0.035, -0.19, 0.14],
            [0.07, -0.04, 0],
            parent="pusher",
            fx_px=175,
        ),
    ]
    contents = {
        name: files(__package__).joinpath(name).read_text(encoding="utf-8")
        for name in ("isaac.py", "mujoco.py")
    }
    contents["cameras.json"] = json.dumps(cameras, indent=2) + "\n"
    contents["README.md"] = README
    folder = Path(folder).expanduser()
    try:
        folder.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise FileExistsError(
            f"Choose a new directory. Nothing overwritten at {folder}"
        ) from None
    for name, text in contents.items():
        with (folder / name).open("x", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return folder


README = """# Sim2Hand

Run commands inside this folder with Sim2Hand installed. Choose either simulator.
Use a fresh output directory for each recording.

在已安装 Sim2Hand 的环境中进入本目录，任选一个仿真器。每次录制请使用新目录。

## Isaac Sim · Push a block / 推块

Check both training cameras on CPU. This reads the same file as `isaac.py`.
It checks declarations only. The scene probe below checks the actual mounts.

先在 CPU 检查两路训练相机的配置。宿主读取同一个文件，实际挂点由后面的场景探测验证。

```sh
s2h preflight cameras.json --mount pusher
```

Use Python 3.11, Pillow and Isaac Sim 5.1 standalone. Set `S2H_ISAAC_PYTHON`
to the Isaac launcher (python.bat or python.sh). For the browser editor run
`s2h ui --host isaac.py`. For the terminal run the commands below.

使用 Python 3.11、Pillow 和 Isaac Sim 5.1 独立版。把环境变量 `S2H_ISAAC_PYTHON`
设为启动脚本路径。可用 `s2h ui --host isaac.py` 打开图形界面，也可在终端运行以下命令。

```sh
s2h doctor --probe-scene --host isaac.py --out runs/probe
s2h capture isaac.py --out runs/cell
s2h render runs/cell --out runs/cell-rgb
s2h validate runs/cell-rgb --html runs/report.html
```

Expect 96 commands, 32 states and 64 offline RGB frames. Edit `cameras.json`
before recording. `offset` and `look_at` are points in metres in the parent
frame (world or the moving pusher). `fx_px` is focal length in pixels.
Use deferred views only for training. Keep policy and operator inputs online.

预期得到 96 条指令、32 个采样状态和 64 张离线图像。录制前可编辑 `cameras.json`。
`offset` 和 `look_at` 是父坐标系（世界或移动推杆）下的点，单位米。`fx_px` 是像素焦距。
只有训练视图可延后渲染，策略和操作员依赖的视图要保持在线。

## MuJoCo · Reach with two links / 双关节平面臂

Install MuJoCo in the same Python environment. This path needs no GPU.
在同一个 Python 环境中安装 MuJoCo，无需 GPU。

```sh
python -m pip install mujoco
python mujoco.py --out runs/arm
s2h inspect runs/arm --html runs/arm/report.html
```

Expect 60 controls and states, with joint angles in radians. This adapter
records state and commands only. Replace the model and targets in `mujoco.py`.

预期得到 60 条指令和 60 个状态，关节角以弧度表示。该适配器仅录制状态与指令。
可在 `mujoco.py` 替换模型和目标。

## Integrate / 接入自己的控制循环

Copy the adapter and recording hooks from `record()`. Keep your own simulator
setup and step calls. Match `control_hz` to one complete control interval.
Call `rec.new_segment()` after a reset.

从 `record()` 复制适配器和录制钩子，保留原有初始化与仿真步进。
`control_hz` 应匹配完整控制周期的频率。重置后调用 `rec.new_segment()`。
"""
