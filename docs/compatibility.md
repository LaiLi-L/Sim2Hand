# Simulator versions

[简体中文](#仿真器版本) · [Installation](../README.md#quick-start) · [Starter presets](presets.md)

### Choose a Python environment

| Use | Install in the source folder | Python |
| --- | --- | --- |
| Studio, trajectory inspection, training windows, Micrave | `python -m pip install .` | 3.10+ |
| Native MuJoCo tasks | `python -m pip install ".[mujoco]"` | 3.11 recommended |
| MuJoCo Core with a renderer | `python -m pip install ".[mujoco4]"` | 3.11+ |
| Panda manipulation tasks in robosuite | `python -m pip install ".[panda]"` | 3.11 in a separate environment |
| Existing MuJoCo with a renderer | `python -m pip install ".[images]"` | Match the simulator |
| Isaac Sim | `python -m pip install ".[isaac]"` | 3.11 for Studio, Kit runs in its own Python |

Use one MuJoCo distribution per environment. Keep the version that recorded each trajectory for replay and new camera views. Use the [robosuite environment](toolkit.md#robosuite) for the Panda examples. For new captures use robosuite 1.5.2 with MuJoCo 3.3.7 and NumPy 1.26. Keep a working robosuite 1.5.1 environment with MuJoCo 3.2.3 for older Panda recordings.

### Native MuJoCo

The following versions ran all 12 native tasks on Windows. For every task, both state replay and action replay matched the recorded joint positions. A second check rendered the same 125 flight states at 160 × 120 from three cameras. The serial and shared render paths matched on camera pose, sample ID, control ID, segment and every JPEG byte.

| Distribution | Versions tested |
| --- | --- |
| `mujoco` | 3.2.3, 3.3.7, 3.5.0, 3.8.1, 3.10.0, 3.14.0, 3.17.0 |
| `mujoco-core[rendering]` | 4.0.1, 4.1.0, 4.2.0 |

Run `python tools/check_cameras.py` in the target environment. Use `--no-images` to run the physics and replay checks without a graphics context. Optional suites have their own dependencies. See the [task guide](toolkit.md).

### Isaac Sim

Install Isaac Sim separately. Point `S2H_ISAAC_PYTHON` to its `python.bat` or `python.sh`. Check the launcher with `s2h doctor --backend isaac`. Then run `s2h doctor --backend isaac --probe-scene --variant desk --width 320 --out runs/probe` for a local camera test.

| Release | Coverage | Camera interface |
| --- | --- | --- |
| 5.1.0 | Standalone simulation and RGB rendering on Windows 11, D3D12 | Classic Camera with CPU annotations |
| [4.5](https://pypi.nvidia.com/isaacsim-sensor/) | Interface checks | Automatic RGB attachment, legacy aperture and teardown |
| [5.0](https://github.com/isaac-sim/IsaacSim/blob/v5.0.0/source/extensions/isaacsim.sensors.camera/isaacsim/sensors/camera/camera.py) | Interface checks | Optional CPU and RGB arguments |
| [6.3](https://docs.isaacsim.omniverse.nvidia.com/6.3.0/py/source/deprecated/isaacsim.sensors.camera/docs/index.html) | Interface checks | Requires the classic `isaacsim.sensors.camera` compatibility extension |

The adapter selects arguments from the installed camera interface. Interface checks exercise call signatures and resource cleanup. Use the probe above to test rendering on your installation.

## 仿真器版本

初次使用推荐 Python 3.11。只查看状态、切分样本或启动 Micrave，安装基础包即可。使用现有 MuJoCo 时可安装 `".[images]"` 补齐图像依赖。在同一环境保留一种 MuJoCo 发行包。回放或重新渲染时，使用录制时的版本。在独立环境运行 `python -m pip install ".[panda]"` 即可安装 [Panda 示例](toolkit.zh-CN.md#robosuite) 所需的 robosuite 1.5.2、MuJoCo 3.3.7 和 NumPy 1.26。旧录制可继续用原先的 robosuite 1.5.1 和 MuJoCo 3.2.3 环境。

- **MuJoCo**　上表的 10 个版本都在 Windows 实际跑过 12 个原生任务。状态回放与指令回放的关节位置一致。飞行任务另取 125 个状态，三机位共 375 张图，逐路与共享渲染的位姿、样本编号、控制编号、分段和 JPEG 字节均一致。运行 `python tools/check_cameras.py` 可在本机复核。
- **Isaac Sim**　5.1.0 在 Windows 11、D3D12 上完成实际采集与渲染。4.5、5.0 和 6.3 的覆盖范围为接口核对与测试。6.3 需要保留经典相机兼容扩展。按[启动说明](../README.zh-CN.md#isaac-sim)配置，运行上方相机探测命令检查本机环境。
- **可选任务集**　Gymnasium、Control Suite 和 robosuite 的依赖与原生示例分开，见[安装与示例](toolkit.zh-CN.md)。
