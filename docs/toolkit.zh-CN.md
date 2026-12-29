# 仿真工具手册

[English](toolkit.md) · [快速开始](../README.zh-CN.md#快速开始) · [本地演示页](index.html) · [示例代码](../examples/README.md)

在源码根目录运行 `python -m pip install ".[mujoco]"` 或 `python -m pip install ".[isaac]"`。同时使用两个仿真器时，选择 `".[mujoco,isaac]"`。用 `s2h ui` 打开本地工作台，先选仿真器，再选任务或工具。命令预览里的内容也可以复制到终端执行。以下示例为每次新录制单独创建目录。

[预设方案](presets.md#预设方案) · [仿真器版本](compatibility.md#仿真器版本) · [训练窗口](windows.md) · [Micrave 桌面监控](micrave.md#桌面监控)

## 内置任务

打开[任务演示](index.html)选择任务，点击时间点跳到关键动作，或按英文逗号、句号键逐帧后退和前进。切换机位可以从不同角度查看同一瞬间。暂停时，地址栏末尾会保留任务、机位和从零开始的视频帧号，例如 `#demo/insert/wrist/67`。收藏后可以直接回到这一帧。

在曲线上拖动，或选中曲线后按左右方向键，可以对照画面查看每个采样点的实测值。点击「CSV」下载帧号、视频时间（秒）、分段号和测量值。虚线标出环境重置的位置。试试[四次触达](index.html#demo/Reacher-v5/top/49)，前进一帧就能看到下一个目标。

在演示页或 Studio 工具箱按 `/`，输入「双臂」查找协作任务，或输入 `Panda wrist` 查看带腕部相机的 Panda 示例。在 Studio 按回车选中首个结果，点击「打开示例」设置采集参数。命令行可以直接搜索 MuJoCo 任务，无需安装仿真器。

```bash
s2h example --find "panda wrist"
s2h example --find 无人机 --json
```

### MuJoCo

输入 `s2h example` 查看任务清单，`s2h example --json` 还会列出机位名称和频率。试试 `s2h example slalom --camera bumper --out runs/rover`，打开 `runs/rover/report.html` 逐帧查看小车绕桩。`state` 保存录制数据，`replay` 保存两种回放检查，`rgb` 保存渲染图像，`result.json` 给出任务实测指标。没有 OpenGL 时把 `--camera bumper` 换成 `--no-images`。

打开 `runs/rover/path/index.html` 可以旋转查看三维轨迹。在同一个项目下运行 `s2h ui`，选择 `rover/state` 可以补充其他机位，选择 `rover/rgb` 可以检查并导出已有图像。

想从演示视频开始，可以点击「下载 Studio 配置」。执行 `s2h ui`，选择「载入配置」，核对任务、采样率和输出名后再运行。内置配置的默认图像宽度为 320 像素，点击「分步命令」可查看 MuJoCo 大图的生成方法。

在「MuJoCo → 浏览示例 → 内置任务」中选择 12 个内置任务。每个任务都带有模型、控制器、相机和基于物理状态的完成条件。用 `s2h scene` 可导出模型和可编辑的控制表。

还可以在同一窗口选择 [Gymnasium](#gymnasium)、[Gymnasium Robotics](#gymnasium-robotics)、[Control Suite](#deepmind-control-suite) 或 [robosuite](#robosuite)。设好种子，选择一个或两个视角，也可以跳过图像渲染。运行后，`report.html`、`path/index.html` 和 `transitions.npz` 分别保存检查报告、三维轨迹和交互数据。要复现同一条轨迹，请保留包版本、任务 ID 和起始种子。多回合示例每次重置时将种子加一。

**录完再选相机**　15 个可选任务都会随状态保存任务设置。执行第一条命令后即可关闭 Python。再次进入同一环境，可选择机位补图、测量单帧或核对录制状态。Sim2Hand 从本机安装的任务集重建场景，检查编译后的模型是否与录制时一致，再还原已保存的样本，无需重新执行策略。

```bash
s2h example Reacher-v5 --seed 3 --no-images --out runs/reach
s2h render runs/reach/state --camera detail --out runs/reach/rgb
s2h snapshot runs/reach/state --camera top --frame 25 --out runs/target
s2h replay runs/reach/state --mode state --out runs/verified
```

在 Studio 里，从结果页点击「渲染相机」或「单帧测量」。下次打开时，选择工作区里的 `reach/state`。请使用录制时的 MuJoCo 和任务集版本。自己的环境可以按下方 Python 示例传入原模型。

`s2h example --all --json` 可列出任务 ID、机位名称和采样率。安装 wheel 和对应任务的依赖后，就能直接运行 `s2h example Reacher-v5 --seed 3 --camera detail --out runs/close-up`，也可在 Python 中调用 `sim2hand.examples.run_example("Reacher-v5", "runs/overhead", seed=3, cameras=["top"])`。

**选择安装方式**　`mujoco` 选项安装 MuJoCo 3.x。使用 Python 3.11 或更新版本时，也可以在独立环境中执行 `python -m pip install ".[mujoco4]"`，安装 MuJoCo Core 4.0.1–4.x 及其渲染依赖。已有 MuJoCo 和渲染环境时，安装 `".[images]"` 即可。一个环境只安装一种 MuJoCo 发行包。

下表的 7 个任务按预设轨迹运行，4 秒内执行 80 条指令。除最后一列的机位外，都有全景 `overview` 和俯视 `top`。

| `--task` | 动作 | 完成条件 | 第三个机位 |
|---|---|---|---|
| `push` | 沿导轨推圆块 | 圆块中心与目标相距小于 24 mm | `wrist` |
| `insert` | 夹起工件并转动 90° | 对准插槽，位置误差小于 4 mm，夹爪松开并抬起 | `wrist` |
| `catch` | 分别打开三条滑道上的闸门 | 三颗球各自落到对应颜色的格子里 | `basket` |
| `dial` | 推动销钉转动表盘 | 指针角度误差小于 0.05 弧度 | `wrist` |
| `tilt` | 改变面板的横滚和俯仰 | 小球留在面板上并进入终点区 | `board` |
| `relay` | 推杆单次触发连锁反应 | 23 块骨牌倾角全部超过 45° | `finish` |
| `reach` | 双关节机械臂沿弧线运动 | 末端距目标小于 10 mm | `wrist` |

```bash
s2h doctor --backend mujoco
s2h scene --backend mujoco --task insert --preview --out runs/fixture
s2h demo --backend mujoco --task insert --width 640 --out runs/insertion
s2h replay runs/insertion --mode action --out runs/action
s2h render runs/insertion --camera overview --camera wrist --preset reuse --out runs/rgb
s2h inspect runs/rgb --html runs/insertion.html
```

`scene.json` 列出了关节、驱动范围、刚体、传感器、相机类型和关键帧。打开生成的 JPEG 可检查初始视野。试着修改 `controls.csv` 中的一行，或调整 `model.xml` 中的关节参数，再运行修改后的场景。

```bash
s2h run --backend mujoco --model runs/fixture/model.xml --keyframe home --controls runs/fixture/controls.csv --out runs/edited
s2h replay runs/edited --mode state --model runs/fixture/model.xml --out runs/restored
s2h render runs/edited --model runs/fixture/model.xml --cameras-json runs/fixture/cameras.json --out runs/edited-rgb
```

如果只想试一次运动，将 `--controls` 和表格路径替换为 `--target x=0.18 --target yaw=1.2 --steps 60`。指定的驱动输入会从初始值线性过渡到目标值，其他输入保留初始值。使用 `demo` 运行预设轨迹时，结果中包含任务完成指标。

### 闭环控制

这 5 个任务以 50 Hz 读取位置和速度。5 秒内记录 250 条控制指令，以 25 Hz 采样 125 个状态。所有任务都有全景相机 `overview`。小车、四旋翼和吊车还会在每个物理步检查是否碰到障碍物。

| `--task` | 动作 | 完成条件 | 其他机位 |
|---|---|---|---|
| [`slalom`](../src/sim2hand/mj/assets/slalom.xml) | 小车绕桩入位 | 交替绕过三根路桩，停车位置误差小于 20 mm，朝向误差小于 5° | `chase`、`bumper` |
| [`flight`](../src/sim2hand/mj/assets/flight.xml) | 四旋翼穿环降落 | 穿过两个错位圆环，落稳后距停机坪中心小于 20 mm | `chase`、`pilot` |
| [`crane`](../src/sim2hand/mj/assets/crane.xml) | 吊起货箱越过堆垛再放下 | 落位偏差小于 10 mm，最后 0.4 秒摆角小于 1° | `carriage` |
| `flywheel` | 反作用轮倒立摆起摆 | 最后一秒始终保持竖直向上，角度误差小于 1° | `face` |
| `orbit` | 滚珠沿圆环循迹 | 完成一圈，最大跟踪误差小于 25 mm | `board` |

```bash
s2h demo --backend mujoco --task flight --out runs/flight
s2h replay runs/flight --mode action --out runs/flight-check
s2h render runs/flight --camera chase --camera pilot --preset reuse --out runs/flight-rgb
s2h inspect runs/flight-rgb --html runs/flight.html
```

**更换控制器**　运行 `python examples/mujoco/feedback.py --task crane --out runs/lift`。[示例循环](../examples/mujoco/feedback.py)接收 `policy(qpos, qvel, time)` 函数，传入测量状态的副本，返回每个执行器的输入。脚本生成模型、录制目录、动作回放和 `result.json`，方便和[参考控制器](../src/sim2hand/mj/feedback.py)对比。`s2h scene` 导出的 CSV 保存了一次参考运行的指令。修改模型后，想重新计算反馈就用 Python 控制器，想重放原指令就用 `s2h run` 并指定 `--control-hz 50`。

### 运动轨迹

打开[三维轨迹查看器](media/tasks/paths.html)，或在[任务演示](index.html#demos)中点击「三维轨迹」。拖动轨迹可以旋转视角。在速度曲线上选一帧，点击「设为起点」，再选另一帧，就能对比两点间的直线距离和实际走过的路程。点击「在视频中查看」回到对应画面。

**对照两次伸手。** 打开 [Reacher 第 0 和第 1 回合](media/tasks/paths.html#zh/18/Reacher-v5/1)。虚线表示对照回合。点击「最大间距」找到两次运动中指尖相距最远的时刻，再点击「对照帧」下的帧号切换回合。选择「对照数据 CSV」可下载每对帧的编号、相对时间、各轴坐标差（当前减对照）和三维间距，单位为秒和米。

两条轨迹以各自的首帧为零时刻。工具只配对相对时间相同的实测点，容差为 `10⁻⁷` 秒。均方根间距按配对点的三维间距计算。目标位置可能随回合改变，间距反映两条路径的差异。只有预览包含完整采样点的回合才能参与对照。

在 Studio 中录制完成后点击「运动轨迹」，或打开「数据检查」并选择已有录制。下面用穿环任务测量飞行路径。如果用的是一条命令运行的示例，把 `runs/flight` 换成 `runs/flight/state`。

```bash
s2h trace runs/flight --list
s2h trace runs/flight --object flight --out runs/flight-path
s2h trace runs/flight --site front_left --camera overview --tail 32 --out runs/rotor
```

打开 `runs/flight-path/index.html` 查看机身轨迹，再与左前旋翼定位点的轨迹对比。

| 目标 | 需要的条件 |
|---|---|
| `--object` 或 `--mount` | 录制中保存了该物体或挂点的位姿。基础包可直接读取 Isaac Sim、MuJoCo 与 robosuite 的这些数据。 |
| `--body` 或 `--site` | MuJoCo 回放状态与匹配的模型。使用自己的 MJCF 时传入 `--model robot.xml`。Gymnasium 双倒立摆可以在 Python 中调用 `sim2hand.motion.trace(source, out, model=env.unwrapped.model, site="tip")`。 |

`path.csv` 保留全部采样帧、对应的指令行号、仿真时间、世界坐标和累计路程。坐标与路程以米计，速度根据相邻采样点的位置与时间计算，单位为米每秒。每回合首帧路程归零，速度留空。`trace.json` 汇总每回合的路程、位移大小、时长和采样速度峰值。页面最多预览前 256 个非空回合的 8,192 个采样点。用 `--segment 1` 可单独查看第二回合。

跟踪刚体或定位点时，加上 `--camera` 可生成带轨迹的 `trace.mp4`，需要 OpenGL、Pillow 和支持 H.264 的 FFmpeg。录制包含多个回合时，用 `--segment` 选择一个回合。用 `--tail` 调整拖尾帧数。

### 接触时间线

打开[双臂交接叠放](index.html#demo/tower/detail/78)，点击「接触」。右手两指（R1、R2）接触橙色工件时，左手两指（L1、L2）仍夹着它。选择一行，点击「下一处变化」，找到松手时刻。点击「定位视频帧」回到最近的画面。旁边带正负号的时间差表示视频帧比所选读数晚或早了多少毫秒。

在工作台中录制后选择「接触时间线」，或在「检查数据」中选择录制。以上面的转向插装为例，也可以运行下面的命令。

```bash
s2h contacts runs/insertion --min-force 0.05 --out runs/grip
```

打开 `runs/grip/index.html`。选择一行，拖动图表或按方向键逐点查看。点击「峰值」定位该行法向力最大的采样点。Python 中先执行 `from sim2hand.contacts import contacts`，再调用 `contacts("runs/insertion", "runs/grip", min_force=0.05)`。

| 录制类型 | 每个读数的含义 |
|---|---|
| 保存了回放状态的 MuJoCo 录制 | 用匹配的模型还原每一个采样点，把两个物体间各接触点的压缩法向力相加，单位为 N。`--min-force` 只保留总和高于阈值的读数，默认为零。采样间隔内的短暂碰撞可能不会出现在图上。 |
| Isaac Sim 双臂 Panda | 每条指令包含两个 120 Hz 物理步。逐步记录手指或桌面与工件的接触力是否超过 0.01 N。 |
| Isaac Sim 桌面 | 每条 60 Hz 指令记录一次。两个物理步中任一步超过 0.01 N，就标记为接触。 |

自定义 MJCF 加 `--model robot.xml`，也可以在 Python 中传入编译好的模型。Isaac Sim 的接触标记已随指令保存，安装核心包就能读取。跑完[双臂任务](#双臂任务)后可以试试 `s2h contacts runs/tower --out runs/hands`。

`windows.csv` 列出每对物体连续接触的首尾读数，包含两个端点。`ticks.csv` 保留每个时刻，包括没有接触的时刻。`contacts.csv` 逐行列出发生接触的物体对。`source` 对应从零开始的指令行号，`tick` 在环境重置后从零重新计数。`contacts.json` 保存通道名称和统计量。[交互图](media/tasks/contacts.html)最多展示前 256 个回合，每回合最多 64 对，长录制合并为至多 8,192 个时间格。CSV 保留所有读数。加 `--segment 1` 可单独查看第二个回合。

### 深度与三维测量

打开[转向插装的测量图](media/tasks/measure.html)，切换 RGB、深度和刚体图层，在可见表面上点选两个位置，查看两点的三维直线距离。也可以用方向键移动光标，按回车键设置测量点。

在 Studio 里完成一次 MuJoCo 录制后，点击「单帧测量」。也可以在「相机渲染」中选择已有录制，指定相机和采样帧。若使用前面保存的插装任务，在终端运行以下命令。

```bash
s2h snapshot runs/insertion --camera overview --frame 43 --cloud --out runs/part
```

打开 `runs/part/index.html`。帧号从零开始，按已保存的采样点计数，重置后连续编号。`frame.json` 提供对应的分段号、指令行号、仿真时间、相机标定和可见几何体清单。外部录制需指定原始的 `--model robot.xml`。加上 `--cloud` 可生成世界坐标系下的彩色点云 `cloud.ply`。

`frame.npz` 保存全分辨率数组。`depth_m` 是沿相机光轴的深度，背景为零。`geom_id` 和 `body_id` 是整数编号，非几何体像素为 −1。`object_type` 和 `object_id` 保留 MuJoCo 原始标注。三张 PNG 用于预览，交互测量图最多选取 720 × 540 个原始像素中心。

```python
import numpy as np

with np.load("runs/part/frame.npz", allow_pickle=False) as frame:
    depth = frame["depth_m"]
    v, u = (n // 2 for n in depth.shape)
    z = depth[v, u]
    if z > 0:
        xyz = np.linalg.solve(frame["K"], [u, v, 1]) * z
        world = frame["T_world_camera"] @ np.r_[xyz, 1]
        print(world[:3])  # 单位为米
```

像素坐标原点在左上角像素的中心。相机 X 轴朝右，Y 轴朝下，Z 轴朝前。深度和标注都按每像素一个采样点渲染，使物体边缘对齐。

### 自己的 MJCF

执行 `s2h ui --model robot.xml`，或在 `scene` 命令中把 `--task` 和任务名换成 `--model robot.xml`。网格与被引用文件要保持原有相对位置。只打开可信的本地模型和脚本。

如果模型包含关键帧，可以在工作台中直接选择。执行「场景与相机」后点击「设置执行器目标」，从列表中选择驱动器，按界面给出的范围填写目标值。也可以修改导出的 CSV，再选择「使用控制表」。

- **初始姿态**　如果模型有名为 `home` 的关键帧，可用 `--keyframe home` 选择。省略参数则使用模型默认状态。有驱动器时会生成 20 行保持初始输入的控制表。
- **控制表**　每个驱动器占一列，列名与 `scene.json` 一致，列的顺序可变。每一行是一条指令，单位由驱动器决定。`--control-hz` 设置控制频率，`--record-hz` 设置采样频率。每个控制周期应包含整数个物理步。
- **相机**　中心投影的透视相机可固定在世界坐标系或刚体上，也可使用 `track`、`trackcom`、`targetbody`、`targetbodycom` 跟踪模式。Sim2Hand 会记录运动相机的位姿。镜头信息见 `native_cameras`。没有兼容机位时可以使用自动生成的全景，或修改 `cameras.json`。控制所需的实时画面继续由仿真器提供。
- **回放**　保持 MuJoCo 版本、编译后的模型和资产一致。外部模型需再次指定可信的文件路径。状态回放逐个恢复采样点。动作回放从每段开头重新执行指令并测量偏差。控制器内部状态或额外施加的力可能影响结果。
- **图形环境**　录制无需打开窗口。预览和渲染需要 OpenGL。支持 EGL 的无桌面 Linux 主机可以在启动 Studio 或 Python 之前设置 `MUJOCO_GL=egl`。

### 接入现有控制循环

已有 `MjModel` 和 `MjData` 时可以直接构建 `MuJoCoAdapter`。默认保存轻量状态轨迹，启用 `replay` 后还会保存回放和相机渲染所需的积分状态。以下示例读取前面生成的 `runs/fixture`。

```python
import mujoco
import sim2hand as s2h
from sim2hand.adapters.mujoco import MuJoCoAdapter
from sim2hand.controls import read_csv
from sim2hand.mj import load_model

model = load_model("runs/fixture/model.xml")
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
mujoco.mj_forward(model, data)
host = MuJoCoAdapter(model, data, control_hz=20, replay=True)
names = [model.actuator(i).name for i in range(model.nu)]
config = s2h.Config(record_hz=10, preset="minimal")
with s2h.attach(host, output="runs/attached", config=config) as log:
    for k, u in enumerate(read_csv("runs/fixture/controls.csv", names)):
        data.ctrl[:] = u
        log.before_step(host.q(), data.ctrl, control_id=k)
        mujoco.mj_step(model, data, nstep=host.stride)
        log.after_step(control_id=k)
```

[小车示例](../examples/mujoco/native.py)演示了重置后如何开启新的一段录制。另有[基于 robosuite 的 Panda 示例](../examples/mujoco/gallery.py)。

### Gymnasium

在新的 Python 3.11 环境中，从项目根目录执行以下命令。已有 MuJoCo 的环境只需安装 `".[gym,images]"`。

```bash
python -m pip install ".[mujoco,gym]"
s2h example Reacher-v5 --out runs/targets
```

打开 `runs/targets/report.html` 查看结果。[示例](../src/sim2hand/suites/gym_tasks.py)生成两个视角，保留原始控制序列。在没有 OpenGL 的机器上可加 `--no-images` 生成状态报告。

| `--task` | 控制方法 | 测量指标 |
|---|---|---|
| [Reacher-v5](https://gymnasium.farama.org/environments/mujoco/reacher/) | 逆运动学和最小加加速度轨迹 | 连续四个一秒回合中，指尖与目标的最终距离 |
| [Swimmer-v5](https://gymnasium.farama.org/environments/mujoco/swimmer/) | 两路带相位差的正弦驱动 | 五秒内的前向位移 |
| [InvertedDoublePendulum-v5](https://gymnasium.farama.org/environments/mujoco/inverted_double_pendulum/) | 由仿真模型计算线性二次型调节器 | 小车移动范围和最后半秒的最大关节角 |

用 `np.load(path, allow_pickle=False)` 打开 `transitions.npz`。其中的 `observation`、`action`、`reward`、`next_observation`、`terminated`、`truncated`、`episode` 和 `step` 按原控制频率保存。可用 `state/trajectory.hdf5` 中的 `samples/source` 查找每个仿真采样点对应的交互行。[演示影片](index.html)在渲染时加上刻度和运动轨迹，运行 `python tools/film_gym.py --out runs/films` 即可生成。

接入自己的策略时，可直接包装固定 `frame_skip` 的单个 MuJoCo 环境。动作变换放在录制器外层，确保记录到的是传给执行器的指令。每次显式重置后，从下一条动作开始新的录制分段。

```python
import gymnasium as gym
from sim2hand.adapters.gymnasium import record_env

with gym.make("Reacher-v5") as env:
    with record_env(env, "runs/my-policy", record_hz=25) as trial:
        obs, info = trial.reset(seed=1)
        for _ in range(50):
            action = trial.action_space.sample()
            obs, reward, terminated, truncated, info = trial.step(action)
            if terminated or truncated:
                break
```

`record_env` 负责录制仿真状态和驱动输入。示例脚本另存 Gymnasium 的交互数据。用 Python 回放或补图时，将同一环境的 `env.unwrapped.model` 传给 `model` 参数。

### Gymnasium Robotics

在 Python 3.11 环境中运行 [Fetch 与 Shadow Hand 示例](../src/sim2hand/suites/robotics.py)。默认录制两个回合，每回合 50 步，控制频率为 25 Hz。脚本生成两路图像，逐帧还原状态，再把动作送进新建的环境，核对观测和奖励。

```bash
python -m pip install ".[mujoco]" "gymnasium-robotics==1.4.3"
s2h example FetchPickAndPlace-v4 --out runs/fetch
```

打开 `runs/fetch/report.html` 查看录制，`result.json` 列出每个种子的最终距离和达标情况。加上 `--seed 7 --episodes 1` 可以试试把方块放到桌面上。加上 `--no-images` 可以跳过 OpenGL 渲染。

| `--task` | 练习内容 |
|---|---|
| `FetchReach-v4` | 用笛卡尔增量跟踪平滑轨迹，对照运动指令和夹爪位置。 |
| `FetchPickAndPlace-v4` | 合拢夹爪、抬起方块，搬运时根据物体位置纠偏。 |
| `FetchPush-v4` | 在独立环境中预演不同接触位置，接近目标时减速。 |
| `FetchSlide-v4` | 调整击打速度和方向，观察夹爪离开后圆盘的滑行轨迹。 |
| `HandReach-v3` | 向前预测两步，调整 20 路归一化控制量，使五个指尖分别靠近目标点。 |

每步控制对应一行交互数据。下面的代码取出每个回合结束时的误差，单位为毫米。

```python
import numpy as np

with np.load("runs/fetch/transitions.npz", allow_pickle=False) as data:
    error = data["next_achieved_goal"] - data["next_desired_goal"]
    distance_mm = 1000 * np.linalg.norm(error, axis=1)
    print(distance_mm[data["terminated"] | data["truncated"]])
```

如果宿主会在内部转换动作，调用 `record_env` 时传入 `action_names`。例如 Fetch 抓放使用 `action_names=["dx", "dy", "dz", "grip"]`。录制器按原顺序保存传给 `env.step` 的向量，并将控制器标为 `gymnasium.step`。每步需推进固定的 `frame_skip` 或 `n_substeps`。动作回放用原种子重新创建 Gymnasium 回合，状态回放用同一 MuJoCo 模型和 `mode="state"`。

[演示数据](media/tasks/robotics.json)来自 [Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics) 提供的 [Fetch 和 Shadow Hand 模型](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/main/gymnasium_robotics/envs/assets/LICENSE.md)。安装 FFmpeg 或 `".[video]"` 后，运行 `python tools/film_robotics.py --out runs/films` 即可生成带目标标记和轨迹的[演示视频](index.html)及对应误差曲线数据。

### robosuite

[Panda 任务](../src/sim2hand/suites/panda.py)使用 MuJoCo 3.2.3，建议单独创建 Python 3.11 环境。在 Studio 选择「MuJoCo → 浏览示例 → robosuite」，也可以直接运行命令。

```bash
python -m pip install ".[images]" "robosuite==1.5.1" "mujoco==3.2.3" "numpy<2"
s2h example Stack --camera wrist --out runs/stack
s2h example TwoArmLift --out runs/lift
s2h example PickPlaceCan --no-images --out runs/can
```

装好 FFmpeg 后，用 `s2h extract runs/can/state --video --camera wrist --out runs/can-film` 导出分拣时的腕部视频。要一次生成三组双视角视频、轨迹和接触时间线，可以在同一环境运行 [Panda 演示脚本](../examples/mujoco/gallery.py)。

打开 `runs/lift/report.html`，从全景和腕部相机观察双爪闭合时刻。在 `path/index.html` 中测量锅体抬升高度。种子 1 使用标准布局，其他种子会沿 x 轴平移初始抓取位置，幅度不超过 1 cm。

| 任务 | 20 Hz 控制步数 | 最后 10 步需要持续满足的目标 |
| --- | ---: | --- |
| `Stack` | 137 | 将橙色方块叠到另一个方块上并松开 |
| `TwoArmLift` | 92 | 抓住两侧把手，抬起锅体 |
| `PickPlaceCan` | 171 | 将易拉罐放入对应料格并松开 |

`transitions.npz` 中的每个 `obs_*` 数组都从摆放完毕的初始场景开始。`action[i]` 对应第 `i+1` 次观测以及 `reward[i]`、`done[i]` 和 `success[i]`。示例在新环境中重新执行保存的动作，再从录制的 MuJoCo 状态渲染图像。`result.json` 分别记录两项回放检查的结果。

接入自己的策略时，先重置单个环境，再调用 `record_env`。动作沿用宿主的输入顺序，每个回合使用新目录。

```python
from sim2hand.adapters.robosuite import record_env
from sim2hand.mj import render

obs = env.reset()
with record_env(env, "runs/policy", record_hz=10) as trial:
    for _ in range(100):
        obs, reward, done, info = trial.step(policy(obs))
        if done:
            break
```

要查看画面，在重置或关闭环境前调用 `render("runs/policy", "runs/views", model=env.sim.model._model)`。录制器保存的是传入 `env.step` 的控制器指令，回放时选择状态模式。

### DeepMind Control Suite

在单独的 Python 3.11 环境运行[四个控制示例](../src/sim2hand/suites/control.py)。每个示例都会在 MuJoCo 中回放动作，再新建环境复跑一遍。打开 `runs/cup/report.html` 对照两路画面，打开 `runs/cup/path/index.html` 旋转绳球的三维轨迹。只看状态和轨迹时，在最后一条命令后加 `--no-images`。

```bash
python -m pip install ".[mujoco]" "dm-control==1.0.50"
s2h example ball_in_cup-catch --out runs/cup
```

| 任务 | 控制 / 采样频率 | 看什么 |
| --- | --- | --- |
| `ball_in_cup-catch` | 50 / 50 Hz | 找到绳球的最高点，观察球进入杯中后何时首次得到奖励。 |
| `finger-spin` | 50 / 50 Hz | 对照指尖接触和转子角速度。 |
| `cheetah-run` | 100 / 50 Hz | 跟踪前脚落点。每两步控制对应一帧相机采样。 |
| `fish-swim` | 25 / 25 Hz | 观察鱼嘴到随机目标的距离。 |

录制自己的策略时，保留 [Control Suite](https://github.com/google-deepmind/dm_control) 的控制循环，通过录制器调用 `reset` 和 `step`。每回合使用新目录。录制器在 `reset()` 后绑定模型，保留本回合随机生成的目标位置。动作按驱动器顺序给出，数值保持在各自的范围内，收到最后一个时间步后结束录制。

```python
from contextlib import closing
import numpy as np
from dm_control import suite
from sim2hand.adapters.dm_control import record_env

def policy(obs):
    return np.clip(-0.7 * obs["position"][:2], -1, 1)

options = {"random": 1, "time_limit": 2}
with closing(suite.load("finger", "spin", task_kwargs=options)) as env:
    with record_env(env, "runs/spin", record_hz=25) as trial:
        step = trial.reset()
        while not step.last():
            step = trial.step(policy(step.observation))
```

把 `policy` 换成自己的控制器。在下一次重置前，将 `model=env.physics.model.ptr` 传给 `sim2hand.mj.replay` 或 `render`。退出录制上下文后，原环境仍可继续使用。

示例脚本还会生成 `transitions.npz`。一个回合有 `N` 个动作，观测与时间步类型各有 `N+1` 条，第 0 条对应重置后的初始状态。动作 `i` 将观测 `i` 推进到 `i+1`，这一步的奖励与折扣均取索引 `i`。下面的代码找出第一次接住绳球时的动作和新位置。

```python
import numpy as np

with np.load("runs/cup/transitions.npz", allow_pickle=False) as rows:
    hits = np.flatnonzero(rows["reward"] > 0)
    if len(hits):
        i = hits[0]
        print(i, rows["action"][i], rows["obs_position"][i + 1])
```

[任务记录](media/tasks/control.json) · [渲染轨迹视频](../tools/film_control.py) · [从绳球最高点开始看](index.html#demo/ball_in_cup-catch/front/38)

## Isaac Sim

采集前先配置 [Isaac Sim 5.1](../README.zh-CN.md#isaac-sim)。准备控制表和检查相机配置时无需启动 Kit。

### 双臂任务

`panda` 让两台机械臂依次交接两根工件。`tower` 在第二次交接后把工件叠到第一根上。通过物理仿真的接触和位姿记录检查任务结果。[模型说明](handover.md#model)介绍了如何指定 Franka 描述文件。使用基础几何体场景时选择 `desk`。

```bash
s2h demo --backend isaac --variant tower --width 960 --record-hz 15 --out runs/tower
s2h render runs/tower --cameras-json examples/isaac/tower-cameras.json --preset reuse --timeout 1200 --out runs/tower-rgb
s2h validate runs/tower-rgb --html runs/tower.html
python examples/isaac/tower.py --check runs/tower
```

要修改轨迹，执行 `s2h scene --backend isaac --variant tower --out runs/tower-plan`。保留表中全部 18 个关节列，每一行是两个 120 Hz 物理步共用的绝对位置目标。默认控制表包含 1,200 行。执行 `s2h run --backend isaac --variant tower --controls runs/tower-plan/controls.csv --out runs/second`，再用检查脚本评估叠放效果。

要对照视口和三路相机，录制 `panda` 或 `desk` 短任务时勾选「录制视口用于回放」，样本数控制在 180 以内，再渲染 `high`、`left` 和 `right`。将原始录制和 RGB 目录保留在同一工作区。下次打开 Studio，在「检查数据」中选中 RGB 目录，运行检查后点击「同步回放」。

### 本地 USD 和 Python 宿主

```bash
python -m pip install ".[usd]"
s2h scene --backend isaac --scene lab.usda --out runs/inventory
s2h ui --scene lab.usda
```

OpenUSD 会列出场景单位、向上轴、关节、关节系统根节点、刚体和相机。清单保留 USD 中的角度和距离单位。要录制自己的控制器，使用 [Python 宿主](integration.md#随录制保存场景)声明动作空间和相机。

```bash
s2h init --out quickstart
s2h preflight quickstart/cameras.json --mount pusher
s2h doctor --probe-scene --host quickstart/isaac.py --out runs/setup
s2h capture quickstart/isaac.py --out runs/session
s2h render runs/session --preset reuse --out runs/views-host
s2h validate runs/views-host --html runs/host.html
```

探测会执行脚本至首次 `attach`。生成的推杆示例包含 32 个状态样本、64 张图。需要实时输入时可参考[混合采集](../examples/isaac/mixed.py)。相机较多时可先做[显存预检](../README.zh-CN.md#显存优化)。

## 数据

两个仿真器共用检查和导出命令。以下命令使用前面插装任务渲染出的目录。

```bash
s2h extract runs/rgb --out runs/arrays
s2h extract runs/rgb --format csv --images --out runs/tables
s2h export runs/rgb --check-only --html runs/pairs.html
```

- `trajectory.npz` 包含全部命令和采样状态。`columns.json` 记录数组形状、名称和已声明的单位。CSV 模式会生成 `commands.csv` 与 `samples.csv`。`samples.source` 指向该样本采集前刚执行完的命令。
- `--images` 按机位提取 JPEG。使用 `--video` 可按采样频率为各机位生成无声 MP4。可使用系统 PATH 中支持 H.264 的 FFmpeg，或执行 `python -m pip install ".[video]"`。重置后另存一段，例如 `front.part-000001.mp4`。`columns.json` 记录每段的起始行号和帧数。
- `extract` 保留末帧。[LeRobot 导出](integration.md#学习接口)使用 `export`，将每个观测与同段中的下一条命令配对。这段含 80 个样本的插装录制可生成 79 对训练数据。
- 跨机器移动内置任务录制时，运行 `s2h pack runs/insertion --out runs/insertion.zip`。外部 MJCF 和依赖资产请另行保留。

### 导出视频

在 Studio 打开「提取数据」，选中录制，勾选 MP4 和需要的机位。插装任务的腕部相机会跟随钥匙转动。下面这条命令会直接从 MuJoCo 状态生成 `wrist.mp4` 和数据表。

```bash
s2h extract runs/insertion --video --camera wrist --out runs/key-film
```

在浏览器里打开 `runs/key-film/index.html`。输入从 0 开始的采样行号可以跨回合定位。切换机位时保留当前采样行，时间显示从每段视频开头计起。移动文件时，把 MP4 和 HTML 放在同一目录。

- 可以多次指定 `--camera`，省略时导出所有机位。加上 `--images` 可在同一次处理中保存 JPEG。
- 对于含回放状态和相机的 MuJoCo 录制，工具会逐个机位还原画面并直接送入 FFmpeg，不用落盘整份图像数据。需要版本匹配的仿真器、OpenGL 和 Pillow。自定义场景请用 `--model robot.xml` 指定原模型。
- 如果 MuJoCo 或 Isaac Sim 已有渲染结果，选择 `runs/rgb` 这样的渲染目录即可复用原图，无需安装仿真器。只需要数据表时省略两个媒体选项。

### 检查现有交接数据

[源码与数据包](https://github.com/LaiLi-L/Sim2Hand/releases/download/v1.3.1/Sim2Hand-1.3.1.zip)里有一份三机位交接录制。解压后在包内根目录运行以下命令。

```bash
python -m zipfile -e docs/results/panda/panda-sample.zip runs/sample
s2h export runs/sample/rgb --check-only --html runs/sample/report.html
```

报告会解码全部 300 张 JPEG。最后一个观测没有后续命令，共得到 99 对训练数据，包含 297 张图。
