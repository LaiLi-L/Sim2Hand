# 把 Sim2Hand 接到自己的仿真里

## 先分清一张图被谁使用

如果策略、任务判定、安全观察或操作员需要某路实时图像，就把相应的消费者列入相机声明。只有消费者全部属于 `training` 或 `offline` 时才可延迟。声明和覆盖会合并，不能通过配置抹去已有的实时依赖。

```python
from sim2hand import Config

specs = [
    {"id": "high", "consumers": ["policy", "training"]},
    {"id": "left", "consumers": ["training"]},
    {"id": "right", "consumers": ["training"]},
]
plan = Config(preset="low-vram").resolve(specs)
assert plan["conflicts"] == ["high"]
assert plan["cameras"]["high"]["effective"] == "live"
```

在宿主创建传感器的地方使用 `effective`，先分配需要实时读取的相机。宿主仍负责推理前的取图、控制器提交和物理步进。仅在循环后接入插件不会回收已经分配的 GPU 资源。示例中的 `--live` 在采样点读取图像并写入分片。接入视觉策略时，请按推理频率取图，并核对图像与控制命令的时间戳。

## 第一次选择 Isaac Sim

把下面的路径换成自己的 standalone 安装目录。静态检查只读取环境和设备信息，不执行所选 Python、启动 Kit 或创建输出目录。

```powershell
# Windows PowerShell
s2h doctor --isaac-python "D:\Apps\Isaac Sim" --out runs/setup
```

```bash
# Linux
s2h doctor --isaac-python "$HOME/isaacsim" --out runs/setup
```

查看 `isaac_python` 是否指向预期的 `python.bat` 或 `python.sh`。已有独立 Python 环境时，可直接指定其中配置好 Isaac 的解释器，例如 `"$HOME/venv/bin/python"`。Sim2Hand 保留虚拟环境的符号链接路径。

- **只试一次**时用 `--isaac-python`。**后续命令和工作台**可在启动前[设置 `S2H_ISAAC_PYTHON`](../README.zh-CN.md#isaac-sim)。这两个选项都接受安装目录或文件。下文直接用环境变量运行脚本时，请设为文件。
- 设置的优先级依次为 `--isaac-python`、`S2H_ISAAC_PYTHON`、`ISAAC_PATH`（目录）。如果路径无效，按 `isaac_source` 和 `isaac_requested` 修正当前设置，工具不会自行切换到其他 Python。
- `status` 为 `checked` 时，可复制 `next` 中的命令实测内置场景。若要探测自己的脚本，请用下节的 `--host`。静态检查无法判断 Kit 能否加载或场景是否装得下。
- `blocked` 时查看 `blocked_by`。检查解释器或驱动，等待 GPU 空闲，或按 `block_reason` 核对显存和目标盘的可用空间。启动前会按相同标准重新检查。缺少选装库时，`optional_installs` 列出当前环境的 JPEG 检查和主机内存采样所需的安装命令。
- 只有在 Kit 启动前被拦下，且输出目录里仅有启动前检查记录和空的图像目录时，才能在原位置重新采集。启动后中断的录制请保留现场，改用新名称。补图可以在原目录续跑。

## 随录制保存场景

从[双 Panda](../examples/isaac/portable.py)或[单臂工作台](../examples/isaac/usd_cameras.py)开始。后者在运行时创建几何体、两台 USD 相机和一张临时照明贴图，可单独验证贴图原件移除后的补图。

```bash
s2h doctor --probe-scene --host examples/isaac/usd_cameras.py --out runs/setup
s2h capture examples/isaac/usd_cameras.py --out runs/crane
s2h doctor --episode runs/crane
s2h render runs/crane --preset reuse --camera table-eye --out runs/both
s2h render runs/crane --preset reuse --out runs/both
s2h validate runs/both --html runs/both.html
```

预期为 96 条命令、32 个采样点、2 路共 64 张图。已有录制可以跳过采集。`s2h ui --host examples/isaac/usd_cameras.py` 打开对应的本地工作台。录制后可以调整焦距、机位、裁剪面和分辨率。点击「播放」预览轨迹，点击「中心出框」跳到至少一个物体原点落在画面或裁剪范围外的时刻。取景图最多抽取 121 个时刻，播放速度仅作预览。遮挡、材质和照明要试渲染确认。

在已完成初始化的主循环中，保留原有控制器、视口和物理步进。按[最小改动](../examples/isaac/attach.diff)添加钩子。用 `s2h capture` 启动时会自动传入输出目录。直接执行时则用 `s2h.attach(host, output="runs/session")`。

```python
from sim2hand.adapters.isaac import IsaacAdapter, pinhole

views = [
    pinhole("table", [0.7, -0.5, 0.8], [0, 0, 0.1], fx_px=280),
    {"id": "wrist", "prim": "/Cell/Arm/Tool/Camera", "resolution": [320, 240]},
]
host = IsaacAdapter.from_scene(
    world, robot, None, views, portable=True, control_hz=60,
    task="Lift the part", controller="Absolute joint positions",
)
```

- **机械臂**。传入已初始化的单个 articulation，或按控制顺序排列的字典，如 `{"left": arm_l, "right": arm_r}`。插件读取关节顺序、单位、各臂根和连杆姿态。跨臂同名连杆用 `left/panda_hand` 区分，也可用 `mounts={"tool": "left/panda_hand"}` 给挂点改名。动作维度或语义与关节状态不同时，填写 `action_names` 和 `controller`。
- **物体**。第三个参数为 `None` 时自动发现机械臂以外的启用刚体。要自定义名称，传入覆盖所有其他刚体的字典。独立运动的纯视觉物体用 `visuals={"marker": prim}` 注册。检查未记录的运动、灯光或材质变化，避免出现姿态检查通过但图像内容改变的情况。
- **相机**。把 `prim` 换成实际路径。可读取已建 USD Camera 的内外参，也可通过 `pinhole` 声明。支持 1 至 16 路中心主点、方形像素的透视相机。ID 使用字母、数字、下划线或短横线，忽略大小写后仍须唯一。父坐标系默认是世界，也可以是已注册的连杆。
- **环境**。当前方案面向 Isaac Sim 5.1、米制、Z 轴向上、物理频率为控制频率整数倍的刚体场景。使用本地光栅贴图时，传入 `asset_roots=[texture_folder]`。内置材料支持 OmniPBR、OmniGlass、OmniSurface。远端资源先在本地解析。自定义 MDL、动画属性、动态计算图、布料、粒子和畸变镜头需另行处理。

### 诊断训练相机

若要先检查内置任务，在工作台设置采样率和相机用途，再点「诊断此场景」。例如，策略每秒需要 20 组图像，则单组时间预算为 50 ms。下方第一行把俯视相机标为在线，第二行按已有录制检查相机。两种方式都不执行控制循环。

```bash
s2h doctor --probe-scene --variant panda --live high --target-hz 20 --out runs/pilot
s2h doctor --probe-scene --episode runs/crane --watch-frames 120 --target-hz 20 --out runs/pressure
```

`--host` 探针会执行可信脚本的初始化，在第一次进入 `attach` 时保存临时初态，退出后再由独立进程测量。脚本进入采集前的代码会实际执行。`--episode` 静态检查只读文件，配合 `--probe-scene` 才重建第一个采样点。打开 `diagnosis.html` 查看逐路显存、读回、编码和缓冲写入耗时。观察至少 16 组时，对四段显存读数比较中位数。仅在总增量达到 64 MiB 和初始值 3% 中的较大者、且每个间隔都至少增长该阈值的十分之一时提示持续增长。整卡读数会受桌面和缓存影响。实际队列等待以录制报告为准。

### 只在线保存一路训练图

```bash
s2h capture examples/isaac/mixed.py --out runs/high -- --live high
s2h inspect runs/high --html runs/live.html
s2h render runs/high --preset reuse --out runs/full
s2h validate runs/full --html runs/full.html
```

在[混合采集示例](../examples/isaac/mixed.py)里，`Config(cameras={"high": "live"})` 配合 `s2h.attach(host, config=cfg, isaac_app=app)` 让插件在选中的采样点同步保存俯视图。宿主无需重复创建这一路训练相机。策略、任务判定和操作输入仍由宿主按原频率读取。已录图像在校验一致后复用。若在线文件丢失，先恢复原件。如需主动从状态重建，显式传入 `--rerender-live`。

### 选择补图方式

| 补图参数 | 进程与相机 | 适用情况 |
|---|---|---|
| `--preset serial` | 每个视角独立启动，依次退出 | 默认方式。希望逐路释放进程，或需要隔离问题时使用。 |
| `--preset reuse` | 每种分辨率启动一次，依次切换镜头位置、焦距和裁剪范围，每路重新预热 | 有多路同尺寸训练图像，希望减少启动时间时使用。 |
| `--preset parallel` | 同时创建所有待补相机 | 仅在探针显示余量充足时尝试。 |

执行 `s2h inspect` 可查看已保存的在线图像。合并报告会逐路标记在线录制或离线补图。同一预设、相机和源数据再次提交时，先检查已有结果的完整性。`reuse` 在合并文件通过逐帧校验后，将冗余分片替换为指向已发布版本的索引。合并前仍需为分片和最终文件同时预留空间。中途失败只复用已完整关闭且通过校验的视角。旧的完整版本会保留。

### 移动一次录制

```bash
s2h pack runs/crane --out runs/crane.zip
python -m zipfile -e runs/crane.zip runs/relocated
s2h doctor --episode runs/relocated
s2h render runs/relocated --out runs/relocated-rgb
```

同机补图可以直接使用录制目录。跨机时，`pack` 直接压缩文件并逐项回读校验，返回原始大小、输出大小和解压命令。指定目录形式的目标可省去归档副本。包内保留清单、HDF5 轨迹、`scene/scene.usdc`、按内容和扩展名去重的贴图与已验证的在线图像。宿主脚本和 Kit 日志不随包发送。场景快照包含几何与元数据，分享之前需要确认素材权限。只加载来自可信来源的文件。校验摘要用于发现内容变化。

Windows 独立启动器把本次 Kit 及其子进程放入独立作业，退出时释放其辅助进程占用的目录。若宿主刻意启动长期运行的外部程序，可在启动前设置 `S2H_KEEP_CHILDREN=1`。直接在已有进程中调用 `attach` 不改变进程生命周期。

## 只需检查和录状态

[最小改动](../examples/isaac/attach.diff) 展示接入位置。已有 Isaac 脚本先启动 SimulationApp，初始化 World 和机器人，再导入依赖 Kit 的代码。单机械臂使用 `IsaacAdapter.from_scene(world, robot, objects, camera_specs, control_hz=60, units=units)`。机器人原生 DOF 顺序和每一维的单位需一致。动作不是关节位置时还应传入 `action_names` 与 `controller`。将所有运动刚体放在稳定名称到对象的字典里。

* `before_step(q, u, control_id=k)` 记录命令前关节观测和即将提交的真实动作。读取完整观测字典时提供字段 `q`。
* 宿主下发原动作并推进一个控制区间。每个控制区间可含多个物理子步。暂停期间不调用采集钩子。
* `after_step(control_id=k)` 记录命令后状态，返回已选样本的 `sample_id` 或 `None`。调用宿主 reset 后、下一条命令前调用 `rec.new_segment()`。退出上下文只排空写入队列并关闭本次录制。
* 不整除的控制与物理频率或非固定步长使用自定义 `stamp()`。最小协议为 `describe()`、`stamp()`、`snapshot()`。参见 [独立滑块示例](../examples/custom_host.py)，执行 `python examples/custom_host.py --out runs/slider`。该例为合成宿主。
* 命令、采样与起止边界分开存储。首个状态另存，固定采样在窗口 (0,T] 选择不早于目标时刻的第一个真实控制边界。60→24 Hz 交替跨 3、2 条命令。时钟缺口只计数，不复制相邻状态。默认队列上限为 128 条和 8 MiB，写盘阻塞超过设定超时会保留未完成状态。保留 `.inprogress` 便于诊断。
* 固定频率会按每段起点校验累计仿真时间与实际 tick 间隔。可变步长需声明 `clock.variable=True`。为避免浮点累加刚好落在截止时刻之前，新录制最多容许两个浮点数间距，且容差不超过采样周期的百万分之一。旧录制保留原来的截止规则。
* 写入线程将小批次合并，最多额外等待 80 ms。队列有压力、只允许一帧或退出采集时立即排空。这个等待上限约束批处理，实际磁盘写入可能更久。

## 想给自己的场景补图

[完整公共宿主](../examples/isaac/host.py) 直接使用桌面模型，不调用 CLI。下面的 [自定义工作台](../examples/isaac/my_cell.py) 则注册了独立的五关节单臂、两个方块和两个不同机位。用法适合可由刚体姿态还原的单关节链或单个 articulation。

**Windows PowerShell**

```powershell
$site = python -c "import sysconfig; print(sysconfig.get_path('purelib'))"
& $env:S2H_ISAAC_PYTHON examples/isaac/host.py --headless --out runs/host --site $site
& $env:S2H_ISAAC_PYTHON examples/isaac/my_cell.py --out runs/cell --site $site
s2h render runs/cell --restorer examples/isaac/my_cell.py --out runs/cell-rgb
s2h validate runs/cell-rgb --html runs/cell-rgb/report.html
```

**Linux**

```bash
site=$(python -c "import sysconfig; print(sysconfig.get_path('purelib'))")
"$S2H_ISAAC_PYTHON" examples/isaac/host.py --headless --out runs/host --site "$site"
"$S2H_ISAAC_PYTHON" examples/isaac/my_cell.py --out runs/cell --site "$site"
s2h render runs/cell --restorer examples/isaac/my_cell.py --out runs/cell-rgb
s2h validate runs/cell-rgb --html runs/cell-rgb/report.html
```

上面的 `--site` 仅在 Python 次版本、系统和架构与 Kit 匹配时使用。如已在兼容 Kit 解释器安装所需库，则可省略。直接运行宿主前确认设备空闲。这个脚本由宿主自己启动 Kit，退出时在 finally 内自行关闭。

1. 将场景构造放在 `build_scene(app)`，返回 `RigidScene.from_scene(...)`。注册 DOF 单位、对象、挂点 ID 到链接名的映射、相机和资产文件。示例复用了单个机械组件，实际工作时可换成自己的机器人。场景初态和物理设置由此函数固定。
2. 对每路明确给出 `id`、`parent`、`offset`、`look_at`、`fx_px`、`resolution`、`projection="pinhole"`、`consumers`。外参在父坐标系内，米制，世界姿态用 xyz + wxyz，USD 相机沿 −Z 看向目标，+Y 向上。示例按方形像素和中心主点建模，不支持鱼眼和镜头畸变。渲染前后均回读姿态。
3. 把所有影响画面的本地依赖放进 `assets={稳定名称: 路径}`。首次采集记录内容摘要，换电脑时通过自有配置定位文件后重算。脚本本身按字节比对，换行格式改变也会触发拒绝。通过配置指定部署路径，并在恢复器中注册影响画面的物体、资产和内部状态。
4. 离线命令仅加载显式传入的可信 Python 文件。通过 `s2h ui --restorer examples/isaac/my_cell.py` 将该文件绑定到本次工作台。导入的配置无法指定另一份脚本。若不提供恢复器，数据仍可用 `inspect` 检查。
5. 先用恢复器核对关节、根位姿、刚体、腕挂点和帧事件，再用移动标记检查镜头和图像时序。自定义场景的初始阈值为 0.005 rad、0.001 m、0.5°。不同精度或动态属性应另建 profile。布料、粒子、流体、未记录的可变材质和求解器缓存不在恢复范围内。

## 测量自己的相机

已经按上面注册场景时，可在首次采集前先运行一次独立探针。

```bash
s2h doctor --probe-scene --restorer examples/isaac/my_cell.py --out runs/cell-probe
```

探针只在用户显式指定时执行可信的 Python 构建函数。相机尺寸取自场景定义。只检查 USD 引用时，使用 `s2h doctor --scene scene.usd`，无需启动 Kit。

打开 `runs/cell-probe/diagnosis.html` 查看每次增加一路相机后的读数、采样峰值和可用显存。工作台可从工作区重新打开显存报告。默认保留 1200 MiB 显存与 1024 MiB 磁盘，可用 `--reserve-mib` 和 `--disk-mib` 调整。从第二路开始，增加相机前还要留出上一次观测到的正增量。预算不足时停止增加负载。单路分配、场景载入或瞬时峰值仍可能超出余量。相机按声明顺序逐一叠加，差值也包含缓存变化。

工作台的「资源预留」可以设置相同的两项参数。例如，`s2h ui --reserve-mib 2304 --disk-mib 8192` 为本次工作台设置 2304 MiB 显存和 8192 MiB 磁盘的最低余量。导入配置时按项取较高值，界面摘要和复制出的命令会显示实际使用值。

## 两种回放

`render` 允许复用已校验的实时分片。`replay --mode state` 按状态重新构图。`replay --mode action` 只支持带完整命令的内置桌面或双 Panda 单段任务，写一次初态及已记录的速度，随后仅下发命令。检查 `action-replay.json` 和各作业的 `drift.csv`。老的稀疏 5 Hz Cobot 文件没有全部 60 Hz 子命令。

## 键盘、JSONL、SpaceMouse

```text
python examples/inputs.py --out runs/keys.jsonl
s2h demo --backend isaac --preset minimal --intents runs/keys.jsonl --out runs/keys-replayed
s2h demo --backend isaac --keyboard --out runs/manual
```

第一条独立生成 120 行合成键盘意图并展示 Panda OSC 映射。第二条逐控制编号消费一行，时间戳用来检查来源顺序。第三条监听当前 Kit 窗口。Space 开始或保存，WASD 按观察者坐标平移，Q/E 升降，H/G 闭合或张开，Tab 切臂，释放运动键后再继续。Backspace 或 Esc 放弃本次，保留未发布记录。等待开始上限 120 秒，默认最多 3600 条控制命令。桌面示例的直线机构没有旋转自由度。人工控制体验仍需人工验收。

`Keyboard("panda")` 的 Space 支持暂停与恢复，Enter 确认。宿主用 `key()` 输入按下或释放，用 `sample()` 获取归一化意图。`PandaOSC` 返回左臂在前的 14 维命令，传给 `DualPanda.command()` 转回原生顺序。`CobotIK` 接收宿主的逆解函数，形参依次为臂名、当前 6 关节、位移和旋转增量，返回 6 个绝对关节角。插件不建立硬件连接。

`sim2hand.devices.spacemouse.SpaceMouse` 可回放 HID 报文，也可从宿主提供的非阻塞句柄 `poll()`。observer 输入需要实时视向和上轴，扭转用工具轴。切臂、模式切换需要回中。掉线停止运动并保留夹爪。连接实体设备时，请先检查驱动、访问权限、按键映射和输入延迟。

## robosuite 与双臂 HDF5 格式

自己的 robosuite 控制循环可通过 [record_env](toolkit.zh-CN.md#robosuite) 记录。它按宿主 `env.step` 的顺序保存动作和完整 MuJoCo 状态。下文的双臂格式针对 `s2h demo --backend robosuite` 和已有数据文件。

在[独立环境](../examples/README.md#run-the-mujoco-check)中安装 MuJoCo 3.3.7 和 robosuite 1.5.2，执行 `s2h demo --backend robosuite --out runs/panda`。用 `python tools/check_panda_host.py --out runs/panda-pair` 在同一 seed 下比较裸跑、挂接和写入的数据。该例运行双 Panda CPU 物理仿真，不创建渲染器。使用 `s2h inspect` 可以只读检查已有的三路 RGB 文件。

Windows 11 和 WSL Ubuntu 24.04 分别以 20 Hz 执行 120 条控制，共 3,000 个物理步。逐行还原机器人原生输入顺序，核对 14 维命令、16 维关节和夹爪观测、6 个自由物体的位姿。在各自系统内，三份记录的最大差均为 0。跨系统比较时命令和时间戳一致，物体位置最大差为 0.00754 mm，旋转最大差为 0.00257°。[分系统结果](results/mujoco.json)可在完整发行包内用 `python tools/check_panda_host.py --verify docs/results/mujoco.zip` 复算，无需安装仿真器。

* Cobot 使用 `s2h inspect cobot.hdf5 --profile cobot`。每侧为 6 个 IK 后绝对关节角和 1 个夹爪半宽。实测 qpos、命令和末端位姿不能替换。镜像两指为 (+w,−w)，非对称时折叠会丢信息。采集在命令提交和 app.update 之后读关节，原文件的 physics_steps 可能只是宿主循环计数。
* Panda 使用 `s2h inspect panda.hdf5 --profile panda`。每侧状态为 7 个角和开口。原生动作从 `/data/demo_0/actions` 取两组 OSC 六维增量及夹爪，该格式下根目录的 `/action` 是关节观测。模型采用 robot1→robot0，原生为 robot0→robot1。三路分别来自 birdview、robot1_eye_in_hand 和 robot0_eye_in_hand。监督相位为步前。
* [数据与资产说明](reuse.md)列出了复核所需的输入和各类结果的适用范围。

有兼容的 Cobot 场景时，用装有 `usd-core` 的独立 Python 建立本地镜像。指定场景根目录、DATALIB、Isaac 5.1 资产根和 Kit 内置 MDL 目录。工具只读取用户提供的文件。

```text
python tools/pack_cobot.py cobot.hdf5 --project PROJECT --datalib DATALIB --vendor ISAAC_ASSETS --mdl MDL_BASE --out runs/assets
s2h cobot-render cobot.hdf5 --assets runs/assets --mdl MDL_BASE --out runs/cobot-rebuild
s2h validate runs/cobot-rebuild --html runs/cobot-rebuild/report.html
python tools/check_native_rgb.py cobot_rgb.hdf5 runs/cobot-rebuild
python tools/check_cobot_phase.py runs/cobot-rebuild cobot_rgb.hdf5 runs/assets MDL_BASE
python tools/check_cobot_geometry.py runs/cobot-rebuild ARCHIVES --original ARCHIVES/episode_0001_rgb.hdf5 --out runs/timing
```

只有顶层场景摘要来自原录制。间接依赖在迁移时锁定。未录制的后臂、轮组等保持初始化状态。旧惯性链接可视引用和若干材料绑定存在原生警告。仅支持相应的前臂、根、单方块和固定镜头合同。每路检查中间姿态隐藏与显示机器人后的画面差异。不可见或被遮挡也可能导致证据不足，需检查机位。

### 右腕图像的时序检查

[离线几何检查](../tools/check_cobot_geometry.py) 适用于 320×240 的固定右腕视角和 50 mm 的木色方块。将重建记录对应的原始 RGB 文件传给 `--original`，其余同目录的 `episode_NNNN_rgb.hdf5` 用作独立检查。脚本比较第 i 行的投影与第 i+s 行的图像，把各偏移的误差和有效行数写入 `timing.json`。更换机位、颜色或几何后需重新标定。请保留原始标签，单靠局部投影无法确定控制相位。

## 原生 MuJoCo

从[工具手册](toolkit.zh-CN.md#内置任务)选择一个场景即可预览相机、编辑控制表、录制和回放。已有 `MjModel` 和 `MjData` 时，可接入 [MuJoCoAdapter](../src/sim2hand/adapters/mujoco.py)。默认记录状态和指令。指定 `replay=True` 后，可从积分状态回放并渲染相机。详见[接入现有控制循环](toolkit.zh-CN.md#接入现有控制循环)。

安装 `".[mujoco]"` 后可运行下面的小车示例。

```bash
python examples/mujoco/native.py --out runs/cart
s2h validate runs/cart --html runs/cart.html
```

关节按原生 `qpos` 顺序保存。滑动副单位为米，转动副为弧度，球关节和自由关节使用 wxyz 四元数。采样同时保留 `qvel` 与自由关节的位姿。物理步序号由本段仿真时间和固定步长推算。若主机传入的是控制器输入，需要显式声明 `action_names` 和 `controller`，保留原动作的顺序与语义。双 Panda 的 OSC 专用映射仍由 robosuite 适配器处理。

## 双 Panda 交接

Isaac 示例用 `--variant panda`。左臂在前，右臂在后。每只臂 7 个角度（rad）和两指独立位置（m），状态与绝对位置命令各 18 维。每条命令对应两个 120 Hz 物理步，每步对每个工件记录左右两臂四个指尖及桌面接触。工作台把 Isaac 与 MuJoCo 分开显示。robosuite 双臂示例保留 16 维关节观测和 14 维 OSC 动作。

[双 Panda 交接与判定](handover.md) · [实测标注及掩码](results/panda/loader.json)

## 学习接口

在工作台「检查数据」中勾选「预检 LeRobot 数据配对」。选择原始录制只检查状态和动作，选择合并结果还会验证图像。也可以在基础环境中执行以下命令，检查 RGB 需安装 `images` 扩展。

```bash
s2h export runs/both --check-only --html runs/pairs.html
s2h export runs/crane --check-only --state-only
```

预检逐段检查时间戳，在转成 float32 之前核对每个观测与下一条命令的起始关节状态。报告列出每段可导出的行数、图像数和因缺少下一条命令而省略的段尾观测。点击图像可单看某一路，方向键逐帧切换，Esc 回到全部视角。预检不写数据集，实际加载器的读回结果见正式导出目录下的 `s2h-proof.json`。

若观测与下一条命令的初始状态不一致，失败报告会标出采样编号、命令来源行、关节维度、原始数值和同段相邻记录。先核对重置边界。预检还会检查单精度时间戳能否保留采样间隔。若单段过长，请在下一次实际任务重置后另起一段。不要修改原始时间戳来消除报错。

读取已有 Cobot RGB 文件时，须明确确认它采用控制更新后的稀疏采样。在工作台上选择该文件并勾选 Cobot 确认项，或用 `--legacy-post-update`。Panda 数据保持原始控制相位。

可选导出环境使用 LeRobot 0.3.3、PyTorch 2.6.0+cpu、torchvision 0.21.0+cpu、datasets 3.6。镜像和软件包必须与所在系统匹配。基础包不引入这些依赖。下面均使用空的输出目录名。

```text
s2h export runs/rgb --out runs/lerobot/handover
s2h export runs/crane --state-only --out runs/lerobot/crane-state
s2h export runs/both --task "Move the crane over two parts" --out runs/lerobot/crane
s2h export panda.hdf5 --out runs/lerobot/panda
s2h export cobot_rgb.hdf5 --legacy-post-update --out runs/lerobot/cobot
```

采样频率须为控制频率的整数分频，时间戳须等间隔。每次 `rec.new_segment()` 都会开始新的 LeRobot episode，保留原始采样行号、命令序号和每段起始时间。每段末尾如无下一条同段命令，就省略该观测。任何一段无法形成监督对时停止导出，并报告原因。可用 `s2h capture examples/isaac/usd_cameras.py --out runs/repeats -- --episodes 2` 录制两次独立动作，分别重置时钟与指令编号。

只导出状态时，对原始录制目录使用 `--state-only`。即使在线相机文件已单独存放，也能核验轨迹摘要、控制时钟和指令来源。要导出 RGB，请选择补图或合并完成的目录。

图像嵌入 Parquet 后，导出器会清除临时 PNG，再调用真实加载器读回图像。校验通过才发布数据集。CLI 使用临时缓存，Python 接口沿用宿主的 Hugging Face 缓存设置。估计磁盘用量时还需给中间文件留出空间。

查看 `s2h-source.json` 和 `s2h-proof.json`。每个采样点与同段内紧随其后的控制命令配对，段尾缺少下一条命令时跳过该行。双 Panda 示例的 100 个观测可导出 99 行，含 297 张原分辨率图像。桌面示例的 35 个观测可导出 34 行。两次采样之间的全频命令保存在源录制中。Cobot 兼容模式保留原始配对，训练前请核对控制相位。

OpenPI 数据边界另用 CPU 隔离环境验证。采用 [OpenPI 固定修订](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) 及其 [依赖声明](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/pyproject.toml) 中的 [LeRobot 修订](https://github.com/huggingface/lerobot/tree/0cf864870cf29f4738d3ade893e6fd13fbd7cdb5)。环境实测 JAX 0.5.3、Flax 0.10.2、torch 2.7.1+cpu、torchvision 0.22.1+cpu、NumPy 1.26.4、pyarrow 18.1。将源码放在两个独立目录并在各目录的 revision 文件写入实际修订号，确保当前解释器导入相应源码和 openpi-client。如需检查 Panda，另传 `--panda panda.hdf5 --panda-adapter adapter.py`。该文件应定义可无参构造的 OpenPI 变换 `PandaInputs` 和 `PandaOutputs`，会作为 Python 代码执行，只使用可信文件。

```text
python tools/check_openpi.py --revisions CHECKOUTS --root runs/lerobot --cobot cobot_rgb.hdf5
```

脚本依次运行数据加载、重排和输入输出变换，每个样本窗口 16 条动作。Cobot 的 12 个关节只在输入变换做一次差分，夹爪绝对量，adapt_to_pi=false。Panda OSC 无二次差分。检查 224×224 补边、32 维填充、任务、时间、三路图、臂序、逆变换和末帧掩码。训练前另行核对归一化统计和模型输入。
