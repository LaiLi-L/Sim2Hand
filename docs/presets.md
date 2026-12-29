# Starter presets

[简体中文](#预设方案) · [Install](../README.md#quick-start) · [Simulator versions](compatibility.md)

Select **Starter presets** on the Studio home screen. Edit the cameras and rates, review the generated command, then start. To share a configuration, download its JSON from Studio or the [project page](index.html#start).

| Name | Use it for | What you get |
| --- | --- | --- |
| `cpu-check` | Check your install | 180 controls and 60 state samples, with a report |
| `wrist` | MuJoCo puck push | 80 states, wrist and overview cameras |
| `flight-rig` | MuJoCo flight | 125 states, pilot, chase and overview cameras |
| `orbit-state` | MuJoCo control logging | Joint states and commands only |
| `policy` | [Gymnasium Reacher](toolkit.md#gymnasium) | Four episodes, two views, transitions and rewards |
| `panda-light` | Isaac Sim handover | Three views using one render product, ready for [training windows](windows.md#three-isaac-sim-views) |
| `desk-batch` | Isaac Sim gantry | Three small views rendered together after capture |
| `live-wrist` | Isaac Sim with a live camera | Left wrist RGB during capture, two views available for later rendering |

```bash
s2h launch --list
s2h launch --preset flight-rig --plan-only
s2h launch --preset flight-rig
s2h render runs/flight-rig --preset auto --width 160 --out runs/flight-rgb
s2h inspect runs/flight-rgb --html runs/flight.html
```

The first launch prints the plan. The second creates `runs/flight-rig`. Use `--root experiments --out flight-02` for another run. An exported recipe works the same way, for example `s2h launch s2h-flight-rig.json --plan-only`.

### Pick a rendering strategy

- **MuJoCo.** `--preset auto` groups views by resolution. Each group shares one renderer and restores the physical state once per timestamp. Repeated `--camera` arguments set the output order. Resizing preserves horizontal field of view.
- **Quick preview.** Use `s2h render runs/flight-rig --preset preview --width 160 --out runs/flight-preview` to check framing in MuJoCo. This limits shadow maps to 512 px, preserves the model's antialiasing and keeps the same camera and control IDs. Shadows can look softer. Use `auto` for the original lighting settings. The two modes have separate cache keys.
- **Isaac Sim.** `--preset serial` uses a separate process per camera. `reuse` shares a process and render product across matching resolutions. `auto` chooses parallel rendering for two or three views totalling up to 230,400 pixels, and reuse for larger jobs. This choice uses image sizes. Probe a scene to check actual GPU memory.
- **Capture and finish.** For a dedicated Isaac Sim job, `s2h demo --backend isaac --variant panda --preset compact --out runs/pass` writes the recording and `runs/pass/rgb` before closing Kit. Use `--preset batch` when all selected views fit together. Use a separate `s2h render` job to add views later.
- **Existing loops.** Keep sensors used for control or operator feedback live. A dedicated portable host can call `sim2hand.render_before_close(app, session, out, names=["high"])` after leaving `attach()` as the final operation on that world. This restores recorded poses and clears velocities. For a world you plan to keep stepping, use a separate worker. See [the example](../examples/isaac/mixed.py).

### Finish two views in the same Isaac session · 同一进程补渲染两个视角

```sh
s2h capture examples/isaac/mixed.py --out runs/pass -- --finish reuse --camera left --camera high
s2h validate runs/pass/rgb --html runs/pass/rgb/report.html
s2h windows runs/pass/rgb --image-history --out runs/pass-train
```

The script finishes recording before rendering the left wrist and overhead views.
Both share one render product. Open `runs/pass/rgb/report.html` to compare them.

示例先录制状态，再用同一渲染目标依次生成左腕和全景画面。
打开 `runs/pass/rgb/report.html` 对照两个视角。

## 预设方案

在 Studio 首页打开「预设方案」，选好参数后再启动。可直接运行上方命令，也可以从[项目主页](index.html#start)下载配置，在 Studio 中载入。默认输出到 `runs/方案名`，复用参数时用 `--root experiments --out flight-02` 指定新的目录。

- **入门**　`cpu-check` 使用合成轨迹检查安装和报告。
- **MuJoCo**　`wrist` 录制推物任务并注册腕部与全景机位。`flight-rig` 注册驾驶舱、跟随和全景三路相机。二者均可在采集完成后使用 `s2h render` 补图。`orbit-state` 只保留控制和关节状态。`policy` 运行四个 Reacher 回合，生成双视角图像与交互数据。
- **Isaac Sim**　`panda-light` 在同一个 Kit 进程内完成采集和逐路渲染，`desk-batch` 在采集结束后并行渲染三路小图。两者的结果都在录制目录下的 `rgb/`，可以直接[切分训练窗口](windows.md#three-isaac-sim-views)。`live-wrist` 保留左腕实时画面，其他机位可后续补图。
- **快速预览**　在 Studio 的渲染设置中选择「快速预览」，或执行 `s2h render runs/flight-rig --preset preview --width 160 --out runs/flight-preview`。MuJoCo 阴影贴图最大为 512 像素，阴影边缘可能变软。抗锯齿、机位、帧号和时间对齐方式保持不变。用 `auto` 可按原场景的画质渲染，缓存与预览分开。
- **选择机位**　在渲染命令中按输出顺序重复 `--camera`。用 `--width 160` 缩小图像并保持水平视场角。MuJoCo 的 `auto` 按分辨率分组，同一时刻只恢复一次状态。Isaac Sim 的 `auto` 对总像素不超过 230,400 的两到三路相机使用并行模式，其余采用复用模式。显存紧张时，先用[相机探测](preflight.md)实测。
- **接入现有程序**　策略、操作员或判定逻辑需要的相机应保留实时输入。在专用的可移植场景里，可以在退出 `attach()` 后调用 `render_before_close` 作为关闭前的最后一步。此操作会恢复位姿并清空速度。后续还需继续步进时，使用独立的 `s2h render` 进程。
