# Check cameras before starting Isaac Sim

[中文操作说明](#在启动前检查相机) · [Host integration](portable.md) · [Examples](../examples/README.md)

Run this CPU check before you create camera sensors. It reads one JSON file, leaves it untouched and does not import Kit, execute your host or allocate a RenderProduct.

```sh
s2h preflight examples/isaac/desk-cameras.json --mount left_tool --mount right_tool --input left
```

Here the left wrist feeds a controller. Keep that sensor running. The overhead and right wrist images can be rendered from a portable recording later.

| Report | What to do |
| --- | --- |
| Host inputs | Keep each policy, operator, safety or other online input in your existing control loop at its required rate. |
| Live training | For synchronous training images on a portable host, pass `isaac_app=app` to `attach`. Defer these views if training can wait. |
| Deferred | Skip creating these training sensors during capture. Run `s2h render` after recording. |

`--input` models an extra online requirement for this check only. Declare the actual consumers in your host before capture. Sim2Hand cannot free a sensor you already created. Every consumer except `training` and `offline` keeps a view live, even when the requested mode is deferred.

Use `--json` for automation. Exit code 0 means the supplied declarations passed, possibly with warnings. Exit code 2 means an invalid declaration or an unreadable file. The JSON report includes requested and effective modes under `cameras`, plus `conflicts` for views that must stay live. Check `ok` before using a plan.

## Use the same declarations in Python

```python
from sim2hand import Config
from sim2hand.adapters.isaac import pinhole
from sim2hand.preflight import preflight

camera_specs = [
    pinhole("table", [0, -1, 0.6], [0, 0, 0.1]),
    pinhole("tool", [0, -0.1, 0], [0, 0, 0], parent="pusher",
            consumers=["policy", "training"]),
]
config = Config(record_hz=10)
report = preflight(camera_specs, config=config, mounts=["pusher"],
                   control_hz=60, physics_dt=1 / 120,
                   up_axis="Z", meters_per_unit=1, features=["rigid"])
if not report["ok"]:
    raise ValueError(report["errors"])
print(report["host_inputs"], report["deferred"])  # ['tool'] ['table']
```

Pass the same views to `IsaacAdapter.from_scene(..., portable=True)` and the same config to `attach`. `mounts` lists final link names after aliasing. For multiple robots use names such as `left/hand`. Omit `mounts` for an unchecked registry or use `[]` to allow only world-mounted views. A dictionary supplies its keys.

## Inputs and limits

- `python -m sim2hand.preflight FILE.json` accepts the same flags as `s2h preflight`. Supply a [camera array](../examples/isaac/desk-cameras.json) or wrap it in an object with `cameras` and the optional Python keywords shown above. Supply `config` as an object. Repeat `--mount` and `--input` to list names.
- A built-in Isaac collection recipe such as [one-live.json](../examples/isaac/one-live.json) provides its variant, width and configuration. The check covers camera planning and sampling rate only. The built-in collector records the effective live views. Output location, storage and runtime checks happen separately.
- Portable capture expects 1–16 views on a metre-scale, Z-up stage. `features` is an optional list of declared scene categories. Use `rigid`, `articulation`, `static` or `visual` for independent registered visual props. Cloth, fluids, animated material state and unrecognized categories fall outside this check's supported set. Omitted properties remain unchecked.
- For pinholes, use a centered lens, square pixels and `[width, height]` from 16 to 8192 per side. Give `offset` and `look_at` in metres in the parent's frame. `up` must be independent of the viewing direction. For [USD cameras](../examples/isaac/usd_cameras.py) supply `id`, `prim`, `resolution` and optionally `mode` and `consumers`. Only Kit can confirm the actual camera, lens, aspect ratio and mounting link.
- `preflight([], backend="mujoco", physics_dt=0.002, control_hz=50)` checks timing for the state-only MuJoCo adapter. The model, controls and joint layout still require an initialized host.

The check cannot establish scene coverage, image quality, available VRAM or whether an episode will render. To check an actual scene, run a trusted host through [the scene probe](portable.md#try-the-full-path). That step starts Kit.

## 在启动前检查相机

在创建传感器之前运行文首命令。示例中左腕相机是控制输入，宿主要继续按控制所需频率供图。俯视和右腕相机只用于训练，可以在采集时跳过创建这两路传感器，录制结束后再补图。已创建的传感器不会被自动释放。

- `--input left` 仅模拟这次检查中的在线需求。实际录制前，请在相机的 `consumers` 或对应的 `Config` 中声明所有用途。除 `training` 和 `offline` 外，其他用途都会保留实时输入。
- `--mount` 可重复指定挂点，使用别名替换后的名称。多机械臂可写 `left/hand`。省略挂点时会提示尚未核对，传入空列表则仅接受世界坐标系下的相机。
- `--json` 输出检查结果。返回码 0 表示所提供的声明通过检查，仍需查看警告。返回码 2 表示文件或声明有错误。先看 `errors`，再看 `conflicts` 中哪些相机因在线用途无法延后。
- 此过程只读配置，不加载 USD、不执行宿主代码、不测显存。确认真实场景时，请使用可信脚本运行 [场景探测](portable.md#try-the-full-path)。MuJoCo 通用适配器仅录制状态与指令，请传空相机列表。
