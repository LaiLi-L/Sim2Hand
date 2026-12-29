# Train on control windows · 训练窗口

Start with a CPU recording. The first call previews the split. The second writes
`windows.npz` and `windows.json` to a new folder. No simulator or image decoder is needed.

先用 CPU 样例试跑。第一次调用只预览，第二次把数据和说明写入新目录，无需仿真器或图像解码器。

```sh
s2h demo --backend cpu --out runs/check
s2h windows runs/check
s2h windows runs/check --out runs/train
```

Use the [release samples](https://github.com/LaiLi-L/Sim2Hand/releases) to try
policy inputs and camera alignment. Run these commands from the extracted sample folder.

用发布包中的样本验证策略输入和相机帧对齐。以下命令在含 `reacher` 和 `handover` 的目录下执行。

```sh
s2h windows reacher/transitions.npz --history 3 --horizon 8 --holdout 3 --frames reacher/state --out reach
s2h windows handover/video/trajectory.npz --out arms
s2h windows reacher/transitions.npz --frames reacher/state --holdout 3 --image-history --out reach-frames
s2h windows handover/video/trajectory.npz --image-history --out arms-frames
```

| Source / 输入 | Observation / 观测 | Action / 动作 | Train / 训练 | Evaluation / 验证 |
| --- | --- | --- | ---: | ---: |
| Reacher policy | 164 × 3 × 10 | 164 × 8 × 2 | 123 | 41 |
| Reacher · `reacher/vision` | 160 × 3 × 10 | 160 × 8 × 2 | 120 | 40 |
| Isaac handover | 1191 × 3 × 18 | 1191 × 8 × 18 | 1191 | 0 |
| Isaac handover · `handover/vision` | 296 × 3 × 18 | 296 × 8 × 18 | 296 | 0 |

The `vision` folders contain numeric windows with a frame index for every input.
Open `index.html` to inspect them next to the camera clips.

`vision` 目录包含数值窗口和每个输入对应的帧号。打开 `index.html` 即可对照相机视频检查样本。

Reserve **whole episodes** with `--holdout 3`, `--holdout 1,3` or `--holdout 20%`.
With no holdout every window trains. Studio accepts the same values and lets you
move episodes between splits in the preview. Fit normalization on training rows only.

A percentage selects a fixed, reproducible subset of episodes that yield complete
windows. The count rounds to the nearest whole episode, with at least one in each
split. Window counts can differ between episodes. To reuse an exact split across
different window settings, pass the IDs in `windows.json` → `evaluation_episodes`.

用 `--holdout 3`、`--holdout 1,3` 或 `--holdout 20%` 按**完整回合**划分验证集。
省略时全部训练。Studio 支持同样的输入，也可以在预览中逐个调整回合归属。
仅用训练集估计归一化参数。

按比例划分时，工具会在能产生完整窗口的回合中按固定顺序抽取，回合数四舍五入，
两组至少各留一个。回合长度不同，窗口数占比也可能不同。更换窗口参数时，如需
沿用同一批验证回合，请显式传入 `windows.json` 中 `evaluation_episodes` 列出的编号。

```python
import numpy as np

with np.load("reach/windows.npz", allow_pickle=False) as batch:
    test = batch["is_eval"]
    x, y = batch["observation"], batch["action"]
    x_train, y_train = x[~test], y[~test]
    x_eval, y_eval = x[test], y[test]
    print(batch["observation_row"][0], batch["action_row"][0])
    frame = int(batch["observation_frame"][0, -1])
    if frame >= 0:
        print("Global pre-action sample", frame)
```

## Time and frames · 时序与图像

The example uses observations at rows `[0, 1, 2]` and actions at `[2, …, 9]`.
`episode` and `step` identify the first target. `observation_row` and `action_row`
are zero-based global control rows. Windows stop at resets, terminal flags, gaps
and discontinuous states. No padding or interpolation is applied.

首窗使用第 0 到 2 行观测，预测第 2 到 9 行动作。`episode` 与 `step` 标识首个目标，
两组 `*_row` 是从零开始的全局控制行。窗口不跨重置、终止、断档或状态跳变，不填充或插值。

| Array | What it indexes / 含义 |
| --- | --- |
| `observation_frame` | Previous continuous command’s post-step sample, if present. 上一条连续指令结束后的采样行，可用作当前输入。 |
| `action_frame` | Same command’s **post-step** sample. 当前指令执行后的采样行，不能作为执行前输入。 |

Both arrays use **global sample rows**. Skip `-1` before indexing. A sample
may have no saved images. For extracted JPEGs, use `images/<camera>/<row:06d>.jpg`.
For split videos, find the clip containing the row in `columns.json` → `mp4.clips`
and subtract its `start`. In the downloadable 15 Hz handover, sample 0 follows
control 3 and precedes control 4.

两个数组均指向**全局采样行**。索引前先排除 `-1`，否则会误取最后一帧。是否已保存图像取决于
渲染和导出结果。各视角的 JPEG 使用同一全局帧号。分段视频需在 `columns.json` 的 `mp4.clips`
中匹配片段，再减去起始行 `start`。下载包中的交接录像以 15 Hz 采样，第 0 帧
对应控制行 3 结束、控制行 4 开始的状态。

## Multi-camera histories · 多机位历史帧

For image policies, select **Use frame history** in Studio or add `--image-history`.
History now counts real frames. The horizon still counts control commands.
All commands between those frames must be continuous. With a 60 Hz controller
and 5 Hz sampling, the first three frames follow rows 11, 23 and 35.
Their pre-action observations are rows 12, 24 and 36. Targets start at 36.

视觉策略可在 Studio 选中「按相机帧取历史观测」，或使用 `--image-history`。
历史按实际帧数计，预测仍按控制步数计。中间任何一步不连续，该窗口都会被排除。
在 60 Hz 控制、5 Hz 采样下，前三帧分别来自第 11、23、35 行动作结束后的状态，
对应第 12、24、36 行的动作前观测。第一个预测目标是第 36 行动作。

```sh
python -m pip install ".[mujoco,gym]"
s2h launch --preset policy
s2h windows runs/policy/transitions.npz --frames runs/policy/rgb --holdout 3 --image-history --out runs/vision
```

```python
from sim2hand import iter_rgb_windows

for sample in iter_rgb_windows("runs/vision", "runs/policy/rgb", split="eval"):
    print(sample["episode"], sample["step"])
    print(sample["rgb"]["top"].shape, sample["rgb"]["detail"].shape)
    print(sample["observation"].shape, sample["action"].shape)
    break
```

These four Reacher episodes yield 120 training and 40 evaluation windows. Each
camera supplies a separate `uint8` array in time, height, width, channel order.
Use `names=["detail", "top"]` to choose cameras and order. The default split
is `"train"`. Use `"eval"` or `"all"` to read the other rows. The iterator verifies
the render and recording identity, reads the numeric archive one row at a time
and shares decoded frames across overlapping windows. It needs Pillow.

四个 Reacher 回合得到 120 个训练窗口和 40 个验证窗口。每路画面分别为
`uint8` 的「时间、高、宽、通道」数组。用 `names=["detail", "top"]` 选择顺序。
默认只读取训练集，`split="eval"` 读取验证集，`split="all"` 读取全部。
读取器先验证录制和渲染结果的对应关系，再按行读取数值并复用重叠帧。需要 Pillow。

For a joint-state policy, pass the recording or merged render directly to
`s2h windows`. Keep the matching render for `iter_rgb_windows`. A numeric
`trajectory.npz` alone contains no verified link to the rendered camera files.

关节状态策略可以把录制目录或合并后的渲染目录直接交给 `s2h windows`。
读取图像时请保留对应的渲染目录。仅有数值表 `trajectory.npz` 时，无法核实对应图像。

### Three Isaac Sim views

Run [`panda-light`](presets.md) once. If you already have the recording, start
with the second command. The 5 Hz cameras each supply 100 frames. Three input
frames and eight future controls give 97 complete windows in this 20-second run.

先运行一次 [`panda-light`](presets.md#预设方案)。已有录制时从第二条命令开始。
三路相机以 5 Hz 各采集 100 帧，取 3 帧历史和 8 步动作，可得到 97 个完整窗口。

```sh
s2h launch --preset panda-light
s2h windows runs/panda-light/rgb --history 3 --horizon 8 --image-history --out runs/panda-train
```

```python
from sim2hand import iter_rgb_windows

for sample in iter_rgb_windows("runs/panda-train", "runs/panda-light/rgb"):
    print(sample["observation_row"], sample["action_row"])
    for camera, images in sample["rgb"].items():
        print(camera, images.shape)  # (3, 240, 320, 3)
    break
```

## Choose the observation · 选择观测来源

- Recording directories and `s2h extract` tables use `commands/pre_q` and the submitted actions.
  录制目录与 `trajectory.npz` 使用指令前关节状态和实际提交的动作。
- Gymnasium transitions use policy observations. Goal tasks append achieved and desired goals.
  Single-episode Control Suite and robosuite inputs use the initial and subsequent
  `obs_*` fields in sorted key order. See `source.features` in `windows.json`.
  Gymnasium 使用策略观测，目标任务追加已达目标与期望目标。单回合 Control Suite 和 robosuite
  按键名排序拼接 `obs_*`，字段宽度见元数据。
- Pass `--frames` only with transitions and only for the **same run**.
  It checks every episode, step and action against a recording or extracted trajectory.
  Identical commands cannot prove scene identity. No neighboring files are auto-paired.
  仅为交互数据指定同一次录制的 `--frames`。工具逐行检查回合、步号和动作。
  相同动作无法证明场景相同，不会自动配对邻接文件。

Use `--json` for a machine-readable preview. Windows are compressed in batches.
NPZ inputs accept up to 256 numeric columns and 1 GiB uncompressed. For larger
recordings pass the recording directory directly. Keep the original files for frame lookup.

`--json` 可输出机器可读预览。工具分批压缩写出窗口，NPZ 输入限 256 个数值列、解压后 1 GiB。
较大的录制可直接使用录制目录。请保留原数据以便按索引读取图像。
