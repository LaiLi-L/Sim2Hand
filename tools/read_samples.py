"""用 NumPy 对齐视频帧、控制行和策略数据。只读取随附的两个样本目录。"""

from pathlib import Path
import csv
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recording(name):
    """按全局采样行配对，保留完整控制历史和各自的回合边界。"""
    root = ROOT / name
    video = root / "video"
    info = json.loads((video / "columns.json").read_bytes())
    if digest(root / "state" / "trajectory.hdf5") != info["source_sha256"]:
        raise ValueError(f"{name} 的状态文件与导出记录不一致")
    for item, expected in info["files"].items():
        path = (video / item).resolve()
        if path.parent != video or digest(path) != expected:
            raise ValueError(f"{name} 导出文件校验失败")
    with np.load(video / "trajectory.npz", allow_pickle=False) as data:
        rows = data["samples_source"].astype(np.int64)
        if np.any(rows < 0) or np.any(rows >= info["controls"]):
            raise ValueError("采样点缺少对应的控制行")
        np.testing.assert_array_equal(
            data["commands_segment"][rows], data["samples_segment"]
        )
        np.testing.assert_array_equal(data["commands_post_q"][rows], data["samples_q"])
        return dict(
            row=rows,
            episode=data["samples_segment"],
            time=data["samples_time"],
            before=data["commands_pre_q"][rows],
            action=data["commands_action"][rows],
            after=data["samples_q"],
        )


def handover():
    frames = recording("handover")
    # 同一个视频帧对应的是执行完该控制行时的姿态。每条指令推进两个物理步。
    i = 80
    print("Isaac Sim · 双臂交接")
    print(f"第 {i} 帧对应控制行 {frames['row'][i]}，仿真时间 {frames['time'][i]:.4f} s")
    print("左臂前 3 个关节的目标值 (rad)", frames["action"][i, :3])
    print("执行前", frames["before"][i, :3], "执行后", frames["after"][i, :3])

    with (ROOT / "handover/contacts/windows.csv").open(
        encoding="utf8", newline=""
    ) as f:
        windows = {
            w["participant_b"]: w
            for w in csv.DictReader(f)
            if w["participant_a"] == "Amber"
            and w["participant_b"] in ("L1", "L2", "R1", "R2")
        }
    if len(windows) != 4:
        raise ValueError("需要两只夹爪的四个接触通道")
    first = max(int(w["first_tick"]) for w in windows.values())
    last = min(int(w["last_tick"]) for w in windows.values())
    print(
        f"两只夹爪的四个接触通道同时激活于第 {first} 至 {last} 个物理步，共 {last - first + 1} 步"
    )


def reacher():
    frames = recording("reacher")
    print("\nMuJoCo · Reacher-v5")
    with np.load(ROOT / "reacher/transitions.npz", allow_pickle=False) as t:
        # 每条交互保存 step 前后的观测。按回合切分可避免把重置当成一次运动。
        np.testing.assert_array_equal(t["episode"][frames["row"]], frames["episode"])
        np.testing.assert_array_equal(t["action"][frames["row"]], frames["action"])
        for episode in np.unique(t["episode"]):
            mask = t["episode"] == episode
            np.testing.assert_allclose(
                t["next_observation"][mask][:-1], t["observation"][mask][1:]
            )
            print(
                f"回合 {episode}，{mask.sum()} 步，累计奖励 {t['reward'][mask].sum():.5f}"
            )
        print(
            "观测、动作、下一观测的形状",
            *(t[key].shape for key in ("observation", "action", "next_observation")),
        )

    with (ROOT / "reacher/path/path.csv").open(encoding="utf8", newline="") as f:
        points = list(csv.DictReader(f))
    xyz = np.array(
        [[float(p[field]) for field in ("x_m", "y_m", "z_m")] for p in points]
    )
    a, b = (np.flatnonzero(frames["episode"] == k) for k in (0, 1))
    ta, tb = frames["time"][a], frames["time"][b]
    np.testing.assert_allclose(ta - ta[0], tb - tb[0], atol=1e-7, rtol=0)
    gap = np.linalg.norm(xyz[a] - xyz[b], axis=1)
    k = int(np.argmax(gap))
    print(f"回合 0 与 1 最大间距 {gap[k] * 1000:.2f} mm，对应全局帧 {a[k]} 和 {b[k]}")


def check_windows(name, count, held_out, *, vision=False):
    """Rebuild the observation and action indices independently of Sim2Hand."""
    folder = ROOT / name
    sample = folder / ("vision" if vision else "windows") / "windows.npz"
    info = json.loads((sample.parent / "windows.json").read_bytes())
    if info["sha256"] != digest(sample):
        raise ValueError("Window file checksum mismatch")
    with (
        np.load(sample, allow_pickle=False) as data,
        np.load(folder / "video/trajectory.npz", allow_pickle=False) as take,
        np.load(
            folder
            / ("transitions.npz" if name == "reacher" else "video/trajectory.npz"),
            allow_pickle=False,
        ) as src,
    ):
        x = src["observation" if name == "reacher" else "commands_pre_q"]
        y = src["action" if name == "reacher" else "commands_action"]
        episode = src["episode" if name == "reacher" else "commands_segment"]
        frame = np.full(len(x), -1, dtype=np.int64)
        frame[take["samples_source"].astype(np.int64)] = np.arange(
            len(take["samples_source"])
        )
        if vision:
            recorded = take["samples_source"].astype(np.int64) + 1
            inputs = np.array(
                [
                    recorded[i - 2 : i + 1]
                    for i in range(2, len(recorded))
                    if recorded[i] + 7 < len(x)
                    and episode[recorded[i - 2] - 1] == episode[recorded[i] + 7]
                ]
            )
            centers = inputs[:, -1]
        else:
            centers = np.array(
                [i for i in range(2, len(x) - 7) if episode[i - 2] == episode[i + 7]]
            )
            inputs = centers[:, None] + np.arange(-2, 1)
        np.testing.assert_equal(len(centers), count)
        outputs = centers[:, None] + np.arange(8)
        np.testing.assert_array_equal(data["observation_row"], inputs)
        np.testing.assert_array_equal(data["action_row"], outputs)
        np.testing.assert_array_equal(data["observation"], x[inputs])
        np.testing.assert_array_equal(data["action"], y[outputs])
        np.testing.assert_array_equal(data["is_eval"], episode[centers] == held_out)
        previous = frame[inputs - 1]
        previous[(inputs == 0) | (episode[inputs - 1] != episode[inputs])] = -1
        np.testing.assert_array_equal(data["observation_frame"], previous)
        np.testing.assert_array_equal(data["action_frame"], frame[outputs])
        print(
            name,
            sample.parent.name,
            "train",
            info["train"],
            "evaluation",
            info["evaluation"],
        )


if __name__ == "__main__":
    handover()
    reacher()
    check_windows("reacher", 164, 3)
    check_windows("handover", 1191, -1)
    check_windows("reacher", 160, 3, vision=True)
    check_windows("handover", 296, -1, vision=True)
