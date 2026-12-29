# Micrave

[简体中文](#桌面监控) · [Sim2Hand](../README.md)

![Micrave showing one minute of CPU activity, GPU activity and memory use](media/micrave.svg)

In Studio, go to **Diagnose → Micrave → Open Micrave**. A small window shows CPU, GPU and VRAM on the computer running Studio. It stays open when you close Studio. Press **Esc** in the monitor to quit. To set the device, scale or sampling interval at startup, launch it from a terminal.

```sh
micrave
micrave --device 0 --interval 2 --scale 1.2
```

Use **s2h micrave** or **python -m sim2hand.micrave** with the same options. The desktop window uses Tk from your Python distribution. If your Python build lacks Tk, use a Tk-enabled Python or the terminal commands below.

| Action | Desktop control | Key |
| --- | --- | --- |
| Move or minimize | Drag the title bar or graph. Use the native minimize button. | |
| Resize | Drag a window edge. The text and charts scale together. | + / − and 0 to reset |
| Keep above other apps | Toggle **Pinned** where supported. Start unpinned with **--no-pin**. | P |
| Change GPU | Choose the NVML index at the top left. Switching clears the graph. | D |
| Change refresh rate | Choose the seconds menu. The default is 1 s. | I |
| Quit | Close the window. | Esc |

The chart shows the last 60 seconds on a fixed 0–100% scale. Gaps indicate missing samples. The window keeps at most 241 readings in memory and writes no log. Set **--interval** between 0.25 and 10 seconds, or **--scale** between 0.8 and 2.5. Longer intervals reduce polling and can miss short peaks.

## Terminal and remote hosts

```sh
micrave --once
micrave --json
micrave --no-gpu --json
```

**--json** prints one snapshot and exits. Neither snapshot mode opens a window. CPU activity comes from two system counter readings about 200 ms apart. NVIDIA activity comes from the driver's own sampling period. JSON memory values use MiB. The window displays GiB.

CPU counters use Windows system times, Linux /proc/stat or macOS host statistics. GPU readings require NVIDIA's NVML driver library on Windows or Linux. With no NVML device the window shows CPU only. **--no-gpu** skips loading NVML entirely. Unsupported readings appear as a dash in the window and null in JSON. Check the **notes** array for details. An invalid explicit device index exits with status 2.

Readings cover the host and the selected device, including other processes. NVML indices may differ from CUDA-visible indices. Use the device name to check the selection. To estimate the cost of adding a camera, run a [scene probe](preflight.md).

## Monitor overhead

One 60-second run per mode on Windows 11, Python 3.11.14, RTX 4060 Laptop. Each run used a fresh Python process, a visible window and one sample per second. CPU time starts after a two-second warm-up. Memory includes the interpreter and the loaded drivers, measured at the end.

| Mode | Samples | CPU time | One logical core | Working set | Private memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU only | 60 | 0.328 s | 0.55% | 36.1 MiB | 18.8 MiB |
| CPU, GPU and VRAM | 60 | 0.469 s | 0.78% | 57.9 MiB | 38.3 MiB |

From the project directory, run either command to measure the window on your desktop. Each window closes automatically.

```sh
python tools/check_micrave.py --no-gpu
python tools/check_micrave.py
```

## 桌面监控

在 Studio 选择 **显存诊断 → Micrave · 桌面监控 → 打开 Micrave**。窗口在运行 Studio 的电脑上显示，关闭工作台后可继续使用。也可以在安装了 Sim2Hand 的终端运行 **micrave** 或 **s2h micrave**。

- 拖动标题栏或曲线移动窗口。拖动边缘缩放，按 **0** 恢复默认尺寸。点系统最小化按钮收起，按 **P** 切换置顶，按 **Esc** 退出。
- 点左上角或按 **D** 选择显卡。切换后清空曲线，防止不同设备的数据混在一起。点秒数或按 **I** 设置刷新间隔。默认每秒一次，**micrave --interval 2** 改为每两秒一次。
- 曲线覆盖最近 60 秒，纵轴为 0–100%。VRAM 显示已用显存和总显存。数值包含其他进程的占用，短时峰值可能漏采。NVML 的设备序号可能与 CUDA 环境中的序号不同。
- 没有 NVIDIA 驱动时仅显示 CPU。运行 **micrave --no-gpu** 可完全跳过显卡查询。没有桌面或缺少 Tk 时，使用 **micrave --once** 或 **micrave --json**。JSON 中的 **null** 表示读数缺失，可查看 **notes** 了解原因。

[本机开销测量](#monitor-overhead)用两个独立进程各运行 60 秒。默认每秒采样一次时，CPU、GPU 和显存三条曲线合计占用单个逻辑核心的 0.78%，结束时进程私有内存为 38.3 MiB。运行上方命令可在自己的电脑上测量。
