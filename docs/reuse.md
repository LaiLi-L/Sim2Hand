# Data and asset provenance

[Measured results](portable.md#portable-capture-benchmarks) · [数据接入](integration.md) · [CPU verification](study.md)

| Material | Source and scope |
| --- | --- |
| Starter scenes | `s2h init` writes editable Python and camera declarations. The pusher and the planar arm use primitive geometry. No downloaded robot asset is required. |
| Dual Panda recordings | The [handover script](handover.md#model) reads a separately installed Franka model. The release contains rendered examples, recorded arrays and measurements. Obtain the model locally to repeat the simulation. |
| MuJoCo demonstrations | [Gallery scripts](../examples/mujoco/gallery.py) run scripted controllers in robosuite. The videos show the resulting manipulation sequences. |
| CPU example | Synthetic observations for checking timing, segmentation and reports on CPU. |
| HDF5 import | Cobot and Panda profiles describe file layouts and action semantics. Supply your own compatible recordings. See [integration](integration.md) before choosing a control phase. |

The [MIT license](../LICENSE) covers Sim2Hand code. Simulators, robot descriptions, assets and optional packages retain their own terms. Check redistribution rights before sharing a scene bundle. A portable recording can include meshes, textures, task text and camera images.

## 数据与资产

入门场景由几何体生成。双 Panda 实验需要本机安装的模型。发行包包含示例图像、状态和测量数据，未打包仿真器、机器人模型或训练权重。CPU 示例只用于检查流程。对自有 HDF5 文件，先确认关节顺序、动作含义和控制相位。分享录制包前请检查场景、相机图像、任务文本与素材的授权。
