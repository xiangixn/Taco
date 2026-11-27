---
name: taberox-assemble-replay-data
description: 批量将 Tacumi 录制数据转换为 Tabero_X 回放所用的 assembled HDF5，适用于时间戳对齐、动作转换和夹爪二值化。
---

# 批量组装 Replay 数据

从仓库根目录运行。转换器按 Pick and Place 的任务目录名区分 Firm 和 Gentle；每个选中任务至少需要一个匹配 `*/episode_0000.hdf5` 的源文件。原始采集数据需单独准备。仓库的 `benchmarks/datasets/realworld/assembled_hdf5/` 已含 180 个组装文件，可直接用于回放。

```bash
python scripts/tools/data/convert_hdf5_real2sim.py \
  --dataset-root benchmarks/datasets/realworld/pick_and_place \
  --action-type eef \
  --target-hz 5 \
  --task-suite pick_and_place \
  --output-root benchmarks/datasets/realworld/assembled_hdf5
```

## 任务映射

| 物体 | Firm 源目录 → 任务 ID | Gentle 源目录 → 任务 ID |
| --- | --- | --- |
| 维他奶 | `taskmilkf` → 0 | `taskmilkg` → 1 |
| 可口可乐 | `taskcolof` → 2 | `taskcolog` → 3 |
| 饼干 | `taskcookief` → 4 | `taskcookieg` → 5 |

省略 `--task` 会处理全部六组。只准备了轻抓可乐数据时传 `--task colog`。接入新数据集时，按采集记录更新 `scripts/tools/data/convert_hdf5_real2sim.py` 的 `TASK_EPISODE_DIRS`。

## 动作与时钟

| `--action-type` | 输入 | 每行动作 |
|---|---|---|
| `eef` | xArm EEF 反馈（毫米、度）。沿姿态旋转 link7 到 EEF 的局部偏移 `[0, 0, 0.232]` 米，再加到位置上 | XYZ 米、Euler XYZ 弧度、夹爪，共 7 维 |
| `vr`、`vrd` | VR 位姿，`--vrd-pose-mode` 选择绝对或相对 | EEF 位姿加夹爪，共 7 维 |
| `joint` | xArm 7 个关节角，度转弧度 | 关节角加夹爪，共 8 维 |

转换器优先按 `timestamps/images/third_camera` 的时间范围建立固定频率时间线。缺少该流时使用动作流时间戳。机械臂和夹爪分别按自己的时间戳取最近的原始样本。动作、夹爪及存在的相机时间戳须非空、有限且严格递增。脚本先预检整个选中批次，再写入输出。

- VR 数据先确认保存的是绝对位姿还是相对变化量，通过 `--vrd-pose-mode absolute|relative` 选择。相对模式从第一帧 xArm EEF 反馈起算，有该反馈时先核对起点。要显式指定 VR 来源，用 `--vrd-dataset-key action` 或 `--vrd-dataset-key observations/qpos`。
- Pick and Place 原始轨迹的夹爪读数大于 1.0 rad 写入 `-1`（闭合），其余写入 `0`（张开）。换采集设备时先对照已知张开、夹住物体时的读数，按两组数据调整 `GRIPPER_RAW_CLOSE_THRESHOLD`，再检查轨迹里的开合切换。
- assembled HDF5 保存回放动作和来源元数据。相机、触觉和力在 Isaac 回放时重新采集。

## 核对源数据字段

换数据集时，在 `TASK_EPISODE_DIRS` 中为每组填写 `--task` 名称、目标 task ID 和相对 `--dataset-root` 的 HDF5 glob。Firm/Gentle 按实际采集记录填写。对本批先核对每个有效目录和文件数，再运行组装。

| 流 | 原始数据键 | 时间戳键 |
|---|---|---|
| EEF | `observations/xarm_eef_pose` | `timestamps/xarm_eef` |
| 关节 | `observations/xarm_joint_state` | `timestamps/xarm_joint` |
| VR | `action` 或 `observations/qpos` | `timestamps/trajectory`、`timestamps/vrd`、`timestamps/qpos` 中匹配的流 |
| 夹爪 | `observations/gripper_position` 或 `observations/gripper` | `timestamps/gripper` 或 `timestamps/gripper_position` |

每个流的时间戳数应等于样本数。出现缺失、反序、重复或非有限时间戳时查原始采集或同步过程，修正后重新组装。若动作流起止时间比主时间线短，最近邻会在两端重复最早或最晚的样本，检查这段是否本来就在停顿。VR 相对模式还要核对第一帧反馈是否正确，缺少反馈时实现以零位姿起算。

## 验收

- 在 `/data` 的 `env_args` 核对 task ID 和指令，在 `/data/demo_0/actions` 核对行数、维度、`float32`、数值有限性及开合计数。动作属性记录 `action_type`、`source_hdf5`、`target_hz` 和对齐元数据。
- 录制时长按 `行数 / target_hz` 估算。5 Hz 下 200 步约为 40 秒。超过 200 步时标出并保留全部动作。检查采样空洞时，比较主时间线与各源流的起止时间，并看最近邻时间差的最大值和第 95 百分位。
- 核对日志中的成功数与各任务输入文件数。新批次用独立的 `--output-root`；已有同名文件需要 `--overwrite`。回放时 EEF/VR 用 `--action_type eef`，关节轨迹用 `--action_type joint`。按[回放时间预检](../taberox-run-replay/SKILL.md#时间预检)核对仿真与录制时长。

下面只读检查一个 assembled 文件。将 `ASSEMBLED_HDF5` 设为该文件路径。批量抽检时逐个遍历选中任务的输出文件，把异常时长或对齐范围单独记下来。

```bash
python - "$ASSEMBLED_HDF5" <<'PY'
import json
import sys

import h5py
import numpy as np

with h5py.File(sys.argv[1], "r") as source:
    data = source["data"]
    task = json.loads(data.attrs["env_args"])
    action = data["demo_0/actions"]
    values = action[:]
    mode = action.attrs["action_type"]
    hz = float(action.attrs["target_hz"])
    assert values.ndim == 2 and values.shape[1] == (8 if mode == "joint" else 7)
    assert values.shape[0] > 0 and values.dtype == np.float32
    assert np.isfinite(values).all() and np.isfinite(hz) and hz > 0
    assert np.isin(values[:, -1], (0.0, -1.0)).all()
    print("task:", task.get("task_id"), task.get("language_instruction"))
    print("source:", action.attrs["source_hdf5"])
    print("mode, shape, Hz, seconds:", mode, values.shape, hz, len(values) / hz)
    print("clock:", action.attrs["master_name"])
    print("arm, gripper samples:", action.attrs["source_samples"], action.attrs["gripper_samples"])
    print("closed, open:", (values[:, -1] < 0).sum(), (values[:, -1] == 0).sum())
PY
```

验收结果保留 task ID、Firm/Gentle 来源、输入与输出路径、动作维度和频率。组装文件以采集组和 episode 目录参与命名，同一组里保持 episode 目录名唯一。
