# RealWorld Replay 数据规范（`replay_realworld.py`）

本文档说明 [Taco](https://tacinf.github.io/#taco) 的真机轨迹如何通过 `scripts/tools/replay/replay_realworld.py` 在任务对齐的场景中回放和重采集。用于配对评测和混合数据后训练的数据集见[仓库首页](../README.md#taco-datasets-and-checkpoints)。

## 0. 总体说明

- 本文档中的 HDF5 格式适用于：对原始数据进行转换后的**同步数据**。
- 该数据在回放时**不依赖视觉图像输入**（包括第三人称相机、腕部相机、左右指触觉传感器图像），仅依赖机械臂本体信息与夹爪信息执行回放。
- 指标评估侧需要额外使用**六维力**与 **marker motion** 做量化测试。
- 回放完成后，通常会产出两类结果：
  - `replayed_demos`（回放后导出的 HDF5）
  - 仿真中的视觉数据（四组图像流）
- 后处理流程建议：将 replay 后数据通过 convert 脚本转换为 **LeRobot** 标准格式，用于统一训练/评估管线。

## 1. 适用范围

- 脚本：`scripts/tools/replay/replay_realworld.py`
- 任务域：realworld
- 任务集合（`--task_suite`）：
  - `pick_and_place`（从 [pick_and_place.json](../benchmarks/datasets/realworld/config/pick_and_place.json) 读取场景和入篮目标。任务 0/1 对应维他奶、2/3 对应可乐、4/5 对应饼干，每组依次为 Firm/Gentle。）
  - `real_plus` 的试管插架使用 [real_plus.json](../benchmarks/datasets/realworld/config/real_plus.json) 中的任务 3，任务 0 至 2 仅保留真机录制信息。
  - 入篮判定将目标物体的根位置变换到篮子坐标系，再检查是否落在篮内的 `placement_xy_bounds`。边界以缩放后的篮子 USD 内壁为准，沿篮子本地 X 轴为 `(-0.132, 0.125) m`，沿本地 Y 轴为 `(-0.047, 0.047) m`。各任务的高度和其他物体位姿限制仍同时生效。
  - 入篮 HDF5、视频目录和回放清单使用 `pick_and_place_task{task_id}_*` 前缀。独立抓取场景和增强试验配置使用 `gentle_grasp`。

---

## 2. 数据目录与环境变量

### 输入目录

- 回放模式（不带 `--dump_data`）：
  - 从 `REPLAYED_DEMOS_DIR` 读取输入 HDF5
- 重采集模式（带 `--dump_data`）：
  - 从 `HDF5_TRAJ_SOURCE_DIR` 读取输入 HDF5

### 输出目录

- `--dump_data` 时输出到：
  - `--output_file`（显式指定时优先）
  - 否则 `OUTPUT_REPLAYED_DEMOS_DIR`（自动命名）
- 只传 `--task_suite pick_and_place` 时，按 JSON 清单批量回放。可以加 `--assembled_dir DIR --task_ids 0 1 2` 指定来源和任务子集。
- `--limit_per_task 1` 为每个选中的任务读取排序后的第一个匹配 HDF5 文件。默认值 `0` 表示读取所有匹配文件。
- 批量回放默认在 `benchmarks/datasets/replay/replay_<YYYYMMDD_HHMMSS>/` 下写入 `replayed_demos/` 和启用后的 `video_datasets/`、`force_plot_datasets/`。输出目录参数或对应环境变量可以覆盖这些默认值。

### 触觉与力

xArm UMI 默认启用 [Xense 视触觉仿真](tactile.md)。在上述入篮和试管任务中，20 Hz 绝对末端位姿与二值夹爪指令的回放会自动估计左右指的 SDK 等效力。导出 HDF5 时，`obs/gripper_sdk_force_estimate_N` 的形状为 `(T, 1, 2, 3)`，`obs/physx_pad_force_N` 的形状为 `(T, 2, 3)`。两者的最后两维依次是左右指和 XYZ。标准 LeRobot 转换优先读取估计值，保留物理力可选 `--force-alignment raw`。

### 视频目录（可选）

- 传入 `--video` 且没有指定相机或传感器列表时，默认保存第三视角、腕部相机和左右指 `tactile_rgb`。

- 单任务直接运行时，带 `--video` 需设置 `OUTPUT_REPLAYED_VIDEOS_DIR`。批量模式会把视频目录传给回放进程。

---

## 3. 文件命名规范

脚本按 `(task_suite, task_id)` 自动解析文件时，匹配模式为：

`{task_suite}_task{task_id}_*_demo.hdf5`

示例：

- `pick_and_place_task0_seed0_demo.hdf5`

> 注意：`pick_and_place_task0_demo.hdf5` 不满足该模式（缺少 `_*_` 部分），会导致自动解析失败。

---

## 4. HDF5 结构要求

必须包含以下结构（最小可用）：

```text
/
└── data (Group)
    ├── attrs["env_args"]         # 必须，IsaacLab dataset handler 依赖
    ├── demo_0 (Group)            # 至少一个
    │   ├── actions (Dataset)     # 必须，形状 (T, 7)，dtype 建议 float32
    │   └── initial_state (...)   # 可选，建议保留
    ├── demo_1
    └── ...
```

关键点：

- 数据键名必须是 `actions`（不是 `action`）
- `data` 组必须有属性 `env_args`
- `demo_x` 至少有一条（如 `demo_0`）

### `env_args` 示例

`env_args` 是挂在 `data` 组上的 **JSON 字符串**。  
来自当前可用的 `libero` 样例（真实值）：

```json
{"env_name": "libero_10_0_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket", "type": 2}
```

在 realworld 数据里可使用同结构的最小模板（推荐）：

```json
{"env_name": "Isaac-RealWorld-PickAndPlace-XarmUmi-IK-Camera-Tactile-v0", "type": 2}
```

说明：

- `env_name`：用于加载入篮环境的 Isaac 环境 ID。迁移过的回放可用 `recorded_env_name` 查阅原始录制环境。
- `type`：整数；当前工程中可运行样例使用 `2`
- 存储位置必须是：`data.attrs["env_args"]`

---

## 5. `actions` 语义（当前脚本约定）

`actions` 每一帧是 7 维：

`[x, y, z, roll, pitch, yaw, gripper]`

- `x, y, z`：末端位置
- `roll, pitch, yaw`：欧拉角（XYZ）
- `gripper`：夹爪开合度

脚本执行时会将 7D 转换为 IK 环境需要的 8D：

`[x, y, z, qw, qx, qy, qz, gripper]`

---

## 6. 最小运行示例

### 6.1 仅回放（从 replayed 目录读取）

```bash
source scripts/tools/replay/set_replay_env.sh realworld benchmarks/datasets/replay/replay

python scripts/tools/replay/replay_realworld.py \
  --task_suite pick_and_place \
  --task_id 0 \
  --replay_source replayed \
  --headless
```

### 6.2 回放并重采集（从 assembled 读取，导出 replayed）

```bash
python scripts/tools/replay/replay_realworld.py \
  --task_suite pick_and_place \
  --task_ids 0 --limit_per_task 1
```

---

## 7. 常见失败原因（排查优先级）

1. **文件名不匹配**  
   未满足 `{suite}_task{id}_*_demo.hdf5`

2. **缺少 `env_args`**  
   `data.attrs["env_args"]` 不存在，`HDF5DatasetFileHandler` 会报错

3. **键名错误**  
   使用了 `action` 而不是 `actions`

4. **动作维度不对**  
   `actions.shape[1]` 不是 7

---

## 8. 时序对齐注意事项

构造训练/回放样本时，必须保证状态和动作的时间对齐方式一致：

- `state`（观测）使用**上一帧**的位置/状态（`t-1`）
- `action`（动作）使用**当前帧**的位置/动作（`t`）

可简记为：`state_{t-1} -> action_t`。  
若把二者都取同一帧，通常会造成“看起来能跑但策略学习效果差”或 replay 行为偏移。

---

## 9. 帧率注意事项

- 入篮回放默认按 **20 Hz** 推进仿真，每个仿真步执行一条输入动作，视频按 **20 fps** 导出。
- 原始轨迹的采样率与仿真步频分别定义。例如，输入 HDF5 以 **5 Hz** 采样时，回放仍按每步一条动作执行。转换 LeRobot 数据时，`--fps` 应与实际导出的回放视频帧率一致。
