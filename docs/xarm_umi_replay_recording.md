# xarm_umi 的 LIBERO 数据录制说明

本文介绍 `replay_libero.py`。牛奶、可乐、饼干盒和试管的 RealWorld 回放及默认触觉配置见 [Xense 视触觉仿真](tactile.md)。

## 一、Franka 录制流程梳理（replay_libero.py）

### 1. 命令行与数据流

你之前的 Franka 指令：

```bash
python scripts/tools/replay/replay_libero.py \
  --task Isaac-Libero-Franka-Replay-Camera-Tactile-v0 \
  --task_suite libero_object \
  --dump_data \
  --recorder_type 7dpf \
  --video
```

**程序逻辑概要：**

1. **task_suite / task_id**  
   - 若只给 `--task_suite libero_object` 且未给 `--task_id`，脚本会对该 suite 下所有 task_id 逐个起子进程跑（见 164–298 行）。  
   - 单次运行会归一化为一个 suite + 一个 task_id（300–302 行）。

2. **输入 HDF5（dump_data=True 时）**  
   - `setup_task_objects(task_suite, task_id)` 设置 `TASK_SUITE` / `TASK_ID` 等。  
   - `resolve_input_hdf5(..., prefer='assembled')` 从 **HDF5_TRAJ_SOURCE_DIR** 按模式  
     `{task_suite}_task{task_id}_*_demo.hdf5` 解析一个 HDF5，**与 --task 的机器人类型无关**。  
   - 即：输入文件路径只由 task_suite / task_id 决定，不区分 Franka / xarm_umi。

3. **输出 HDF5**  
   - 未指定 `--output_file` 时，必须设置 **OUTPUT_REPLAYED_DEMOS_DIR**。  
   - 输出文件名由输入文件名派生：`*_demo.hdf5` → `*_replayed_demo.hdf5`。

4. **--task（env）**  
   - 用 `parse_env_cfg(args_cli.task)` 创建 env。  
   - Replay-Camera-Tactile 使用 **JointPosition** arm + **AbsBinaryJointPosition** gripper，action 为 **9D 关节空间**（7 臂 + 2 指）。  
   - 从 HDF5 读出的 `get_next_action()` 会直接 `env.step(actions)`，因此 **输入 HDF5 里的 actions 必须是该 env 的 9D 关节空间**，且关节顺序与当前机器人一致。

5. **--recorder_type 7dpf**  
   - 使用 `AbsEEFPoseAxisAngleAbsGripperWithForceActionStateRecorderManagerCfg`。  
   - 每步从 `obs_buf["policy"]` 读：`eef_pose`、`gripper_pos`、`gripper_net_force`。  
   - 写出 **13D actions**：pos(3) + axis-angle(3) + abs_gripper(1) + left_force(3) + right_force(3)。

6. **--video**  
   - 若 task 名包含 `"Tactile"`，会自动补全：  
     `camera_view_list = ["agentview", "eye_in_hand"]`，  
     `tactile_sensor_list = ["xense_left", "xense_right"]`（xarm_umi）或 `["gsmini_left", "gsmini_right"]`（Franka）。  
   - 会用到 `env.scene.sensors["agentview_cam"]`、`eye_in_hand_cam` 及触觉传感器（xarm_umi: xense_left/xense_right，Franka: gsmini_left/gsmini_right）。  
   - 需要设置 **OUTPUT_REPLAYED_VIDEOS_DIR**。

7. **7dpf 力统计**  
   - 脚本会缓存每步的 `gripper_net_force`，在每条成功 demo 后打印 squeeze_mean / external_mean（458–469、662–670、778–789、998 行等）。

---

## 二、xarm_umi 代码与流程兼容性

### 0. 环境命名（与 Franka 对齐）

- **Replay 系列**：关节控制（9D），仅 `Isaac-Libero-XarmUmi-Replay-Camera-Tactile-v0`。
- **IK 系列**：末端位姿控制（8D），键盘控制、录制、以及从 obs 构建 8D 的回放均用 `Isaac-Libero-XarmUmi-IK-Camera-Tactile-v0`。

### 1. 观测与 7dpf 录制

- **TactileForceAndMotionPolicyCfgXarmUmi** 提供：  
  `eef_pose`、`gripper_pos`、`arm_joint_pos`（xarm_arm_joint_pos）、`gripper_marker_motion`、`gripper_net_force`。  
- **Recorder** 只依赖 `eef_pose`、`gripper_pos`、`gripper_net_force`，与 Franka 一致，因此 **7dpf 在 xarm_umi 上可用**。

### 2. 触觉视频

- **JointPositionTactileXarmUmiLiberoCameraEnvCfg** 在 scene 中注册了 `xense_left`、`xense_right`（UMI XENSE 传感器）。  
- 脚本里 `save_tactile_images` 使用 `env.scene.sensors[tac_sensor]`，**触觉视频逻辑无需改**。

### 3. 相机

- xarm_umi camera env 提供 `agentview_cam`、`eye_in_hand_cam`（挂在 `link7` 等），名称与 Franka 一致，**相机录制逻辑无需改**。

### 4. 输入 HDF5 的 action 维度

- **关节空间 Replay**（`Isaac-Libero-XarmUmi-Replay-Camera-Tactile-v0`）：action 为 **9D 关节空间**（7 臂 + 2 夹爪）。  
  **输入 HDF5 中的 actions 必须是 xarm_umi 的 9D 关节空间**（joint1..7, right_grip_joint, left_grip_joint），且来源轨迹应为 xarm_umi 采集。

- **末端位姿+夹爪（IK）**（`Isaac-Libero-XarmUmi-IK-Camera-Tactile-v0`）：  
  action 为 **8D**（末端位姿 7D quat + 夹爪 1D）。**Assembled 中 actions 为关节空间**，回放时**必须用观测 obs**（`eef_pose` + `gripper_pos`）构建 8D，脚本会自动从 `episode.data["obs"]` 生成 8D 动作序列；若为 replayed 的 7D 则再转 8D。用 IK 驱动 xarm_umi 末端、对称夹爪映射驱动两指。

### 5. 触觉 USD 依赖

- **Isaac-Libero-XarmUmi-Replay-Camera-Tactile-v0** 使用 **XARM_UMI_LIBERO_HIGH_PD_WITH_XENSE_CFG**，会加载  
  `Robots/xarm_umi/xarm_umi.usd`（机械臂与传感器在同一 USD）。  
- 你已在替换后的 URDF/USD 中加入相机与 pad 的 link/prim；代码已按 **xarm_umi.urdf** 的 link 名配置 prim 路径：  
  `Robot/left_tactile_camera_link`、`Robot/right_tactile_camera_link`、`Robot/left_tactile_pad`、`Robot/right_tactile_pad`。  
  若你的 USD 由该 URDF 导出且采用默认 articulation 根命名，则无需再改；否则在 `xarm_umi_tactile_libero_env_cfg.py` 中修改 `prim_path` 以匹配实际 USD 结构。

---

## 三、xarm_umi 数据录制命令

在 **输入 HDF5 已是 xarm_umi 兼容（9D joint-space）** 且 **已配置 xarm_umi 触觉 USD**（机械臂+传感器同一文件）的前提下，使用：

```bash
# 环境变量（与 Franka 相同逻辑，可按需改为 xarm_umi 专用目录）
export HDF5_TRAJ_SOURCE_DIR=/path/to/libero/assembled_hdf5    # 存放 libero_object_task*_*_demo.hdf5（xarm_umi 关节空间）
export OUTPUT_REPLAYED_DEMOS_DIR=/path/to/output/replayed_demos
export OUTPUT_REPLAYED_VIDEOS_DIR=/path/to/output/video_datasets

# 单次运行：指定 task_suite + task_id（与 Franka 一致）
python scripts/tools/replay/replay_libero.py \
  --task Isaac-Libero-XarmUmi-Replay-Camera-Tactile-v0 \
  --task_suite libero_object \
  --task_id 0 \
  --dump_data \
  --recorder_type 7dpf \
  --video
```

**与 Franka 的对应关系：**

| 项目           | Franka 原命令 | xarm_umi 命令 |
|----------------|----------------|----------------|
| --task         | Isaac-Libero-Franka-Replay-Camera-Tactile-v0 | Isaac-Libero-XarmUmi-Replay-Camera-Tactile-v0 |
| --task_suite   | libero_object  | libero_object（不变） |
| --task_id      | 可选           | 可选，同上 |
| --dump_data    | 是             | 是 |
| --recorder_type| 7dpf           | 7dpf |
| --video        | 是             | 是 |

**不写 --task_id 且只写一个 task_suite 时**，脚本会为该 suite 下所有 task 逐个起子进程（和 Franka 一样），例如：

```bash
python scripts/tools/replay/replay_libero.py \
  --task Isaac-Libero-XarmUmi-Replay-Camera-Tactile-v0 \
  --task_suite libero_object \
  --dump_data \
  --recorder_type 7dpf \
  --video
```

此时会遍历 libero_object 的全部 task_id，每个 task 的输入仍为 `HDF5_TRAJ_SOURCE_DIR` 下的 `libero_object_task{N}_*_demo.hdf5`。

---

### 共用 assembled HDF5（末端位姿+夹爪回放，用 IK 环境）

Assembled HDF5 中 **actions 为关节空间**（如 9D），**无力**；力相关动作是后续用 **replay_libero 的 7dpf 模式重新录制** 时写入的。用 IK 环境回放时**必须用 assembled 的观测 obs**（`eef_pose` + `gripper_pos`）构建 8D 动作，不能直接用 actions。

若希望用 **assembled** 在 xarm_umi 上做末端+夹爪回放：

- 使用任务 **`Isaac-Libero-XarmUmi-IK-Camera-Tactile-v0`**。  
- 输入 HDF5 为 **assembled**，且需包含 **obs**（`obs/eef_pose`、`obs/gripper_pos`）。脚本从 obs 构建 8D（pos + quat + gripper），用 **IK** 驱动 xarm_umi 臂、**对称夹爪** 映射驱动两指。  
- 环境变量与 Franka 一致：`HDF5_TRAJ_SOURCE_DIR` 指向 assembled 目录即可。

示例：

```bash
export HDF5_TRAJ_SOURCE_DIR=/path/to/franka/assembled_hdf5
export OUTPUT_REPLAYED_DEMOS_DIR=/path/to/output/replayed_demos
export OUTPUT_REPLAYED_VIDEOS_DIR=/path/to/output/video_datasets

python scripts/tools/replay/replay_libero.py \
  --task Isaac-Libero-XarmUmi-IK-Camera-Tactile-v0 \
  --task_suite libero_object \
  --task_id 0 \
  --dump_data \
  --recorder_type 7dpf \
  --video
```

**注意**：IK 环境使用 assembled 时从 **obs**（eef_pose + gripper_pos）构建 8D，不直接使用 actions；assembled 需包含 obs 组。

---

## 四、注意事项（严格参数、不兼容错误输入）

1. **输入数据必须为 xarm_umi**  
   - 用于 Replay 的 HDF5 中 actions 必须是 **xarm_umi 的 9D 关节空间**。  
   - 不要用 Franka 的 assembled HDF5 给 xarm_umi Replay env 用（关节名、顺序与数值含义不同，见第六节）。

2. **触觉 env 依赖 xarm_umi USD**  
   - 使用 **xarm_umi/xarm_umi.usd**（机械臂与传感器在同一文件），其中需包含触觉 prim：  
     `Robot/left_tactile_camera_link`、`right_tactile_camera_link`、`Robot/left_tactile_pad`、`right_tactile_pad`。

3. **目录建议**  
   - 若 Franka 与 xarm_umi 数据分开存，可为 xarm_umi 单独设：  
     `HDF5_TRAJ_SOURCE_DIR=/path/to/xarm_umi/assembled_hdf5`，  
     `OUTPUT_REPLAYED_DEMOS_DIR=/path/to/xarm_umi/replayed_demos`，  
     再执行上述命令。

---

## 五、触觉 prim / link 对照：Franka GelSight vs xarm_umi XENSE

### 1. 原 Franka + GelSight Mini 使用的 prim（均在 Franka_gsmini USD 下）

代码里引用的是 **`{ENV_REGEX_NS}/Robot/` 下的 prim 名**，不是 URDF link 名。Franka 的 URDF 本身也没有这些名字，它们是在 **Franka_gsmini 的 USD** 里为触觉传感器单独建的。

| 用途 | prim 路径（相对 Robot） | 说明 |
|------|-------------------------|------|
| 左相机挂载 | `gelsight_mini_case_left` | 触觉传感器挂在此 prim，内部会在此下创建 `/Camera` 子 prim |
| 左 gelpad 跟踪 | `gelpad_left` | FrameTransformer / marker motion 跟踪此 prim 的位姿 |
| 右相机挂载 | `gelsight_mini_case_right` | 同上 |
| 右 gelpad 跟踪 | `gelpad_right` | 同上 |
| 接触力（夹爪） | `panda_.*finger`（即 `panda_leftfinger` / `panda_rightfinger`） | Contact 传感器绑在手指 link 上，用于 `gripper_net_force` |

即：**原 GelSight 有 4 个触觉相关 prim**（`gelsight_mini_case_left/right`、`gelpad_left/right`），外加 Franka 自带的 `panda_leftfinger` / `panda_rightfinger` 用于接触力。

### 2. xarm_umi + XENSE 当前配置期望的 prim（与 xarm_umi.urdf 一致）

xarm_umi.urdf 中已定义触觉相机与 pad 的 link，URDF 转 USD 后这些 link 通常成为 articulation 根（Robot）下的 prim。配置使用的路径与 URDF link 名一致：

| 用途 | prim 路径（相对 Robot） | 说明 |
|------|-------------------------|------|
| 左相机挂载 | `left_tactile_camera_link` | 传感器挂在此 prim（URDF 中挂在 left_grip_1 下） |
| 左 gelpad 跟踪 | `left_tactile_pad` | FrameTransformer 跟踪此 prim |
| 右相机挂载 | `right_tactile_camera_link` | 同上 |
| 右 gelpad 跟踪 | `right_tactile_pad` | 同上 |
| 接触力（夹爪） | `.*grip_1`（即 `left_grip_1` / `right_grip_1`） | 来自 xarm_umi URDF，用于 `gripper_net_force` |

### 3. “缺哪些 link”的结论

- **URDF 层面**：xarm_umi.urdf 已包含触觉 link：`left_tactile_camera_link`、`right_tactile_camera_link`、`left_tactile_pad`、`right_tactile_pad`（以及夹爪 `left_grip_1`、`right_grip_1`）。
- **USD 层面**：**xarm_umi/xarm_umi.usd** 中，上述 link 为 `Robot/` 下的 prim；配置已按此路径填写，无需再改。

**简要对照：**

| 功能 | Franka GelSight（原） | xarm_umi XENSE（当前配置） |
|------|------------------------|----------------------------|
| 左相机挂载 prim | `Robot/gelsight_mini_case_left` | `Robot/left_tactile_camera_link` |
| 左 gelpad prim | `Robot/gelpad_left` | `Robot/left_tactile_pad` |
| 右相机挂载 prim | `Robot/gelsight_mini_case_right` | `Robot/right_tactile_camera_link` |
| 右 gelpad prim | `Robot/gelpad_right` | `Robot/right_tactile_pad` |
| 接触力 link | `Robot/panda_leftfinger`、`panda_rightfinger` | `Robot/left_grip_1`、`right_grip_1`（URDF 已有） |

---

## 六、关节数与 Franka + GelSight Mini 对应关系

### 1. 关节数量

| 机器人 | 臂关节数 | 夹爪/指关节数 | 总 DoF | Replay 时 action 维度 |
|--------|----------|----------------|--------|------------------------|
| **xarm_umi** | 7（joint1～joint7） | 2（right_grip_joint, left_grip_joint） | **9** | 9D 关节空间 |
| **Franka + GelSight Mini** | 7（panda_joint1～panda_joint7） | 2（panda_finger_joint1, panda_finger_joint2） | **9** | 9D 关节空间 |

两者都是 **9 个关节**，Replay 时都是 9D 关节空间 action。

### 2. 维度对应（仅结构一致，数值不可混用）

| 维度 | xarm_umi | Franka + GelSight Mini |
|------|----------|-------------------------|
| 0～6 | joint1 … joint7（弧度） | panda_joint1 … panda_joint7（弧度） |
| 7 | right_grip_joint（开：-0.048） | panda_finger_joint1（开：0.04） |
| 8 | left_grip_joint（开：0.048） | panda_finger_joint2（开：0.04） |

- **臂**：两者都是 7 个旋转关节，但运动学不同，同一末端位姿对应的关节角不同，**数值不能直接照抄**。
- **夹爪**：xarm_umi 为两指独立平移（右 -0.048 / 左 0.048 表示开）；Franka 为两指对称（0.04 表示开，0 表示合）。**单位与含义都不同**。

因此：**不能把 Franka 的 9D action 直接给 xarm_umi Replay 用**。用于 xarm_umi 的 HDF5 必须来自 xarm_umi 采集（如 IK 录制或关节空间轨迹），或对 Franka 轨迹做**重映射/转换**（例如用逆解算到 xarm_umi 关节空间再写入 HDF5）。

---
