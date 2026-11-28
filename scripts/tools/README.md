# 回放、评估与数据工具

## 路径与环境

在仓库根目录运行命令。RealWorld 使用根目录 README 中的 Taco 资产和 assembled HDF5。LIBERO 的 Franka、GelSight Mini、场景 USD 和轨迹从上游单独取得。[LIBERO 资产与安装目录](https://github.com/NathanWu7/Tabero#download-datasets)

| 变量 | 内容 |
| --- | --- |
| `HDF5_TRAJ_SOURCE_DIR` | assembled HDF5 输入 |
| `LIBERO_ASSETS_DATA_DIR`、`LIBERO_CONFIG_DIR` | LIBERO 场景 USD 和任务 JSON |
| `OUTPUT_REPLAYED_DEMOS_DIR`、`OUTPUT_REPLAYED_VIDEOS_DIR` | 本次导出的 HDF5 和视频目录 |
| `REPLAYED_DEMOS_DIR` | 用于验证和评估的回放 HDF5 |
| `RECORDED_DEMOS_PATH`、`RECORDED_DEMOS_DIR` | 手动录制的单文件或任务目录 |

在 Bash 或 zsh 中用 profile 设置路径。例如 LIBERO Force 的 Gentle 数据使用：

```bash
source scripts/tools/replay/set_replay_env.sh tabero_force_gentle
```

`realworld` profile 默认输出到 `benchmarks/datasets/replay/replay_YYYYMMDD_HHMMSS/`。复用已有回放目录时，将该目录作为第二个参数传入：

```bash
source scripts/tools/replay/set_replay_env.sh realworld /path/to/existing/replay_run
```

`replay_libero.py` 和 `replay_demos.py` 支持按 suite 批处理，每个任务在独立子进程中执行。

## 回放与采集

### LIBERO 再采集

`replay_libero.py` 读取 assembled HDF5，`--dump_data` 保存回放，`--video` 导出相机和触觉视频。`--recorder_type 7dpf` 将两指的六维力附在 7 维位姿和夹爪动作之后。示例回放任务 2 的一条示范。

```bash
export HDF5_TRAJ_SOURCE_DIR=/path/to/libero/assembled_hdf5
export OUTPUT_REPLAYED_DEMOS_DIR=/path/to/output/replayed_demos
export OUTPUT_REPLAYED_VIDEOS_DIR=/path/to/output/video_datasets

python scripts/tools/replay/replay_libero.py \
  --task Isaac-Libero-Franka-Replay-Camera-Tactile-v0 \
  --task_suite libero_goal \
  --task_id 2 --demo_id 0 \
  --num_envs 1 \
  --video \
  --camera_view_list agentview eye_in_hand \
  --tactile_sensor_list gsmini_left gsmini_right \
  --tactile_output_type tactile_rgb \
  --recorder_type 7dpf \
  --dump_data \
  --headless
```

#### 统计 LIBERO 回放保留率

运行 `replay_libero.py --retention` 可按任务统计 `/data/demo_*` 的条数，并与每个文件的预期条数比较。这个模式直接读取 `benchmarks/datasets/{tabero,tabero_force}/{firm_force,gentle_force}/replayed_demos/`，生成 JSON 和 TXT 报告。

```bash
python scripts/tools/replay/replay_libero.py --retention \
  --dataset-kind tabero_force \
  --task-suites libero_10 libero_spatial libero_goal libero_object \
  --expected-episodes-per-file 50
```

---

### 仿真遥操作录制

键盘录制 `libero_goal` 任务 5 时，聚焦仿真窗口。W/S、A/D、Q/E 平移，Z/X、T/G、C/V 旋转，K 开合夹爪，R 丢弃本轮并复位。连续满足目标 `--num_success_steps` 步后保存，录满 `--num_demos` 条后退出。

```bash
python scripts/tools/replay/record_demos.py --task Isaac-Libero-Franka-IK-v0 \
  --task_suite libero_goal --task_id 5 --teleop_device keyboard \
  --num_demos 1 --dataset_file ./output/manual_demo.hdf5
```

接入可读的 3Dconnexion SpaceMouse 后，可用 `8d2` 保存实测 XYZ、wxyz 四元数及夹爪开度。

```bash
python scripts/tools/replay/record_demos.py \
  --task Isaac-Libero-Franka-IK-v0 \
  --task_suite libero_goal \
  --task_id 1 \
  --teleop_device spacemouse \
  --step_hz 30 \
  --num_demos 5 \
  --num_success_steps 10 \
  --recorder_type 8d2 \
  --dataset_file ./output/manual_demo.hdf5
```

---

### 仿真轨迹扩增

基础回放放在 `benchmarks/datasets/replay/replay/`，已有增广产物放在同级的 `benchmarks/datasets/replay/replay_plus/`。新批次的产物目录由 `--output` 指定。

从 assembled EEF 轨迹生成带新物体的仿真回放。主流程是 `plan` 生成计划，`run` 执行回放，`check` 和 `review` 核对结果，最后用 `manifest` 和 `export-tabero` 导出。

`plan` 按 `--seed-plan` 中的文件名读取轨迹，相对路径从 `--demo-root` 解析。`replay-plus` 从 `--demo-root` 读取 `pick_and_place_task*` 的 EEF 轨迹，参考场景和回放文件可以通过 `--config` 与 `--reference-replay` 指定。默认路径见 `replay-plus --help`。使用 `--prepare-only` 可以在启动仿真前检查输入。

- 换轨迹目录用 `--demo-root`。`--seed-plan` 可替换种子表。
- 换仿真场景用 `--config`，换物体资产目录用 `--assets-root`。做 `replay-plus` 时，可用 `--objects cup` 指定待采集物体。
- 参考回放用 `--reference-replay`，`--reference-root` 需要干净的 Git 检出。新批次使用仓库内两个尚不存在的目录，`--work` 放在 `tmp/` 下。继续旧批次时保留原来的 `--work` 和 `--output`，再加 `--resume`。

```bash
python scripts/tools/augmentation_cli.py replay-plus \
  --demo-root benchmarks/datasets/realworld/assembled_hdf5 \
  --assets-root assets/USD \
  --reference-root /path/to/clean/Tabero_X \
  --config benchmarks/datasets/realworld/config/pick_and_place.json \
  --reference-replay benchmarks/datasets/replay/replay/replayed_demos/pick_and_place_task0_replayed_demo.hdf5 \
  --work tmp/cup-work --output tmp/cup-output \
  --objects cup --prepare-only
```

批量 `plan` 前准备锁文件所列的资产、网格和纹理；`--tasks 2 3` 选择可乐的 Firm/Gentle。运行 `run --tactile-video` 保留后续导出需要的触觉视频。`run` 在输出目录中新建 `run_*`，续跑时把这个子目录传给 `run --resume --output`。

`run` 汇总本次通过数 `automated_passed`、检查未通过数 `rejected` 和执行失败数 `failed`。发生执行失败，或本次运行的案例全部未通过检查时，命令退出 1，仍保留各案例的日志和检查文件。仿真子进程沿用当前环境的 `LD_LIBRARY_PATH`，包括安装指南中的 CUDA 库路径修复。

查看 `attempt_*/review_frames/` 的接近、夹取、抬升和放置帧，用 `review` 登记判定与证据。`manifest --checks-root <run目录>/trials` 汇总已通过的样本，再用 `export-tabero` 生成 LeRobot 数据。

---

## 回放验证和评估

### LIBERO 轨迹验证

从 `HDF5_TRAJ_SOURCE_DIR` 中选择轨迹并按原始 `demo_id` 回放。

```bash
python scripts/tools/replay/replay_demos.py --task Isaac-Libero-Franka-Replay-Camera-v0 \
  --task_suite libero_goal --task_id 2 --dataset_file "$HDF5_TRAJ_SOURCE_DIR/libero_goal_task2_put_the_wine_bottle_on_top_of_the_cabinet_demo.hdf5" --demo_id 0
```

对包含逐帧 `states` 的录制使用 `--validate_states`，并保持 `--num_envs 1`。`--dump_data` 把成功的示范和原始编号写进 `--output_file`。

```bash
STATE_HDF5=/path/to/libero_goal_task5_with_states.hdf5

python scripts/tools/replay/replay_demos.py \
  --task Isaac-Libero-Franka-Replay-Camera-ContactForce-v0 \
  --task_suite libero_goal \
  --task_id 5 --dataset_file "$STATE_HDF5" \
  --num_envs 1 \
  --validate_states \
  --dump_data --output_file ./output/task5-replay.hdf5 \
  --headless
```

---

### `replay_realworld.py` · Taco 入篮回放

批处理用 `--task_ids` 选择任务，默认读取仓库里的 `benchmarks/datasets/realworld/assembled_hdf5`。同一任务有多个文件时按文件名排序，`--limit_per_task 1` 取第一个文件并回放其中的所有 demo。

```bash
python scripts/tools/replay/replay_realworld.py \
  --task_suite pick_and_place --task_ids 0 --limit_per_task 1 \
  --video --tactile_output_types markers_rgb tactile_rgb
```

单文件模式用 `--task_id` 和 `--dataset_file`。默认按 `--action_type eef` 把 7 维 XYZ、Euler XYZ、夹爪转换为 8 维 IK 输入；7 个关节角加夹爪的轨迹用 `--action_type joint`。省略文件名时，`--replay_source` 选择输入目录，默认值为 `assembled`。若同一任务匹配多个文件，显式给出文件名。单文件模式用 `--dump_data` 导出成功 episode，批处理自动导出。

```bash
export HDF5_TRAJ_SOURCE_DIR="$PWD/benchmarks/datasets/realworld/assembled_hdf5"
REPLAY_RUN="$(mktemp -d)"
export OUTPUT_REPLAYED_VIDEOS_DIR="$REPLAY_RUN/video_datasets"
python scripts/tools/replay/replay_realworld.py \
  --task_suite pick_and_place --task_id 2 --demo_id 0 \
  --dataset_file "$HDF5_TRAJ_SOURCE_DIR/pick_and_place_task2_colof_taskcolof10_eef_demo.hdf5" \
  --video --camera_view_list agentview eye_in_hand \
  --tactile_sensor_list xense_left xense_right \
  --dump_data --output_file "$REPLAY_RUN/task2.hdf5"
```

默认打开仿真窗口。无显示的 SSH 会话加 `--headless`，后台生成视频时将标准输入接到 `/dev/null`。看见 `Finished replaying` 后核对其中的 `success` 和 `failed`。[动作时钟和夹取力配置](../../.agents/skills/taberox-run-replay/SKILL.md)

### LIBERO 成功率评估

将 `REPLAYED_DEMOS_DIR` 指向刚生成的 `7dpf` 回放。Hybrid 使用 13 维动作，包括 6 维指力；旧 7 维动作从 `obs/gripper_net_force` 补足，缺少时补零。上游 8 维四元数轨迹可先通过上面的再采集步骤转换。

```bash
export REPLAYED_DEMOS_DIR="$OUTPUT_REPLAYED_DEMOS_DIR"
python scripts/tools/evaluation/run_data_evaluations.py \
  --task_suites libero_goal --task_ids 2 --control_mode hybrid_tactile \
  --max_episodes 1 --num_envs 1 --output_dir ./evaluation_results \
  --output_format both --headless
```

`--task_suites` 和 `--task_ids` 均可指定多项。`--max_episodes` 是每个任务的上限，按数值编号从小到大选取。结果中的 `total_episodes` 是实际跑完的条数，`successful_episodes` 是其中达到成功条件的条数。

### OpenPI 批量评测

启动策略服务器后，按[OpenPI 指南](../../benchmarks/openpi/README.md)设置场景路径、控制模式、任务和推理步数。`openpi_task_eval.py` 为每个任务生成日志和结果 JSON，批次汇总包括完成任务数、试验数和成功率。

## 查看与诊断

### `lerobot_viewer.py`（浏览 LeRobot 数据集）

窗口里可以切换数据集和 episode，播放并逐帧检查相机、触觉图像与动作。交互窗口使用 Matplotlib。用 `--datasets_parent` 扫描父目录，或用 `--dataset` 指定一个数据集（也接受 `--root`）。

```bash
python scripts/tools/data/lerobot_viewer.py --datasets_parent /path/to/lerobot_datasets
```

SSH 下可以直接列出 episode 或导出 MP4：

```bash
python scripts/tools/data/lerobot_viewer.py --dataset /path/to/lerobot_dataset --list_episodes
python scripts/tools/data/lerobot_viewer.py \
  --dataset /path/to/lerobot_dataset --episode 0 --fps 5 \
  --image_keys image wrist_image tactile_image \
  --value_keys actions state tactile_gripper_force \
  --export_mp4 ./preview.mp4
```

---

### `force_debug_playground.py`（键盘/VR 遥操作 + 局部力调试）

调试器控制仿真机器人，从 `obs["policy"]["gripper_net_force"]` 读取左右指局部力 `(2,3)`，可打印、绘图或保存。
- **任务域**：`--task_domain` 支持 `libero / realworld`。
- **夹爪模式**：`--gripper_mode binary | position`。在 `realworld + position` 下会自动选择 `Position-Tactile` 环境。
- **控制来源**：
  - `keyboard`（默认）：保持原键盘控制，Position 夹爪使用 `O/P`。
  - `vr`：Quest 控制仿真机械臂，键盘 `O/P` 控制仿真夹爪，不访问实体串口。
  - `vr_hardware`：Quest 控制仿真机械臂，实体 DM4310 的位置同步到仿真夹爪。

键盘调试可在窗口中操作，也可加 `--headless --max_steps 4 --save_npz forces.npz` 采样四步双侧指力。

```bash
python scripts/tools/debug/force_debug_playground.py \
  --robot xarm_umi \
  --task_domain realworld \
  --task_suite pick_and_place \
  --gripper_mode position
```

纯 VR 模式：

```bash
python scripts/tools/debug/force_debug_playground.py \
  --robot xarm_umi \
  --task_domain realworld \
  --task_suite pick_and_place \
  --gripper_mode position \
  --control_source vr
```

`vr` 和 `vr_hardware` 需要可导入的 `quest_pose` 驱动和实时位姿流。确认移动手柄时位姿在更新，连接中断时旧驱动可能继续返回最后一帧。

VR + 实体夹爪模式还需要 DM4310 驱动、控制器和与设备匹配的两个串口：

```bash
python scripts/tools/debug/force_debug_playground.py \
  --robot xarm_umi \
  --task_domain realworld \
  --task_suite pick_and_place \
  --gripper_mode position \
  --control_source vr_hardware \
  --motor_port /dev/ttyACM0 \
  --servo_port /dev/ttyUSB0
```

---

### `upload_lerobot_to_hf.py`（上传 LeRobot 数据到 Hugging Face）

统一入口支持 `tabero`、`tabero_force`、`tabero_binary`、`realworld` 四种数据集预设，也可以用 `--local-path` 指定任意目录。建议先做离线校验：

```bash
python scripts/tools/data/upload_lerobot_to_hf.py \
  --local-path /path/to/lerobot_dataset_root \
  --repo-id your_username/your_dataset \
  --validate-only
```

上传集包含 `.gitattributes`、`data/` 和 `meta/`。

```bash
python scripts/tools/data/upload_lerobot_to_hf.py \
  --dataset tabero_force \
  --repo-id your_username/your_dataset
```

默认会同步替换远端 `data/`、`meta/`，并将 `v2.1` 标签移动到本次上传的 revision。若要保留远端已有内容和标签：

```bash
python scripts/tools/data/upload_lerobot_to_hf.py \
  --local-path /path/to/lerobot_dataset_root \
  --repo-id your_username/your_dataset \
  --no-delete-remote \
  --no-retag
```

---

### `generate_realworld_object_overlay.py`（RealWorld 物体物理 Overlay）

使用 OpenUSD 为扫描物体的 `*.usdc` 生成 `*.usda` overlay，添加刚体、质量 API 和碰撞，并修复可定位的贴图引用。具体质量在工作副本的刚体上填写 `physics:mass`。
物体和夹爪的摩擦材质见[场景指南](../../.agents/skills/taberox-build-replay-scene/SKILL.md)。

```bash
ASSET_WORK="$(mktemp -d)"
python -m venv "$ASSET_WORK/usd-env"
"$ASSET_WORK/usd-env/bin/python" -m pip install usd-core
cp -R assets/USD/cup "$ASSET_WORK/"
"$ASSET_WORK/usd-env/bin/python" scripts/tools/assets/generate_realworld_object_overlay.py \
  --asset-dir "$ASSET_WORK/cup" --usdc-name cup.usdc --force
```
