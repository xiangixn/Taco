---
name: taberox-run-replay
description: 在 Isaac 中回放 Tabero_X assembled HDF5，配置任务与场景映射、夹爪 PD、回放时钟及相机和触觉输出，并验证回放结果。
---

# 运行真实世界 Replay

从仓库根目录运行。先核对 assembled 文件的任务、动作类型、步数与 `target_hz`，再选择场景、夹爪控制和输出目录。

### 入口脚本

- 统一入口：`scripts/tools/replay/replay_realworld.py`
- 单文件使用 `--dataset_file`；批量使用 `--assembled_dir` 或 `--task_ids`。

按[安装说明](../../../README_zh-CN.md#安装)激活环境。仅在 CUDA 求解报 `libtorch_cuda_linalg.so` 找不到时，按 README 补充库路径。用下列命令核对包路径和批量参数。

```bash
python -c 'from importlib.util import find_spec; print(find_spec("isaaclab")); print(find_spec("tac_manip"))'
python scripts/tools/replay/replay_realworld.py --task_ids 0 --help
```

确认两个包都能定位。批处理的 `--help` 只检查批处理入口，Isaac 子进程启动时才加载 AppLauncher。使用有显示的会话可打开窗口，SSH 无显示时加 `--headless`。

### 任务和场景

`--task_ids` 选源任务。Pick and Place 的偶数任务是 Firm，后一个奇数任务是同物体的真实 Gentle。批处理默认沿用源任务的场景、指令和输出编号。

| 目的 | 例子 | 输入与输出 |
|---|---|---|
| 回放真实轻抓可乐 | `--task_ids 3` | 读取 task 3，按 task 3 输出 |
| 同一条用力轨迹对照轻抓设置 | `--task_ids 2 --even_to_odd` | 保留 task 2 动作，以 task 3 的语言、场景和文件名输出 |

`--even_to_odd` 支持 0→1、2→3、4→5。要单独覆盖场景，用 `--scene_task_id`。真实 Gentle 读取 `1/3/5`，Firm 映射为 Gentle 读取 `0/2/4` 并加 `--even_to_odd`。任务编号和映射决定轨迹、场景及输出身份，力度另用下面的参数设置。LIBERO 的 `set_replay_env.sh` 中 `force_mode` 只参与拼接输出目录。

| ID | 控制什么 | 怎么设置 |
|---|---|---|
| 源 task | 读哪组 assembled 输入 | `--task_ids` 或单文件路径 |
| 输出 task | 语言指令、manifest 分组、输出文件名 | 批处理沿用源任务，或按 `--even_to_odd` 映射 |
| 场景 task | 仿真物体、摆放和目标判定 | 默认沿用输出任务，用 `--scene_task_id` 覆盖 |

例如 `--task_ids 2 --even_to_odd` 保留 task 2 的动作，默认按 task 3 的场景和指令输出。回放采集的轻抓数据时直接选 task 3。

### Firm/Gentle 夹爪配置

assembled action 记录夹爪开合。Isaac 根据以下 PD 配置执行闭合。

```text
source/tac_manip/tac_manip/assets/robots/xarm_umi.py
└─ XARM_UMI_LIBERO_HIGH_PD_CFG
   └─ actuators['xarm_gripper']
      ├─ stiffness
      ├─ damping
      └─ effort_limit_sim
```

RealWorld 加载 `XARM_UMI_LIBERO_HIGH_PD_WITH_XENSE_CFG`。`pick_and_place` 的默认夹爪刚度/阻尼为 1500/150，仿真 effort 上限为 500。`real_plus` 任务 3（试管）单独设置为 415/62。批处理会把每轮的覆盖参数传给各 Isaac 子进程。

| 模式 | 刚度 / 阻尼 | 每轮传参 |
|---|---|---|
| Gentle 对照 | 500 / 50 | `--augmentation_stiffness 500 --augmentation_damping 50` |
| Firm 对照 | 1000 / 100 | `--augmentation_stiffness 1000 --augmentation_damping 100` |

- 刚度影响闭合受阻后的执行力度。阻尼抑制闭合时的冲击和振荡。`--augmentation_effort_limit` 单独设置执行上限。要改长期默认值，在 `xarm_umi.py` 里只调主动的 `xarm_gripper`。
- 比较两组时，两次都用同一条源轨迹、同一场景和同一 effort 上限。可用 `--task_ids 2 --limit_per_task 1` 固定输入，给两轮指定各自的输出目录，加 `--save_force_plot` 记录左右指估计力，并比较是否抬起、是否滑落、是否入篮。碰上抖动或冲击，先单独试阻尼。需要增加夹持时，先确认双侧有接触、物体质量和摩擦合适，再小幅试刚度。
- 指定牛顿目标时用 `--target_squeeze_force`，它开启回放的力反馈，目标是双指总夹取力。500/50 和 1000/100 分别是刚度/阻尼数值。此前 task 2 的同一条轨迹用两组 PD 都成功入篮，用 6 N 力反馈时未入篮。

### 输入预检

核对默认输入目录中的 HDF5 文件。使用自定义输入时替换路径。

```bash
find benchmarks/datasets/realworld/assembled_hdf5 -maxdepth 1 \
  -type f -name 'pick_and_place_task*_demo.hdf5' -print | sort
```

`--dry_run` 在本次临时目录保存合并后的输入和 manifest，并打印 Isaac 命令。`--work_dir` 指定这些临时目录的父目录，默认使用系统临时目录。正式回放完成后会清理合并输入，需保留时加 `--keep_work_dir`。`--overwrite` 会替换同任务的 HDF5、失败记录、manifest，以及本次启用的视频或力图。做力度对照时为每组用单独的输出目录。

检查每个任务日志中的 `files=` 和 `demos=`，以及 dry run 的 `prepared N replay command(s)`。无匹配文件的任务显示 `[skip] no files`。全部任务无匹配文件、任务 ID 无效或输出冲突时，命令返回非零状态。

### 批量抽样命令

按原始语义回放可口可乐的 Firm 和 Gentle，各选一个匹配的 HDF5 文件。

```bash
REPLAY_TEST_DIR="$(mktemp -d)"

python scripts/tools/replay/replay_realworld.py \
  --task_suite pick_and_place \
  --task_ids 2 3 --limit_per_task 1 \
  --output_replayed_demos_dir "$REPLAY_TEST_DIR/replayed_demos" \
  --output_replayed_videos_dir "$REPLAY_TEST_DIR/video_datasets" \
  --work_dir "$REPLAY_TEST_DIR/work" \
  --video
```

需要将 Firm task 2 映射为 Gentle 时，把 `--task_ids 2 3` 替换为：

```text
--task_ids 2 --even_to_odd
```

用 `--assembled_dir` 指定输入副本，用 `--scene_task_id` 选择其他场景。省略输出目录参数时，批量回放写入 `benchmarks/datasets/replay/replay_<YYYYMMDD_HHMMSS>/`。

xArm UMI 默认启用 [Xense 视触觉仿真](../../../docs/tactile.md)。用 20 Hz 末端位姿轨迹和夹爪二值开合指令回放牛奶、可乐、饼干盒和试管（`real_plus` 任务 3）时，力图默认显示 Xense 指尖力估计器的输出。HDF5 的 `obs/gripper_sdk_force_estimate_N` 保存估计值，`obs/gripper_net_force` 和 `obs/physx_pad_force_N` 保留物理反力。

| 需要什么 | 回放选项 |
|---|---|
| 第三视角和腕部 RGB | `--video --camera_view_list agentview eye_in_hand` |
| 相机深度视频 | 在 `--video` 基础上加 `--save_depth` |
| 相机和双指触觉 RGB | `--video` 默认导出两路相机和两路 `tactile_rgb` |
| 每个 demo 的指尖力曲线 | `--save_force_plot`，可用 `--force_plot_dir` 另设根目录 |
| 触觉后端 | 默认 `xensim`，用 `--tactile_backend taxim_fots` 切换到 Taxim/FOTS |

### 单条 Replay 模板

示例回放 task 2 文件中的 `demo_0`。将 `ASSEMBLED_HDF5` 指向该任务的输入文件。

```bash
export HDF5_TRAJ_SOURCE_DIR="$PWD/benchmarks/datasets/realworld/assembled_hdf5"
ASSEMBLED_HDF5="$HDF5_TRAJ_SOURCE_DIR/pick_and_place_task2_colof_taskcolof10_eef_demo.hdf5"
REPLAY_TEST_DIR="$(mktemp -d)"
export OUTPUT_REPLAYED_VIDEOS_DIR="$REPLAY_TEST_DIR/video_datasets"

python scripts/tools/replay/replay_realworld.py \
  --task_suite pick_and_place --task_id 2 \
  --dataset_file "$ASSEMBLED_HDF5" --demo_id 0 \
  --video
```

单文件模式从 `HDF5_TRAJ_SOURCE_DIR` 配置场景；同一任务匹配多个文件时，用 `--dataset_file` 选定轨迹。用 `--dump_data --output_file <output.hdf5>` 导出 Replay HDF5。单文件回放可用 `--output_failure_record_file` 指定失败记录，批处理会按任务生成路径。

### 长任务终端

```bash
tmux new -s taberox-replay
## 激活目标 Isaac 环境，进入仓库目录并运行回放命令
```

按 `Ctrl+B` 再按 `D` 脱离会话。用 `tmux attach -t taberox-replay` 恢复，并在独立文件中记录命令和日志路径。

### 时间预检

用动作的 `target_hz` 和 Isaac 日志的 `Environment step-size` 核对时间。

```text
recorded_duration = input_steps / source_hz
simulated_duration = executed_sim_steps / simulator_hz
```

5 Hz 输入在 20 Hz 仿真中等时回放，可在临时 assembled HDF5 中把每条动作重复 4 次，将该副本的 `target_hz` 设置为 20。实测 103 步扩展为 412 步后，环境时长和视频时长均为 20.6 秒。使用插值时预先确定平移、旋转和夹爪切换方式。旋转可先转四元数，再沿最短路径插值。夹爪用分段保持，在原动作对应的时间切换。只改导出视频或 LeRobot 的 FPS 会重标时间戳，动作在 Isaac 中的执行时长仍由仿真步数决定。

### 输出验证

1. 在 `replayed_demos/batch_manifests/<task>_manifest.jsonl` 对照 `source_file`、`source_demo` 和 `merged_demo`。例如每个源文件可能都叫 `demo_0`，合并后要通过 manifest 才能知道它的编号。
2. 看 `Finished replaying` 的总数、成功数和失败数，回查 `replayed_demos/failure_records/<task>_failures.jsonl`。启动错误或子进程提前退出会返回非零。启动成功但物体没抬起、滑落或未入篮时，结合场景和 PhysX 指垫反力排查接触。
3. 检查保存的 HDF5 各 demo 的动作、观测及力，逐路解码 RGB、深度或触觉视频，核对帧数和时长。需要严格同比时，用同一段动作、同一场景重新跑并比较。
4. 记录源 task、输出 task、场景 task、轨迹来源、PD 或目标力、时间步、帧数，以及成功/失败的 demo。完成抽样后清理临时输出。
