---
name: taberox-convert-publish
description: 检查并转换 Tabero_X 原始录制或 Replay 产物为 LeRobot 数据集，验证时间和力对齐，或发布到 Hugging Face。
---

# 转换与发布 Tabero_X 数据

从仓库根目录运行。按输入选择转换器，并为每批数据指定新的输出目录。

### CPU 转换环境

在 Ubuntu 的 Python 3.10 环境中安装下列版本，已验证原始录制、仿真回放转换与本地数据校验。导出 MP4 时还需系统的 `ffmpeg`。

```bash
python3.10 -m venv ../taco-data
source ../taco-data/bin/activate
python -m pip install numpy==2.2.6 scipy==1.15.3 h5py==3.16.0 opencv-python-headless==4.13.0.92 \
  pyarrow==23.0.1 datasets==4.8.4 pandas==2.3.3 matplotlib==3.9.4 pillow==12.2.0
python -m pip check
```

### 选择转换脚本

| 源数据 | 入口 | 重要频率行为 |
|---|---|---|
| 真实世界原始 HDF5 与录制 MP4 | `benchmarks/convert/convert_realworld_to_lerobot.py` | 依据第三视角相机时间戳建立固定目标时间线。默认 5 Hz，用 `--fps` 改变采样频率。 |
| Replay HDF5 与 Replay 视频/触觉目录 | `benchmarks/convert/convert_replayed_to_lerobot.py` | 按相机、触觉和轨迹帧数整理输出，用 `--fps` 写入帧率元数据，并按 `index / fps` 生成时间戳。各流帧数一致时，保留同样的输出帧数。 |

### Replay 转换的触觉与指尖力

标准回放转 LeRobot 时，触觉视频优先读取 `tactile_rgb`，指尖力优先使用 Xense 指尖力估计器输出的 `obs/gripper_sdk_force_estimate_N`。缺少估计值时，使用 `obs/gripper_net_force` 中的物理反力。试管插架用 `--task-suite real_plus --task-ids 3`。

| 选项 | 力来源 |
|---|---|
| `--force-alignment xense` | 强制使用 Xense 估计值，缺少该通道时报错 |
| `--force-alignment raw` | 保留原始物理反力 |
| `--force-alignment pick_and_place` | 仅用于旧流程，按任务映射原始物理反力的左右指 XYZ |

用 `--save-force-plots` 保存对照曲线。按任务和 Firm/Gentle 分组，与真机轨迹核对方向、张开时的零点和接触幅度。

`actions[:, 7:13]` 和 `tactile_gripper_force` 的力来自同一序列。验证时按 action 对应的下一帧与力历史窗口的对应帧比较。

### 仿真策略的力对齐

- Isaac Sim 的 OpenPI Pick and Place 单任务和批量评测，在 `hybrid`、`hybrid_tactile` 下默认按任务启用力对齐。仿真观测转到训练坐标，执行时将模型预测转回仿真夹紧方向（左指 +Fz、右指 −Fz）。LIBERO、纯位置控制和 `--abs7d` 默认关闭。
- 先核对 checkpoint 的训练力坐标。使用原始力训练的权重，评测时传 `--force-alignment none`。单任务的场景和训练任务编号不同时，可用 `--force-alignment-task-id` 指定原始 Pick and Place 编号。可乐 Firm 的编号是 2，Gentle 是 3。
- 录制观测评测使用 LeRobot 的 `task_index` 选力反变换系数。只导出某个任务时，局部编号可能重排，例如单独导出的可乐 Firm 可能变为 0。评测前对照 `meta/tasks.jsonl` 和原始任务编号，`--scene-task-id` 只选场景。
- 闭环验收时，检查日志中的 `[ForceAlignment]` 和实际系数编号。保存预测、转换后目标和实测夹紧力，用同任务的结果对比。运行方式见 [OpenPI 仿真评测](../../../benchmarks/openpi/README.md#仿真任务)。

### 原始数据转换模板

```bash
python benchmarks/convert/convert_realworld_to_lerobot.py \
  --dataset-roots benchmarks/datasets/realworld/pick_and_place/taskcolof \
  --task-name coca_cola_raw \
  --output-root benchmarks/datasets/lerobot \
  --action-type eef \
  --normalize-units
```

该示例把可乐 Firm 原始轨迹写入 `benchmarks/datasets/lerobot/coca_cola_raw`。脚本按单层查找输入，传入每个实际 task/category 根目录。触觉力尖峰滤波默认开启，`--disable-force-filter` 关闭滤波。用 `--force-plot-dir` 另存力曲线。绘图和交互式数据查看器需要 Matplotlib。

### Replay 数据转换模板

将 `REPLAY_RUN` 设为本轮回放实际生成的目录。下面转换 README 回放的任务 2。

```bash
REPLAY_RUN=benchmarks/datasets/replay/replay_YYYYMMDD_HHMMSS
python benchmarks/convert/convert_replayed_to_lerobot.py \
  --hdf5-folder "$REPLAY_RUN/replayed_demos" \
  --video-dir "$REPLAY_RUN/video_datasets" \
  --output-root benchmarks/datasets/lerobot \
  --task-name coca_cola_replay \
  --task-suite pick_and_place \
  --task-ids 2 --fps 20 \
  --tactile-output-type tactile_rgb
```

用 `--task-ids` 选择任务。`--force-history-len` 和 `--marker-history-len` 默认都为 8，改动前核对模型的输入形状。`--num-markers` 可明确指定每侧的点数，当前 Xense 回放为 220 点/侧，省略时从 HDF5 推断。`--tactile-image-layout mosaic_4x4` 用左右各 8 帧拼图，`current_lr` 只放当前左右两张。

用 `--manual-rejections` 排除已复核的坏轨迹，按 `pick_and_place_task2` 等任务键列条目，每项填写 `output_demo`、`merged_demo` 和 `reason`。用回放 manifest 核对编号。转换器按 `output_demo` 对应的 HDF5 `demo_<id>` 排除。

按实际 Replay 视频和仿真步频设置 `--fps`。这个参数设置 LeRobot 时间轴。需要保留源录制时长时，先按 [回放时间预检](../taberox-run-replay/SKILL.md#时间预检) 对齐动作和仿真时钟，再转换。

### 本地验证

1. 在 `meta/info.json` 核对格式版本、机器人、帧率、episode/frame 总数和 features。在 `meta/tasks.jsonl` 核对指令，抽查 episode 索引与 Parquet 行数。
2. 对每条轨迹检查时间戳递增、间隔为 `1 / fps`，用源录制或本轮仿真时长复核。多路相机和触觉逐路解码并核对帧数。检查 state、action、左右力和 marker 历史的维度是否匹配目标配置。
3. 用回放 manifest 找到原始文件和 demo，再核对转换后的 episode 索引和排除记录。已有人工排除时保留任务 ID、`output_demo`、`merged_demo`、原因和纳入数量。
4. 有力对齐时，按真机参考版本、任务和 Firm/Gentle 分组比较。记录原始仿真力、换算后的左右 XYZ 及匹配的真机统计，检查零点、符号和接触阶段幅度。比较 action 和力历史时按脚本的帧偏移取同一次采样。

### 上传前验证

用 `--validate-only` 核对本地 LeRobot v2.1 结构。

```bash
python scripts/tools/data/upload_lerobot_to_hf.py \
  --local-dir benchmarks/datasets/lerobot/coca_cola_replay \
  --repo-id example/coca-cola-replay \
  --validate-only
```

### 远端影响

上传器的默认行为如下。

- 在需要时创建数据集仓库。
- 上传 `.gitattributes`、`data/**` 和 `meta/**`，排除本地 `videos/`。
- 替换远端 `data/**` 和 `meta/**`。
- 重新创建或移动配置的 tag。

上传前核对本地目录、远端 repo ID、`--revision`、`--tag` 和远端文件处理方式。默认分支是 `main`，默认 tag 是 `v2.1`。

| 选项 | 影响 |
|---|---|
| `--no-delete-remote` | 跳过远端目录的批量删除。同名文件仍按上传内容更新。 |
| `--no-retag` | 已有同名 tag 时保留它，缺少时创建。 |
| `--skip-tag` | 只上传，跳过 tag 步骤。 |
| `--tag-only` | 只执行远端 tag 步骤，跳过本地结构验证和上传。 |
| `--no-create-repo` | 选现有远端仓库时跳过创建。 |
