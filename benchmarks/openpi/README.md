# OpenPI 策略推理

Taco 模型推理由 T2-VLA 的策略服务执行。Taco 的仿真和真机客户端通过 WebSocket 发送观测、接收预测动作并执行评测。先用对应的训练配置和检查点在 T2-VLA 启动服务，再从 Taco 仓库根目录运行下列客户端示例。[T2-VLA](https://github.com/NathanWu7/T2-VLA) · [服务启动命令](../../README_zh-CN.md#策略评估)

## 仿真任务

先激活 [Taco Conda 环境](../../README_zh-CN.md#创建-python-311-conda-环境)，在该环境中完成 [OpenPI 仿真客户端安装](../../README_zh-CN.md#安装-openpi-仿真客户端)并运行本节的仿真示例。以下命令评测可乐用力抓取（任务 2）。先将 `HDF5_TRAJ_SOURCE_DIR` 指向用于场景初始化的 assembled HDF5。`--hdf5-folder` 指定用于 episode reset 的目录，可使用同一目录。文件应匹配 `{suite}_task{id}_*_demo.hdf5`；只有 episode 中存在 `initial_state` 才会恢复录制姿态。只有 `actions` 的轨迹使用环境默认姿态。

```bash
export HDF5_TRAJ_SOURCE_DIR="$PWD/benchmarks/datasets/realworld/assembled_hdf5"
python benchmarks/openpi/sim/openpi_inference_client.py \
  --server-host 127.0.0.1 --server-port 8000 \
  --task-domain realworld --task-id 2 --hdf5-folder "$HDF5_TRAJ_SOURCE_DIR" \
  --num-total-experiments 1 --no-headless
```

有桌面时 `--no-headless` 打开仿真窗口；通过 SSH 运行可省略此项，策略客户端默认 headless。服务地址须与服务端监听地址一致。单任务结果在 `evaluation_results/sim/inference/`，可用 `--eval-result-path` 指定文件。用 `--debug-mode 2` 保存每步动作和提交观测时的双相机图像，再在有显示器的环境运行 `python benchmarks/openpi/sim/visualize_openpi_debug.py /path/to/debug`。

`realworld` 仿真域默认 `pick_and_place` 和 `hybrid_tactile`，任务 0/1 是维他奶，2/3 是可乐，4/5 是饼干，每组先用力、后轻抓。相机输入是两张 224×224 RGB，状态为 XYZ、旋转向量和夹爪开度，共 7 维。控制模式需与权重匹配。

| 模式 | 观测与动作 |
| --- | --- |
| `diffik` | 视觉、状态和指令，使用服务端动作前 7 维；仿真将旋转向量转成四元数 |
| `hybrid` | 增加 `observation/gripper_force`，使用包含左右指 XYZ 力的前 13 维 |
| `hybrid_tactile` | 增加 `observation/tactile_image`、`observation/tactile_gripper_force` 和 `observation/tactile_marker_motion`，使用前 13 维 |

RealWorld 单任务和批量评测默认使用 [Xense 视触觉仿真（Xense Tactile Simulation）](../../docs/tactile.md)，后端为 `xensim`。`hybrid_tactile` 的策略输入和 `--debug-mode 6` 的预览视频默认使用左右指原始触觉图 `tactile_rgb`。传入 `--tactile-output-type markers_rgb` 可同时切换到带墨点运动标记的图像。需要复现旧后端时，单任务在命令前加 `TACTILE_BACKEND=taxim_fots`，批量评测可传 `--tactile-backend taxim_fots`。

双指接触力历史默认 (8, 6)。marker 的第 0 帧是初始位置，后跟 8 帧坐标；每只 Xense 有 220 个对齐点。仿真默认 `mosaic_4x4`；使用左右并排图像训练的 checkpoint 需指定 `--tactile-image-layout current_lr`。LIBERO 的默认传感器为 `gsmini_left/gsmini_right`，xArm 为 `xense_left/xense_right`。

LIBERO 在 `--task-domain libero` 下默认选择 `libero_goal`、任务 1、`diffik`。将 `HDF5_TRAJ_SOURCE_DIR` 指向 LIBERO assembled 轨迹，`--hdf5-folder` 或 `TACMANIP_HDF5_FOLDER` 指向要读取的 reset 目录。另需准备对应物体 USD，默认目录为 `benchmarks/datasets/libero/USD`，可用 `LIBERO_ASSETS_DATA_DIR` 指定。物体之外还要放置场景使用的桌子，例如 `libero_goal` 需要 `kitchen_table/kitchen_table.usd`。仓库的锁定资产包覆盖 xArm 入篮任务。

OpenPI 闭环控制使用仿真接触反力 `gripper_net_force`。Xense 指尖力估计器用于 20 Hz 二值夹爪回放，输出的 SDK 等效力不参与闭环控制。

Pick and Place 仿真的 `hybrid` 和 `hybrid_tactile` 默认开启力对齐。单任务和批量评测都按当前任务选系数，将观测投到训练坐标，将预测恢复成左指 +Fz、右指 −Fz。使用原始力训练的权重可传 `--force-alignment none`。单任务需要按另一训练任务的系数对齐时，可显式指定 `--force-alignment-task-id`。LIBERO、纯位置控制及 `--abs7d` 模式默认关闭。

默认异步推理在一个环境中按绝对位姿执行，至少间隔 5 个仿真步提交新观测；用 `--async-min-sim-steps` 调整，须小于预测段长度。`--inference-mode sync` 每次请求后执行至多 `--replan-steps` 个动作。异步模式的总步数预算为 `--max-inference-steps × --replan-steps`，直至连续成功步数达到 `--num-success-steps`（默认 8）或用完预算。

### 批量评测

使用上文导出的轨迹路径。批量命令会为每个匹配的任务启动子进程。缺少轨迹的任务由 `--require-hdf5` 筛掉。

```bash
python benchmarks/openpi/sim/openpi_task_eval.py \
  --server-host 127.0.0.1 --task-suites pick_and_place --task-ids 0 2 4 \
  --hdf5-folder "$HDF5_TRAJ_SOURCE_DIR" --require-hdf5 \
  --num-total-experiments 20 --debug-mode 0 --no-headless
```

在 `evaluation_results/sim/batch/<时间戳>/` 查看汇总和各任务的 `client.log`、`result.json`。若 `Completed tasks` 为 0 或缺少 `result.json`，打开该任务的日志定位启动异常；正常跑完整轮但未达成功条件会得到 `successful_experiments: 0`。

### 用录制观测评测

`sim/openpi_dataset_eval.py` 从 LeRobot v2.1 的 Parquet 逐帧生成策略输入，执行预测并与录制动作比较。数据集任务编号同时用于选择 Pick and Place 触觉力对齐系数。`--scene-task-id` 单独选场景，例中两个编号都为 2。同步设置上文的 `HDF5_TRAJ_SOURCE_DIR`。此入口使用 pandas 和 PyArrow 读取 Parquet。用 `--dry-run` 可检查所选 episode 的输入字段。

```bash
python -m pip install pandas==2.3.3 pyarrow==23.0.1
python benchmarks/openpi/sim/openpi_dataset_eval.py \
  --dataset-root benchmarks/datasets/lerobot/realworld_replayed_task820 \
  --task-indices 2 --scene-task-id 2 --episodes-per-task 1 \
  --max-replans-per-episode 1 --replan-steps 3
```

数据集评测默认打开窗口；在无显示器的主机上追加 `--headless`。输出在 `evaluation_results/sim/dataset/`，包括动作对比视频、逐项误差及 CSV 汇总。

## Tacinf-VTLA 训练和参考权重

[T2-VLA](https://github.com/NathanWu7/T2-VLA) 提供 π₀ 和 π₀.₅ 的训练与策略服务。本仓库负责执行动作和评测。启动服务前按 checkpoint 对应的配置核对触觉观测和动作表示。

| 资源 | 链接 |
| --- | --- |
| 参考权重 | [π₀ 力编码](https://huggingface.co/xiangxin0923/pi0_lora_tacforce_enc_pick_and_place_sim_replay_4x4/tree/7239c132dd9056beda02b83ce986c5a45cf0d76f/checkpoints/pi0_lora_tacforce_enc_pick_and_place_sim_replay_4x4/pi0_lora_tacforce_enc_pick_and_place_sim_replay_4x4/29999) · [π₀.₅ 触觉图像](https://huggingface.co/xiangxin0923/pi05_lora_tacimg_pick_and_place_sim_replay_current_nostate/tree/8a86e57fa51df3c3b39abca5609ecc13de594699/checkpoints/pi05_lora_tacimg_pick_and_place_sim_replay_current_nostate/pi05_lora_tacimg_pick_and_place_sim_replay_current_nostate/29999) · [π₀ 力解码](https://huggingface.co/xiangxin0923/pi0_lora_tacforce_dec_pick_and_place_sim_replay_4x4/tree/f198f9b05f97b9c342eeb10305918f1d23dcaf2a/checkpoints/pi0_lora_tacforce_dec_pick_and_place_sim_replay_4x4/pi0_lora_tacforce_dec_pick_and_place_sim_replay_4x4/29999) · [π₀.₅ 无触觉基线](https://huggingface.co/xiangxin0923/pi05_lora_notac_pick_and_place_sim_replay_4x4/tree/38babccdc1ad6c63f6a7d52f0deb05be48639e35/checkpoints/pi05_lora_notac_pick_and_place_sim_replay_4x4/pi05_lora_notac_pick_and_place_sim_replay_4x4/29999) |
| 评测数据 | [回放数据](https://huggingface.co/datasets/xiangxin0923/realworld_replayed_task820) · [Current 回放数据](https://huggingface.co/datasets/xiangxin0923/realworld_replayed_task820_current) |
| 触觉标定 | [XENSE 标定资产](https://huggingface.co/datasets/xiangxin0923/Taco-assets/tree/main/source/tac_manip/tac_manip/assets/data/Sensors/Xense/calibs) |

## 真机设备配置

真机客户端用 [`main(defaults=...)`](realworld/openpi_inference_client_realworld.py#L697) 接受本机默认值。启动包装脚本中传入 Tacumi 的 `config/config.yaml` 路径、`server_host` 和 `server_port`；设备配置路径的字段名见[客户端参数](realworld/config.py#L94)。内置夹爪参数为张开 `0.0 rad`、闭合 `2.95 rad`、舵机输入 `2753–2808`。

夹爪使用本机示教得到的电机位置（rad）。在 `gripper_settings` 中，`motor_position_max` 对应张开端，`motor_position_min` 对应闭合端。客户端据此把实时电机位置映射为模型开度（0=闭、1=开）。

真机推理的 `--tactile-image-layout` 默认为 `current_lr`，将当前对齐的左右触觉图并排拼成 224×224 的 RGB 图像。需要每指 8 帧历史拼图的 checkpoint 可显式传入 `--tactile-image-layout mosaic_4x4`。

相机、左右 Xense、xArm 和夹爪的对齐队列各保留最近 5 秒内入队的样本。采集频率决定每路保留的条数。时间对齐仍使用各路原有时间戳。

#### Xense 合包

Tacumi 的 `tactile/tactile_ros2_bundle.py` 在 `/xense/left/frame` 和 `/xense/right/frame` 发布 `TactileFrame`。每帧包含触觉图、220 个对齐 marker（440 个 XY 坐标分量）、700 个原始 marker 和六维力/力矩。推理和录像用 `header.stamp` 与第三视角图像对齐。话题前缀由 `tactile_settings.topic_prefix` 设置。

用 ROS 2 Humble 的 Python 3.10 环境，加载 Tacumi 已构建的消息工作区。终端的 `ROS_DOMAIN_ID` 应与发布器相同，否则相机可能正在采集，但客户端看不到图像。

```bash
source /opt/ros/humble/setup.bash
TACUMI_ROOT=/path/to/Tacumi
source "$TACUMI_ROOT/tactile/ros2_ws/install/setup.bash"
ros2 topic list -t
```

#### xArm Python SDK

在真机客户端的 Python 环境中安装 xArm SDK。[上游安装说明](https://github.com/xArm-Developer/xArm-Python-SDK#installation)

```bash
python -m pip install xarm-python-sdk
python -c "from xarm.wrapper import XArmAPI"
```

使用 `--tcp-frame-info` 打印力坐标变换，用 `--convert-tcp-force` 离线转换力日志。这两个入口在连接硬件前返回。真机推理命令会连接并驱动机械臂。

机械臂位姿与七关节角从只读 TCP `30003` 接收原生 100 Hz 上报，同帧反馈以本机接收时间入队。控制 SDK 通过 `30002` 富报文获取错误码等控制器状态，发运动命令前检查该状态持续更新。组观测时，从已接收的 xArm 上报中取最接近第三视角拍摄时间的一包。推理日志中的 `pose`、`pose_sdk` 和 `joints` 使用所选包的实际接收时间。

### 真机观测频率和时间告警

第一份实际发给推理服务的第三视角图像，其拍摄时间记作 `t0`。观测时间轴从 `t0` 起按默认 20 Hz 划分，后续目标时刻是 `t0 + 50 ms`、`t0 + 100 ms` 等。每个时刻先选择拍摄时间最接近的第三视角图，可等待至下一个节拍寻找时刻之后拍到的图，最多等 50 ms。腕部图、xArm、夹爪和两侧 Xense 再按所选图的实际拍摄时间各取最近样本。用过的图不重复发布，错过的节拍直接跳过。推理在上一请求结束并有新观测时继续发送。

第三视角图与观测时间轴的偏差，或其他所选样本与第三视角的偏差超过 50 ms 时，终端显示黄色 `[WARN]`。第三视角图像年龄告警默认关闭，排查延迟时可用 `--observation-age-warn-ms` 显式开启。每项最多每秒提示一次，告警会列出各项实际值和阈值。可用 `--alignment-warn-ms` 调整对齐阈值，`--observation-hz` 调整观测频率。推理日志保留实际拍摄时间 `master_ts`、目标时刻 `observation_grid_ts` 和它们的差 `third_grid_skew_ms`。

### 真机录像保存方式

在真机推理命令后追加 `--video-save-mode`，可选择以下输出：

| 参数 | 保存的视频 |
| --- | --- |
| `--video-save-mode combined` | 1 个 720p、20 FPS 四宫格 |
| `--video-save-mode separate` | 4 个独立视频，分别保存第三视角、腕部相机和左右触觉 |
| `--video-save-mode both` | 四宫格和四路独立视频，共 5 个（默认） |

所有选中的视频都在停止运行后编码，保存到本次实验目录。使用
`--no-save-aligned-videos` 可关闭录像。

### 真机夹紧力与 TCP 力转换

真机入口 `benchmarks/openpi/realworld/openpi_inference_client_realworld.py` 提供独立选项，
可以附在现有启动命令上：

- `--squeeze-method min|sum` 选择夹爪的目标和实测夹紧力算法。默认 `min` 为
  `2 * min(|Lz|, |Rz|)`，`sum` 为 `|Lz| + |Rz|`。
  `--squeeze-kp` 和 `--squeeze-feedforward` 可单独设置，默认分别为 `0.011`
  和 `1.1`。夹爪力闭环仍由 `--enable-force-kp-gripper` 开启。
- `--tcp-force-mode legacy|resultant` 选择位置反馈和诊断的力转换。
  默认 `resultant` 将左右指的力分别转到 TCP，求向量和，再转到基座坐标系，
  输出 `forces_base.jsonl`。`legacy` 先扣掉两指共同的夹紧分量，输出 `forces_tcp.jsonl`。
  可以根据实机接触和动作效果选择力反馈方案。位置反馈由 `--enable-applied-force-admittance`
  开启，在线诊断可用 `--record-tcp-force`。
  离线转换沿用 `--convert-tcp-force`，基座合力转换要求每条输入记录包含 `rotation_base_tcp`。

夹爪 Kp（`--squeeze-kp`）、接触后目标夹紧力的前馈系数（`--squeeze-feedforward`）以及机械臂 XYZ 位置 Kp（`--applied-force-pos-kp KX KY KZ`）都以默认值为起点。不同任务的物体和接触方式可能不同，要根据实机夹持是否稳定、末端接触时是否平稳分别调整。

例如，`--squeeze-method sum --squeeze-kp 0.04 --tcp-force-mode resultant`
可同时选择总夹紧力和基座合力转换。

历史实验使用以下参数。

| 原入口 | 主入口追加选项 |
| --- | --- |
| 真机 TCP 合力 | `--tcp-force-mode resultant --squeeze-kp 0.02 --squeeze-feedforward 1.8` |
| 真机 sum 夹紧力 | `--squeeze-method sum --squeeze-kp 0.04` |
| 仿真 sum 夹紧力 | 在 `benchmarks/openpi/sim/openpi_inference_client.py` 后加 `--squeeze-method sum` |

原 TCP 合力入口的 `--convert-base-force` 和 `--record-base-force` 分别对应主入口的
`--tcp-force-mode resultant --convert-tcp-force` 和 `--tcp-force-mode resultant --record-tcp-force`。

### 真机任务和提示词

默认任务套件为 `pick_and_place`。使用 `--task-index` 选择
[`pick_and_place.json`](../datasets/realworld/config/pick_and_place.json) 中同一
`task_id` 的 `language_instruction`。例如，任务 2 对应 Firmly 拿起 Coca-Cola 放进篮子。

```bash
python benchmarks/openpi/realworld/openpi_inference_client_realworld.py \
  --model-name t2-vla-realworld-all-step20000 --task-suite pick_and_place --task-index 2
```

使用 `--language-instruction` 可以覆盖预设提示词，也可以为 JSON 中未定义的任务编号指定提示词。

### 真机动作时序与热键

当前客户端固定以 20 Hz 执行基础动作，每个预测段最多取前 15 步，在相邻动作之间插 4 点，以 100 Hz 发送指令。首个 chunk 从推理结果到达时起步，后续 chunk 按第三视角的观测时间对齐。
机械臂、力和夹爪轨迹使用同一套动作融合。触觉历史每个已执行的基础动作步更新一次。

请求发完后，客户端默认最多等 1 秒收 WebSocket 回复（`--inference-timeout-sec`）。
执行线程没有未来动作时默认最多保持最后一个目标 2 秒（`--action-hold-timeout-sec`）。
两个计时分别开始，任一个超时都会结束本轮运行。

按 `e` 停止、保存记录并复位机械臂。按 Ctrl+C 停止并保存记录。
对以 `Firmly` 或 `Gently` 开头的指令启用 `--enable-prompt-hotkeys` 后，按 `g` 切换为 `Gently`，按 `f` 切换为 `Firmly`。切换时清空待执行动作并丢弃旧 prompt 的在途预测，
等到新预测前保持最后目标。结束后的标注提示接受 `s`（成功）或 `f`（失败）；`d` 会删除本轮目录。

### 离线力转换

```bash
python benchmarks/openpi/realworld/openpi_inference_client_realworld.py \
  --convert-tcp-force /path/to/run/forces.jsonl
```

输入也可以是 run 目录，或包含直属 `task*_run*` 子目录的任务目录。
默认跳过两个目标文件均已存在且非空的 run。已有部分输出时报告错误。
用 `--no-tcp-force-skip-existing` 重画，或用 `--tcp-force-output-dir` 另存。
`--enable-causal-force-filter` 会在各指局部系对离线原始测量做因果滤波，在线模式
则复用 ROS 已滤波的值。三个 `--tcp-force-*-rotvec` 选项的单位是 rad，表示源力
坐标系到 TCP 的旋转。历史数据应使用采集时的安装方向。

### Replay Plus 提示词

用 `--language-instruction` 传入与训练数据相同的指令。例如，雪碧罐的轻抓指令是 `Gently grasp the Sprite soda can and place it in the basket`。用力抓取时将首词换成 `Firmly`。完整指令保存在数据集的 `meta/tasks.jsonl`，物体名称如下。

| 物体 | 提示词中的名称 |
| --- | --- |
| 吉百利怡口莲糖盒 | Cadbury candy box |
| 玻璃牛奶瓶 | glass milk bottle |
| 冰淇淋桶 | ice cream container |
| 绿箭口香糖 | Wrigley's Doublemint chewing gum pack |
| Flora Light 盒 | Flora Light spread tub |
| 浅蓝色燕麦盒 | light blue oat flakes box |
| 雪碧罐 | Sprite soda can |
| 面包储物罐 | bread storage tin |
| 布朗尼预拌粉盒 | brownie baking mix box |
| 漂白清洁剂瓶 | cleanser bottle |
| 酸奶瓶 | yogurt drink bottle |
| 蓝色随行杯 | blue tumbler |
| 芥末挤压瓶 | mustard squeeze bottle |
| 番茄汤罐 | tomato soup can |
| 盒装牛奶 | milk carton |
