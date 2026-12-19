<h1 align="center">Taco</h1>
<p align="center"><strong>Tacinf 的力感知回放与仿真–真机配对评估</strong></p>

<p align="center">
  <a href="https://tacinf.github.io/#taco"><img src="https://img.shields.io/badge/Project-Tacinf-2C6E49?style=flat-square" alt="Tacinf 项目主页"></a>
  <a href="https://arxiv.org/abs/2611.29240"><img src="https://img.shields.io/badge/arXiv-2611.29240-B31B1B?style=flat-square" alt="Tacinf 论文"></a>
  <a href="LICENCE"><img src="https://img.shields.io/badge/License-Apache%202.0-2563A6?style=flat-square" alt="Apache 2.0 许可证"></a>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="#安装">安装</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="https://github.com/NathanWu7/T2-VLA">T2-VLA</a> ·
  <a href="#taco-数据集与检查点">数据集与检查点</a> ·
  <a href="#引用">引用</a>
</p>

---

## 项目简介

**Taco** 是 Tacinf 中用于仿真和真机配对评估的模块。它沿用原版 Tabero 的回放流程，在 Isaac Sim 中对齐真机的 xArm、任务物体、相机视角和触觉响应，便于用同一套任务和语言指令评估策略在两个域中的表现。[Tacinf 技术报告](https://arxiv.org/abs/2611.29240) · [原版 Tabero](https://github.com/NathanWu7/Tabero)

Taco 模型的训练和推理服务统一由 T2-VLA 提供，仿真与真机客户端都连接该服务。Taco 客户端负责执行任务并记录评估结果。[T2-VLA][policy-server]

## 演示

[![Taco 真机与仿真配对回放](docs/assets/taco-real2sim.gif)](https://tacinf.github.io/assets/video/taco-real2sim.mp4)

配对回放对照真机与仿真的第三视角、腕部相机和触觉观测。 [播放 MP4 视频](https://tacinf.github.io/assets/video/taco-real2sim.mp4)

## 主要贡献

| 工作流 | Taco 提供的功能 |
| --- | --- |
| **真机到仿真回放** | 在对齐场景中回放 xArm 示范，并导出同步的相机图像、触觉观测和指尖力。 |
| **策略配对评估** | 在同一套任务及用力或轻柔指令下，比较仿真与真机的操作成功率和握力。 |
| **混合数据后训练** | 将回放轨迹转换为 LeRobot 格式，与遥操作和手持 Tacumi 示范混合使用。 |

## 安装

运行策略评估时，先在推理主机准备独立的 T2-VLA 环境。只需回放示范时，从[克隆 Taco](#克隆-taco)开始。

### 配置 T2-VLA 推理环境

推理主机需要 NVIDIA GPU、`uv` 和 Git LFS。T2-VLA 使用 `uv` 创建独立的 Python 3.11 环境。首次安装时执行以下命令。[T2-VLA 安装指南][policy-install]

```bash
git clone --recurse-submodules https://github.com/NathanWu7/T2-VLA.git
cd T2-VLA
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
cd ..
```

### 克隆 Taco

Isaac Sim 5.1 的 Linux wheel 需要 Python 3.11 和 glibc 2.35 或更高版本。[系统要求][sim-requirements]

回放验证使用 Ubuntu 22.04.5 x86_64、RTX 4090 和 NVIDIA 驱动 580.126.09。以下命令固定 `taco` 独立环境中的主要 Python 包。可用 `nvidia-smi` 核对本机 GPU 和驱动，并按 NVIDIA 的要求确认兼容性。[系统要求][sim-requirements]

```bash
git clone https://github.com/xiangixn/Taco.git
cd Taco
```

如果使用发布压缩包，解压后进入其根目录。后续命令均在仓库根目录的 Bash 中执行。

### 创建 Python 3.11 Conda 环境

创建名为 `taco` 的 Python 3.11 Conda 环境。若 Bash 尚未初始化 Conda，先执行 `source "$(conda info --base)/etc/profile.d/conda.sh"`。[Conda 安装指南][conda-install]

```bash
conda create -n taco python=3.11 pip
conda activate taco
python --version
python -m pip --version
```

确认 pip 输出的路径属于当前环境。后续安装步骤都在这个环境中执行。

### 安装 Isaac Sim 5.1.0

[NVIDIA Isaac Sim 5.1.0 官方 pip 安装指南][sim-pip]

在当前 `taco` 环境中安装 CUDA 12.8 版 PyTorch wheel，再用 GPU 解一次线性方程。仿真回放设置 USD 物体位姿时会用到同一个算子。[PyTorch 2.7.0 安装包][torch-wheels]

```bash
python -m pip install pip==25.3 setuptools==80.9.0 wheel==0.45.1
python -m pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128 \
  --extra-index-url https://download.pytorch.org/whl/cu128
python -c 'import torch; a=torch.eye(2, device="cuda"); print(torch.linalg.solve(a, a))'
```

<details>
<summary>CUDA 求解找不到 libtorch_cuda_linalg.so</summary>

仅当 GPU 求解报错找不到 `libtorch_cuda_linalg.so` 时启用这个处理。脚本从当前环境的 PyTorch 安装位置查找库文件；确认文件存在后，将目录加入当前终端的库搜索路径，再重跑上面的 GPU 检查。若 wheel 中缺少该文件，重新安装上面指定的 PyTorch wheel。

```bash
TORCH_LIB="$(python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent / "lib")')" &&
  test -r "$TORCH_LIB/libtorch_cuda_linalg.so" &&
  export LD_LIBRARY_PATH="$TORCH_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

</details>

从 NVIDIA 软件包索引下载仿真器及其扩展缓存。

```bash
python -m pip install 'isaacsim[all,extscache]==5.1.0' \
  --extra-index-url https://pypi.nvidia.com
```

### 安装 Isaac Lab v2.3.0 和 Taco

在 Taco 仓库旁克隆 Isaac Lab v2.3.0。若 Git 传输中断，也可从[该版本发布页][lab-release]下载 Source code，将解压目录命名为 `../IsaacLab`，再从 `LAB=...` 开始执行。[Isaac Lab 安装说明][lab-install]

```bash
git clone --depth 1 --branch v2.3.0 https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
LAB=../IsaacLab/source
python -m pip install --no-build-isolation flatdict==4.0.1
python -m pip install 'isaacsim[all,extscache]==5.1.0' \
  -e "$LAB/isaaclab" -e "$LAB/isaaclab_assets" -e "$LAB/isaaclab_tasks" \
  -e "$LAB/isaaclab_rl" -e "$LAB/isaaclab_mimic" -e source/tac_manip \
  huggingface_hub==1.16.1 typer==0.22.0
python -m pip check
```

全新 Python 3.11 环境已通过 `pip check`，task 2 在有窗口和无显示器的 SSH 会话中均回放成功。Lab v2.3.1 固定的 Starlette 版本与 Isaac Sim 的 FastAPI 依赖冲突。Lab v2.2.1 缺少 Taco 注册任务时需要导入的 `manipulation.place` 模块。

### 安装 OpenPI 仿真客户端

如果要运行仿真策略评估，在同一个 Taco Conda 环境中安装一次客户端。以下版本用于兼容 Isaac Sim 5.1.0。

```bash
python -m pip install -e 'benchmarks/openpi/openpi-client[sim]' \
  tyro==0.9.17 typeguard==4.4.2 typing-extensions==4.12.2
python -m pip check
```

### 检查 Taco 环境

装完 Taco 及所需的可选仿真客户端后，核对核心版本并重跑 GPU 求解。这些检查覆盖指定的 Python 和核心包版本。间接依赖可能随系统和安装时间变化。

```bash
python -m pip check && python - <<'PYTHON'
import sys
from importlib.metadata import version

from packaging.version import Version

if sys.version_info[:2] != (3, 11):
    raise SystemExit(f"Expected Python 3.11, found {sys.version.split()[0]}")

expected = {
    "isaacsim": "5.1.0",
    "torch": "2.7.0+cu128",
    "torchvision": "0.22.0+cu128",
}
for name, pinned in expected.items():
    installed = version(name)
    if Version(installed) != Version(pinned):
        raise SystemExit(f"Expected {name}=={pinned}, found {installed}")
    print(f"{name}=={installed}")

import torch

a = torch.eye(2, device="cuda")
print(torch.linalg.solve(a, a))
PYTHON
```

### 首次启动与运行资产

在交互终端运行 `python -c 'import isaacsim'`。首次导入时按提示确认 [NVIDIA Omniverse 许可][kit-eula]。若用多行 `python -c` 创建 `SimulationApp` 遇到退出码 139，把同一段代码保存为 `.py` 后运行。通过无显示器的 SSH 会话回放时，在下方批量回放命令末尾加上 `--headless`。

下载锁定版本的运行资产到 `.assets/`，再按清单校验文件。[Hugging Face 运行资产][runtime-assets]

```bash
python assets/hf_assets.py fetch
python assets/hf_assets.py check
```

## 快速开始

从 Taco 仓库根目录激活 Taco Conda 环境，再运行回放或仿真评估。

```bash
conda activate taco
```

### 批量回放

[抓取放置任务](benchmarks/datasets/realworld/config/pick_and_place.json)涵盖维他奶、可口可乐和饼干，每种物体各有用力与轻柔抓取。示例选取任务 2（用力抓取可口可乐）的第一个匹配 HDF5 文件。回放所有匹配文件时省略 `--limit_per_task`。

`--video` 使用 `/usr/bin/ffmpeg` 导出视频。在 Ubuntu 上缺少 FFmpeg 时，可用 `sudo apt install ffmpeg` 安装。

```bash
python scripts/tools/replay/replay_realworld.py \
  --task_suite pick_and_place --task_ids 2 --limit_per_task 1 \
  --video
```

RealWorld 的 xArm UMI 回放默认使用 [Xense 视触觉仿真](docs/tactile.md)，需先安装 XenSim 运行包。加 `--video` 导出第三视角、腕部相机和左右指触觉（`tactile_rgb`）共四路 RGB 视频。

用 20 Hz 末端位姿轨迹和夹爪二值开合指令回放时，这三种物体和试管（`real_plus` 任务 3）默认启用 Xense 指尖力估计器。HDF5 中的 `obs/gripper_sdk_force_estimate_N` 保存估计值，`obs/physx_pad_force_N` 保存 PhysX 指垫反力。

用 `Finished replaying` 核对成功与失败数。启动出错时，查看日志里的 `[ReplayInit]` 和异常堆栈。

每行动作推进 0.05 秒。5 Hz 的录制轨迹直接回放会快 4 倍。保持原时长的做法见[回放时间预检](.agents/skills/taberox-run-replay/SKILL.md#时间预检)。

默认打开仿真窗口，无显示器时可加 `--headless`。输入目录为 `benchmarks/datasets/realworld/assembled_hdf5`。默认输出在 `benchmarks/datasets/replay/replay_YYYYMMDD_HHMMSS/` 下生成 `replayed_demos/` 和 `video_datasets/`。[Tacumi 数据组装指南](.agents/skills/taberox-assemble-replay-data/SKILL.md)

### 策略评估

#### 在 T2-VLA 启动策略服务

完成 [T2-VLA 环境配置](#配置-t2-vla-推理环境)后，在推理主机的独立终端进入 T2-VLA 仓库根目录。示例使用 Pick and Place VR 模型的 step 29999 权重。[T2-VLA 服务启动指南][policy-serving-guide]

```bash
HF_OWNER=xiangxin0923 bash server.sh pi05_lora_tacfield_pick_and_place_vr_current_nostate 29999
```

启动脚本会下载检查点，并在默认端口 `8000` 提供 WebSocket 服务。仿真和真机 Taco 客户端均连接该服务。发布权重位于 Hugging Face 模型仓库的 `checkpoints/<配置名>/<实验名>/29999/`，实验名与配置名相同。

#### 运行 Taco 客户端

完成 [OpenPI 仿真客户端安装](#安装-openpi-仿真客户端)后，在 Taco 仓库根目录运行下方命令，用默认的 `hybrid_tactile` 控制器和任务 2 的力对齐参数评估仿真任务 2。使用原始力训练的权重可加 `--force-alignment none`。服务部署在另一台机器时，将 `--server-host` 改为 T2-VLA 服务地址。

```bash
export HDF5_TRAJ_SOURCE_DIR="$PWD/benchmarks/datasets/realworld/assembled_hdf5"
python benchmarks/openpi/sim/openpi_inference_client.py \
  --server-host 127.0.0.1 --server-port 8000 --task-domain realworld --task-id 2 \
  --hdf5-folder "$HDF5_TRAJ_SOURCE_DIR" \
  --num-total-experiments 1 --no-headless
```

真机端使用独立的 ROS 2 Humble Python 3.10 环境，并确保能导入 `rclpy` 和 xArm Python SDK。[硬件配置](benchmarks/openpi/README.md#真机设备配置) · [真机客户端](benchmarks/openpi/realworld/openpi_inference_client_realworld.py) · [批量评估](benchmarks/openpi/sim/openpi_task_eval.py)

## 论文实验结果

| 实验 | 论文报告结果 |
| --- | --- |
| 仿真与真机的一致性 | 对 8 个策略变体，仿真与真机的平均任务成功率达到 Pearson **r = 0.998**，平均最大排名违背（MMRV）为 **0.010**。 |
| 语言条件力控 | 在报告了力测量的 4 个策略中，3 个评估任务在仿真和真机上均表现为用力指令下的平均握力高于轻柔指令。 |
| 混合数据后训练 | 在物体位置和物体实例均随机化的设置下，混合遥操作、仿真和 Tacumi 数据，相比仅使用遥操作数据，将真机平均任务成功率从 **20% 提高到 60%**。 |

评估协议、实测握力与策略目标力的定义见论文。[技术报告](https://arxiv.org/abs/2611.29240) · [Taco 实验结果](https://tacinf.github.io/#taco)

## Taco 数据集与检查点

### 数据集

任务数按语言指令统计。

| 任务组 | 数据集 | 来源 | 任务数 |
| --- | --- | --- | --- |
| Pick and Place | [VR](https://huggingface.co/datasets/xiangxin0923/taco_pick_and_place_vr_current) | VR 遥操作 | 6 |
| Pick and Place | [Replay (4×4)](https://huggingface.co/datasets/xiangxin0923/taco_pick_and_place_sim_replay_4x4) | 仿真回放 | 6 |
| Pick and Place | [Replay (Current)](https://huggingface.co/datasets/xiangxin0923/taco_pick_and_place_sim_replay_current) | 仿真回放 | 6 |
| Pick and Place | [ReplayPlus](https://huggingface.co/datasets/xiangxin0923/taco_pick_and_place_sim_replay_plus_current) | 仿真增广回放 | 30 |
| Pick and Place | [UMI](https://huggingface.co/datasets/xiangxin0923/taco_pick_and_place_umi_current) | 手持 UMI | 6 |
| Real++ | [VR](https://huggingface.co/datasets/xiangxin0923/taco_real_plus_vr_current) | VR 遥操作 | 3 |
| Supplemental | [UMI](https://huggingface.co/datasets/xiangxin0923/taco_supplemental_umi_current) | 手持 UMI | 8 |
| Supplemental | [VR](https://huggingface.co/datasets/xiangxin0923/taco_supplemental_vr_current) | VR 遥操作 | 5 |

### 检查点

以下链接均指向 step `29999`。运行 `server.sh` 时，第一个参数填写模型仓库名中账号后的部分，第二个参数填写 `29999`。

<details>
<summary>Pick and Place · 仿真与 Sim-to-Real</summary>

| 策略 | 评估范围 | 检查点 |
| --- | --- | --- |
| π₀ 力编码器 | 仿真与 Sim-to-Real | [Step 29999](https://huggingface.co/xiangxin0923/pi0_lora_tacforce_enc_pick_and_place_sim_replay_4x4/tree/7239c132dd9056beda02b83ce986c5a45cf0d76f/checkpoints/pi0_lora_tacforce_enc_pick_and_place_sim_replay_4x4/pi0_lora_tacforce_enc_pick_and_place_sim_replay_4x4/29999) |
| π₀ 力解码器 | 仿真与 Sim-to-Real | [Step 29999](https://huggingface.co/xiangxin0923/pi0_lora_tacforce_dec_pick_and_place_sim_replay_4x4/tree/f198f9b05f97b9c342eeb10305918f1d23dcaf2a/checkpoints/pi0_lora_tacforce_dec_pick_and_place_sim_replay_4x4/pi0_lora_tacforce_dec_pick_and_place_sim_replay_4x4/29999) |
| π₀ 标记点位移场 | 仿真与 Sim-to-Real | [Step 29999](https://huggingface.co/xiangxin0923/pi0_lora_tacfield_pick_and_place_sim_replay_4x4/tree/524f577e243332b10f7e1d57d6dac14f73dab11d/checkpoints/pi0_lora_tacfield_pick_and_place_sim_replay_4x4/pi0_lora_tacfield_pick_and_place_sim_replay_4x4/29999) |
| π₀.₅ 标记点位移场（含状态） | 仿真与 Sim-to-Real | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_sim_replay_4x4/tree/ff5a976fcbfa3777b33509bb35b4e2f12b6919ca/checkpoints/pi05_lora_tacfield_pick_and_place_sim_replay_4x4/pi05_lora_tacfield_pick_and_place_sim_replay_4x4/29999) |
| π₀.₅ 标记点位移场（无状态） | 仿真与 Sim-to-Real | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_sim_replay_4x4_nostate/tree/d0d173d7886216fb35032ff1feb14fddf05dd8c6/checkpoints/pi05_lora_tacfield_pick_and_place_sim_replay_4x4_nostate/pi05_lora_tacfield_pick_and_place_sim_replay_4x4_nostate/29999) |
| π₀.₅ 触觉图像（无状态） | 仿真与 Sim-to-Real | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacimg_pick_and_place_sim_replay_current_nostate/tree/8a86e57fa51df3c3b39abca5609ecc13de594699/checkpoints/pi05_lora_tacimg_pick_and_place_sim_replay_current_nostate/pi05_lora_tacimg_pick_and_place_sim_replay_current_nostate/29999) |
| π₀.₅ 无触觉基线 | 仿真与 Sim-to-Real | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_notac_pick_and_place_sim_replay_4x4/tree/38babccdc1ad6c63f6a7d52f0deb05be48639e35/checkpoints/pi05_lora_notac_pick_and_place_sim_replay_4x4/pi05_lora_notac_pick_and_place_sim_replay_4x4/29999) |
| π₀ 触觉图像（无力监督） | 仿真与 Sim-to-Real | [Step 29999](https://huggingface.co/xiangxin0923/pi0_lora_tacimgwo_pick_and_place_sim_replay_4x4/tree/a22df4370e70bd7ff516d8546d69cf9a955906f8/checkpoints/pi0_lora_tacimgwo_pick_and_place_sim_replay_4x4/pi0_lora_tacimgwo_pick_and_place_sim_replay_4x4/29999) |

</details>

<details>
<summary>Real++ · 控制器评估</summary>

| 策略 | 评估条件 | 检查点 |
| --- | --- | --- |
| π₀.₅ 标记点位移场（无状态） | 控制器开启与关闭 | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_real_plus_vr_current_nostate/tree/4c41e890977cc0051dc16a6f9706cecb0451f3b8/checkpoints/pi05_lora_tacfield_real_plus_vr_current_nostate/pi05_lora_tacfield_real_plus_vr_current_nostate/29999) |
| π₀.₅ 触觉图像（无状态） | 控制器开启 | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacimg_real_plus_vr_current_nostate/tree/90124ce79d264eae6dcda29770dacbca0d55cd43/checkpoints/pi05_lora_tacimg_real_plus_vr_current_nostate/pi05_lora_tacimg_real_plus_vr_current_nostate/29999) |

</details>

<details>
<summary>Pick and Place · 联合训练</summary>

此处的 Sim 由仿真回放和 ReplayPlus 组成。

| 训练组合 | 检查点 |
| --- | --- |
| VR only | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_vr_current_nostate/tree/08f090fd16542353fc1999bbd26846590ce95545/checkpoints/pi05_lora_tacfield_pick_and_place_vr_current_nostate/pi05_lora_tacfield_pick_and_place_vr_current_nostate/29999) |
| UMI only | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_umi_current_nostate/tree/ffcc081969eb1a77ee7f1a3015c17f35928a7e08/checkpoints/pi05_lora_tacfield_pick_and_place_umi_current_nostate/pi05_lora_tacfield_pick_and_place_umi_current_nostate/29999) |
| VR + UMI | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_vr_umi_nostate/tree/bb2f4e75b342ef63f09a73ba9db38837789e152c/checkpoints/pi05_lora_tacfield_pick_and_place_vr_umi_nostate/pi05_lora_tacfield_pick_and_place_vr_umi_nostate/29999) |
| VR + Sim | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_vr_sim_nostate/tree/c5b8baff0cd877a4f5d4c49a5ec3a49fef7269d0/checkpoints/pi05_lora_tacfield_pick_and_place_vr_sim_nostate/pi05_lora_tacfield_pick_and_place_vr_sim_nostate/29999) |
| Sim + UMI | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_sim_umi_nostate/tree/6ce285d9e79b4b43ee69a96d2d6c0d8e9cd483e4/checkpoints/pi05_lora_tacfield_pick_and_place_sim_umi_nostate/pi05_lora_tacfield_pick_and_place_sim_umi_nostate/29999) |
| VR + Sim + UMI | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_vr_sim_umi_nostate/tree/107f28be4f7f5c593b007ba0ae58561e83cee71b/checkpoints/pi05_lora_tacfield_pick_and_place_vr_sim_umi_nostate/pi05_lora_tacfield_pick_and_place_vr_sim_umi_nostate/29999) |

</details>

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [`source/tac_manip/`](source/tac_manip/) | Isaac Lab 扩展，包含任务环境、机器人资产和触觉传感器 |
| [`scripts/tools/`](scripts/tools/) | 场景构建、回放、数据转换和评估工具 |
| [`benchmarks/openpi/`](benchmarks/openpi/) | 仿真与真机 OpenPI 推理客户端 |
| [`benchmarks/datasets/realworld/`](benchmarks/datasets/realworld/) | Taco 任务配置与示范数据目录约定 |
| [`docs/`](docs/) | 运行资产、回放格式和触觉仿真文档 |

## 指南

- [运行资产](docs/hf_assets.md) · [回放数据格式](docs/realworld_replay_data_spec.md) · [触觉仿真](docs/tactile.md)
- [回放工具与 LIBERO](scripts/tools/README.md) · [LeRobot 转换](.agents/skills/taberox-convert-publish/SKILL.md) · [OpenPI 指南](benchmarks/openpi/README.md)

## 引用

在研究中使用 Taco 时，请引用 Tacinf。

```bibtex
@misc{wu2026tacinf,
  title         = {{Tacinf}: A Unified Tactile Infrastructure for Robot Manipulation},
  author        = {Wu, Qiwei and Chen, Xiangyu and Xiang, Xin and Zhang, Rui and
                   Kang, Yihang and Chen, Weiran and Xie, Zikang and Li, Yangfan and
                   Wang, Tao and Wang, Xiangzheng and Bi, Tianyi and Zhang, Zhiyan and
                   Wang, Xianpeng and Zhou, Mingqian and Yu, Yan and Li, Chuanyu and
                   Zhang, Wenjie and Li, Tao and Zhang, Weihua and Xu, Renjing and
                   Lai, Junjie},
  year          = {2026},
  eprint        = {2611.29240},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.29240}
}
```

## 许可证

代码采用 [Apache 2.0 许可证](LICENCE)。运行资产的访问方式见[运行资产指南](docs/hf_assets.md)。原始基准的设计见 [Tabero 论文](https://proceedings.mlr.press/v306/wu26cb.html)。

[sim-pip]: https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html#installation-using-pip
[torch-wheels]: https://pytorch.org/get-started/previous-versions/#v270
[kit-eula]: https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/licenses-isaac-sim.html
[conda-install]: https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html
[lab-release]: https://github.com/isaac-sim/IsaacLab/releases/tag/v2.3.0
[lab-install]: https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/pip_installation.html
[sim-requirements]: https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html
[runtime-assets]: https://huggingface.co/datasets/xiangxin0923/Taco-assets
[policy-server]: https://github.com/NathanWu7/T2-VLA
[policy-serving-guide]: https://github.com/NathanWu7/T2-VLA#3-spinning-up-a-policy-server-and-running-inference
[policy-install]: https://github.com/NathanWu7/T2-VLA#installation
