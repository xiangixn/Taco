<h1 align="center">Taco</h1>
<p align="center"><strong>Force-aware replay and sim-to-real evaluation in Tacinf</strong></p>

<p align="center">
  <a href="https://tacinf.github.io/#taco"><img src="https://img.shields.io/badge/Project-Tacinf-2C6E49?style=flat-square" alt="Tacinf project page"></a>
  <a href="https://arxiv.org/abs/2611.29240"><img src="https://img.shields.io/badge/arXiv-2611.29240-B31B1B?style=flat-square" alt="Tacinf paper on arXiv"></a>
  <a href="LICENCE"><img src="https://img.shields.io/badge/License-Apache%202.0-2563A6?style=flat-square" alt="Apache 2.0 license"></a>
</p>

<p align="center">
  <a href="README_zh-CN.md">简体中文</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="https://github.com/NathanWu7/T2-VLA">T2-VLA</a> ·
  <a href="#taco-datasets-and-checkpoints">Datasets and checkpoints</a> ·
  <a href="#citation">Citation</a>
</p>

---

## Overview

**Taco** is the task-aligned sim-to-real evaluation module of Tacinf. It builds on the original Tabero replay pipeline and matches the xArm robot, task objects, camera views, and tactile response in Isaac Sim to the physical setup. The same tasks and language instructions can then be used to evaluate a policy in both domains. [Tacinf technical report](https://arxiv.org/abs/2611.29240) · [Original Tabero](https://github.com/NathanWu7/Tabero)

For all Taco checkpoints, T2-VLA handles model training and serves policy predictions to both simulation and real-robot clients. Taco's clients connect to that service to run tasks and record evaluation results. [T2-VLA][policy-server]

## Demo

[![Taco replay of the real robot and matched simulation](docs/assets/taco-real2sim.gif)](https://tacinf.github.io/assets/video/taco-real2sim.mp4)

The replay compares third-person and wrist camera views alongside tactile observations. [Watch the MP4](https://tacinf.github.io/assets/video/taco-real2sim.mp4)

## Key contributions

| Workflow | What Taco provides |
| --- | --- |
| **Real-to-sim replay** | Replay xArm demonstrations in matched scenes and export synchronized camera images, tactile observations, and fingertip forces. |
| **Paired policy evaluation** | Use a shared task suite and firm or gentle instructions to compare success and grip force in simulation and on the real robot. |
| **Mixed-data post-training** | Convert replayed episodes to LeRobot format and combine them with teleoperation and handheld Tacumi demonstrations. |

## Installation

For policy evaluation, prepare a separate T2-VLA environment on the inference host. For demonstration replay, start with [Clone Taco](#clone-taco).

### Prepare the T2-VLA inference environment

The inference host needs an NVIDIA GPU, `uv`, and Git LFS. T2-VLA uses `uv` to create its own Python 3.11 environment. Run these commands for the first installation. [T2-VLA installation guide][policy-install]

```bash
git clone --recurse-submodules https://github.com/NathanWu7/T2-VLA.git
cd T2-VLA
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
cd ..
```

### Clone Taco

Isaac Sim 5.1 wheels for Linux require Python 3.11 and glibc 2.35 or later. [System requirements][sim-requirements]

Replay was validated on Ubuntu 22.04.5 x86_64 with an RTX 4090 and NVIDIA driver 580.126.09. The commands below pin the core Python packages in the dedicated `taco` environment. Use `nvidia-smi` to check your GPU and driver against NVIDIA’s requirements. [System requirements][sim-requirements]

```bash
git clone https://github.com/xiangixn/Taco.git
cd Taco
```

If you are using a release archive, extract it and open its root directory. Run the remaining commands from the repository root in Bash.

### Create a Python 3.11 Conda environment

Use a Conda environment named `taco` with Python 3.11. If Bash cannot activate Conda environments yet, run `source "$(conda info --base)/etc/profile.d/conda.sh"` first. [Conda installation guide][conda-install]

```bash
conda create -n taco python=3.11 pip
conda activate taco
python --version
python -m pip --version
```

Check that pip reports a path inside the active environment. Keep it active for the remaining installation steps.

### Install Isaac Sim 5.1.0

[NVIDIA Isaac Sim 5.1.0 official pip installation guide][sim-pip]

Install the CUDA 12.8 PyTorch wheels in the active `taco` environment and solve a small linear system on the GPU. Replay uses this operation when setting USD asset poses. [PyTorch 2.7.0 wheels][torch-wheels]

```bash
python -m pip install pip==25.3 setuptools==80.9.0 wheel==0.45.1
python -m pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128 \
  --extra-index-url https://download.pytorch.org/whl/cu128
python -c 'import torch; a=torch.eye(2, device="cuda"); print(torch.linalg.solve(a, a))'
```

<details>
<summary>CUDA solve cannot load libtorch_cuda_linalg.so</summary>

Use this workaround only if the GPU solve reports that it cannot load `libtorch_cuda_linalg.so`. The command locates the library in the active PyTorch installation and adds its directory to the current shell’s library search path when the file exists. Then repeat the GPU check. Reinstall the pinned PyTorch wheel above if the file is missing.

```bash
TORCH_LIB="$(python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).resolve().parent / "lib")')" &&
  test -r "$TORCH_LIB/libtorch_cuda_linalg.so" &&
  export LD_LIBRARY_PATH="$TORCH_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

</details>

Download the simulator and its extension cache from NVIDIA’s package index.

```bash
python -m pip install 'isaacsim[all,extscache]==5.1.0' \
  --extra-index-url https://pypi.nvidia.com
```

### Install Isaac Lab v2.3.0 and Taco

Clone Isaac Lab v2.3.0 next to Taco. If the Git transfer is interrupted, download the source archive from the [release page][lab-release], extract it as `../IsaacLab`, and continue at `LAB=...`. [Isaac Lab installation][lab-install]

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

A clean Python 3.11 installation passed `pip check` and replayed task 2 both with a window and in a headless SSH session. Lab v2.3.1 pins a Starlette version that conflicts with Isaac Sim’s FastAPI dependency. Lab v2.2.1 lacks the `manipulation.place` module Taco imports during task registration.

### Install the OpenPI simulation client

For simulation policy evaluation, install the client once in the same Taco Conda environment. Keep the pinned versions for Isaac Sim 5.1.0 compatibility.

```bash
python -m pip install -e 'benchmarks/openpi/openpi-client[sim]' \
  tyro==0.9.17 typeguard==4.4.2 typing-extensions==4.12.2
python -m pip check
```

### Verify the Taco environment

After installing Taco and any optional simulation client, check the core package versions and repeat the GPU solve. These checks verify the pinned core stack. Transitive dependencies can vary by platform and installation date.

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

### First launch and runtime assets

Run `python -c 'import isaacsim'` in an interactive terminal. Follow the [NVIDIA Omniverse license][kit-eula] prompt on first import. If a multiline `python -c` command that creates a `SimulationApp` exits with code 139, save the same code to a `.py` file and run it. For replay over SSH without a display, add `--headless` to the batch command below.

Download the pinned runtime assets into `.assets/` and verify them against the manifest. [Hugging Face runtime assets][runtime-assets]

```bash
python assets/hf_assets.py fetch
python assets/hf_assets.py check
```

## Quick start

Activate the Taco Conda environment from the Taco repository root before running replay or simulation evaluation.

```bash
conda activate taco
```

### Batch replay

The [pick-and-place suite](benchmarks/datasets/realworld/config/pick_and_place.json) pairs firm and gentle grasps for Vitasoy, Coca-Cola, and cookies. The example uses the first matching HDF5 file for task 2 (firm Coca-Cola). Omit `--limit_per_task` to replay all matching files.

The `--video` option uses `/usr/bin/ffmpeg`. On Ubuntu, install FFmpeg with `sudo apt install ffmpeg` if needed.

```bash
python scripts/tools/replay/replay_realworld.py \
  --task_suite pick_and_place --task_ids 2 --limit_per_task 1 \
  --video
```

RealWorld xArm UMI replay uses [Xense Tactile Simulation](docs/tactile.md) by default. Install the XenSim runtime before replay. With `--video`, you get third-person and wrist RGB videos plus one `tactile_rgb` video per finger.

For these three objects and the test tube (`real_plus` task 3), 20 Hz end-effector replay with binary gripper commands uses the Xense force estimator. The HDF5 file stores the estimates in `obs/gripper_sdk_force_estimate_N` and the PhysX contact forces in `obs/physx_pad_force_N`.

Check the `Finished replaying` success and failure counts. For a startup failure, look for the `[ReplayInit]` message and traceback.

Each row advances the simulator by 0.05 s. A 5 Hz recording replays at four times its recorded speed. For the original duration, see the [replay timing guide](.agents/skills/taberox-run-replay/SKILL.md#时间预检).

The simulator opens a window by default. Use `--headless` for a machine without a display. Input comes from `benchmarks/datasets/realworld/assembled_hdf5`. With the default output settings, the batch writes HDF5 and videos to `replayed_demos/` and `video_datasets/` under `benchmarks/datasets/replay/replay_YYYYMMDD_HHMMSS/`. [Tacumi assembly guide](.agents/skills/taberox-assemble-replay-data/SKILL.md)

### Policy evaluation

#### Start the T2-VLA policy server

After [setting up the T2-VLA environment](#prepare-the-t2-vla-inference-environment), open a separate terminal on the inference host and enter the T2-VLA repository root. The example serves the Pick and Place VR model at step 29999. [T2-VLA serving guide][policy-serving-guide]

```bash
HF_OWNER=xiangxin0923 bash server.sh pi05_lora_tacfield_pick_and_place_vr_current_nostate 29999
```

The launcher downloads the checkpoint and serves it over WebSocket on port `8000` by default. Both Taco evaluation clients connect to this service. In each Hugging Face model repository, the weights are stored under `checkpoints/<config>/<experiment>/29999/`, where the experiment name matches the config name.

#### Run the Taco client

After installing the [OpenPI simulation client](#install-the-openpi-simulation-client), run the example below from the Taco checkout. It evaluates simulation task 2 with the default `hybrid_tactile` controller and task 2 force alignment. Use `--force-alignment none` for a checkpoint trained on unaligned forces. Set `--server-host` to the T2-VLA server address when serving from another machine.

```bash
export HDF5_TRAJ_SOURCE_DIR="$PWD/benchmarks/datasets/realworld/assembled_hdf5"
python benchmarks/openpi/sim/openpi_inference_client.py \
  --server-host 127.0.0.1 --server-port 8000 --task-domain realworld --task-id 2 \
  --hdf5-folder "$HDF5_TRAJ_SOURCE_DIR" \
  --num-total-experiments 1 --no-headless
```

On the robot, use a separate ROS 2 Humble Python 3.10 environment with `rclpy` and the xArm Python SDK. [Hardware setup](benchmarks/openpi/README.md#真机设备配置) · [Real-robot client](benchmarks/openpi/realworld/openpi_inference_client_realworld.py) · [Batch evaluation](benchmarks/openpi/sim/openpi_task_eval.py)

## Experimental results

| Experiment | Reported result |
| --- | --- |
| Sim-to-real agreement | Across eight policy variants, mean task success in simulation and on the real robot yielded Pearson **r = 0.998** and a **Mean Maximum Rank Violation (MMRV) of 0.010**. |
| Language-conditioned force | For the four policies with reported force measurements, firm instructions produced higher mean grip force than gentle instructions on all three evaluated tasks in both domains. |
| Mixed-data post-training | With both object positions and object instances randomized, combining teleoperation, simulation, and Tacumi data raised mean real-robot task success from **20% to 60%** relative to teleoperation alone. |

The report details the evaluation protocol and separates measured grip force from policy force targets. [Technical report](https://arxiv.org/abs/2611.29240) · [Taco results](https://tacinf.github.io/#taco)

## Taco datasets and checkpoints

### Datasets

Task counts are based on language instructions.

| Task group | Dataset | Source | Tasks |
| --- | --- | --- | --- |
| Pick and Place | [VR](https://huggingface.co/datasets/xiangxin0923/taco_pick_and_place_vr_current) | VR teleoperation | 6 |
| Pick and Place | [Replay (4×4)](https://huggingface.co/datasets/xiangxin0923/taco_pick_and_place_sim_replay_4x4) | Simulation replay | 6 |
| Pick and Place | [Replay (Current)](https://huggingface.co/datasets/xiangxin0923/taco_pick_and_place_sim_replay_current) | Simulation replay | 6 |
| Pick and Place | [ReplayPlus](https://huggingface.co/datasets/xiangxin0923/taco_pick_and_place_sim_replay_plus_current) | Augmented simulation replay | 30 |
| Pick and Place | [UMI](https://huggingface.co/datasets/xiangxin0923/taco_pick_and_place_umi_current) | Handheld UMI | 6 |
| Real++ | [VR](https://huggingface.co/datasets/xiangxin0923/taco_real_plus_vr_current) | VR teleoperation | 3 |
| Supplemental | [UMI](https://huggingface.co/datasets/xiangxin0923/taco_supplemental_umi_current) | Handheld UMI | 8 |
| Supplemental | [VR](https://huggingface.co/datasets/xiangxin0923/taco_supplemental_vr_current) | VR teleoperation | 5 |

### Checkpoints

Each link opens step `29999`. Pass the Hugging Face model repository name without its owner as the first argument to `server.sh` and `29999` as the second.

<details>
<summary>Pick and Place · Sim and Sim-to-Real</summary>

| Policy | Evaluation coverage | Checkpoint |
| --- | --- | --- |
| π₀ force encoder | Sim and Sim-to-Real | [Step 29999](https://huggingface.co/xiangxin0923/pi0_lora_tacforce_enc_pick_and_place_sim_replay_4x4/tree/7239c132dd9056beda02b83ce986c5a45cf0d76f/checkpoints/pi0_lora_tacforce_enc_pick_and_place_sim_replay_4x4/pi0_lora_tacforce_enc_pick_and_place_sim_replay_4x4/29999) |
| π₀ force decoder | Sim and Sim-to-Real | [Step 29999](https://huggingface.co/xiangxin0923/pi0_lora_tacforce_dec_pick_and_place_sim_replay_4x4/tree/f198f9b05f97b9c342eeb10305918f1d23dcaf2a/checkpoints/pi0_lora_tacforce_dec_pick_and_place_sim_replay_4x4/pi0_lora_tacforce_dec_pick_and_place_sim_replay_4x4/29999) |
| π₀ marker field | Sim and Sim-to-Real | [Step 29999](https://huggingface.co/xiangxin0923/pi0_lora_tacfield_pick_and_place_sim_replay_4x4/tree/524f577e243332b10f7e1d57d6dac14f73dab11d/checkpoints/pi0_lora_tacfield_pick_and_place_sim_replay_4x4/pi0_lora_tacfield_pick_and_place_sim_replay_4x4/29999) |
| π₀.₅ marker field (with state) | Sim and Sim-to-Real | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_sim_replay_4x4/tree/ff5a976fcbfa3777b33509bb35b4e2f12b6919ca/checkpoints/pi05_lora_tacfield_pick_and_place_sim_replay_4x4/pi05_lora_tacfield_pick_and_place_sim_replay_4x4/29999) |
| π₀.₅ marker field (no state) | Sim and Sim-to-Real | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_sim_replay_4x4_nostate/tree/d0d173d7886216fb35032ff1feb14fddf05dd8c6/checkpoints/pi05_lora_tacfield_pick_and_place_sim_replay_4x4_nostate/pi05_lora_tacfield_pick_and_place_sim_replay_4x4_nostate/29999) |
| π₀.₅ tactile image (no state) | Sim and Sim-to-Real | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacimg_pick_and_place_sim_replay_current_nostate/tree/8a86e57fa51df3c3b39abca5609ecc13de594699/checkpoints/pi05_lora_tacimg_pick_and_place_sim_replay_current_nostate/pi05_lora_tacimg_pick_and_place_sim_replay_current_nostate/29999) |
| π₀.₅ no-tactile baseline | Sim and Sim-to-Real | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_notac_pick_and_place_sim_replay_4x4/tree/38babccdc1ad6c63f6a7d52f0deb05be48639e35/checkpoints/pi05_lora_notac_pick_and_place_sim_replay_4x4/pi05_lora_notac_pick_and_place_sim_replay_4x4/29999) |
| π₀ tactile image (no force supervision) | Sim and Sim-to-Real | [Step 29999](https://huggingface.co/xiangxin0923/pi0_lora_tacimgwo_pick_and_place_sim_replay_4x4/tree/a22df4370e70bd7ff516d8546d69cf9a955906f8/checkpoints/pi0_lora_tacimgwo_pick_and_place_sim_replay_4x4/pi0_lora_tacimgwo_pick_and_place_sim_replay_4x4/29999) |

</details>

<details>
<summary>Real++ · Controller evaluation</summary>

| Policy | Evaluation condition | Checkpoint |
| --- | --- | --- |
| π₀.₅ marker field (no state) | Controller on and off | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_real_plus_vr_current_nostate/tree/4c41e890977cc0051dc16a6f9706cecb0451f3b8/checkpoints/pi05_lora_tacfield_real_plus_vr_current_nostate/pi05_lora_tacfield_real_plus_vr_current_nostate/29999) |
| π₀.₅ tactile image (no state) | Controller on | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacimg_real_plus_vr_current_nostate/tree/90124ce79d264eae6dcda29770dacbca0d55cd43/checkpoints/pi05_lora_tacimg_real_plus_vr_current_nostate/pi05_lora_tacimg_real_plus_vr_current_nostate/29999) |

</details>

<details>
<summary>Pick and Place · Co-training</summary>

Sim in these mixtures combines simulation replay and ReplayPlus.

| Training mix | Checkpoint |
| --- | --- |
| VR only | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_vr_current_nostate/tree/08f090fd16542353fc1999bbd26846590ce95545/checkpoints/pi05_lora_tacfield_pick_and_place_vr_current_nostate/pi05_lora_tacfield_pick_and_place_vr_current_nostate/29999) |
| UMI only | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_umi_current_nostate/tree/ffcc081969eb1a77ee7f1a3015c17f35928a7e08/checkpoints/pi05_lora_tacfield_pick_and_place_umi_current_nostate/pi05_lora_tacfield_pick_and_place_umi_current_nostate/29999) |
| VR + UMI | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_vr_umi_nostate/tree/bb2f4e75b342ef63f09a73ba9db38837789e152c/checkpoints/pi05_lora_tacfield_pick_and_place_vr_umi_nostate/pi05_lora_tacfield_pick_and_place_vr_umi_nostate/29999) |
| VR + Sim | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_vr_sim_nostate/tree/c5b8baff0cd877a4f5d4c49a5ec3a49fef7269d0/checkpoints/pi05_lora_tacfield_pick_and_place_vr_sim_nostate/pi05_lora_tacfield_pick_and_place_vr_sim_nostate/29999) |
| Sim + UMI | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_sim_umi_nostate/tree/6ce285d9e79b4b43ee69a96d2d6c0d8e9cd483e4/checkpoints/pi05_lora_tacfield_pick_and_place_sim_umi_nostate/pi05_lora_tacfield_pick_and_place_sim_umi_nostate/29999) |
| VR + Sim + UMI | [Step 29999](https://huggingface.co/xiangxin0923/pi05_lora_tacfield_pick_and_place_vr_sim_umi_nostate/tree/107f28be4f7f5c593b007ba0ae58561e83cee71b/checkpoints/pi05_lora_tacfield_pick_and_place_vr_sim_umi_nostate/pi05_lora_tacfield_pick_and_place_vr_sim_umi_nostate/29999) |

</details>

## Repository map

| Path | Contents |
| --- | --- |
| [`source/tac_manip/`](source/tac_manip/) | Isaac Lab extension with environments, robot assets, and tactile sensors |
| [`scripts/tools/`](scripts/tools/) | Scene setup, replay, data conversion, and evaluation utilities |
| [`benchmarks/openpi/`](benchmarks/openpi/) | Simulation and real-robot OpenPI inference clients |
| [`benchmarks/datasets/realworld/`](benchmarks/datasets/realworld/) | Taco task configuration and expected demonstration layout |
| [`docs/`](docs/) | Asset setup, replay format, and tactile simulation documentation |

## Guides

- [Runtime assets](docs/hf_assets.md) · [Replay data format](docs/realworld_replay_data_spec.md) · [Tactile simulation](docs/tactile.md)
- [Replay and LIBERO tools](scripts/tools/README.md) · [LeRobot conversion](.agents/skills/taberox-convert-publish/SKILL.md) · [OpenPI guide](benchmarks/openpi/README.md)

## Citation

If you use Taco in your research, please cite Tacinf.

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

## License

The code is distributed under the [Apache 2.0 license](LICENCE). See the [runtime asset guide](docs/hf_assets.md) for asset access and the [original Tabero paper](https://proceedings.mlr.press/v306/wu26cb.html) for the original benchmark.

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
