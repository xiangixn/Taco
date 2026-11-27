# Benchmarks

Taco 的配对仿真与真机数据、混合训练权重见[仓库首页](../README.md#taco-datasets-and-checkpoints)。[采集与回放指南](../scripts/tools/README.md)介绍轨迹生成，[OpenPI 指南](openpi/README.md)介绍策略评测和真机接入。

## LIBERO 回放数据转 LeRobot

在仓库根目录运行 `benchmarks/convert/convert_libero_to_lerobot.py`。转换器使用 LeRobot、NumPy、OpenCV、h5py、tyro 和 tqdm。在 Python 3.10、LeRobot 0.4.4 和 tyro 1.0.17 下验证了四个 profile。若启动报缺少 `tyro`，在运行转换器的环境中执行 `python -m pip install tyro`。

| `--profile` | 输入和默认任务套件 | 输出动作 | 附加字段 |
| --- | --- | --- | --- |
| `openpi` | 单源，四个 suite | 7D | — |
| `tabero-binary` | 双源，`libero_object` | 7D | — |
| `tabero-force` | 单源，四个 suite | 13D | `gripper_force` |
| `tabero` | 双源，四个 suite | 13D | `tactile_image`、`tactile_gripper_force`、`tactile_marker_motion` |

四个 suite 是 `libero_goal`、`libero_object`、`libero_10`、`libero_spatial`，任务指令来自 `benchmarks/datasets/libero/config/`。单源目录包含 `replayed_demos/` 和 `video_datasets/`。双源目录下的 `firm_force/` 和 `gentle_force/` 各含这两个子目录。可从 [IsaacLab LIBERO 数据集](https://huggingface.co/datasets/NathanWu7/Isaaclab_Libero) 取同一任务和 episode 的 HDF5 与视频。

```bash
python benchmarks/convert/convert_libero_to_lerobot.py \
  --profile openpi --task-suites libero_goal libero_10 \
  --data-root /path/to/replayed_dataset \
  --output-dir /path/to/lerobot_outputs --repo-name libero_openpi
```

触觉数据使用 `--profile tabero`。用 `--task-suites libero_object` 选套件，用 `--task-subset /path/to/tasks.json` 进一步筛选任务，文件格式如 `{"libero_object":[0,2,4]}`。可用 `--strong-data-root` 和 `--soft-data-root` 指定两个源，或在单源模式用 `--hdf5-folder`、`--video-dir` 指定各子目录。双源按来源从 firmly/tightly 或 gently/softly 选择副词，`--strong-adverbs firmly --soft-adverbs gently` 可固定措辞。

所有 profile 写入 `image`、`wrist_image`（RGB，224×224）、7D `state` 和 `actions`。7D 模式也接收旧的 8D 四元数动作，保留录制的夹爪值。13D 模式保留左右指的 XYZ 力。`--force-history-len` 默认 8，首帧填充不足的历史。在 `tabero` 中它也控制每指的图像历史长度（1–8），4×4 拼图的左右各两列对应左右指。`--marker-history-len` 默认 8，设为 0 时仅保留初始 marker。

输出在 `output-dir/repo-name/`。LeRobot 0.4.4 将图像嵌入 `data/` 下的 Parquet，格式记在 `meta/info.json`。再次转换时选新的输出名。短视频以最短一路的可解码帧数为准，转换器从状态、动作和力记录中确定性抽取等量样本。缺少视频会跳过该 episode，若全部跳过，转换以错误结束。

转换代码沿用 [Tabero 的 LIBERO 转换器](https://github.com/NathanWu7/Tabero/tree/f57f147c4abd0c223186878ff595e4a0089c0fbe/benchmarks/common)。
