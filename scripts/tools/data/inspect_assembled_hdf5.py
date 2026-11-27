#!/usr/bin/env python3
"""
不依赖 isaaclab，仅用 h5py 读取 assembled HDF5，验证 actions 维度（7D/8D/9D/13D）。
用法（conda 环境 isaac5）：
  export HDF5_TRAJ_SOURCE_DIR=/path/to/assembled_hdf5   # 可选，默认用 benchmarks/datasets/libero/assembled_hdf5
  python scripts/tools/data/inspect_assembled_hdf5.py
  python scripts/tools/data/inspect_assembled_hdf5.py --file /path/to/libero_object_task0_xxx_demo.hdf5
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# 仅依赖 h5py，不导入 isaaclab/torch
try:
    import h5py
except ImportError:
    print("请先安装 h5py，例如: conda install -n isaac5 h5py 或 pip install h5py")
    sys.exit(1)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve_assembled_dir() -> Path:
    env_dir = os.environ.get("HDF5_TRAJ_SOURCE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    default = _repo_root() / "benchmarks" / "datasets" / "libero" / "assembled_hdf5"
    return default


def _find_one_demo_file(assembled_dir: Path, task_suite: str = "libero_object", task_id: int = 0) -> Path | None:
    pattern = f"{task_suite}_task{task_id}_*_demo.hdf5"
    candidates = list(assembled_dir.glob(pattern))
    if not candidates:
        return None
    if len(candidates) > 1:
        candidates = sorted(candidates)
    return candidates[0].resolve()


def _find_actions_shape(f: "h5py.File") -> list[tuple[str, tuple[int, ...]]]:
    """遍历文件中的 group，找到名为 'actions' 的 dataset，返回 (path, shape) 列表。"""
    out: list[tuple[str, tuple[int, ...]]] = []

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.name.split("/")[-1] == "actions":
            out.append((obj.name, obj.shape))

    f.visititems(visit)
    return out


def _inspect_file(path: Path) -> None:
    print(f"\n文件: {path}")
    if not path.exists():
        print("  不存在，跳过。")
        return
    try:
        with h5py.File(path, "r") as f:
            top = list(f.keys())
            print(f"  顶层键: {top}")
            if "data" in top:
                data = f["data"]
                demo_keys = sorted(
                    [k for k in data.keys() if k.startswith("demo_")],
                    key=lambda x: int(x.split("_")[1]) if len(x.split("_")) > 1 and x.split("_")[1].isdigit() else 0,
                )
                print(f"  data/ 下 demo 数量: {len(demo_keys)}")
                if demo_keys:
                    first = data[demo_keys[0]]
                    traj_keys = list(first.keys())
                    print(f"  第一个 trajectory 键: {traj_keys}")
                    if "actions" in first:
                        arr = first["actions"]
                        shp = arr.shape
                        print(f"  actions shape: {shp}  =>  维度 D = {shp[-1]}（assembled 多为关节空间 9D）")
                    if "obs" in first:
                        obs_grp = first["obs"]
                        obs_keys = list(obs_grp.keys())
                        print(f"  obs 键: {obs_keys}")
                        if "eef_pose" in obs_grp:
                            print(f"  obs/eef_pose shape: {obs_grp['eef_pose'].shape}")
                        if "gripper_pos" in obs_grp:
                            print(f"  obs/gripper_pos shape: {obs_grp['gripper_pos'].shape}")
                        if "eef_pose" in obs_grp and "gripper_pos" in obs_grp:
                            print("  → IK 环境回放应使用 obs (eef_pose + gripper_pos) 构建 8D，不使用 actions。")
                    else:
                        print("  → 无 obs 组；若 actions 为关节空间，IK 环境需使用带 obs 的 assembled。")
                    if "actions" not in first:
                        found = _find_actions_shape(f)
                        for p, shp in found[:5]:
                            print(f"  找到 actions: {p} -> shape {shp}")
            else:
                found = _find_actions_shape(f)
                if found:
                    for p, shp in found[:10]:
                        print(f"  actions: {p} -> shape {shp}  =>  D = {shp[-1]}")
                else:
                    for k in top[:5]:
                        node = f[k]
                        if hasattr(node, "keys") and "actions" in node.keys():
                            shp = node["actions"].shape
                            print(f"  {k}/actions shape: {shp}  =>  D = {shp[-1]}")
                            break
    except Exception as e:
        print(f"  读取失败: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="用 h5py 检查 assembled HDF5 的 actions 维度，不依赖 isaaclab。")
    parser.add_argument("--file", type=str, default=None, help="直接指定 HDF5 文件路径。")
    parser.add_argument("--task_suite", type=str, default="libero_object", help="task_suite，用于自动解析文件名。")
    parser.add_argument("--task_id", type=int, default=0, help="task_id，用于自动解析文件名。")
    args = parser.parse_args()

    if args.file:
        _inspect_file(Path(args.file).expanduser().resolve())
        return

    assembled_dir = _resolve_assembled_dir()
    print(f"Assembled 目录 (HDF5_TRAJ_SOURCE_DIR 或默认): {assembled_dir}")
    if not assembled_dir.exists():
        print("目录不存在。请设置 HDF5_TRAJ_SOURCE_DIR 或放置 assembled_hdf5 到默认路径。")
        return
    path = _find_one_demo_file(assembled_dir, args.task_suite, args.task_id)
    if path is None:
        print(f"未找到匹配文件: {args.task_suite}_task{args.task_id}_*_demo.hdf5")
        return
    _inspect_file(path)


if __name__ == "__main__":
    main()
