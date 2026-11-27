"""Official-reader validation and deterministic file inventory for delivery."""

from pathlib import Path
import json
import tarfile
import numpy as np
from .io import read_json, write_json, sha256, output_path


def validate_export(root):
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    torch.set_num_threads(1)
    root = output_path(root)
    info = read_json(root / "meta/info.json")
    dataset = LeRobotDataset(repo_id="local/" + root.name, root=root, video_backend="pyav")
    episodes = [json.loads(s) for s in (root / "meta/episodes.jsonl").read_text().splitlines()]
    video_keys = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    assert info["total_videos"] == len(video_keys) * len(episodes)
    expected = (
        {
            "observation.state": (9,),
            "action": (7,),
            **{k: (3, info["features"][k]["shape"][0], info["features"][k]["shape"][1]) for k in video_keys},
        }
        if video_keys
        else {
            "image": (3, 224, 224),
            "wrist_image": (3, 224, 224),
            "tactile_image": (3, 224, 224),
            "state": (7,),
            "actions": (13,),
            "tactile_gripper_force": (8, 6),
            "tactile_marker_motion": (9, 440, 2),
        }
    )
    start = checked = 0
    for ep in episodes:
        for i in sorted({start, start + ep["length"] // 2, start + ep["length"] - 1}):
            row = dataset[i]
            for key, shape in expected.items():
                assert tuple(row[key].shape) == shape, (i, key, row[key].shape)
                assert np.isfinite(row[key].numpy()).all(), (i, key)
            assert row["task"] in ep["tasks"]
            checked += 1
        start += ep["length"]
    assert len(dataset) == start == info["total_frames"] and len(episodes) == info["total_episodes"]
    # Exercise real temporal decoding, including episode boundary padding.
    key = "observation.state" if video_keys else "state"
    deltas = {k: [-1 / info["fps"], 0.0, 1 / info["fps"]] for k in [key, *video_keys]}
    windowed = LeRobotDataset(repo_id="local/" + root.name, root=root, video_backend="pyav", delta_timestamps=deltas)
    boundary_checks = 0
    start = 0
    for ep in episodes:
        for i in sorted({start, start + ep["length"] - 1}):
            row = windowed[i]
            for k in deltas:
                assert row[k].shape[0] == 3 and row[k + "_is_pad"].shape[0] == 3
                pad = row[k + "_is_pad"]
                if i == start:
                    assert bool(pad[0]) and torch.equal(row[k][0], row[k][1])
                if i == start + ep["length"] - 1:
                    assert bool(pad[-1]) and torch.equal(row[k][-1], row[k][1])
            boundary_checks += 1
        start += ep["length"]
    result = dict(
        passed=True,
        episodes=len(episodes),
        frames=start,
        official_reader_frames_checked=checked,
        temporal_boundary_checks=boundary_checks,
        total_videos=info["total_videos"],
        fps=info["fps"],
    )
    write_json(root / "READER_VALIDATION.json", result)
    return result


def package(root, output):
    root = output_path(root)
    output = output_path(output)
    if root == output or root in output.parents:
        raise ValueError("Archive must be outside dataset root")
    if not read_json(root / "READER_VALIDATION.json").get("passed"):
        raise ValueError("Reader validation required")
    files = [p for p in sorted(root.rglob("*")) if p.is_file() and ".cache" not in p.parts and p.name != "FILES.json"]
    if any(p.is_symlink() for p in files):
        raise ValueError("Package contains file symlinks")
    write_json(
        root / "FILES.json",
        [dict(path=str(p.relative_to(root)), size=p.stat().st_size, sha256=sha256(p)) for p in files],
    )
    with tarfile.open(output, "x:gz") as archive:
        for p in [*files, root / "FILES.json"]:
            archive.add(p, arcname=str(Path(root.name) / p.relative_to(root)), recursive=False)
    result = dict(archive=str(output), bytes=output.stat().st_size, sha256=sha256(output))
    write_json(output.with_suffix(output.suffix + ".json"), result)
    return result
