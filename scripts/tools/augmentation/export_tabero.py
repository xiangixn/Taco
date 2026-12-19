"""Adapt replay HDF5 to the verified realworld_task820_current content contract.

Shared functions are imported from the current checkout, with their SHA-256 recorded.
Camera/force/marker samples come from the same replay; no synthetic placeholder images.
"""

import io
import json
import re
import shutil
from pathlib import Path

import av
import cv2
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Features
from PIL import Image
from scipy.spatial.transform import Rotation

from benchmarks.convert.convert_realworld_to_lerobot import build_sliding_window_with_pad
from benchmarks.convert.lerobot_v21 import IMAGE_KEYS, episode_stats, jsonable, parquet_metadata, write_metadata
from benchmarks.common.tabero_eef_pose import continuous_rotvec_sequence
from benchmarks.common.tactile_force_filter import filter_force_sequence
from benchmarks.common.gripper_action_mapping import map_xarm_sim_gripper_observation_to_model

from .inputs import AUGMENTATION_CONFIG, get_scene
from .io import PROJECT_ROOT, output_path, read_json, sha256

FPS = 5
SCHEMA = Features.from_dict(json.loads(parquet_metadata(440, 7, 13)[b"huggingface"])["info"]["features"]).arrow_schema
source = PROJECT_ROOT / "benchmarks/convert/convert_realworld_to_lerobot.py"
format_source = PROJECT_ROOT / "benchmarks/convert/lerobot_v21.py"
gripper_source = PROJECT_ROOT / "benchmarks/common/gripper_action_mapping.py"


def canonical_asset(name):
    return re.sub(r"^(?:v9|aug)_target_object_\d+_", "", name)


def jd(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))


def sample_video(path, n, idx, size):
    frames = []
    selected = set(idx.tolist())
    k = 0
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            assert abs(float(frame.pts * frame.time_base) - k / 20) < 1e-4, (path, k, frame.pts)
            if k in selected:
                frames.append(cv2.resize(frame.to_ndarray(format="rgb24"), size, interpolation=cv2.INTER_AREA))
            k += 1
    assert k == n and len(frames) == len(idx), (path, k, n, len(frames), len(idx))
    return frames


def image_array(frames):
    rows = []
    for k, im in enumerate(frames):
        assert im.shape == (224, 224, 3) and im.dtype == np.uint8
        buf = io.BytesIO()
        Image.fromarray(im).save(buf, format="PNG")
        rows.append({"bytes": buf.getvalue(), "path": f"frame_{k:06d}.png"})
    return rows


def convert_episode(row, result, idx, global_start, out, catalog):
    task = row["task_id"]
    slot = row.get("grasp_slot") or row.get("grasped_object_key")
    scene = get_scene(read_json(Path(row["config_dir"]) / AUGMENTATION_CONFIG))
    actual = canonical_asset(scene["objects"][slot]["type"])
    assert actual == row["asset"], (idx, actual, row["asset"])
    mode = "Firmly" if task in [0, 2, 4] else "Gently"
    override = catalog[actual].get("episode_overrides", {}).get(row["trial_id"])
    prompt = (override or catalog[actual])["prompts"][mode]
    identical = [key for key, obj in scene["objects"].items() if key != slot and canonical_asset(obj["type"]) == actual]
    assert not identical or override, (
        "Identical neighbour requires visually verified prompt disambiguation",
        row["trial_id"],
        identical,
    )
    assert result["success"] and result["hdf5"], result
    path = Path(result["hdf5"])
    assert path.resolve() == Path(row["output_file"]).resolve(), "Manifest must pair this exact replay HDF5"
    with h5py.File(path, "r") as replay:
        obs = replay["data/demo_0/obs"]
        eef = obs["eef_pose"][:]
        g = obs["gripper_pos"][:]
        gnf = obs["gripper_net_force"][:, -1]
        markers = obs["gripper_marker_motion"][:]
        sim = json.loads(replay["data"].attrs["env_args"])["sim_args"]
    n = len(eef)
    hz = 1 / (sim["dt"] * sim["decimation"])
    assert abs(hz - 20) < 1e-6
    # Same 5 Hz master grid as raw converter. Source simulator has exact uniform 20 Hz clock.
    selected = np.arange(int(np.floor(((n - 1) / hz) * FPS + 1e-9)) + 1, dtype=np.int64) * 4
    length = len(selected)
    assert markers.shape == (n, 2, 2, 220, 2)
    rotvec = continuous_rotvec_sequence(Rotation.from_quat(eef[:, [4, 5, 6, 3]]), warning_context=row["trial_id"])
    # obs/eef_pose already includes the 0.232 m TCP offset; never apply it a second time.
    # Use the repository's model-facing mapping, not misleading binary action cfg names:
    # replay q=0 is open; |q|=.045 is closed. This is the main-branch replay converter's helper.
    grip = map_xarm_sim_gripper_observation_to_model(g[:, 0])
    states = np.concatenate([eef[:, :3], rotvec, grip[:, None]], axis=1).astype(np.float32)[selected]
    forces = []
    filter_stats = []
    for side in range(2):
        wrench = np.concatenate([gnf[:, side, :], np.zeros((n, 3), np.float32)], axis=1)
        filtered, st = filter_force_sequence(wrench)
        forces.append(filtered[selected, :3])
        filter_stats.append(jsonable(st))
    force6 = np.concatenate(forces, axis=1).astype(np.float32)
    forcehistory = build_sliding_window_with_pad(force6, 8).astype(np.float32)
    init = markers[0, :, 0].reshape(440, 2)
    current = markers[selected, :, 1].reshape(length, 440, 2)
    markhistory = np.concatenate(
        [np.broadcast_to(init, (length, 1, 440, 2)), build_sliding_window_with_pad(current, 8)], axis=1
    ).astype(np.float32)
    actions = np.concatenate([states, force6], axis=1).astype(np.float32)
    actions[:-1] = actions[1:].copy()
    vids = [Path(v) for v in result["videos"]]

    def find(suffix):
        found = [p for p in vids if p.name == suffix]
        assert len(found) == 1, (suffix, found)
        return found[0]

    image = sample_video(find("demo_0_agentview_rgb.mp4"), n, selected, (224, 224))
    wrist = sample_video(find("demo_0_eye_in_hand_rgb.mp4"), n, selected, (224, 224))
    # Choose one modality for both fingers. Incomplete RGB pairs must fail the lookup.
    tactile_type = "tactile_rgb" if any(p.name.endswith("_tactile_rgb.mp4") for p in vids) else "markers_rgb"
    left = sample_video(find(f"demo_0_xense_left_{tactile_type}.mp4"), n, selected, (112, 224))
    right = sample_video(find(f"demo_0_xense_right_{tactile_type}.mp4"), n, selected, (112, 224))
    touch = [np.concatenate([l, r], axis=1) for l, r in zip(left, right)]
    values = {
        "image": image_array(image),
        "wrist_image": image_array(wrist),
        "tactile_image": image_array(touch),
        "state": states,
        "actions": actions,
        "tactile_gripper_force": forcehistory,
        "tactile_marker_motion": markhistory,
        "timestamp": np.arange(length, dtype=np.float32) / FPS,
        "frame_index": np.arange(length, dtype=np.int64),
        "episode_index": np.full(length, idx, dtype=np.int64),
        "index": np.arange(global_start, global_start + length, dtype=np.int64),
    }
    return (
        values,
        {
            "length": length,
            "prompt": prompt,
            "asset": actual,
            "task_id": task,
            "grasp_slot": slot,
            "source_frame_indices": selected.tolist(),
            "source_replay_hdf5": str(path),
            "source_replay_sha256": sha256(path),
            "source_videos": {p.name: sha256(p) for p in vids},
            "source_episode_index": row.get("episode_index"),
            "source_episode_group": row.get("episode", row.get("source_episode")),
            "trial_id": row["trial_id"],
            "force_filter_stats": filter_stats,
            "tactile_image_layout": "current_lr",
            "tactile_output_type": tactile_type,
            "force_channel": "gripper_net_force",
            "gripper_mapping": "main/benchmarks/common/gripper_action_mapping.py::map_xarm_sim_gripper_observation_to_model",
            "gripper_travel_m": 0.045,
        },
        (image, wrist, touch),
    )


def run(args):
    src = args.manifest
    rows = json.loads(src.read_text())["entries"]
    rows = rows[: args.limit] if args.limit else rows
    if not rows:
        raise ValueError("Empty input manifest")
    out = output_path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    (out / "meta").mkdir()
    catalog = {r["asset"]: r for r in json.loads(args.catalog.read_text())["assets"]}
    tasks = []
    lengths = []
    task_indices = []
    stats = []
    provenance = []
    global_start = 0
    for idx, row in enumerate(rows):
        path = (
            Path(row["result_json"]) if row.get("result_json") else args.replay_root / row["trial_id"] / "RESULT.json"
        )
        result = json.loads(path.read_text())
        values, prov, imgs = convert_episode(row, result, idx, global_start, out, catalog)
        text = prov["prompt"]
        if text not in tasks:
            tasks.append(text)
        ti = tasks.index(text)
        n = prov["length"]
        values["task_index"] = np.full(n, ti, dtype=np.int64)
        arrays = []
        for field in SCHEMA:
            v = values[field.name]
            arrays.append(pa.array(v.tolist() if isinstance(v, np.ndarray) else v, type=field.type))
        table = pa.Table.from_arrays(arrays, schema=SCHEMA)
        p = out / f"data/chunk-{idx//1000:03d}/episode_{idx:06d}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        # Preserve Arrow's "item" child name instead of Parquet's default
        # "element", so the exact nested schema survives serialization.
        pq.write_table(table, p, compression="snappy", use_dictionary=True, use_compliant_nested_type=False)
        # Verify serialized numeric values, embedded PNG payloads and exact reference Arrow schema.
        restored = pq.read_table(p)
        assert restored.schema.equals(SCHEMA, check_metadata=True)
        for key in values:
            if key not in IMAGE_KEYS:
                assert np.array_equal(np.asarray(restored[key].to_pylist(), dtype=values[key].dtype), values[key]), (
                    idx,
                    key,
                )
        for key in IMAGE_KEYS:
            for k, rowim in enumerate(restored[key].to_pylist()):
                im = np.asarray(Image.open(io.BytesIO(rowim["bytes"])))
                assert im.shape == (224, 224, 3)
        assert np.array_equal(values["actions"][:-1, :7], values["state"][1:])
        assert np.array_equal(values["actions"][:-1, 7:], values["tactile_gripper_force"][1:, -1])
        assert np.array_equal(values["actions"][-1, :7], values["state"][-1])
        assert np.array_equal(values["tactile_gripper_force"][1:, :-1], values["tactile_gripper_force"][:-1, 1:])
        assert np.array_equal(values["tactile_marker_motion"][1:, 1:-1], values["tactile_marker_motion"][:-1, 2:])
        assert np.all(values["tactile_marker_motion"][:, 0] == values["tactile_marker_motion"][0, 0])
        assert all(np.isfinite(v).all() for v in values.values() if isinstance(v, np.ndarray))
        stats.append(
            episode_stats(
                episode_index=idx,
                global_start_index=global_start,
                task_index=ti,
                images=imgs[0],
                wrist_images=imgs[1],
                tactile_images=imgs[2],
                states=values["state"],
                actions=values["actions"],
                tactile_force=values["tactile_gripper_force"],
                tactile_marker=values["tactile_marker_motion"],
            )
        )
        provenance.append(
            {
                "episode_index": idx,
                **prov,
                "source_batch": row.get("source_batch", "explicit_manifest"),
                "force_profile": row.get("force_profile"),
                "replay_profile": row.get("replay_profile"),
                "replay_code_sha256": row.get("replay_code_sha256"),
                "source_demo_sha256": row.get("source_demo_sha256"),
                "historical_force_level": row.get("historical_force_level"),
                "original_visual_review_status": row.get("visual_review_status", "not_recorded"),
            }
        )
        lengths.append(n)
        task_indices.append(ti)
        global_start += n
        print("CONVERTED", idx, row["trial_id"], n, prov["tactile_output_type"], prov["force_channel"], text, flush=True)
    write_metadata(
        out,
        marker_dim_2m=440,
        state_dim=7,
        action_dim=13,
        task_texts=tasks,
        episode_task_indices=task_indices,
        episode_lengths=lengths,
        episode_stats=stats,
        fps=FPS,
    )
    info = json.loads((out / "meta/info.json").read_text())
    assert info["fps"] == FPS
    assert info["features"]["state"]["shape"] == [7]
    assert info["features"]["actions"]["shape"] == [13]
    (out / "meta/source_episodes.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in provenance)
    )
    shutil.copy2(args.catalog, out / "meta/asset_prompt_catalog.json")
    shutil.copy2(src, out / "meta/source_manifest.json")
    jd(
        out / "meta/conversion_contract.json",
        {
            "reference_dataset": "https://huggingface.co/datasets/xiangxin0923/realworld_task820_current",
            "reference_converter": "https://github.com/xiangixn/Tabero_X/blob/main/benchmarks/convert/convert_realworld_to_lerobot.py",
            "reference_converter_sha256": sha256(source),
            "format_writer_sha256": sha256(format_source),
            "converter_sha256": sha256(__file__),
            "tactile_layout": "current_lr",
            "tactile_output_types": sorted({episode["tactile_output_type"] for episode in provenance}),
            "force_channel": "gripper_net_force",
            "state": "TCP xyz metres + continuous rotvec radians + normalized gripper openness",
            "actions": "Next sampled state and next sampled filtered bilateral XYZ forces; final frame repeats current state/forces.",
            "force": "Original simulator sensor-local Newton units, reference causal force filter before 5 Hz subsampling. No empirical per-task force fitting.",
            "gripper": "Reuse main-branch map_xarm_sim_gripper_observation_to_model: 1 - clip(abs(q)/0.045, 0, 1). Model units 0=closed, 1=open. Replay q=0 is open, abs(q)=0.045 is closed.",
            "gripper_mapping_sha256": sha256(gripper_source),
            "force_coordinate_convention": "Replacement assets use PhysX pad-local XYZ from gripper_net_force. No object-specific Xense calibration or task projection is applied.",
            "sampling": "Exact simulator 20 Hz -> reference 5 Hz; source frame indices retained per episode.",
        },
    )
    (out / "README.txt").write_text(
        f'Tabero aligned LeRobot v2.1: {len(rows)} episodes, {global_start} frames at 5 Hz.\n\nReference content contract: xiangxin0923/realworld_task820_current.\nThree embedded RGB PNG images per frame: image, wrist_image, tactile_image (224x224x3).\nstate: 7; actions: 13; tactile_gripper_force: 8x6; tactile_marker_motion: 9x440x2.\nNo external MP4 files are required by the dataset reader.\n\nRead with LeRobot 0.3.3:\nfrom lerobot.datasets.lerobot_dataset import LeRobotDataset\ndataset = LeRobotDataset(repo_id="local/{out.name}", root="/path/to/{out.name}")\n\nPrompts identify the visually inspected interactive asset and preserve Firmly/Gently task semantics.\nEach entry in meta/source_episodes.jsonl records the selected tactile video type, physical force channel, original task, source hashes and sampled frame indices.\nOriginal candidate/review status is retained in source_manifest.json; this conversion does not add full manual video review for every episode.\n'
    )
    jd(
        out / "CONVERSION_REPORT.json",
        {
            "episodes": len(rows),
            "scope": json.loads(src.read_text()).get("scope", "Explicit paired replay manifest"),
            "visual_approval_added": False,
            "frames": global_start,
            "source_manifest": str(src),
            "source_schema_reference": "xiangxin0923/realworld_task820_current",
            "source_converter": "xiangixn/Tabero_X/main/benchmarks/convert/convert_realworld_to_lerobot.py",
            "fps": FPS,
            "exact_features_match": True,
            "exact_arrow_schema_match": True,
            "numeric_roundtrip_all_frames": True,
            "all_embedded_images_decoded": True,
            "temporal_alignment_verified_all_frames": True,
            "real_simulator_tactile_images": True,
            "placeholder_images": False,
            "note": "Simulation forces are preserved in sensor-local Newton units with the reference causal filter; no arbitrary per-task peak force fitting.",
        },
    )
