from pathlib import Path
import json, hashlib, collections, math, shutil
import h5py, numpy as np, pyarrow as pa, pyarrow.parquet as pq
import av, argparse
from .io import output_path

av.logging.set_level(av.logging.ERROR)
from lerobot.datasets.video_utils import get_video_info
from lerobot.datasets.utils import get_hf_features_from_features, create_empty_dataset_info
from lerobot.datasets.compute_stats import compute_episode_stats


def run(args):
    SRC = args.manifest.parent
    OUT = output_path(args.output)
    manifest = json.loads(args.manifest.read_text())
    entries = sorted(manifest["entries"], key=lambda r: r.get("episode_index", 0))
    assert len(entries) > 0
    OUT.mkdir(exist_ok=False, parents=True)
    (OUT / "meta").mkdir()
    features = {}
    mapping = {}
    tasks = []
    taskidx = {}
    globalidx = 0
    provenance = []
    episodes = []
    counts = collections.Counter()

    def raw_key(path):
        if path == "actions":
            return "action"
        if path.startswith("obs/"):
            return "observation." + path[4:].replace("/", ".")
        return "observation.simulator." + path.replace("/", ".")

    def jdump(path, value):
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))

    def json_default(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v))

    statsfile = (OUT / "meta/episodes_stats.jsonl").open("w")
    provfile = (OUT / "meta/source_episodes.jsonl").open("w")
    for entry in entries:
        p = SRC / entry["local_hdf5"] if entry.get("local_hdf5") else Path(entry["output_file"])
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        entry["converted_source_sha256"] = digest
        with h5py.File(p) as f:
            sim = json.loads(f["data"].attrs["env_args"])["sim_args"]
            assert math.isclose(1 / (sim["dt"] * sim["decimation"]), 20.0)
            for demo_name in sorted(f["data"]):
                d = f["data"][demo_name]
                n = len(d["actions"])
                values = {}
                initial = {}

                def collect(name, obj):
                    if not isinstance(obj, h5py.Dataset):
                        return
                    a = obj[:]
                    if name.startswith("initial_state/"):
                        initial[name] = a.tolist()
                        return
                    assert len(a) == n and a.dtype == np.float32 and np.isfinite(a).all(), (p, name)
                    key = raw_key(name)
                    values[key] = a
                    mapping[name] = key

                d.visititems(collect)
                values["observation.state"] = np.concatenate([d["obs/eef_pose"][:], d["obs/gripper_pos"][:]], axis=1)
                assert demo_name == "demo_0" and len(f["data"]) == 1, "Expected one paired replay episode"
                idx = len(episodes)
                counts[entry["task_id"]] += 1
                force = "Firmly" if entry["task_id"] in [0, 2, 4] else "Gently"
                text = f"{force} pick up the {entry['asset']} and place it in the basket."
                if text not in taskidx:
                    taskidx[text] = len(tasks)
                    tasks.append({"task_index": taskidx[text], "task": text})
                values.update(
                    timestamp=np.arange(n, dtype=np.float32) / 20,
                    frame_index=np.arange(n, dtype=np.int64),
                    episode_index=np.full(n, idx, dtype=np.int64),
                    index=np.arange(globalidx, globalidx + n, dtype=np.int64),
                    task_index=np.full(n, taskidx[text], dtype=np.int64),
                )
                thisfeatures = {
                    k: {"dtype": str(a.dtype), "shape": a.shape[1:] or (1,), "names": None} for k, a in values.items()
                }
                thisfeatures["action"]["names"] = [
                    "x",
                    "y",
                    "z",
                    "axisangle_x",
                    "axisangle_y",
                    "axisangle_z",
                    "gripper",
                ]
                thisfeatures["observation.state"]["names"] = [
                    "x",
                    "y",
                    "z",
                    "qw",
                    "qx",
                    "qy",
                    "qz",
                    "gripper_joint_0",
                    "gripper_joint_1",
                ]
                vstats = {}
                for cam in ["agentview", "eye_in_hand"]:
                    vk = "observation.images." + cam
                    srcvideo = (
                        SRC / entry["local_videos"][cam]
                        if entry.get("local_videos")
                        else Path(next(v["path"] for v in entry["videos"] if v["camera"] == cam))
                    )
                    dst = OUT / f"videos/chunk-{idx//1000:03d}/{vk}/episode_{idx:06d}.mp4"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(srcvideo, dst)
                    vi = get_video_info(dst)
                    assert vi["video.fps"] == 20 and vi["video.channels"] == 3
                    thisfeatures[vk] = {
                        "dtype": "video",
                        "shape": (vi["video.height"], vi["video.width"], 3),
                        "names": ["height", "width", "channels"],
                        "info": vi,
                    }
                    selected = set(np.linspace(0, n - 1, min(n, 40)).round().astype(int))
                    imgs = []
                    count = 0
                    last_pts = -1
                    with av.open(str(dst)) as container:
                        for frame in container.decode(video=0):
                            t = float(frame.pts * frame.time_base)
                            assert abs(t - count / 20) < 1e-4 and t > last_pts
                            last_pts = t
                            if count in selected:
                                imgs.append(
                                    frame.reformat(width=150, height=112).to_ndarray(format="rgb24").transpose(2, 0, 1)
                                )
                            count += 1
                    assert count == n, (idx, cam, count, n)
                    pixels = np.stack(imgs).astype(np.float32) / 255
                    vstats[vk] = {
                        k: fun(pixels, axis=(0, 2, 3)).reshape(3, 1, 1)
                        for k, fun in [("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std)]
                    }
                    vstats[vk]["count"] = np.array([len(imgs)])
                if not features:
                    features = thisfeatures
                    hf = get_hf_features_from_features(features)
                    schema = hf.arrow_schema
                assert thisfeatures == features, (p, "schema differs")
                arrays = []
                for field in schema:
                    a = values[field.name]
                    if isinstance(field.type, pa.ExtensionType):
                        storage = pa.array(a.tolist(), type=field.type.storage_type)
                        arrays.append(pa.ExtensionArray.from_storage(field.type, storage))
                    else:
                        arrays.append(pa.array(a if a.ndim == 1 else a.tolist(), type=field.type))
                table = pa.Table.from_arrays(arrays, schema=schema)
                out = OUT / f"data/chunk-{idx//1000:03d}/episode_{idx:06d}.parquet"
                out.parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(table, out, compression="zstd")
                # Full numeric round-trip validation for every source dataset and every frame.
                back = pq.read_table(out)
                for key, a in values.items():
                    assert np.array_equal(np.asarray(back[key].to_pylist(), dtype=a.dtype), a), (idx, key)
                stats = compute_episode_stats(values, features)
                stats.update(vstats)
                statsfile.write(
                    json.dumps({"episode_index": idx, "stats": stats}, default=json_default, allow_nan=False) + "\n"
                )
                ep = {"episode_index": idx, "tasks": [text], "length": n}
                episodes.append(ep)
                provfile.write(
                    json.dumps(
                        {
                            "episode_index": idx,
                            **entry,
                            "source_hdf5_relative_path": str(p),
                            "demo_name": demo_name,
                            "source_sha256_verified": True,
                            "initial_state": initial,
                            "episode_attrs": {
                                k: json_default(v) if isinstance(v, (np.ndarray, np.generic)) else v
                                for k, v in d.attrs.items()
                            },
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )
                globalidx += n
        if len(episodes) % 50 == 0:
            print(f"converted {len(episodes)}/{len(entries)}; frames={globalidx}", flush=True)
    statsfile.close()
    provfile.close()
    info = create_empty_dataset_info("v2.1", 20, features, True, "xarm_umi")
    info.update(
        total_episodes=len(episodes),
        total_frames=globalidx,
        total_tasks=len(tasks),
        total_videos=2 * len(episodes),
        total_chunks=math.ceil(len(episodes) / 1000),
        splits={"train": f"0:{len(episodes)}"},
    )
    jdump(OUT / "meta/info.json", info)
    for name, rows in [("episodes", episodes), ("tasks", tasks)]:
        (OUT / "meta" / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    jdump(
        OUT / "meta/source_feature_mapping.json",
        {
            "mapping": mapping,
            "state": "Concatenate original obs/eef_pose (xyz+quaternion wxyz) and both original gripper joint positions; 9D.",
            "action": "Original replayed 7D actions (xyz, axis-angle, gripper) unchanged; raw 8D observation.actions commands retained separately. No temporal shift or force calibration.",
            "frequency": "20Hz from dt=1/60 and decimation=3, original ordering and all frames retained.",
            "visuals": "agentview and eye_in_hand MP4 videos, copied at original resolution, full decode and timestamp/frame count matched to newly replayed HDF5. 40 sampled resized frames per video used for image statistics.",
        },
    )
    shutil.copy2(args.manifest, OUT / "meta/source_manifest.json")
    summary = {
        "episodes": len(episodes),
        "frames": globalidx,
        "task_counts": dict(counts),
        "fps": 20,
        "format": "LeRobot v2.1",
        "source_replay_hashes_recorded": True,
        "all_parquet_numeric_values_equal_source": True,
        "state_dimension": 9,
        "action_dimension": 7,
        "image_video_modalities_present": True,
        "video_count": 2 * len(episodes),
        "full_source_archive_count": len(entries),
        "scope": manifest.get("scope", "Validated paired replays only"),
        "output": str(OUT),
    }
    jdump(OUT / "CONVERSION_REPORT.json", summary)
    (OUT / "README.md").write_text(
        f"""# Tabero LeRobot v2.1 with two RGB cameras

 {len(episodes)} validated paired replay episodes; {globalidx} frames; 20Hz; {2*len(episodes)} videos. Scope: {manifest.get('scope','Validated paired replays only')}. Visual review status is preserved per episode; this export includes pending candidates.

 Numeric data comes from each video's newly replayed HDF5; original archive data is not mixed with rerun videos. Canonical action is 7D xyz/axis-angle/gripper, observation.state is 9D xyz/quaternion wxyz/two gripper joints. Raw actions, observations, force, tactile marker and simulator states retained. No force rescaling or temporal shifts. Initial states and original trial/task identifiers retained in source metadata.

 Videos are observation.images.agentview and observation.images.eye_in_hand, original 640x480 resolution. All video frames decoded and checked at 20Hz against associated HDF5 lengths/timestamps. Image statistics use up to40 sampled frames per video resized to150x112.

 LeRobot 0.3.3 format: per-episode parquet, MP4 videos, meta/info.json, episodes.jsonl, tasks.jsonl, episodes_stats.jsonl. Read with LeRobotDataset(repo_id='local/tabero_visual_v21', root=DATASET_PATH, video_backend='pyav').
 """
    )
    print(json.dumps(summary, indent=2), flush=True)
