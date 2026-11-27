from pathlib import Path
import json, itertools
import numpy as np, h5py, cv2
from .io import output_path


def rotation(q):
    w, x, y, z = np.array(q) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def validate(c, trial):
    T = output_path(trial)
    out = T / "review_frames"
    out.mkdir(exist_ok=True)
    p = T / "result.json"
    if not p.exists():
        raise FileNotFoundError(p)
    r = json.loads(p.read_text())
    row = {
        **c,
        "result": str(p),
        "hdf5": r.get("output_file"),
        "automated_candidate": r["audit"].get("final_candidate", False),
        "audit": r["audit"],
        "numeric_candidate": False,
    }
    valid = False
    n = 0
    if r.get("output_file") and Path(r["output_file"]).exists():
        with h5py.File(r["output_file"]) as f:
            data = f["data/demo_0"]
            actions = np.asarray(data["actions"])
            n = len(actions)
            poses = {s: np.asarray(data["states/rigid_object/" + s + "/root_pose"]) for s in c["geometry_root_frame"]}
            lengths = {s: len(a) for s, a in poses.items()}
            finite = []

            def check(name, item):
                if isinstance(item, h5py.Dataset) and item.dtype.kind == "f":
                    if item.ndim == 0:
                        finite.append(bool(np.isfinite(item[()])))
                    else:
                        for start in range(0, len(item), 16):
                            finite.append(bool(np.isfinite(item[start : start + 16]).all()))

            data.visititems(check)
            valid = n > 0 and all(k == n for k in lengths.values()) and all(finite)
            row["hdf5_check"] = {
                "readable": True,
                "steps": n,
                "object_state_lengths": lengths,
                "finite_float_data": all(finite),
                "valid": valid,
                "actions_shape": list(actions.shape),
            }
            slot = c["grasp_slot"]
            target = poses[slot]
            basket = poses["target_object_4"]
            tf = target[-1]
            bf = basket[-1]
            localcenter = np.array(c["geometry_root_frame"][slot]["center"])
            center = tf[:3] + rotation(tf[3:]) @ localcenter
            binlocal = rotation(bf[3:]).T @ (center - bf[:3])
            bb = c["geometry_root_frame"]["target_object_4"]
            lo = np.array(bb["min"])
            hi = np.array(bb["max"])
            offset = tf[:3] - bf[:3]
            # A geometric proxy for final placement, followed by video review; outer collider bbox is not an exact cavity test.
            within_xy = bool(np.all(binlocal[:2] >= lo[:2] + 0.010) and np.all(binlocal[:2] <= hi[:2] - 0.010))
            tg = c["geometry_root_frame"][slot]
            corners = np.array(list(itertools.product(*zip(tg["min"], tg["max"]))))
            worldcorners = corners @ rotation(tf[3:]).T + tf[:3]
            basketcorners = (worldcorners - bf[:3]) @ rotation(bf[3:])
            bottom = float(basketcorners[:, 2].min())
            within_z = bool(lo[2] - 0.030 <= bottom <= hi[2] + 0.030)
            tight_root = bool(np.linalg.norm(offset[:2]) <= 0.10)
            row["placement_check"] = {
                "target_slot": slot,
                "target_final_root_relative_basket_m": offset.tolist(),
                "target_geometry_center_world_m": center.tolist(),
                "target_geometry_center_in_basket_frame_m": binlocal.tolist(),
                "basket_collider_bounds_min_m": lo.tolist(),
                "basket_collider_bounds_max_m": hi.tolist(),
                "geometry_center_within_xy_bounds_with_10mm_margin": within_xy,
                "target_lower_bbox_extent_in_basket_frame_m": bottom,
                "target_lower_extent_within_z_bounds_with_30mm_margin": within_z,
                "root_xy_distance_m": float(np.linalg.norm(offset[:2])),
                "tight_root_xy_100mm": tight_root,
                "target_specific_placement_proxy_passed": within_xy and within_z and tight_root,
                "requires_visual_cavity_check": True,
            }
            orientations = {}
            for s in poses:
                if s in [slot, "target_object_4"]:
                    continue
                qs = poses[s][:, 3:]
                dot = np.abs(np.sum(qs * qs[0], axis=1) / np.linalg.norm(qs, axis=1) / np.linalg.norm(qs[0]))
                angle = 2 * np.arccos(np.clip(dot, -1, 1))
                orientations[s] = {
                    "max_rotation_deg": float(np.rad2deg(angle).max()),
                    "within_15deg": bool(angle.max() <= np.pi / 12),
                }
            row["neighbour_orientation_checks"] = orientations
    settings = T / "RENDER_SETTINGS.json"
    sp = json.loads(settings.read_text()) if settings.exists() else {}
    row["render_settings"] = sp
    row["render_settings_valid"] = len(sp) == 4 and all(sp.values())
    videos = []
    sheets = []
    for cam in ["agentview", "eye_in_hand"]:
        matches = list(T.rglob("demo_0_" + cam + "_rgb.mp4")) + list(T.rglob("failed_0_" + cam + "_rgb.mp4"))
        assert len(matches) <= 1
        v = matches[0] if matches else None
        vr = {"camera": cam, "path": str(v) if v else None, "readable": False, "decoded_frames": 0}
        sheet = out / (c["trial_id"] + "__" + cam + ".jpg")
        if v:
            cap = cv2.VideoCapture(str(v))
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            vr["reported_frames"] = count
            images = []
            idxs = sorted(
                set(
                    [
                        min(max(count - 1, 0), int(f * count))
                        for f in [0, 0.2, 0.35, 0.45, 0.55, 0.65, 0.75, 0.87, 0.999]
                    ]
                )
            )
            decoded = 0
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                if decoded in idxs:
                    im = cv2.resize(img, (480, 360))
                    cv2.putText(
                        im,
                        f't{c["task_id"]} {c["asset"]} {cam} frame {decoded}',
                        (5, 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 255, 255),
                        1,
                    )
                    images.append(im)
                decoded += 1
            cap.release()
            vr["decoded_frames"] = decoded
            vr["readable"] = decoded == count == n and count > 0
            if len(images) == 9 and not sheet.exists():
                cv2.imwrite(str(sheet), np.vstack([np.hstack(images[k : k + 3]) for k in range(0, 9, 3)]))
            if sheet.exists():
                sheets.append(str(sheet))
        videos.append(vr)
    row["videos"] = videos
    tactile_videos = []
    if r.get("tactile_video"):
        for sensor in ("xense_left", "xense_right"):
            for kind in ("markers_rgb", "tactile_rgb"):
                matches = list(T.rglob(f"demo_0_{sensor}_{kind}.mp4"))
                matches += list(T.rglob(f"failed_0_{sensor}_{kind}.mp4"))
                if len(matches) > 1:
                    raise ValueError("Ambiguous tactile video")
                path = matches[0] if matches else None
                decoded = 0
                if path:
                    cap = cv2.VideoCapture(str(path))
                    while cap.read()[0]:
                        decoded += 1
                    cap.release()
                tactile_videos.append(dict(sensor=sensor, kind=kind, path=str(path) if path else None,
                                           decoded_frames=decoded, valid=decoded == n and n > 0))
    row["tactile_videos"] = tactile_videos
    row["comparison_sheets"] = sheets
    log = Path(r.get("replay_log", ""))
    txt = log.read_text(errors="replace") if log.exists() else ""
    bad = [
        l
        for l in txt.splitlines()
        if any(
            s in l.lower()
            for s in ["cannot create a joint between a body and itself", "cannot create joint", "nan detected"]
        )
    ]
    row["physics_error_lines"] = bad
    row["process_returncode"] = r.get("returncode")
    known_teardown = bool(
        r.get("returncode") in (-6, 134)
        and "Finished replaying" in txt
        and "ReferenceError: weakly-referenced object no longer exists" in txt
        and "tiled_camera.py" in txt
        and "clear_all_callbacks" in txt
    )
    row["known_post_export_teardown_error"] = known_teardown
    process_valid = r.get("returncode") == 0
    row["numeric_candidate"] = bool(
        process_valid
        and row["automated_candidate"]
        and valid
        and row["render_settings_valid"]
        and len(videos) == 2
        and all(v["readable"] for v in videos)
        and (not r.get("tactile_video") or
             len(tactile_videos) == 4 and all(v["valid"] for v in tactile_videos))
        and not bad
        and row.get("placement_check", {}).get("target_specific_placement_proxy_passed")
        and all(v["within_15deg"] for v in row.get("neighbour_orientation_checks", {}).values())
    )
    row["visual_review_status"] = "pending"
    row["requires_continuous_video_review"] = bool(
        not row.get("audit", {}).get("receptacle_check", {}).get("within_limit", False)
        or row.get("placement_check", {}).get("root_xy_distance_m", 1) > 0.08
    )
    return row
