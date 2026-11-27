"""Build explicit plans from reviewed seeds and candidate pools; no dated imports."""

import copy
from pathlib import Path

import numpy as np

from .geometry import build_overlay, collider_points
from .inputs import AUGMENTATION_CONFIG, TABLE_HEIGHT_M, TASK_SLOTS, get_scene, load_scene_config, resolve_seed_demo
from .io import asset_file, new_directory, read_json, write_json


def _native_objects(current, native):
    """Retain legacy layouts with placement limits in the scaled receptacle frame."""
    objects = copy.deepcopy(native)
    for slot, obj in objects.items():
        original = current.get(slot, {})
        bounds = original.get("placement_xy_bounds")
        if bounds is None or "placement_xy_bounds" in obj:
            continue
        if obj["type"] != original["type"]:
            raise ValueError(f"Seed must supply placement_xy_bounds for replacement receptacle {slot}")
        # The success test uses local metres after USD scaling. Mirrored axes
        # reverse the two endpoints, so restore lower/upper ordering per axis.
        source_xy = np.asarray(original["scale"], dtype=float)[:2]
        target_xy = np.asarray(obj["scale"], dtype=float)[:2]
        if np.any(source_xy == 0) or np.any(target_xy == 0):
            raise ValueError(f"Cannot rescale placement_xy_bounds for zero-width receptacle {slot}")
        scaled = np.asarray(bounds) * (target_xy / source_xy)
        obj["placement_xy_bounds"] = np.sort(scaled, axis=0).tolist()
    return objects


def build_plan(seed_plan, config, assets_root, output, pairs_per_seed=48, demo_root=None, tasks=None, support_z=TABLE_HEIGHT_M):
    if pairs_per_seed < 0:
        raise ValueError("pairs_per_seed must be nonnegative")
    output = new_directory(output)
    spec = read_json(seed_plan)
    pool = spec["candidate_assets_prefilter"]
    path_pool = [p["asset"] for p in pool if p["path_slot_candidate"]]
    other_pool = [p["asset"] for p in pool]
    base = load_scene_config(config)
    cache, cases, unchanged_cache = {}, [], {}

    def overlay(name, slot, scale, pose):
        key = (name, slot, float(scale), pose)
        if key not in cache:
            path = output / "overlays" / name / slot / f"{scale:.8f}_{pose}.usda"
            cache[key] = build_overlay(assets_root, config, name, slot, path, scale, pose, support_z=support_z)
        return cache[key]

    for seed in spec["seed_baselines"]:
        task = seed["task_id"]
        if tasks is not None and task not in tasks:
            continue
        demo = resolve_seed_demo(Path(seed["source_demo"]), demo_root)
        target = TASK_SLOTS[task]
        native = seed.get("preserve_native_frame", False)
        if target == "target_object_2" and not native:
            raise ValueError("task2/3 require explicit native regression seeds")
        if not native and (not path_pool or not other_pool):
            raise ValueError("Both candidate pools must be nonempty")
        other = "target_object_3" if target == "target_object_1" else "target_object_1"
        near = "target_object_2"
        pairs = [(a, None, "path_slot_only") for a in path_pool]
        pairs += [("snack048", b, "other_slot_only") for b in other_pool]
        pairs += [
            (path_pool[(j * 5) % len(path_pool)], other_pool[j % len(other_pool)], "both_slots")
            for j in range(min(pairs_per_seed, len(path_pool) * len(other_pool)))
        ]
        if native:
            pairs = [(None, None, "regression")]
        seen = set()
        for n, f, mode in pairs:
            if (n, f) in seen:
                continue
            seen.add((n, f))
            cfg = copy.deepcopy(base)
            scene = get_scene(cfg)
            if native:
                # Historical regression geometry is explicit per trial. Current
                # main goals, workspace and robot configuration are preserved.
                geometry = seed.get("scene_geometry", {})
                if "objects" in geometry:
                    scene["objects"] = _native_objects(scene["objects"], geometry["objects"])
                if "regions" in geometry:
                    scene["regions"] = copy.deepcopy(geometry["regions"])
            before = copy.deepcopy(scene)
            replacements = {
                target: (seed["interactive_asset"], seed["interactive_scale"], "upright"),
                near: (n, 1.0, "flat" if n in path_pool else "upright"),
            }
            if f:
                replacements[other] = (f, 1.0, "flat" if f in path_pool else "upright")
            if native:
                replacements = {}
            overlays, geometries, details = {}, {}, {}
            if native:
                name = seed["interactive_asset"]
                if seed.get("collision"):
                    from .geometry import collision_overlay

                    path = output / "overlays" / name / f"{seed['collision']}.usda"
                    if not path.exists():
                        collision_overlay(assets_root, name, path, seed["collision"])
                    overlays[name] = str(path)
                else:
                    overlays[name] = str(asset_file(assets_root, name).resolve())
            for slot, (name, scale, pose) in replacements.items():
                built = overlay(name, slot, scale, pose)
                alias = f"aug_{slot}_{name}"
                scene["objects"][slot].update(type=alias, scale=[1, 1, 1])
                overlays[alias] = built["overlay"]
                geometries[slot] = built["geometry_root_frame"]
                details[slot] = dict(asset=name, scale=scale, pose=pose, alias=alias)
            for slot, obj in scene["objects"].items():
                if slot not in geometries:
                    source = (
                        Path(overlays[obj["type"]]) if obj["type"] in overlays else asset_file(assets_root, obj["type"])
                    )
                    key = (str(source.resolve()), tuple(obj["scale"]))
                    if key not in unchanged_cache:
                        points, _ = collider_points(source)
                        points *= np.array(obj["scale"])
                        lo, hi = points.min(0), points.max(0)
                        unchanged_cache[key] = dict(
                            min=lo.tolist(),
                            max=hi.tolist(),
                            center=((lo + hi) / 2).tolist(),
                            asset_file=str(source),
                            scale=obj["scale"],
                        )
                    geometries[slot] = copy.deepcopy(unchanged_cache[key])
            assert all(scene[k] == v for k, v in before.items() if k != "objects")
            tid = f"t{task}_{seed['source_episode']}_near_{n}_other_{f or 'original'}"
            cdir = output / "configs" / tid
            write_json(cdir / AUGMENTATION_CONFIG, cfg)
            cases.append(
                dict(
                    trial_id=tid,
                    task_id=task,
                    episode=seed["source_episode"],
                    demo_file=str(demo),
                    asset=seed["interactive_asset"],
                    scale=seed["interactive_scale"],
                    grasp_slot=target,
                    historical_force_level=seed.get("force_level"),
                    group=mode,
                    config_dir=str(cdir.resolve()),
                    overlays=overlays,
                    replacements=details,
                    geometry_root_frame=geometries,
                )
            )
    plan = dict(
        version=1,
        support_z_m=float(support_z),
        source_config=str(Path(config).resolve()),
        assets_root=str(Path(assets_root).resolve()),
        cases=cases,
        note="Candidate worklist only, not approval. Each combined configuration requires replay and review.",
    )
    if not cases:
        raise ValueError("No augmentation cases selected")
    write_json(output / "PLAN.json", plan)
    return plan
