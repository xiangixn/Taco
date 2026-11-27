"""Root-preserving native/flat/scaled collision overlays (OpenUSD runtime required)."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from .inputs import AUGMENTATION_SCENE_ID, TABLE_HEIGHT_M, get_scene, load_scene_config
from .io import asset_file, output_path, sha256


def transform_matrix(rotation, translation, scale):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Scale must be positive and finite")
    from pxr import Gf

    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(rotation).T * scale
    matrix[3, :3] = translation
    # SetScale following SetRotate erases the rotation in OpenUSD. Compose explicitly.
    return Gf.Matrix4d(*matrix.flatten().tolist())


def build_overlay(assets_root, config, asset, slot, output, scale=1.0, pose="upright", yaw_offset=0.0,
                  scene_task_id=AUGMENTATION_SCENE_ID, support_z=TABLE_HEIGHT_M):
    from pxr import Usd, UsdGeom, UsdPhysics

    scene = get_scene(load_scene_config(config), scene_task_id)
    source_path = asset_file(assets_root, asset)
    points, groups = collider_points(source_path)
    position, rotation = pose_of(scene, slot)
    axis = 2
    if pose == "flat":
        axis = int(np.argmin(np.ptp(points, axis=0)))
    elif pose == "tall_edge":
        axis = int(np.argmax(np.ptp(points, axis=0)))
    tilt = rotation_xyz(np.pi / 2 if axis == 1 else 0.0, np.pi / 2 if axis == 0 else 0.0, 0.0)
    if pose == "tall_edge" and axis == 0:
        tilt = rotation_xyz(0.0, -np.pi / 2, 0.0)
    desired = rotation_xyz(0.0, 0.0, heading_of(scene, slot) + yaw_offset) @ tilt
    rotated = points * scale @ desired.T
    low, high = rotated.min(0), rotated.max(0)
    support = float(support_z)
    translation = rotation.T @ np.array(
        [-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, support - position[2] - low[2]]
    )
    output = output_path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    src = Usd.Stage.Open(str(source_path))
    root_path = src.GetDefaultPrim().GetPath()
    root = UsdGeom.Xform.Define(stage, root_path).GetPrim()
    root.GetReferences().AddReference(os.path.relpath(source_path.resolve(), output.parent.resolve()), str(root_path))
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    matrix = transform_matrix(rotation.T @ desired, translation, scale)
    for group in groups:
        if not group:
            raise ValueError("Cannot adapt root transform: robot reset owns the object root")
        prim = stage.GetPrimAtPath(root_path.AppendPath(group))
        xf = UsdGeom.Xformable(prim)
        old = xf.GetOrderedXformOps()
        op = xf.AddTransformOp(opSuffix="slotScaleAdapt")
        op.Set(matrix)
        xf.SetXformOpOrder([op] + old)
    stage.GetRootLayer().Save()
    check = Usd.Stage.Open(str(output))
    if not check.GetDefaultPrim().HasAPI(UsdPhysics.RigidBodyAPI) or nested_rigid_bodies(source_path):
        raise ValueError("Invalid rigid body hierarchy")
    world = world_bounds(output, (position, rotation))
    after, _ = collider_points(output)
    lo, hi = after.min(0), after.max(0)
    return dict(
        asset=asset,
        slot=slot,
        scale=scale,
        pose=pose,
        yaw_offset=yaw_offset,
        source_sha256=sha256(source_path),
        overlay=str(output.resolve()),
        world_aabb_min=world[0].tolist(),
        world_aabb_max=world[1].tolist(),
        world_size_mm=((world[1] - world[0]) * 1000).tolist(),
        support_bottom_z_m=support,
        geometry_root_frame=dict(
            min=lo.tolist(),
            max=hi.tolist(),
            center=((lo + hi) / 2).tolist(),
            asset_file=str(output.resolve()),
            scale=[1, 1, 1],
        ),
    )


def collision_overlay(assets_root, asset, output, approximation="convexHull"):
    """Explicit per-trial mesh collision override; never edits the shared asset."""
    from pxr import Usd, UsdGeom, UsdPhysics

    if approximation not in ("convexHull", "convexDecomposition"):
        raise ValueError(approximation)
    source = asset_file(assets_root, asset)
    original = Usd.Stage.Open(str(source))
    output = output_path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    stage = Usd.Stage.CreateNew(str(output))
    root = stage.OverridePrim(original.GetDefaultPrim().GetPath())
    root.GetReferences().AddReference(os.path.relpath(source.resolve(), output.parent.resolve()), str(root.GetPath()))
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(original))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(original))
    changed = []
    for prim in original.Traverse():
        if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.MeshCollisionAPI.Apply(stage.OverridePrim(prim.GetPath())).CreateApproximationAttr(approximation)
            changed.append(str(prim.GetPath()))
    if not changed:
        raise ValueError("No collision meshes")
    stage.GetRootLayer().Save()
    return dict(overlay=str(output.resolve()), approximation=approximation, changed_meshes=changed)


# Geometry primitives retained from PR #2; no historical filesystem defaults.
def rotation_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx

def pose_of(scene: dict, slot: str) -> tuple[np.ndarray, np.ndarray]:
    region = scene["regions"][scene["objects"][slot]["initial_region"]]["pose_range"]
    pos = np.array([sum(region[k]) / 2 for k in ("x", "y", "z")])
    return pos, rotation_xyz(*(sum(region[k]) / 2 for k in ("roll", "pitch", "yaw")))

def heading_of(scene: dict, slot: str) -> float:
    yaw = scene["regions"][scene["objects"][slot]["initial_region"]]["pose_range"]["yaw"]
    if yaw[0] != yaw[1]:
        raise ValueError(f"Non-deterministic slot heading: {slot}")
    return float(yaw[0])

def transform_group(root, prim):
    from pxr import UsdGeom
    """Topmost xformable ancestor of ``prim`` strictly below ``root``.

    The overlay seats the asset by adding one transform op to this prim, so it
    must be xformable *and* it must not be the root.  The root is off limits:
    the Isaac spawner authors the root's own translate/orient/scale ops when it
    places the object, so an op there can be silently discarded, and
    ``collider_points`` treats root-local coordinates as the reference frame.

    Walking to the *topmost* such ancestor means one op moves every collider
    beneath it -- normally a direct Xform child of the root, which is what all
    the synthesis wrappers use.  Two shipped wrappers are shaped differently:
    ``cup`` nests its mesh under a ``Scope`` (/ObjectCapture/Geometry/Mesh),
    and ``yellow_cube_8cm``'s collider is a ``Cube`` gprim.  Neither has an
    xformable ancestor below the root, so they fall back to the collider prim
    itself; the transform is then authored there.  Applying the same world
    transform to each collider group is equivalent to applying it once at the
    root, provided every collider is covered.
    """
    chosen, p = None, prim.GetParent()
    while p and p != root:
        if p.IsA(UsdGeom.Xformable):
            chosen = p
        p = p.GetParent()
    if chosen is not None:
        return chosen
    if prim.IsA(UsdGeom.Xformable):
        return prim
    raise ValueError(
        f"No xformable prim below root to seat collider {prim.GetPath()}")

def _bound_corners(prim, cache: UsdGeom.BBoxCache) -> list:
    from pxr import Gf
    """Corners of a non-mesh gprim's local bound, in the prim's own frame."""
    rng = cache.ComputeLocalBound(prim).ComputeAlignedRange()
    if rng.IsEmpty():
        return []
    lo, hi = rng.GetMin(), rng.GetMax()
    return [Gf.Vec3d(x, y, z)
            for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]

def collider_points(asset: Path) -> tuple[np.ndarray, list[str]]:
    from pxr import Usd, UsdGeom, UsdPhysics
    """Collision geometry vertices in the wrapper's root frame, plus its groups.

    Mesh colliders contribute their exact vertices.  Non-mesh gprims (e.g. the
    ``Cube`` in ``yellow_cube_8cm``) contribute the corners of their local
    bound, which is the same set of extreme points the mesh path would yield
    for an equivalent box.
    """
    stage = Usd.Stage.Open(str(asset))
    if stage is None or not stage.GetDefaultPrim():
        raise ValueError(f"USD stage has no default prim: {asset}")
    root = stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                                   [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    root_to_world = cache.GetLocalToWorldTransform(root)
    points, groups = [], set()
    for prim in stage.Traverse():
        if prim == root or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if prim.IsA(UsdGeom.Mesh):
            raw = list(UsdGeom.Mesh(prim).GetPointsAttr().Get() or [])
        else:
            raw = _bound_corners(prim, bbox_cache)
        if not raw:
            continue
        transform = cache.GetLocalToWorldTransform(prim) * root_to_world.GetInverse()
        points.extend(tuple(transform.Transform(v)) for v in raw)
        group = transform_group(root, prim)
        rel = group.GetPath().MakeRelativePath(root.GetPath())
        # MakeRelativePath yields "." (not "") when the group IS the root.
        groups.add("" if str(rel) == "." else str(rel))
    if not points:
        raise ValueError(f"No collider vertices: {asset}")
    return np.asarray(points, dtype=np.float64), sorted(groups)

def nested_rigid_bodies(asset: Path) -> list[str]:
    from pxr import Usd, UsdPhysics
    stage = Usd.Stage.Open(str(asset))
    root = stage.GetDefaultPrim()
    return [str(p.GetPath()) for p in stage.Traverse()
            if p != root and p.HasAPI(UsdPhysics.RigidBodyAPI)]

def world_bounds(asset: Path, pose: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    from pxr import Usd, UsdGeom, Gf
    """[low, high] world AABB of the collider after the slot's region transform.

    Evaluates the real stage, so any transform ops authored on the geometry
    groups inside the wrapper are composed exactly as the simulator composes
    them, instead of being predicted analytically.
    """
    position, rotation = pose
    points, _ = collider_points(asset)
    world = points @ rotation.T + position
    return np.stack([world.min(axis=0), world.max(axis=0)])
