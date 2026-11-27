#!/usr/bin/env python3
"""Auto-fix pad collider/material setup for robot USD assets.

What this script does:
1) Find pad prims automatically (name/path regex).
2) For each pad, detect existing collision geometry.
3) If missing, add a collision cube under `<pad>/collisions/auto_box`.
4) Create/update a shared physics material (gel-like defaults).
5) Bind the physics material to every pad collider.
6) Print a detailed post-fix report.
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # pyright: ignore[reportMissingImports]


def _str2bool(v: str) -> bool:
    value = v.strip().lower()
    if value in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid bool value: {v}")


def _parse_vec3(s: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"Expected 3 comma-separated values, got: {s}")
    return float(parts[0]), float(parts[1]), float(parts[2])


def _is_geom_prim(prim: Usd.Prim) -> bool:
    return prim.IsA(UsdGeom.Gprim)


def _mul_vec3(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] * b[0], a[1] * b[1], a[2] * b[2])


def _first_path_token(path: str) -> str | None:
    tokens = [t for t in path.split("/") if t]
    return tokens[0] if tokens else None


def _get_authored_scale(prim: Usd.Prim) -> tuple[float, float, float]:
    attr = prim.GetAttribute("xformOp:scale")
    if attr and attr.HasAuthoredValueOpinion():
        value = attr.Get()
        if value is not None and len(value) == 3:
            return (float(value[0]), float(value[1]), float(value[2]))
    return (1.0, 1.0, 1.0)


def _accumulate_scale_to_ancestor(prim: Usd.Prim, ancestor: Usd.Prim) -> tuple[float, float, float]:
    scale = (1.0, 1.0, 1.0)
    current = prim
    while current and current.IsValid() and current != ancestor:
        scale = _mul_vec3(scale, _get_authored_scale(current))
        current = current.GetParent()
    return scale


def _infer_pad_size_from_visuals(pad_prim: Usd.Prim) -> tuple[float, float, float] | None:
    """Try to infer pad box size from visual cube + authored scales."""
    for prim in Usd.PrimRange(pad_prim):
        path = str(prim.GetPath()).lower()
        if "/visual" not in path:
            continue
        if prim.GetTypeName() != "Cube":
            continue
        cube = UsdGeom.Cube(prim)
        size_attr = cube.GetSizeAttr()
        base = float(size_attr.Get()) if size_attr and size_attr.Get() is not None else 1.0
        scale = _accumulate_scale_to_ancestor(prim, pad_prim)
        inferred = (base * scale[0], base * scale[1], base * scale[2])
        if all(v > 1e-7 for v in inferred):
            return inferred
    return None


def _infer_pad_size_from_bbox(pad_prim: Usd.Prim) -> tuple[float, float, float] | None:
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    bbox = cache.ComputeLocalBound(pad_prim)
    r = bbox.GetRange()
    size = r.GetSize()
    inferred = (float(size[0]), float(size[1]), float(size[2]))
    if all(v > 1e-7 for v in inferred) and not any(math.isinf(v) or math.isnan(v) for v in inferred):
        return inferred
    return None


def _find_pad_prims(stage: Usd.Stage, pad_regex: re.Pattern[str]) -> list[Usd.Prim]:
    excluded_tokens = ("/looks/", "/materials/", "/visuals/", "/colliders/", "/world/")
    pads: list[Usd.Prim] = []
    for prim in stage.Traverse():
        if not prim.IsActive() or prim.GetTypeName() != "Xform":
            continue
        path = str(prim.GetPath())
        path_lower = path.lower()
        name_lower = prim.GetName().lower()
        if not (pad_regex.search(name_lower) or pad_regex.search(path_lower)):
            continue
        if any(t in path_lower for t in excluded_tokens):
            continue
        # Prefer link/body-like pad prims: either physics-enabled or with visual/collision groups.
        has_structural_child = any(c.GetName().lower() in {"visuals", "collisions"} for c in prim.GetChildren())
        has_rigidbody_attr = prim.GetAttribute("physics:rigidBodyEnabled").HasAuthoredValueOpinion()
        if has_structural_child or has_rigidbody_attr:
            pads.append(prim)
    pads.sort(key=lambda p: str(p.GetPath()))
    return pads


def _find_collision_geoms(pad_prim: Usd.Prim) -> list[Usd.Prim]:
    colliders: list[Usd.Prim] = []
    for prim in Usd.PrimRange(pad_prim):
        if prim == pad_prim or not _is_geom_prim(prim):
            continue
        path_lower = str(prim.GetPath()).lower()
        has_collision_api = prim.HasAPI(UsdPhysics.CollisionAPI)
        collision_enabled_attr = prim.GetAttribute("physics:collisionEnabled")
        has_collision_attr = collision_enabled_attr and collision_enabled_attr.HasAuthoredValueOpinion()
        looks_like_collision_path = "/collision" in path_lower or "/collisions/" in path_lower
        if has_collision_api or has_collision_attr or looks_like_collision_path:
            colliders.append(prim)
    colliders.sort(key=lambda p: str(p.GetPath()))
    return colliders


def _ensure_collision_cube(
    stage: Usd.Stage,
    pad_prim: Usd.Prim,
    size_xyz: tuple[float, float, float],
) -> Usd.Prim:
    collisions_path = pad_prim.GetPath().AppendChild("collisions")
    if not stage.GetPrimAtPath(collisions_path):
        UsdGeom.Xform.Define(stage, collisions_path)

    base_name = "auto_box"
    cube_path = collisions_path.AppendChild(base_name)
    suffix = 1
    while stage.GetPrimAtPath(cube_path):
        cube_path = collisions_path.AppendChild(f"{base_name}_{suffix}")
        suffix += 1

    cube = UsdGeom.Cube.Define(stage, cube_path)
    cube.CreateSizeAttr(1.0)
    xformable = UsdGeom.Xformable(cube.GetPrim())
    xformable.ClearXformOpOrder()
    xformable.AddScaleOp().Set(Gf.Vec3f(*size_xyz))
    return cube.GetPrim()


@dataclass
class MaterialParams:
    static_friction: float
    dynamic_friction: float
    restitution: float
    density: float
    compliant_stiffness: float
    compliant_damping: float
    compliant_acceleration_spring: bool


def _ensure_physics_material(stage: Usd.Stage, material_path: Sdf.Path, p: MaterialParams) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, material_path)
    mat_prim = mat.GetPrim()

    mat_api = UsdPhysics.MaterialAPI.Apply(mat_prim)
    mat_api.CreateStaticFrictionAttr(float(p.static_friction))
    mat_api.CreateDynamicFrictionAttr(float(p.dynamic_friction))
    mat_api.CreateRestitutionAttr(float(p.restitution))
    mat_api.CreateDensityAttr(float(p.density))

    # PhysX namespace attributes (works even when PhysxSchema python bindings are unavailable).
    mat_prim.CreateAttribute("physxMaterial:compliantContactStiffness", Sdf.ValueTypeNames.Float).Set(
        float(p.compliant_stiffness)
    )
    mat_prim.CreateAttribute("physxMaterial:compliantContactDamping", Sdf.ValueTypeNames.Float).Set(
        float(p.compliant_damping)
    )
    mat_prim.CreateAttribute("physxMaterial:compliantContactAccelerationSpring", Sdf.ValueTypeNames.Bool).Set(
        bool(p.compliant_acceleration_spring)
    )
    return mat


def _bind_physics_material(collider_prim: Usd.Prim, material_path: Sdf.Path) -> None:
    UsdShade.MaterialBindingAPI.Apply(collider_prim)
    rel = collider_prim.CreateRelationship("material:binding:physics", custom=False)
    rel.SetTargets([material_path])


def _configure_collider(collider_prim: Usd.Prim, contact_offset: float, rest_offset: float) -> None:
    col_api = UsdPhysics.CollisionAPI.Apply(collider_prim)
    col_api.CreateCollisionEnabledAttr(True)
    collider_prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(float(contact_offset))
    collider_prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(float(rest_offset))


def _print_material_report(stage: Usd.Stage, material_path: Sdf.Path) -> None:
    print("\n[Material]")
    print(f"  path: {material_path}")
    mat_prim = stage.GetPrimAtPath(material_path)
    keys = [
        "physics:staticFriction",
        "physics:dynamicFriction",
        "physics:restitution",
        "physics:density",
        "physxMaterial:compliantContactStiffness",
        "physxMaterial:compliantContactDamping",
        "physxMaterial:compliantContactAccelerationSpring",
    ]
    for k in keys:
        attr = mat_prim.GetAttribute(k)
        print(f"  {k}: {attr.Get() if attr else None}")


def _print_pad_report(stage: Usd.Stage, pad_prim: Usd.Prim) -> None:
    pad_path = str(pad_prim.GetPath())
    print("\n[Pad]")
    print(f"  path: {pad_path}")
    colliders = _find_collision_geoms(pad_prim)
    print(f"  collider_count: {len(colliders)}")
    for c in colliders:
        c_path = str(c.GetPath())
        print(f"  - collider: {c_path} ({c.GetTypeName()})")
        print(f"      physics:collisionEnabled = {c.GetAttribute('physics:collisionEnabled').Get()}")
        print(f"      physxCollision:contactOffset = {c.GetAttribute('physxCollision:contactOffset').Get()}")
        print(f"      physxCollision:restOffset = {c.GetAttribute('physxCollision:restOffset').Get()}")
        rel = c.GetRelationship("material:binding:physics")
        targets = [str(t) for t in rel.GetTargets()] if rel else []
        print(f"      material:binding:physics targets = {targets}")
        mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
        print(f"      resolved physics material = {mat.GetPath() if mat else None}")
        if c.GetTypeName() == "Cube":
            size_attr = c.GetAttribute("size")
            scale_attr = c.GetAttribute("xformOp:scale")
            print(f"      size = {size_attr.Get() if size_attr else None}")
            print(f"      xformOp:scale = {scale_attr.Get() if scale_attr else None}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-fix pad colliders and gel-like physics material bindings in USD.")
    parser.add_argument("usd_path", help="Path to robot USD (e.g. xarm_umi.usd, physx_rigid_gelpads.usd).")
    parser.add_argument(
        "--pad-regex",
        default=r"(gelpad|tactile_pad|pad)",
        help="Regex used to discover pad prims (default: %(default)s).",
    )
    parser.add_argument(
        "--material-path",
        default="",
        help="Optional absolute prim path for physics material (default: /<robot_root>/PhysicsMaterial).",
    )
    parser.add_argument(
        "--default-pad-size",
        type=_parse_vec3,
        default=(0.001, 0.02834, 0.0165),
        help="Fallback pad collider size in meters: sx,sy,sz (default: 0.001,0.02834,0.0165).",
    )
    parser.add_argument("--contact-offset", type=float, default=0.001, help="PhysX contact offset.")
    parser.add_argument("--rest-offset", type=float, default=0.0005, help="PhysX rest offset.")

    # Gel-like defaults from current gelpad material in this repo.
    parser.add_argument("--static-friction", type=float, default=0.1)
    parser.add_argument("--dynamic-friction", type=float, default=0.2)
    parser.add_argument("--restitution", type=float, default=1.0)
    parser.add_argument("--density", type=float, default=0.0)
    parser.add_argument("--compliant-stiffness", type=float, default=10.0)
    parser.add_argument("--compliant-damping", type=float, default=1.0)
    parser.add_argument("--compliant-acceleration-spring", type=_str2bool, default=False)

    parser.add_argument("--dry-run", action="store_true", help="Do not save USD, only report intended changes.")
    args = parser.parse_args()

    stage = Usd.Stage.Open(args.usd_path)
    if not stage:
        raise RuntimeError(f"Failed to open USD: {args.usd_path}")

    pad_regex = re.compile(args.pad_regex, re.IGNORECASE)
    pads = _find_pad_prims(stage, pad_regex)
    if not pads:
        print("No pad prims found. Try adjusting --pad-regex.")
        return 1

    if args.material_path:
        material_path = Sdf.Path(args.material_path)
    else:
        root_token = _first_path_token(str(pads[0].GetPath()))
        if root_token is None:
            raise RuntimeError("Failed to infer robot root token for default material path.")
        material_path = Sdf.Path(f"/{root_token}/PhysicsMaterial")

    params = MaterialParams(
        static_friction=args.static_friction,
        dynamic_friction=args.dynamic_friction,
        restitution=args.restitution,
        density=args.density,
        compliant_stiffness=args.compliant_stiffness,
        compliant_damping=args.compliant_damping,
        compliant_acceleration_spring=args.compliant_acceleration_spring,
    )
    _ensure_physics_material(stage, material_path, params)

    for pad in pads:
        colliders = _find_collision_geoms(pad)
        if not colliders:
            inferred_size = _infer_pad_size_from_visuals(pad)
            if inferred_size is None:
                inferred_size = _infer_pad_size_from_bbox(pad)
            size_xyz = inferred_size if inferred_size is not None else args.default_pad_size
            new_collider = _ensure_collision_cube(stage, pad, size_xyz)
            colliders = [new_collider]
            print(f"[INFO] Added collider for {pad.GetPath()}: {new_collider.GetPath()} size={size_xyz}")

        for c in colliders:
            _configure_collider(c, args.contact_offset, args.rest_offset)
            _bind_physics_material(c, material_path)

    if args.dry_run:
        print("\n[DRY-RUN] No file saved.")
    else:
        stage.GetRootLayer().Save()
        print(f"\n[SAVED] {args.usd_path}")

    print(f"\n[SUMMARY] pads_found={len(pads)} material={material_path}")
    _print_material_report(stage, material_path)
    for pad in pads:
        _print_pad_report(stage, pad)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
