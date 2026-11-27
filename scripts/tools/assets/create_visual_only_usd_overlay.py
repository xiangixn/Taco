#!/usr/bin/env python3
"""Create a visual-only USD overlay that disables physics collisions/rigid bodies.

The output USDA references the source USD and applies non-destructive overrides:
- Disable collision on all Mesh prims (physics:collisionEnabled = false)
- Disable rigid-body simulation where RigidBodyAPI is present (physics:rigidBodyEnabled = false)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom, UsdPhysics


def _pick_source_usd(asset_dir: Path, source_name: str) -> Path:
    if source_name:
        source = asset_dir / source_name
        if not source.is_file():
            raise FileNotFoundError(f"Missing source USD file: {source}")
        return source

    candidates = sorted(asset_dir.glob("*.usdc")) + sorted(asset_dir.glob("*.usd")) + sorted(asset_dir.glob("*.usda"))
    if not candidates:
        raise FileNotFoundError(f"No USD file found in: {asset_dir}")
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        raise ValueError(f"Multiple USD files found; use --source-name. Candidates: {names}")
    return candidates[0]


def _get_root_prim_path(stage: Usd.Stage) -> Sdf.Path:
    default_prim = stage.GetDefaultPrim()
    if default_prim and default_prim.IsValid():
        return default_prim.GetPath()

    roots = list(stage.GetPseudoRoot().GetChildren())
    if len(roots) == 1:
        return roots[0].GetPath()
    if not roots:
        raise ValueError("Source stage has no root prims.")
    names = ", ".join(str(p.GetPath()) for p in roots)
    raise ValueError(f"Source stage has multiple root prims and no defaultPrim: {names}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Create visual-only USD overlay by disabling collisions and rigid-body sim.")
    parser.add_argument("--asset-dir", required=True, help="Directory containing source USD file.")
    parser.add_argument("--source-name", default="", help="Source USD filename in asset-dir. Auto-detect if omitted.")
    parser.add_argument(
        "--output",
        default="",
        help="Output USDA path. Default: <asset-dir>/<source_stem>_visual.usda",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite output if exists.")
    args = parser.parse_args()

    asset_dir = Path(args.asset_dir).resolve()
    if not asset_dir.is_dir():
        raise NotADirectoryError(f"Not a directory: {asset_dir}")

    source_usd = _pick_source_usd(asset_dir, args.source_name)
    source_stage = Usd.Stage.Open(str(source_usd))
    if source_stage is None:
        raise RuntimeError(f"Failed to open source stage: {source_usd}")

    root_path = _get_root_prim_path(source_stage)
    output_path = (
        Path(args.output).resolve()
        if args.output
        else asset_dir / f"{source_usd.stem}_visual.usda"
    )

    if output_path.exists() and not args.force:
        raise FileExistsError(f"Output already exists: {output_path}. Use --force to overwrite.")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    overlay_stage = Usd.Stage.CreateNew(str(output_path))
    if overlay_stage is None:
        raise RuntimeError(f"Failed to create output stage: {output_path}")

    root_xform = UsdGeom.Xform.Define(overlay_stage, root_path)
    overlay_stage.SetDefaultPrim(root_xform.GetPrim())
    source_reference = Path(os.path.relpath(source_usd, output_path.parent)).as_posix()
    root_xform.GetPrim().GetReferences().AddReference(assetPath=f"./{source_reference}", primPath=root_path)

    disabled_collision = 0
    disabled_rigidbody = 0

    source_root = source_stage.GetPrimAtPath(root_path)
    for prim in Usd.PrimRange(source_root):
        if not prim.IsActive():
            continue

        prim_path = prim.GetPath()
        over_prim = overlay_stage.OverridePrim(prim_path)

        if prim.GetTypeName() == "Mesh":
            collision_api = UsdPhysics.CollisionAPI.Apply(over_prim)
            collision_api.CreateCollisionEnabledAttr().Set(False)
            disabled_collision += 1

        if UsdPhysics.RigidBodyAPI(prim):
            rigid_api = UsdPhysics.RigidBodyAPI.Apply(over_prim)
            rigid_api.CreateRigidBodyEnabledAttr().Set(False)
            disabled_rigidbody += 1

    overlay_stage.Save()
    print(f"[OK] Source USD: {source_usd}")
    print(f"[OK] Root prim: {root_path}")
    print(f"[OK] Disabled collision on meshes: {disabled_collision}")
    print(f"[OK] Disabled rigid body prims: {disabled_rigidbody}")
    print(f"[OK] Generated overlay: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
