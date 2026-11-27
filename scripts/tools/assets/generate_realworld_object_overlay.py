#!/usr/bin/env python3
"""Generate a generic non-destructive physics overlay for a RealWorld object asset.

Input: an asset directory containing a USD mesh file (typically *.usdc).
Output: a new *.usda overlay that references the original file and adds:
- PhysicsRigidBodyAPI + PhysicsMassAPI on root prim
- PhysicsCollisionAPI + PhysicsMeshCollisionAPI on target mesh prim
- physics:approximation (default: convexDecomposition)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from pxr import Ar, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


def _choose_usdc(asset_dir: Path, usdc_name: str) -> Path:
    if usdc_name:
        usdc_path = asset_dir / usdc_name
        if not usdc_path.is_file():
            raise FileNotFoundError(f"Missing usdc file: {usdc_path}")
        return usdc_path

    usdc_files = sorted(asset_dir.glob("*.usdc"))
    if not usdc_files:
        raise FileNotFoundError(f"No *.usdc file found in: {asset_dir}")
    if len(usdc_files) > 1:
        names = ", ".join(p.name for p in usdc_files)
        raise ValueError(
            "Found multiple *.usdc files. Please specify --usdc-name. "
            f"Candidates: {names}"
        )
    return usdc_files[0]


def _find_first_mesh_under_root(stage: Usd.Stage, root_path: Sdf.Path) -> Sdf.Path:
    root_prim = stage.GetPrimAtPath(root_path)
    if not root_prim or not root_prim.IsValid():
        raise ValueError(f"Root prim does not exist: {root_path}")

    for prim in Usd.PrimRange(root_prim):
        if prim.GetTypeName() == "Mesh":
            return prim.GetPath()
    raise ValueError(f"No Mesh prim found under root prim: {root_path}")


def _resolve_mesh_path(stage: Usd.Stage, root_path: Sdf.Path, mesh_path_arg: str) -> Sdf.Path:
    if not mesh_path_arg:
        return _find_first_mesh_under_root(stage, root_path)

    mesh_path = Sdf.Path(mesh_path_arg)
    if not mesh_path.IsAbsolutePath():
        raise ValueError(f"--mesh-path must be an absolute prim path, got: {mesh_path_arg}")

    mesh_prim = stage.GetPrimAtPath(mesh_path)
    if not mesh_prim or not mesh_prim.IsValid():
        raise ValueError(f"--mesh-path does not exist in source stage: {mesh_path}")
    if mesh_prim.GetTypeName() != "Mesh":
        raise ValueError(f"--mesh-path is not a Mesh prim: {mesh_path}")
    return mesh_path


def _asset_input_raw_path(asset_value: object) -> str:
    if asset_value is None:
        return ""
    if isinstance(asset_value, Sdf.AssetPath):
        return asset_value.path
    if isinstance(asset_value, str):
        return asset_value
    return ""


def _apply_texture_path_fixes(
    source_stage: Usd.Stage,
    overlay_stage: Usd.Stage,
    asset_dir: Path,
    output_dir: Path,
) -> int:
    """Fix unresolved shader asset inputs by redirecting to textures/<basename> when possible."""
    fixed_count = 0
    textures_dir = asset_dir / "textures"
    if not textures_dir.is_dir():
        return 0

    with Ar.ResolverContextBinder(source_stage.GetPathResolverContext()):
        resolver = Ar.GetResolver()
        for prim in source_stage.Traverse():
            if prim.GetTypeName() != "Shader":
                continue

            shader = UsdShade.Shader(prim)
            for inp in shader.GetInputs():
                if str(inp.GetTypeName()) != "asset":
                    continue

                asset_value = inp.Get()
                raw_path = _asset_input_raw_path(asset_value)
                if not raw_path:
                    continue

                resolved = resolver.Resolve(raw_path)
                if resolved or (isinstance(asset_value, Sdf.AssetPath) and asset_value.resolvedPath):
                    continue

                tex_name = Path(raw_path).name
                candidate = textures_dir / tex_name
                if not candidate.is_file():
                    continue

                shader_over = UsdShade.Shader(overlay_stage.OverridePrim(prim.GetPath()))
                over_input = shader_over.CreateInput(inp.GetBaseName(), inp.GetTypeName())
                relative_texture = Path(os.path.relpath(candidate, output_dir)).as_posix()
                over_input.Set(Sdf.AssetPath(relative_texture))
                fixed_count += 1

    return fixed_count


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate generic physics overlay USDA for a scanned object."
    )
    parser.add_argument(
        "--asset-dir",
        required=True,
        help="Directory containing object USD asset files (expects *.usdc by default).",
    )
    parser.add_argument(
        "--usdc-name",
        default="",
        help="Name of source usdc file in asset dir. If omitted, auto-detect single *.usdc.",
    )
    parser.add_argument(
        "--mesh-path",
        default="",
        help="Absolute mesh prim path in source stage. If omitted, auto-pick first Mesh under defaultPrim.",
    )
    parser.add_argument(
        "--approximation",
        default="convexDecomposition",
        help="physics:approximation for dynamic-safe mesh collision.",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Output usda path. Default: <asset-dir>/<usdc-stem>.usda",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite output file if it already exists.",
    )
    parser.add_argument(
        "--fix-textures",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Auto-fix unresolved shader asset paths to textures/<basename> when possible.",
    )
    args = parser.parse_args()

    asset_dir = Path(args.asset_dir).resolve()
    if not asset_dir.is_dir():
        raise NotADirectoryError(f"Not a directory: {asset_dir}")

    source_usdc = _choose_usdc(asset_dir, args.usdc_name)
    source_stage = Usd.Stage.Open(str(source_usdc))
    if source_stage is None:
        raise RuntimeError(f"Failed to open source stage: {source_usdc}")

    default_prim = source_stage.GetDefaultPrim()
    if not default_prim or not default_prim.IsValid():
        raise ValueError(f"Source stage has no valid defaultPrim: {source_usdc}")

    root_path = default_prim.GetPath()
    mesh_path = _resolve_mesh_path(source_stage, root_path, args.mesh_path)

    output_path = (
        Path(args.output).resolve()
        if args.output
        else asset_dir / f"{source_usdc.stem}.usda"
    )
    if output_path.exists() and not args.force:
        raise FileExistsError(f"Output already exists: {output_path}. Use --force to overwrite.")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    overlay_stage = Usd.Stage.CreateNew(str(output_path))
    if overlay_stage is None:
        raise RuntimeError(f"Failed to create output stage: {output_path}")

    root_xform = UsdGeom.Xform.Define(overlay_stage, root_path)
    overlay_stage.SetDefaultPrim(root_xform.GetPrim())

    # Reference the original object under the same root path.
    source_reference = Path(os.path.relpath(source_usdc, output_path.parent)).as_posix()
    root_xform.GetPrim().GetReferences().AddReference(
        assetPath=f"./{source_reference}",
        primPath=root_path,
    )

    UsdPhysics.RigidBodyAPI.Apply(root_xform.GetPrim())
    UsdPhysics.MassAPI.Apply(root_xform.GetPrim())

    mesh_overlay_prim = overlay_stage.OverridePrim(mesh_path)
    UsdPhysics.CollisionAPI.Apply(mesh_overlay_prim)
    mesh_collision_api = UsdPhysics.MeshCollisionAPI.Apply(mesh_overlay_prim)
    mesh_collision_api.CreateApproximationAttr().Set(args.approximation)

    fixed_textures = 0
    if args.fix_textures:
        fixed_textures = _apply_texture_path_fixes(source_stage, overlay_stage, asset_dir, output_path.parent)

    overlay_stage.Save()

    print(f"[OK] Source usdc: {source_usdc}")
    print(f"[OK] Root prim: {root_path}")
    print(f"[OK] Mesh prim: {mesh_path}")
    print(f"[OK] Approximation: {args.approximation}")
    if args.fix_textures:
        print(f"[OK] Texture path fixes applied: {fixed_textures}")
    print(f"[OK] Generated overlay: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
