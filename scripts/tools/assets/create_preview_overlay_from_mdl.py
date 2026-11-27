#!/usr/bin/env python3
"""Create a non-destructive preview-surface overlay from MDL materials."""

from __future__ import annotations

import argparse
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdShade


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--usd", required=True, help="Root USD file path.")
    parser.add_argument(
        "--overlay-name",
        default="proj01_visual_preview.usda",
        help="Overlay filename under configuration/.",
    )
    args = parser.parse_args()

    root_usd = Path(args.usd).resolve()
    src_stage = Usd.Stage.Open(str(root_usd))
    if src_stage is None:
        raise RuntimeError(f"Failed to open: {root_usd}")

    default_prim = src_stage.GetDefaultPrim()
    if not default_prim or not default_prim.IsValid():
        raise RuntimeError("USD has no valid defaultPrim")

    root_path = default_prim.GetPath()
    looks_path = root_path.AppendChild("Looks")
    looks_prefix = looks_path.pathString + "/"

    mat_colors: dict[Sdf.Path, Gf.Vec3f] = {}
    for prim in src_stage.Traverse():
        if prim.GetTypeName() != "Material":
            continue
        mpath = prim.GetPath()
        if not mpath.pathString.startswith(looks_prefix):
            continue

        mat = UsdShade.Material.Get(src_stage, mpath)
        mdl_out = mat.GetSurfaceOutput("mdl")
        src = mdl_out.GetConnectedSource() if mdl_out else None
        color = Gf.Vec3f(0.8, 0.8, 0.8)
        if src:
            shader = UsdShade.Shader(src[0].GetPrim())
            inp = shader.GetInput("diffuse_color_constant")
            if inp and inp.Get() is not None:
                v = inp.Get()
                color = Gf.Vec3f(float(v[0]), float(v[1]), float(v[2]))
        mat_colors[mpath] = color

    if not mat_colors:
        raise RuntimeError(f"No materials found under {looks_path}")

    overlay_path = root_usd.parent / "configuration" / args.overlay_name
    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    ov_stage = Usd.Stage.CreateNew(str(overlay_path))
    if ov_stage is None:
        raise RuntimeError(f"Failed to create overlay: {overlay_path}")

    ov_stage.SetDefaultPrim(ov_stage.OverridePrim(root_path))
    for mpath, color in mat_colors.items():
        mat_prim = ov_stage.OverridePrim(mpath)
        mat = UsdShade.Material(mat_prim)
        sh_path = mpath.AppendChild("PreviewSurface")
        sh = UsdShade.Shader.Define(ov_stage, sh_path)
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")

    ov_stage.Save()

    root_layer = Sdf.Layer.FindOrOpen(str(root_usd))
    rel_overlay = f"configuration/{args.overlay_name}"
    sublayers = list(root_layer.subLayerPaths)
    if rel_overlay not in sublayers:
        sublayers.insert(0, rel_overlay)
        root_layer.subLayerPaths = sublayers
        root_layer.Save()

    print(f"[OK] overlay: {overlay_path}")
    print(f"[OK] materials: {len(mat_colors)}")
    print(f"[OK] root sublayers: {list(root_layer.subLayerPaths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
