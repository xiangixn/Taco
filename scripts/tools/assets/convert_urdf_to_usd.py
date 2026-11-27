#!/usr/bin/env python3
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Convert URDF robots to USD with Isaac Lab. Select the proj09 profile for TacUMI assets."""

from __future__ import annotations

import argparse
import contextlib
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--profile', choices=('generic', 'proj09'), default='generic',
                    help='Conversion profile. The proj09 profile applies TacUMI collision and material rules.')
parser.add_argument('--collision-type', choices=('convex_hull', 'convex_decomposition'),
                    default='convex_decomposition', help='Collision approximation for the generic profile.')
parser.add_argument('--collision-mesh-format', choices=('stl', 'dae', 'auto'),
                    help='Collision mesh preference. Defaults to auto for generic and stl for proj09.')
parser.add_argument('--merge-joints', action='store_true', help='Merge links connected by fixed joints.')
parser.add_argument('--fix-base', action='store_true', help='Fix the imported base link.')
parser.add_argument('--joint-stiffness', type=float, default=100.0, help='Joint drive stiffness.')
parser.add_argument('--joint-damping', type=float, default=1.0, help='Joint drive damping.')
parser.add_argument('--joint-target-type', default='position', choices=('position', 'velocity', 'none'),
                    help='Joint drive target type.')

generic_options = parser.add_argument_group('generic profile')
generic_options.add_argument('--force-dae-material-binding', action=argparse.BooleanOptionalAction,
                             default=False, help='Re-parse DAE diffuse colors and rebind visual materials.')

proj09_options = parser.add_argument_group('proj09 profile')
proj09_options.add_argument('--no-tiny-visual-fix', action='store_true', help='Disable tiny visual auto-upscale.')
proj09_options.add_argument('--no-main-base-sublayer', action='store_true', help='Keep the main USD sublayers as imported.')
proj09_options.add_argument('--keep-debug-overlays', action='store_true', help='Keep /visuals and /colliders visible.')
proj09_options.add_argument('--color-mode', default='urdf', choices=('urdf', 'dae', 'palette'),
                           help='Color source for preview and material fallback.')

AppLauncher.add_app_launcher_args(parser)
parser.add_argument('input', help='Input URDF file.')
parser.add_argument('output', help='Output USD file.')
args_cli = parser.parse_args()
if args_cli.profile == 'proj09' and args_cli.collision_type != 'convex_decomposition':
    parser.error('the proj09 profile requires convex_decomposition')
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import carb
import isaacsim.core.utils.stage as stage_utils
import omni.kit.app
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
from isaaclab.utils.assets import check_file_path
from isaaclab.utils.dict import print_dict


def _resolve_mesh_file_from_urdf(urdf_path: Path, mesh_uri: str) -> Path | None:
    mesh_uri = (mesh_uri or '').strip()
    if not mesh_uri:
        return None
    if mesh_uri.startswith('package://'):
        rel = mesh_uri[len('package://') :]
        parts = rel.split('/', 1)
        if len(parts) != 2:
            return None
        return urdf_path.parent.parent / parts[1]
    if mesh_uri.startswith('file://'):
        return Path(mesh_uri[len('file://') :])
    return (urdf_path.parent / mesh_uri).resolve()


def _prepare_urdf_collision_rewrite(urdf_path: Path, collision_mesh_format: str) -> tuple[Path, int]:
    if collision_mesh_format == 'stl':
        return urdf_path, 0

    tree = ET.parse(urdf_path)
    changed = 0
    for mesh_node in tree.findall('.//collision/geometry/mesh'):
        filename = mesh_node.get('filename') or ''
        src = _resolve_mesh_file_from_urdf(urdf_path, filename)
        if src is None or src.suffix.lower() != '.stl':
            continue
        if collision_mesh_format == 'auto' and src.is_file():
            continue
        if src.with_suffix('.dae').is_file():
            mesh_node.set('filename', filename[:-4] + '.dae')
            changed += 1

    if changed == 0:
        return urdf_path, 0

    with tempfile.NamedTemporaryFile(
        mode='wb', suffix='.urdf', prefix=f'{urdf_path.stem}_daefix_', dir=urdf_path.parent, delete=False,
    ) as temporary:
        tree.write(temporary, encoding='utf-8', xml_declaration=True)
    return Path(temporary.name), changed


def _ensure_main_stage_includes_base_layer(usd_path: Path) -> tuple[bool, Path | None]:
    stage_layer = Sdf.Layer.FindOrOpen(str(usd_path))
    if stage_layer is None:
        return False, None
    base_rel = f'configuration/{usd_path.stem}_base.usd'
    if base_rel in stage_layer.subLayerPaths:
        return False, usd_path
    stage_layer.subLayerPaths.append(base_rel)
    stage_layer.Save()
    return True, usd_path


def _hide_debug_overlay_scopes(usd_path: Path) -> tuple[int, Path | None]:
    base_candidate = usd_path.parent / 'configuration' / f'{usd_path.stem}_base.usd'
    candidates = [base_candidate, usd_path] if base_candidate.is_file() else [usd_path]
    changed = 0
    touched: Path | None = None
    for candidate in candidates:
        stage = Usd.Stage.Open(str(candidate))
        if stage is None:
            continue
        for scope_path in ('/visuals', '/colliders'):
            prim = stage.GetPrimAtPath(scope_path)
            if not prim or not prim.IsValid():
                continue
            vis_attr = prim.GetAttribute('visibility')
            if not vis_attr:
                vis_attr = prim.CreateAttribute('visibility', Sdf.ValueTypeNames.Token)
            if vis_attr.Get() != 'invisible':
                vis_attr.Set('invisible')
                changed += 1
                touched = candidate
        if changed > 0 and touched == candidate:
            stage.Save()
    return changed, touched


def _deinstance_visual_prims(usd_path: Path) -> tuple[int, Path | None]:
    """Disable instanceable on visual prims so material edits are legal."""
    base_candidate = usd_path.parent / 'configuration' / f'{usd_path.stem}_base.usd'
    candidates = [base_candidate, usd_path] if base_candidate.is_file() else [usd_path]
    changed = 0
    touched: Path | None = None
    for candidate in candidates:
        stage = Usd.Stage.Open(str(candidate))
        if stage is None:
            continue
        local_changed = 0
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            if '/visuals/' not in path:
                continue
            if prim.IsInstance():
                prim.SetInstanceable(False)
                local_changed += 1
        if local_changed > 0:
            stage.Save()
            changed += local_changed
            touched = candidate
    return changed, touched


def _deinstance_collision_prims(usd_path: Path) -> tuple[int, Path | None]:
    """Disable instanceable on collision prims so physics APIs can be authored."""
    base_candidate = usd_path.parent / 'configuration' / f'{usd_path.stem}_base.usd'
    candidates = [base_candidate, usd_path] if base_candidate.is_file() else [usd_path]
    changed = 0
    touched: Path | None = None
    for candidate in candidates:
        stage = Usd.Stage.Open(str(candidate))
        if stage is None:
            continue
        local_changed = 0
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            if '/collisions' not in path:
                continue
            if prim.IsInstance():
                prim.SetInstanceable(False)
                local_changed += 1
        if local_changed > 0:
            stage.Save()
            changed += local_changed
            touched = candidate
    return changed, touched


def _ensure_collision_mesh_api_bindings(usd_path: Path) -> tuple[int, Path | None]:
    """Ensure collision meshes are explicitly enabled and use convex decomposition."""
    base_candidate = usd_path.parent / 'configuration' / f'{usd_path.stem}_base.usd'
    candidates = [base_candidate, usd_path] if base_candidate.is_file() else [usd_path]
    changed = 0
    touched: Path | None = None
    for candidate in candidates:
        stage = Usd.Stage.Open(str(candidate))
        if stage is None:
            continue
        local_changed = 0
        for prim in stage.Traverse():
            if prim.GetTypeName() != 'Mesh':
                continue
            path = str(prim.GetPath())
            if '/collisions/' not in path:
                continue
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI.Apply(prim)
                local_changed += 1
            col_api = UsdPhysics.CollisionAPI(prim)
            enabled_attr = col_api.GetCollisionEnabledAttr()
            if not enabled_attr.IsAuthored() or enabled_attr.Get() is not True:
                col_api.CreateCollisionEnabledAttr(True)
                local_changed += 1
            if not prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                UsdPhysics.MeshCollisionAPI.Apply(prim)
                local_changed += 1
            mesh_col_api = UsdPhysics.MeshCollisionAPI(prim)
            approx_attr = mesh_col_api.GetApproximationAttr()
            if not approx_attr.IsAuthored() or approx_attr.Get() != 'convexDecomposition':
                mesh_col_api.CreateApproximationAttr('convexDecomposition')
                local_changed += 1
        if local_changed > 0:
            stage.Save()
            changed += local_changed
            touched = candidate
    return changed, touched


def _apply_link_specific_collision_approximation(usd_path: Path) -> tuple[int, Path | None]:
    """Apply per-link collision approximation policy.

    - left/right finger: convex decomposition
    - left/right case + pad: triangle mesh ("none")
    """
    base_candidate = usd_path.parent / 'configuration' / f'{usd_path.stem}_base.usd'
    candidates = [base_candidate, usd_path] if base_candidate.is_file() else [usd_path]
    changed = 0
    touched: Path | None = None
    tri_mesh_links = {'left_xense_case', 'right_xense_case', 'left_tactile_pad', 'right_tactile_pad'}
    convex_links = {'left_finger', 'right_finger'}
    for candidate in candidates:
        stage = Usd.Stage.Open(str(candidate))
        if stage is None:
            continue
        local_changed = 0
        for prim in stage.Traverse():
            if prim.GetTypeName() != 'Mesh':
                continue
            path = str(prim.GetPath())
            if '/collisions/' not in path:
                continue
            link_name = _extract_link_name_from_mesh_path(path)
            if link_name in tri_mesh_links:
                desired = 'none'
            elif link_name in convex_links:
                desired = 'convexDecomposition'
            else:
                continue
            if not prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                UsdPhysics.MeshCollisionAPI.Apply(prim)
                local_changed += 1
            mesh_col_api = UsdPhysics.MeshCollisionAPI(prim)
            approx_attr = mesh_col_api.GetApproximationAttr()
            if not approx_attr.IsAuthored() or approx_attr.Get() != desired:
                mesh_col_api.CreateApproximationAttr(desired)
                local_changed += 1
        if local_changed > 0:
            stage.Save()
            changed += local_changed
            touched = candidate
    return changed, touched


def _normalize_collision_scale_vs_visual(usd_path: Path) -> tuple[int, Path | None]:
    """Normalize STL collision xform scale to avoid oversized colliders."""
    base_candidate = usd_path.parent / 'configuration' / f'{usd_path.stem}_base.usd'
    candidates = [base_candidate, usd_path] if base_candidate.is_file() else [usd_path]
    changed = 0
    touched: Path | None = None
    for candidate in candidates:
        stage = Usd.Stage.Open(str(candidate))
        if stage is None:
            continue
        local_changed = 0
        for prim in stage.Traverse():
            if prim.GetTypeName() != 'Mesh':
                continue
            path = str(prim.GetPath())
            if '/collisions/' not in path or '/node_STL_BINARY_/mesh' not in path:
                continue
            container = prim.GetParent()
            if not container or not container.IsValid():
                continue
            scale_attr = container.GetAttribute('xformOp:scale')
            if not scale_attr:
                continue
            current_scale = scale_attr.Get()
            if current_scale is None:
                continue
            sx, sy, sz = float(current_scale[0]), float(current_scale[1]), float(current_scale[2])
            if max(abs(sx), abs(sy), abs(sz)) < 100.0:
                continue
            scale_attr.Set((sx / 1000.0, sy / 1000.0, sz / 1000.0))
            local_changed += 1
        if local_changed > 0:
            stage.Save()
            changed += local_changed
            touched = candidate
    return changed, touched


def _first_diffuse_rgb_from_dae(dae_path: Path, *, prefer_non_black: bool = True) -> tuple[float, float, float] | None:
    try:
        root = ET.parse(dae_path).getroot()
    except Exception:
        return None
    first_rgb: tuple[float, float, float] | None = None
    for node in root.iter():
        if node.tag.split('}')[-1] != 'diffuse':
            continue
        for child in node:
            if child.tag.split('}')[-1] == 'color' and child.text:
                vals = child.text.strip().split()
                if len(vals) >= 3:
                    rgb = (float(vals[0]), float(vals[1]), float(vals[2]))
                    if first_rgb is None:
                        first_rgb = rgb
                    if not prefer_non_black or any(c > 1.0e-3 for c in rgb):
                        return rgb
    return first_rgb


def _collect_link_visual_colors(urdf_path: Path) -> dict[str, tuple[float, float, float]]:
    mesh_dir = urdf_path.parent.parent / 'meshes'
    root = ET.parse(urdf_path).getroot()
    out: dict[str, tuple[float, float, float]] = {}
    for link in root.findall('./link'):
        link_name = link.get('name') or ''
        urdf_color = link.find('./visual/material/color')
        if urdf_color is not None:
            rgba = (urdf_color.get('rgba') or '').split()
            if len(rgba) >= 3:
                out[link_name] = (float(rgba[0]), float(rgba[1]), float(rgba[2]))
                continue
        mesh = link.find('./visual/geometry/mesh')
        if mesh is None:
            continue
        filename = mesh.get('filename') or ''
        if not filename.lower().endswith('.dae'):
            continue
        dae_path = mesh_dir / Path(filename).name
        if not dae_path.is_file():
            continue
        rgb = _first_diffuse_rgb_from_dae(dae_path)
        if rgb is not None:
            out[link_name] = rgb
    return out


def _collect_link_visual_colors_dae_first(urdf_path: Path) -> dict[str, tuple[float, float, float]]:
    mesh_dir = urdf_path.parent.parent / 'meshes'
    root = ET.parse(urdf_path).getroot()
    out: dict[str, tuple[float, float, float]] = {}
    for link in root.findall('./link'):
        link_name = link.get('name') or ''
        mesh = link.find('./visual/geometry/mesh')
        if mesh is not None:
            filename = mesh.get('filename') or ''
            if filename.lower().endswith('.dae'):
                dae_path = mesh_dir / Path(filename).name
                if dae_path.is_file():
                    rgb = _first_diffuse_rgb_from_dae(dae_path)
                    if rgb is not None:
                        out[link_name] = rgb
                        continue
        urdf_color = link.find('./visual/material/color')
        if urdf_color is not None:
            rgba = (urdf_color.get('rgba') or '').split()
            if len(rgba) >= 3:
                out[link_name] = (float(rgba[0]), float(rgba[1]), float(rgba[2]))
    return out


def _collect_link_visual_colors_palette(urdf_path: Path) -> dict[str, tuple[float, float, float]]:
    root = ET.parse(urdf_path).getroot()
    links = [link.get('name') or '' for link in root.findall('./link')]
    palette = [
        (0.95, 0.25, 0.25),
        (0.25, 0.85, 0.35),
        (0.20, 0.45, 0.95),
        (0.95, 0.80, 0.25),
        (0.85, 0.35, 0.85),
        (0.20, 0.85, 0.85),
        (0.95, 0.55, 0.20),
        (0.60, 0.60, 0.95),
    ]
    out: dict[str, tuple[float, float, float]] = {}
    for i, name in enumerate(links):
        out[name] = palette[i % len(palette)]
    return out


def _collect_link_colors_by_mode(urdf_path: Path, color_mode: str) -> dict[str, tuple[float, float, float]]:
    if color_mode == 'dae':
        return _collect_link_visual_colors_dae_first(urdf_path)
    if color_mode == 'palette':
        return _collect_link_visual_colors_palette(urdf_path)
    return _collect_link_visual_colors(urdf_path)


def _apply_material_binding_api_and_display_color(
    usd_path: Path, link_colors: dict[str, tuple[float, float, float]]
) -> tuple[int, Path | None]:
    base_candidate = usd_path.parent / 'configuration' / f'{usd_path.stem}_base.usd'
    candidates = [base_candidate, usd_path] if base_candidate.is_file() else [usd_path]
    changed = 0
    touched: Path | None = None
    for candidate in candidates:
        stage = Usd.Stage.Open(str(candidate))
        if stage is None:
            continue
        local_changed = 0
        for prim in stage.Traverse():
            if prim.HasRelationship('material:binding'):
                UsdShade.MaterialBindingAPI.Apply(prim)
                local_changed += 1
        for link, rgb in link_colors.items():
            mesh_prim = stage.GetPrimAtPath(f'/meshes/{link}/mesh')
            if not mesh_prim or not mesh_prim.IsValid() or mesh_prim.GetTypeName() != 'Mesh':
                continue
            mesh_api = UsdGeom.Mesh(mesh_prim)
            pv = mesh_api.GetDisplayColorPrimvar()
            if not pv:
                pv = mesh_api.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant)
            pv.Set([Gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2]))])
            local_changed += 1
        if local_changed > 0:
            stage.Save()
            changed += local_changed
            touched = candidate
    return changed, touched


def _material_diffuse_rgb(
    stage: Usd.Stage, material_path: Sdf.Path,
) -> tuple[float, float, float] | None:
    material = UsdShade.Material.Get(stage, material_path)
    if not material:
        return None
    outputs = [material.GetSurfaceOutput('mdl'), material.GetSurfaceOutput()]
    for output in outputs:
        src = output.GetConnectedSource() if output else None
        if not src:
            continue
        shader = UsdShade.Shader(src[0].GetPrim())
        for name in ('diffuse_color_constant', 'diffuseColor'):
            inp = shader.GetInput(name)
            if inp and inp.Get() is not None:
                val = inp.Get()
                return (float(val[0]), float(val[1]), float(val[2]))
    return None


def _material_pbr_params(stage: Usd.Stage, material_path: Sdf.Path) -> tuple[tuple[float, float, float], float, float]:
    """Approximate PBR params from imported MDL-style material inputs."""
    material = UsdShade.Material.Get(stage, material_path)
    if not material:
        return (0.8, 0.8, 0.8), 0.0, 0.55

    outputs = [material.GetSurfaceOutput('mdl'), material.GetSurfaceOutput()]
    shader = None
    for output in outputs:
        src = output.GetConnectedSource() if output else None
        if src:
            shader = UsdShade.Shader(src[0].GetPrim())
            break
    if shader is None:
        return (0.8, 0.8, 0.8), 0.0, 0.55

    def _vec3_input(names: tuple[str, ...]) -> tuple[float, float, float] | None:
        for name in names:
            inp = shader.GetInput(name)
            if inp and inp.Get() is not None:
                v = inp.Get()
                return float(v[0]), float(v[1]), float(v[2])
        return None

    def _float_input(names: tuple[str, ...]) -> float | None:
        for name in names:
            inp = shader.GetInput(name)
            if inp and inp.Get() is not None:
                try:
                    return float(inp.Get())
                except Exception:
                    continue
        return None

    base = _vec3_input(('diffuse_color_constant', 'diffuseColor', 'base_color')) or (0.8, 0.8, 0.8)
    spec = _vec3_input(('specular_color_constant', 'specularColor', 'specular_color'))
    shin = _float_input(('shininess', 'glossiness', 'reflection_roughness_constant'))

    metallic = 0.0
    roughness = 0.55

    if spec is not None:
        spec_strength = max(0.0, min(1.0, (spec[0] + spec[1] + spec[2]) / 3.0))
        metallic = max(metallic, spec_strength * 0.85)
        roughness = min(roughness, max(0.08, 0.8 - spec_strength * 0.7))

    if shin is not None:
        # Phong shininess to roughness approximation.
        roughness = max(0.05, min(1.0, (2.0 / (shin + 2.0)) ** 0.5))

    # Enhance metallic feeling for near-gray mid/high luminance materials.
    is_gray = abs(base[0] - base[1]) < 0.04 and abs(base[1] - base[2]) < 0.04
    lum = 0.2126 * base[0] + 0.7152 * base[1] + 0.0722 * base[2]
    if is_gray and 0.25 < lum < 0.95:
        # Push neutral gray metal look:
        # 1) reduce tiny channel tint offsets (more "gray"),
        # 2) slightly darken to avoid chalky highlights,
        # 3) increase metal response with finer micro-surface.
        neutral = lum * 0.9
        base = (
            max(0.0, min(1.0, base[0] * 0.3 + neutral * 0.7)),
            max(0.0, min(1.0, base[1] * 0.3 + neutral * 0.7)),
            max(0.0, min(1.0, base[2] * 0.3 + neutral * 0.7)),
        )
        metallic = max(metallic, 0.78)
        roughness = min(roughness, 0.22)

    metallic = max(0.0, min(1.0, metallic))
    roughness = max(0.04, min(1.0, roughness))
    return base, metallic, roughness


def _is_near_black(rgb: tuple[float, float, float]) -> bool:
    # Keep override strict: only near-pure black should be treated as black style.
    return max(rgb) < 0.08


def _is_near_white(rgb: tuple[float, float, float]) -> bool:
    # Keep override strict: bright gray should NOT be forced to printed-white style.
    chroma = max(rgb) - min(rgb)
    return min(rgb) > 0.94 and chroma < 0.05


def _is_tactile_link3_name(name_or_path: str) -> bool:
    s = name_or_path.lower()
    return (
        'left_tactile_link_3' in s
        or 'right_tactile_link_3' in s
        or 'left_tactile_link3' in s
        or 'right_tactile_link3' in s
    )


def _style_profile_for_context(
    rgb: tuple[float, float, float],
    prim_path_or_link: str,
) -> str:
    """Classify style target by color + link context."""
    if _is_near_black(rgb):
        if _is_tactile_link3_name(prim_path_or_link):
            return 'rubber_black'
        return 'matte_metal_black'
    if _is_near_white(rgb):
        return 'printed_white'
    return 'default'


def _apply_profile_overrides(
    profile: str,
    rgb: tuple[float, float, float],
    metallic: float,
    roughness: float,
) -> tuple[tuple[float, float, float], float, float]:
    """Override PBR values to target requested surface feel."""
    if profile == 'rubber_black':
        return rgb, 0.0, 0.93
    if profile == 'matte_metal_black':
        # Fine sandblasted black metal: keep metal response, add moderate reflection.
        return rgb, 0.78, 0.42
    if profile == 'printed_white':
        softened = (min(0.94, rgb[0]), min(0.94, rgb[1]), min(0.94, rgb[2]))
        return softened, 0.0, 0.88
    return rgb, metallic, roughness


def _apply_preview_surface_materials(
    usd_path: Path, link_colors: dict[str, tuple[float, float, float]]
) -> tuple[int, Path | None]:
    """Author UsdPreviewSurface materials for usdview-style viewers.

    Keep existing MDL/full bindings untouched and add preview-purpose bindings.
    """
    base_candidate = usd_path.parent / 'configuration' / f'{usd_path.stem}_base.usd'
    candidates = [base_candidate, usd_path] if base_candidate.is_file() else [usd_path]
    changed = 0
    touched: Path | None = None

    def _binding_strength_for_prim(prim: Usd.Prim):
        # Parent Xform/Mesh should not override per-face or per-subset bindings.
        # GeomSubset keeps strong binding to preserve multi-material links.
        return (
            UsdShade.Tokens.strongerThanDescendants
            if prim.GetTypeName() == 'GeomSubset'
            else UsdShade.Tokens.weakerThanDescendants
        )

    for candidate in candidates:
        stage = Usd.Stage.Open(str(candidate))
        if stage is None:
            continue
        default_prim = stage.GetDefaultPrim()
        if not default_prim or not default_prim.IsValid():
            continue
        default_prim_path = str(default_prim.GetPath())
        looks_path = default_prim.GetPath().AppendChild('PreviewLooks')
        UsdGeom.Scope.Define(stage, looks_path)

        # 1) Build preview materials from existing full materials (best for multi-color links).
        full_to_preview: dict[Sdf.Path, UsdShade.Material] = {}
        full_to_base_pbr: dict[Sdf.Path, tuple[tuple[float, float, float], float, float]] = {}
        full_profile_to_preview: dict[tuple[Sdf.Path, str], UsdShade.Material] = {}
        existing_material_paths: list[Sdf.Path] = []
        looks_prefix = str(looks_path) + '/'
        for prim in stage.Traverse():
            if prim.GetTypeName() != 'Material':
                continue
            mpath = prim.GetPath()
            # Important: do not include materials under PreviewLooks itself,
            # otherwise re-running conversion can self-reference recursively.
            if str(mpath).startswith(looks_prefix):
                continue
            existing_material_paths.append(mpath)

        for mpath in existing_material_paths:
            rgb, metallic, roughness = _material_pbr_params(stage, mpath)
            full_to_base_pbr[mpath] = (rgb, metallic, roughness)
            preview_path = looks_path.AppendChild(f'preview_from_{mpath.name}')
            material = UsdShade.Material.Define(stage, preview_path)
            shader = UsdShade.Shader.Define(stage, preview_path.AppendChild('PreviewSurface'))
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(float(rgb[0]), float(rgb[1]), float(rgb[2]))
            )
            shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(roughness))
            shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(float(metallic))
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
            full_to_preview[mpath] = material

        local_changed = 0
        # 2) Rebind by existing material relationships (preserve geom-subset colors).
        for prim in stage.Traverse():
            full_rel = prim.GetRelationship('material:binding')
            if not full_rel:
                continue
            targets = full_rel.GetTargets()
            if not targets:
                continue
            target = targets[0]
            preview_mat = full_to_preview.get(target)
            if preview_mat is None:
                continue
            rgb, metallic, roughness = full_to_base_pbr.get(target, ((0.8, 0.8, 0.8), 0.0, 0.55))
            profile = _style_profile_for_context(rgb, str(prim.GetPath()))
            if profile != 'default':
                cache_key = (target, profile)
                preview_mat = full_profile_to_preview.get(cache_key)
                if preview_mat is None:
                    out_rgb, out_metallic, out_roughness = _apply_profile_overrides(
                        profile, rgb, metallic, roughness
                    )
                    profile_path = looks_path.AppendChild(f'preview_from_{target.name}_{profile}')
                    preview_mat = UsdShade.Material.Define(stage, profile_path)
                    shader = UsdShade.Shader.Define(stage, profile_path.AppendChild('PreviewSurface'))
                    shader.CreateIdAttr('UsdPreviewSurface')
                    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(
                        Gf.Vec3f(float(out_rgb[0]), float(out_rgb[1]), float(out_rgb[2]))
                    )
                    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(out_roughness))
                    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(float(out_metallic))
                    preview_mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
                    full_profile_to_preview[cache_key] = preview_mat
            if prim.IsInstanceProxy():
                continue
            try:
                UsdShade.MaterialBindingAPI.Apply(prim)
                mba = UsdShade.MaterialBindingAPI(prim)
            except Exception:
                continue
            bind_strength = _binding_strength_for_prim(prim)
            # preview purpose for usdview
            mba.Bind(
                preview_mat,
                bindingStrength=bind_strength,
                materialPurpose=UsdShade.Tokens.preview,
            )
            # full purpose fallback for isaacsim when mdl isn't resolved
            mba.Bind(
                preview_mat,
                bindingStrength=bind_strength,
            )
            local_changed += 1

        # 3) Fallback: links without material binding still get per-link color.
        for link, rgb in link_colors.items():
            mesh_prim_for_link = stage.GetPrimAtPath(f'/meshes/{link}/mesh')
            # If mesh already contains per-subset material assignments,
            # keep that multi-material structure and skip per-link override.
            has_subset_bindings = False
            if mesh_prim_for_link and mesh_prim_for_link.IsValid():
                for child in mesh_prim_for_link.GetChildren():
                    if child.GetTypeName() != 'GeomSubset':
                        continue
                    if child.GetRelationship('material:binding') and child.GetRelationship('material:binding').GetTargets():
                        has_subset_bindings = True
                        break
            if has_subset_bindings:
                continue

            material_path = looks_path.AppendChild(f'preview_{link}')
            shader_path = material_path.AppendChild('PreviewSurface')

            material = UsdShade.Material.Define(stage, material_path)
            shader = UsdShade.Shader.Define(stage, shader_path)
            shader.CreateIdAttr('UsdPreviewSurface')
            profile = _style_profile_for_context(rgb, link)
            out_rgb, out_metallic, out_roughness = _apply_profile_overrides(profile, rgb, 0.5, 0.3)
            shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(float(out_rgb[0]), float(out_rgb[1]), float(out_rgb[2]))
            )
            shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(out_roughness))
            shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(float(out_metallic))
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')

            bind_targets = [
                stage.GetPrimAtPath(f'/meshes/{link}'),
                stage.GetPrimAtPath(f'/meshes/{link}/mesh'),
                stage.GetPrimAtPath(f'{default_prim_path}/{link}/visuals/{link}'),
                stage.GetPrimAtPath(f'/visuals/{link}/{link}'),
            ]
            for prim in bind_targets:
                if not prim or not prim.IsValid():
                    continue
                if prim.IsInstanceProxy():
                    continue
                try:
                    UsdShade.MaterialBindingAPI.Apply(prim)
                    mba = UsdShade.MaterialBindingAPI(prim)
                except Exception:
                    continue
                bind_strength = _binding_strength_for_prim(prim)
                # Bind preview-purpose for usdview/Storm.
                mba.Bind(
                    material,
                    bindingStrength=bind_strength,
                    materialPurpose=UsdShade.Tokens.preview,
                )
                # Also bind as full-purpose so Isaac Sim can show non-white
                # when MDL materials are unavailable or unresolved.
                mba.Bind(
                    material,
                    bindingStrength=bind_strength,
                )
                local_changed += 1

        if local_changed > 0:
            stage.Save()
            changed += local_changed
            touched = candidate

    return changed, touched


def _extract_link_name_from_mesh_path(path: str) -> str | None:
    """Try to infer link name from common visual/collision mesh paths."""
    parts = [p for p in path.split('/') if p]
    if not parts:
        return None
    for marker in ('visuals', 'collisions', 'colliders'):
        if marker not in parts:
            continue
        idx = parts.index(marker)
        # /<root>/<link>/visuals/<mesh_root>/... or /visuals/<link>/...
        if idx > 0 and parts[idx - 1] not in ('visuals', 'collisions', 'colliders'):
            return parts[idx - 1]
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return None


def _upscale_tiny_visual_meshes(
    usd_path: Path,
    tiny_threshold: float = 0.005,
    collider_reference_min: float = 0.02,
) -> tuple[int, Path | None, float]:
    candidates: list[Path] = []
    base_candidate = usd_path.parent / 'configuration' / f'{usd_path.stem}_base.usd'
    if base_candidate.is_file():
        candidates.append(base_candidate)
    candidates.append(usd_path)

    target_stage_path: Path | None = None
    for candidate in candidates:
        stage = Usd.Stage.Open(str(candidate))
        if stage is None:
            continue
        has_visual_mesh = any(
            prim.GetTypeName() == 'Mesh' and '/visuals/' in str(prim.GetPath())
            for prim in stage.Traverse()
        )
        if has_visual_mesh:
            target_stage_path = candidate
            break
    if target_stage_path is None:
        return 0, None, 1.0

    stage = Usd.Stage.Open(str(target_stage_path))
    if stage is None:
        return 0, None, 1.0

    visual_dims_by_link: dict[str, float] = {}
    collider_dims_by_link: dict[str, float] = {}
    for prim in stage.Traverse():
        if prim.GetTypeName() != 'Mesh':
            continue
        prim_path = str(prim.GetPath())
        if not (
            '/visuals/' in prim_path
            or '/collisions/' in prim_path
            or '/colliders/' in prim_path
        ):
            continue
        extent_attr = prim.GetAttribute('extent')
        extent = extent_attr.Get() if extent_attr else None
        if not extent or len(extent) != 2:
            continue
        dim_x = float(extent[1][0] - extent[0][0])
        dim_y = float(extent[1][1] - extent[0][1])
        dim_z = float(extent[1][2] - extent[0][2])
        dim = max(dim_x, dim_y, dim_z)
        link_name = _extract_link_name_from_mesh_path(prim_path)
        if not link_name or link_name == 'base_link':
            continue
        if '/visuals/' in prim_path:
            visual_dims_by_link[link_name] = max(visual_dims_by_link.get(link_name, 0.0), dim)
        else:
            collider_dims_by_link[link_name] = max(collider_dims_by_link.get(link_name, 0.0), dim)

    tiny_links = [
        link for link, visual_dim in visual_dims_by_link.items() if 0.0 < visual_dim < tiny_threshold
    ]
    if not tiny_links:
        return 0, target_stage_path, 1.0

    scale_by_link: dict[str, float] = {}
    for link in tiny_links:
        visual_dim = visual_dims_by_link.get(link, 0.0)
        collider_dim = collider_dims_by_link.get(link, 0.0)
        if visual_dim <= 0.0:
            continue
        if collider_dim < collider_reference_min:
            scale_by_link[link] = 1000.0
        else:
            scale_by_link[link] = max(10.0, min(5000.0, collider_dim / visual_dim))

    if not scale_by_link:
        return 0, target_stage_path, 1.0

    scaled_targets: set[str] = set()
    changed = 0
    for prim in stage.Traverse():
        if prim.GetTypeName() != 'Mesh':
            continue
        prim_path = str(prim.GetPath())
        if not ('/visuals/' in prim_path or '/colliders/' in prim_path):
            continue
        link_name = _extract_link_name_from_mesh_path(prim_path)
        if link_name not in scale_by_link:
            continue
        target_prim = prim
        scale_attr = target_prim.GetAttribute('xformOp:scale')
        if not scale_attr:
            parent = prim.GetParent()
            if parent and parent.IsValid():
                target_prim = parent
                scale_attr = target_prim.GetAttribute('xformOp:scale')
        if not scale_attr:
            continue
        target_key = str(target_prim.GetPath())
        if target_key in scaled_targets:
            continue
        current_scale = scale_attr.Get()
        if current_scale is None:
            continue
        factor = scale_by_link[link_name]
        scale_attr.Set(
            (
                float(current_scale[0]) * factor,
                float(current_scale[1]) * factor,
                float(current_scale[2]) * factor,
            )
        )
        scaled_targets.add(target_key)
        changed += 1

    if changed > 0:
        stage.Save()
    # Report dominant factor for logging compatibility.
    report_factor = max(scale_by_link.values()) if scale_by_link else 1.0
    return changed, target_stage_path, report_factor


def _upscale_generic_visual_meshes(
    usd_path: Path,
    tiny_threshold: float = 0.005,
    collider_reference_min: float = 0.02,
) -> tuple[int, Path | None, float]:
    """Upscale tiny visual meshes by matching collider mesh scale."""
    candidates: list[Path] = []
    base_candidate = usd_path.parent / "configuration" / f"{usd_path.stem}_base.usd"
    if base_candidate.is_file():
        candidates.append(base_candidate)
    candidates.append(usd_path)

    target_stage_path: Path | None = None
    for candidate in candidates:
        stage = Usd.Stage.Open(str(candidate))
        if stage is None:
            continue
        has_visual_mesh = any(
            prim.GetTypeName() == "Mesh" and str(prim.GetPath()).startswith("/visuals/")
            for prim in stage.Traverse()
        )
        if has_visual_mesh:
            target_stage_path = candidate
            break

    if target_stage_path is None:
        return 0, None, 1.0

    stage = Usd.Stage.Open(str(target_stage_path))
    if stage is None:
        return 0, None, 1.0

    max_visual_dim = 0.0
    max_collider_dim = 0.0
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh":
            continue
        prim_path = str(prim.GetPath())
        if not (prim_path.startswith("/visuals/") or prim_path.startswith("/colliders/")):
            continue
        extent_attr = prim.GetAttribute("extent")
        extent = extent_attr.Get() if extent_attr else None
        if not extent or len(extent) != 2:
            continue
        dim_x = float(extent[1][0] - extent[0][0])
        dim_y = float(extent[1][1] - extent[0][1])
        dim_z = float(extent[1][2] - extent[0][2])
        if prim_path.startswith("/visuals/"):
            max_visual_dim = max(max_visual_dim, dim_x, dim_y, dim_z)
        else:
            max_collider_dim = max(max_collider_dim, dim_x, dim_y, dim_z)

    if max_visual_dim >= tiny_threshold:
        return 0, target_stage_path, 1.0
    if max_visual_dim <= 0.0:
        return 0, target_stage_path, 1.0

    # If both visual and collider are tiny (e.g., both switched to .dae),
    # the ratio-based method cannot infer the intended metric scale. Use 1000x fallback.
    if max_collider_dim < collider_reference_min:
        scale_factor = 1000.0
    else:
        scale_factor = max(10.0, min(5000.0, max_collider_dim / max_visual_dim))
    changed = 0
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh":
            continue
        prim_path = str(prim.GetPath())
        if not prim_path.startswith("/visuals/"):
            continue
        scale_attr = prim.GetAttribute("xformOp:scale")
        if not scale_attr:
            continue
        current_scale = scale_attr.Get()
        if current_scale is None:
            continue
        scale_attr.Set(
            (
                float(current_scale[0]) * scale_factor,
                float(current_scale[1]) * scale_factor,
                float(current_scale[2]) * scale_factor,
            )
        )
        changed += 1

    if changed > 0:
        stage.Save()
    return changed, target_stage_path, scale_factor



def _align_visual_parent_material_bindings(usd_path: Path) -> tuple[int, Path | None]:
    """Align /visuals parent Xform binding to match child mesh binding."""
    base_candidate = usd_path.parent / "configuration" / f"{usd_path.stem}_base.usd"
    target = base_candidate if base_candidate.is_file() else usd_path

    stage = Usd.Stage.Open(str(target))
    if stage is None:
        return 0, None

    changed = 0
    for prim in stage.Traverse():
        prim_path = str(prim.GetPath())
        if prim.GetTypeName() != "Xform":
            continue
        if not prim_path.startswith("/visuals/"):
            continue

        children = prim.GetChildren()
        if len(children) != 1 or children[0].GetTypeName() != "Mesh":
            continue

        parent_rel = prim.GetRelationship("material:binding")
        mesh_rel = children[0].GetRelationship("material:binding")
        if mesh_rel is None:
            continue
        mesh_targets = mesh_rel.GetTargets()
        if not mesh_targets:
            continue

        parent_targets = parent_rel.GetTargets() if parent_rel else []
        if parent_targets == mesh_targets:
            continue

        if parent_rel is None:
            parent_rel = prim.CreateRelationship("material:binding", custom=False)
        parent_rel.SetTargets([Sdf.Path(str(mesh_targets[0]))])
        changed += 1

    if changed > 0:
        stage.Save()
    return changed, target



def _collect_link_dae_colors(urdf_path: Path) -> dict[str, tuple[float, float, float]]:
    mesh_dir = urdf_path.parent.parent / "meshes"
    root = ET.parse(urdf_path).getroot()
    out: dict[str, tuple[float, float, float]] = {}
    for link in root.findall("./link"):
        link_name = link.get("name") or ""
        mesh = link.find("./visual/geometry/mesh")
        if mesh is None:
            continue
        filename = mesh.get("filename") or ""
        if not filename.lower().endswith(".dae"):
            continue
        dae_path = mesh_dir / Path(filename).name
        if not dae_path.is_file():
            continue
        rgb = _first_diffuse_rgb_from_dae(dae_path, prefer_non_black=False)
        if rgb is not None:
            out[link_name] = rgb
    return out



def _force_dae_material_binding(usd_path: Path, urdf_path: Path) -> tuple[int, Path | None]:
    """Force full rebind of visual materials according to DAE diffuse colors."""
    base_candidate = usd_path.parent / "configuration" / f"{usd_path.stem}_base.usd"
    target = base_candidate if base_candidate.is_file() else usd_path

    stage = Usd.Stage.Open(str(target))
    if stage is None:
        return 0, None

    default_prim = stage.GetDefaultPrim()
    root_path = default_prim.GetPath() if default_prim and default_prim.IsValid() else Sdf.Path("/proj01")
    looks_prefix = root_path.AppendChild("Looks").pathString + "/"

    material_candidates: dict[Sdf.Path, tuple[float, float, float]] = {}
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Material":
            continue
        mpath = prim.GetPath()
        if not mpath.pathString.startswith(looks_prefix):
            continue
        rgb = _material_diffuse_rgb(stage, mpath)
        if rgb is not None:
            material_candidates[mpath] = rgb
    if not material_candidates:
        return 0, target

    link_colors = _collect_link_dae_colors(urdf_path)
    if not link_colors:
        return 0, target

    def _pick_material(rgb: tuple[float, float, float]) -> Sdf.Path:
        def dist2(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
            return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2

        return min(material_candidates.items(), key=lambda kv: dist2(rgb, kv[1]))[0]

    changed = 0
    for link, rgb in link_colors.items():
        mat_path = _pick_material(rgb)
        material = UsdShade.Material.Get(stage, mat_path)
        for path in (
            f"/visuals/{link}/{link}",
            f"/visuals/{link}/{link}/mesh",
            f"/meshes/{link}/mesh",
        ):
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                continue
            UsdShade.MaterialBindingAPI(prim).Bind(material)
            changed += 1

    if changed > 0:
        stage.Save()
    return changed, target



def _finish_proj09(usd_out: Path, urdf_path: Path, args: argparse.Namespace) -> None:
    if not args.no_tiny_visual_fix:
        scaled_meshes, scaled_layer, factor = _upscale_tiny_visual_meshes(usd_out)
        if scaled_meshes > 0:
            print(
                f'[fix] tiny visual scale: changed={scaled_meshes}, '
                f'factor={factor:.3f}, layer={scaled_layer}'
            )

    changed, layer = _deinstance_collision_prims(usd_out)
    if changed > 0:
        print(f'[fix] de-instance collision prims: changed={changed}, layer={layer}')

    changed, layer = _normalize_collision_scale_vs_visual(usd_out)
    if changed > 0:
        print(f'[fix] normalize collision-vs-visual scale: changed={changed}, layer={layer}')

    changed, layer = _ensure_collision_mesh_api_bindings(usd_out)
    if changed > 0:
        print(f'[fix] collision mesh api bindings: changed={changed}, layer={layer}')

    changed, layer = _apply_link_specific_collision_approximation(usd_out)
    if changed > 0:
        print(f'[fix] link-specific collision approximation: changed={changed}, layer={layer}')

    if not args.no_main_base_sublayer:
        changed, layer = _ensure_main_stage_includes_base_layer(usd_out)
        if changed:
            print(f'[fix] injected base sublayer into main usd: {layer}')

    if not args.keep_debug_overlays:
        changed, layer = _hide_debug_overlay_scopes(usd_out)
        if changed > 0:
            print(f'[fix] hide debug overlays: changed={changed}, layer={layer}')

    link_colors = _collect_link_colors_by_mode(urdf_path, args.color_mode)
    print(f'[fix] color mode: {args.color_mode}, colored_links={len(link_colors)}')

    changed, layer = _deinstance_visual_prims(usd_out)
    if changed > 0:
        print(f'[fix] de-instance visual prims: changed={changed}, layer={layer}')

    changed, layer = _apply_material_binding_api_and_display_color(usd_out, link_colors)
    if changed > 0:
        print(f'[fix] material binding api + displayColor applied: changed={changed}, layer={layer}')

    changed, layer = _apply_preview_surface_materials(usd_out, link_colors)
    if changed > 0:
        print(f'[fix] preview surface materials applied: changed={changed}, layer={layer}')


def _finish_generic(usd_out: Path, urdf_path: Path, args: argparse.Namespace) -> None:
    changed, layer, factor = _upscale_generic_visual_meshes(usd_out)
    if changed:
        print(f'[fix] tiny visual scale: changed={changed}, factor={factor:.3f}, layer={layer}')

    changed, layer = _align_visual_parent_material_bindings(usd_out)
    if changed:
        print(f'[fix] visual parent material binding: changed={changed}, layer={layer}')

    if args.force_dae_material_binding:
        changed, layer = _force_dae_material_binding(usd_out, urdf_path)
        if changed:
            print(f'[fix] DAE material binding: changed={changed}, layer={layer}')


def main(args: argparse.Namespace) -> None:
    urdf_path = Path(args.input).expanduser().resolve()
    if not check_file_path(str(urdf_path)):
        raise ValueError(f'Invalid file path: {urdf_path}')
    dest_path = Path(args.output).expanduser().resolve()
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    proj09 = args.profile == 'proj09'
    mesh_format = args.collision_mesh_format or ('stl' if proj09 else 'auto')
    import_path, rewrite_count = _prepare_urdf_collision_rewrite(urdf_path, mesh_format)
    try:
        if rewrite_count:
            print(f'[pre] rewrote {rewrite_count} collision mesh references to DAE')

        options = {'make_instanceable': False} if proj09 else {}
        cfg = UrdfConverterCfg(
            asset_path=str(import_path),
            usd_dir=str(dest_path.parent),
            usd_file_name=dest_path.name,
            fix_base=args.fix_base,
            merge_fixed_joints=args.merge_joints,
            force_usd_conversion=True,
            collider_type=args.collision_type,
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=args.joint_stiffness,
                    damping=args.joint_damping,
                ),
                target_type=args.joint_target_type,
            ),
            **options,
        )
        print(f'Input URDF: {urdf_path}')
        print(f'Output USD: {dest_path}')
        print(f'Profile: {args.profile}')
        print_dict(cfg.to_dict(), nesting=0)

        usd_out = Path(UrdfConverter(cfg).usd_path)
        print(f'[out] generated USD: {usd_out}')
        finish = _finish_proj09 if proj09 else _finish_generic
        finish(usd_out, urdf_path, args)
    finally:
        if import_path != urdf_path:
            import_path.unlink(missing_ok=True)

    settings = carb.settings.get_settings()
    if settings.get('/app/window/enabled') or settings.get('/app/livestream/enabled'):
        stage_utils.open_stage(str(usd_out))
        app = omni.kit.app.get_app_interface()
        with contextlib.suppress(KeyboardInterrupt):
            while app.is_running():
                app.update()


if __name__ == '__main__':
    try:
        main(args_cli)
    finally:
        simulation_app.close()
