"""Create relocatable named USD assets; retain upstream raw files separately."""

from pathlib import Path
import os
import shutil
from .io import asset_file, read_json, write_json, sha256, output_path, new_directory

MATERIAL_PROFILE = dict(opacity_floor=0.65, ior=1.47, roughness_floor=0.22,
                        specular_color=[0.04, 0.04, 0.04], clearcoat=0.15)


def fingerprint(stage):
    """All composed non-material properties, including joints, mass and collision."""
    from pxr import UsdShade

    values = []
    for prim in stage.Traverse():
        if prim.IsA(UsdShade.Material) or prim.IsA(UsdShade.Shader) or "/materials/" in str(prim.GetPath()):
            continue
        values.append(
            (
                str(prim.GetPath()),
                prim.GetTypeName(),
                sorted(prim.GetAppliedSchemas()),
                [
                    (a.GetName(), str(a.Get()), str(a.GetConnections()))
                    for a in prim.GetAttributes()
                    if not a.GetName().startswith("material:")
                ],
                [
                    (r.GetName(), str(r.GetTargets()))
                    for r in prim.GetRelationships()
                    if not r.GetName().startswith("material:")
                ],
            )
        )
    return values


def pack(assets_root, index, material_manifest, output):
    """Flatten the deployed wrappers, copy resolved resources, and prove invariants.

    ``index`` is the original Synthesis ID/name index, not a directory enumeration.
    The 28 material overrides and three compatibility exceptions are recorded per asset.
    No scene scale or pose is baked into these native wrappers.
    """
    from pxr import Usd, Sdf, UsdUtils

    output = output_path(output)
    assets_root = Path(assets_root).resolve()
    if assets_root == output or assets_root in output.parents or output in assets_root.parents:
        raise ValueError("Asset pack output must be separate from its input asset tree")
    output = new_directory(output)
    changes = {r["asset"]: r for r in read_json(material_manifest)["materials"]}
    rows = []
    for entry in read_json(index)["assets"]:
        name = entry["name"].replace(" ", "")
        source = asset_file(assets_root, name)
        original = Usd.Stage.Open(str(source))
        assert original and original.GetDefaultPrim(), source
        dest = output / "assets" / name / f"{name}.usda"
        dest.parent.mkdir(parents=True)
        layer = original.Flatten()
        layer.Export(str(dest))
        stage = Usd.Stage.Open(str(dest))
        copied = []

        def resource(value):
            if not value.path:
                return value
            resolved = Path(value.resolvedPath or value.path)
            if not resolved.is_file():
                # Built-in renderer MDL module resolved by Isaac, not a local texture.
                if value.path in ("OmniPBR.mdl", "OmniGlass.mdl", "OmniSurface.mdl"):
                    return Sdf.AssetPath(value.path)
                raise FileNotFoundError(f"{name}: unresolved resource {value.path}")
            digest = sha256(resolved)
            target = output / "resources" / (digest + resolved.suffix.lower())
            target.parent.mkdir(exist_ok=True)
            if not target.exists():
                shutil.copy2(resolved, target)
            copied.append(dict(file=str(target.relative_to(output)), sha256=digest))
            return Sdf.AssetPath(os.path.relpath(target, dest.parent))

        for prim in stage.TraverseAll():
            for attr in prim.GetAttributes():
                value = attr.Get()
                if isinstance(value, Sdf.AssetPath):
                    attr.Set(resource(value))
                elif attr.GetTypeName() == Sdf.ValueTypeNames.AssetArray and value is not None:
                    attr.Set([resource(v) for v in value])
        stage.GetRootLayer().Save()
        reloaded = Usd.Stage.Open(str(dest))
        if fingerprint(original) != fingerprint(reloaded):
            raise ValueError(f"{name}: flatten changed geometry/physics")
        if any(p.GetPrimIndex().localErrors for p in reloaded.TraverseAll()):
            raise ValueError(f"{name}: asset composition has unresolved references")
        _, _, unresolved = UsdUtils.ComputeAllDependencies(str(dest))
        if any(str(p) not in ("OmniPBR.mdl", "OmniGlass.mdl", "OmniSurface.mdl") for p in unresolved):
            raise ValueError(f"{name}: unresolved resources: {unresolved}")
        detail = changes.get(name, {})
        rows.append(
            dict(
                asset=name,
                source_id=entry["id"],
                source_usd_entry=entry["usd_entry"],
                source_wrapper_sha256=sha256(source),
                usd=str(dest.relative_to(output)),
                sha256=sha256(dest),
                resources=list({r["file"]: r for r in copied}.values()),
                material_changes=detail.get("material_changes", []),
                joint_compatibility_changes=detail.get("joint_compatibility_changes", []),
                removed_stale_articulation_roots=detail.get("stale_articulation_root_api_removed", []),
                source_physics_unchanged=detail.get("source_physics_unchanged", True),
                native_scale=1.0,
                scene_scale_baked=False,
                geometry_physics_equal_deployed_variant=True,
            )
        )
        print("PACKED", name, flush=True)
    report = dict(
        schema_version=1,
        profile="material-safe-v6",
        assets=rows,
        asset_count=len(rows),
        material_variant_count=len(changes),
        all_geometry_physics_invariants_passed=True,
        raw_upstream_files_overwritten=False,
        license="CC-BY-NC-4.0",
        creator="Extwin / Extwin Synthesis",
        changes="Tabero root-rigid-body wrappers, flattened relative resources, 28 material revisions, three explicitly listed physics compatibility repairs; no scene scaling.",
    )
    write_json(output / "ASSET_MANIFEST.json", report)
    return report


def build_material_variant(assets_root, asset, output, replace_clear_glass=False):
    from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf

    source = asset_file(assets_root, asset)
    output = output_path(output)
    assets_root = Path(assets_root).resolve()
    if assets_root in output.parents:
        raise ValueError("Material output must be separate from its input asset tree")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    original = Usd.Stage.Open(str(source))
    stage = Usd.Stage.CreateNew(str(output))
    root = stage.OverridePrim(original.GetDefaultPrim().GetPath())
    root.GetReferences().AddReference(os.path.relpath(source.resolve(), output.parent.resolve()), str(root.GetPath()))
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(original))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(original))
    changes = []

    def inputs(shader, opacity, roughness):
        values = [
            ("opacity", Sdf.ValueTypeNames.Float, opacity),
            ("ior", Sdf.ValueTypeNames.Float, 1.47),
            ("roughness", Sdf.ValueTypeNames.Float, max(roughness, 0.22)),
            ("useSpecularWorkflow", Sdf.ValueTypeNames.Int, 1),
            ("specularColor", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0.04)),
            ("clearcoat", Sdf.ValueTypeNames.Float, 0.15),
        ]
        for name, kind, value in values:
            inp = shader.CreateInput(name, kind)
            inp.DisconnectSource()
            inp.Set(value)

    for prim in original.Traverse():
        if not prim.IsA(UsdShade.Shader):
            continue
        shader = UsdShade.Shader(prim)
        opacity = shader.GetInput("opacity").Get() if shader.GetInput("opacity") else None
        if shader.GetIdAttr().Get() == "UsdPreviewSurface" and opacity is not None and float(opacity) < 0.65:
            rough = shader.GetInput("roughness").Get() if shader.GetInput("roughness") else 0.0
            target = UsdShade.Shader(stage.OverridePrim(prim.GetPath()))
            inputs(target, 0.65, float(rough or 0.0))
            changes.append(dict(shader=str(prim.GetPath()), opacity_before=float(opacity), opacity_after=0.65))
    if replace_clear_glass:
        material = UsdShade.Material.Define(stage, root.GetPath().AppendPath("materials/VisibilityPlasticV6"))
        shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("PBRShader"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.82, 0.87, 0.9))
        inputs(shader, 0.65, 0.22)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        for prim in original.Traverse():
            if prim.IsA(UsdGeom.Mesh):
                bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                if bound and str(bound.GetPath()).endswith("/Clear_Glass"):
                    UsdShade.MaterialBindingAPI.Apply(stage.OverridePrim(prim.GetPath())).Bind(material)
                    changes.append(
                        dict(
                            mesh=str(prim.GetPath()),
                            old_material=str(bound.GetPath()),
                            new_material=str(material.GetPath()),
                        )
                    )
    stage.GetRootLayer().Save()
    if fingerprint(original) != fingerprint(Usd.Stage.Open(str(output))):
        raise ValueError("Material variant changed non-material geometry or physics")
    return dict(
        asset=asset,
        source_sha256=sha256(source),
        output=str(output),
        material_changes=changes,
        profile=MATERIAL_PROFILE,
        source_geometry_and_physics_edited=False,
    )


def verify_pack(pack_root, lock):
    """Read-only verification of the fixed augmentation pack and its resources."""
    root = Path(pack_root).resolve()
    spec = read_json(lock)
    manifest_file = root / "ASSET_MANIFEST.json"
    if sha256(manifest_file) != spec["manifest_sha256"]:
        raise ValueError("Augmentation manifest SHA-256 differs from the lock")
    manifest = read_json(manifest_file)
    if len(manifest["assets"]) != spec["asset_count"]:
        raise ValueError("Augmentation asset count differs from the lock")
    checked = {}
    for asset in manifest["assets"]:
        records = [dict(file=asset["usd"], sha256=asset["sha256"]), *asset["resources"]]
        for record in records:
            relative = record["file"]
            path = (root / relative).resolve()
            if root not in path.parents or not path.is_file():
                raise ValueError(f"Missing or unsafe augmentation resource: {relative}")
            expected = record["sha256"]
            if relative in checked and checked[relative] != expected:
                raise ValueError(f"Conflicting resource hash: {relative}")
            if relative not in checked and sha256(path) != expected:
                raise ValueError(f"Augmentation resource hash mismatch: {relative}")
            checked[relative] = expected
    return dict(assets=len(manifest["assets"]), files=len(checked), revision=spec["revision"], passed=True)


def fetch_pack(output, lock):
    """Download only the locked augmentation pack into this checkout."""
    from huggingface_hub import snapshot_download

    output = output_path(output)
    spec = read_json(lock)
    if output.exists():
        if read_json(output / "DOWNLOAD_IDENTITY.json") != spec:
            raise ValueError("Existing download belongs to another asset revision")
    else:
        output.mkdir(parents=True)
        write_json(output / "DOWNLOAD_IDENTITY.json", spec)
    snapshot_download(
        repo_id=spec["repo_id"], repo_type=spec["repo_type"], revision=spec["revision"],
        local_dir=output / "snapshot", allow_patterns=[spec["subdirectory"] + "/**"],
        cache_dir=output / "cache",
    )
    root = output / "snapshot" / spec["subdirectory"]
    result = verify_pack(root, lock)
    write_json(output / "ASSET_CHECK.json", result)
    return dict(pack_root=str(root), **result)


def stage_assets(pack_root, scene_assets, output):
    """Merge portable retail wrappers with the repository's original scene assets."""
    output = new_directory(output)
    sources = {p.name: p for p in Path(scene_assets).iterdir() if p.is_dir()}
    sources.update({p.name: p for p in (Path(pack_root) / "assets").iterdir() if p.is_dir()})
    for name, path in sources.items():
        reference_wrapper(asset_file(path.parent, name), output / name / f"{name}.usda")
    return dict(output=str(output), asset_count=len(sources))


def reference_wrapper(source, output, allow_existing=False):
    """Anchor a composed file at its real path, rather than symlinking its layer.

    USD anchors relative resources at the *opened* layer filename. A layer symlink
    in a trial directory would silently redirect texture/reference resolution.
    """
    source = Path(source).resolve()
    output = output_path(output)
    if any(c in str(source) for c in "@\n\r"):
        raise ValueError("Unsupported USD path delimiter")
    if not source.is_file():
        raise FileNotFoundError(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    text = (
        '#usda 1.0\n(\n defaultPrim = "Object"\n metersPerUnit = 1\n upAxis = "Z"\n)\n'
        'def Xform "Object" (\n prepend references = @' + str(source) + "@\n)\n{\n}\n"
    )
    if output.exists():
        if not allow_existing or output.read_text() != text:
            raise FileExistsError(output)
    else:
        output.write_text(text)


def _fit_collision_meshes(path, precise_target=False):
    """Fit convex decomposition to graphics surfaces in a fresh trial wrapper.

    Coarse hulls can stop a grasp while the surface stays outside XENSE's 2 mm
    optical layer. This changes object cooking, not camera/calibration or USD
    geometry. The old PhysX defaults remain recorded for reproducibility.
    """
    from pxr import Usd, UsdGeom, UsdPhysics, Sdf

    previous_defaults = dict(shrinkWrap=False, errorPercentage=10.0,
                             maxConvexHulls=32, voxelResolution=500000)
    profile = dict(shrinkWrap=True, errorPercentage=1.0,
                   maxConvexHulls=64, voxelResolution=1000000)
    previous_fitting_profile = dict(profile)
    if precise_target:
        # The former 1% / 64 hull / 1M voxel target profile is kept above.
        # On OG001939/OG001940, snack048 cookieg23 twice remained on an
        # open finger with that profile. Two controls changed only cooking
        # precision and released correctly. Context/generic fitting stays as is.
        profile = dict(shrinkWrap=True, errorPercentage=.1,
                       maxConvexHulls=128, voxelResolution=2000000)
    stage = Usd.Stage.Open(str(path))
    changed = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() != "convexDecomposition":
            continue
        old_authored = {}
        for key in profile:
            attr = prim.GetAttribute("physxConvexDecompositionCollision:" + key)
            old_authored[key] = attr.Get() if attr and attr.HasAuthoredValueOpinion() else None
        prim.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
        for key, value in profile.items():
            kind = Sdf.ValueTypeNames.Bool if isinstance(value, bool) else (
                Sdf.ValueTypeNames.Int if isinstance(value, int) else Sdf.ValueTypeNames.Float)
            prim.CreateAttribute("physxConvexDecompositionCollision:" + key, kind).Set(value)
        changed.append(dict(mesh=str(prim.GetPath()), previous_authored=old_authored))
    if not changed:
        colliders = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
        if not colliders:
            raise ValueError(f"No physical collider to fit or retain: {path}")
        # Exact primitives and authored convex hulls need no decomposition.
        # Retain them unchanged, including an ordinary cube used as a support.
        return dict(profile=profile, previous_schema_defaults=previous_defaults, meshes=[],
                    retained_colliders=[str(p.GetPath()) for p in colliders],
                    skipped_reason='No convexDecomposition colliders; authored colliders retained')
    stage.GetRootLayer().Save()
    return dict(profile=profile, previous_schema_defaults=previous_defaults,
                previous_fitting_profile=previous_fitting_profile, precise_target=precise_target,
                meshes=changed)


def _include_transparent_depth(path):
    """Keep transparent contact surfaces in RTX annotations without changing opacity.

    The bottle's previous doNotCastShadows=True excluded its glass shell from
    tactile depth. Preserve that source value in metadata; override only the
    fresh per-trial wrapper. Camera, material opacity and physics stay intact.
    """
    from pxr import Usd, UsdGeom, Sdf

    stage = Usd.Stage.Open(str(path))
    changed = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        attr = prim.GetAttribute("primvars:doNotCastShadows")
        if attr and attr.Get() is True:
            prim.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(False)
            changed.append(dict(mesh=str(prim.GetPath()), previous=True, current=False))
    stage.GetRootLayer().Save()
    return dict(attribute="primvars:doNotCastShadows", meshes=changed)


def compose_trial_assets(assets_root, output, overlays, fit_contact_mesh=False,
                         include_transparent_depth=False):
    output = output_path(output)
    if (fit_contact_mesh or include_transparent_depth) and output.exists():
        raise FileExistsError(f"Contact asset preparation requires fresh trial assets: {output}")
    output.mkdir(parents=True, exist_ok=True)
    fitted, visible = {}, {}
    sources = {p.name: asset_file(assets_root, p.name) for p in Path(assets_root).iterdir() if p.is_dir()}
    sources.update({name: Path(path) for name, path in overlays.items()})
    for name, source in sources.items():
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(name)
        wrapper = output / name / f"{name}.usda"
        reference_wrapper(source, wrapper, allow_existing=True)
        if fit_contact_mesh and name in overlays:
            fitted[name] = dict(source=str(source.resolve()), source_sha256=sha256(source),
                                **_fit_collision_meshes(wrapper, precise_target=name.startswith('plus_')))
        if include_transparent_depth and name in overlays:
            visible[name] = dict(source=str(source.resolve()), source_sha256=sha256(source),
                                 **_include_transparent_depth(wrapper))
    if fit_contact_mesh:
        write_json(output / "CONTACT_MESH_PROFILE.json", fitted)
    if include_transparent_depth:
        write_json(output / "TRANSPARENT_DEPTH_PROFILE.json", visible)
