#!/usr/bin/env python3
"""Visualize proj09 DAE meshes with trimesh."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh


DEFAULT_PROJ09_MESH_DIR = (
    Path(__file__).resolve().parents[3]
    / 'source'
    / 'tac_manip'
    / 'tac_manip'
    / 'assets'
    / 'data'
    / 'Robots'
    / 'proj09'
    / 'meshes'
)
DEFAULT_PROJ09_URDF = (
    Path(__file__).resolve().parents[3]
    / 'source'
    / 'tac_manip'
    / 'tac_manip'
    / 'assets'
    / 'data'
    / 'Robots'
    / 'proj09'
    / 'urdf'
    / 'proj09.urdf'
)
DEFAULT_GAP = 0.08
DEFAULT_TARGET_SIZE = 0.25


def _default_urdf() -> Path:
    tacumi = DEFAULT_PROJ09_URDF.with_name('tacumi.urdf')
    return tacumi if tacumi.is_file() and not DEFAULT_PROJ09_URDF.is_file() else DEFAULT_PROJ09_URDF


def _collect_dae_files(path: Path, recursive: bool) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() != '.dae':
            raise ValueError(f'仅支持 .dae 文件，当前为: {path}')
        return [path.resolve()]
    if not path.is_dir():
        raise FileNotFoundError(f'路径不存在: {path}')
    if recursive:
        files = sorted(path.rglob('*.dae'))
    else:
        files = sorted(path.glob('*.dae'))
    if not files:
        raise FileNotFoundError(f'目录下未找到 .dae 文件: {path}')
    return [f.resolve() for f in files]


def _load_file_as_mesh_list(dae_path: Path) -> list[trimesh.Trimesh]:
    if dae_path.suffix.lower() == '.dae' and importlib.util.find_spec('collada') is None:
        raise RuntimeError('读取 DAE 网格需要 pycollada，请在当前 Python 环境安装。')
    loaded = trimesh.load(dae_path, force='scene')
    if isinstance(loaded, trimesh.Scene):
        meshes = [m.copy() for m in loaded.dump() if isinstance(m, trimesh.Trimesh)]
    elif isinstance(loaded, trimesh.Trimesh):
        meshes = [loaded.copy()]
    else:
        meshes = []
    if not meshes:
        raise RuntimeError(f'未从文件中解析出可渲染网格: {dae_path}')
    return meshes


def _normalize_meshes(meshes: list[trimesh.Trimesh], target_size: float) -> tuple[list[trimesh.Trimesh], float, float]:
    min_b, max_b = _group_bounds(meshes)
    extents = max_b - min_b
    max_extent = float(max(np.max(extents), 1e-12))
    scale = float(target_size) / max_extent if target_size > 0 else 1.0

    normalized: list[trimesh.Trimesh] = []
    center = 0.5 * (min_b + max_b)
    for mesh in meshes:
        m = mesh.copy()
        m.apply_translation(-center)
        m.apply_scale(scale)
        normalized.append(m)

    n_min, _ = _group_bounds(normalized)
    ground_offset = np.array([0.0, 0.0, -n_min[2]], dtype=np.float64)
    for mesh in normalized:
        mesh.apply_translation(ground_offset)
    return normalized, max_extent, scale


def _group_bounds(meshes: list[trimesh.Trimesh]) -> tuple[np.ndarray, np.ndarray]:
    mins = []
    maxs = []
    for mesh in meshes:
        b = mesh.bounds
        mins.append(b[0])
        maxs.append(b[1])
    return np.min(np.asarray(mins), axis=0), np.max(np.asarray(maxs), axis=0)


def _build_gallery_scene(files: list[Path], gap: float, target_size: float) -> tuple[trimesh.Scene, list[str]]:
    scene = trimesh.Scene()
    report: list[str] = []
    cursor_x = 0.0

    for idx, file_path in enumerate(files):
        raw_meshes = _load_file_as_mesh_list(file_path)
        meshes, raw_max_extent, scale = _normalize_meshes(raw_meshes, target_size=target_size)
        min_b, max_b = _group_bounds(meshes)
        center = 0.5 * (min_b + max_b)
        width = float(max(max_b[0] - min_b[0], 1e-3))
        height = float(max(max_b[2] - min_b[2], 1e-3))

        translate = np.array(
            [
                cursor_x - center[0],
                -center[1],
                -min_b[2],
            ],
            dtype=np.float64,
        )

        for m_i, mesh in enumerate(meshes):
            mesh.apply_translation(translate)
            scene.add_geometry(mesh, node_name=f'{file_path.stem}_{idx}_{m_i}')

        report.append(
            f'[{idx:02d}] {file_path.name} | meshes={len(meshes)} | '
            f'raw_max_extent={raw_max_extent:.6f} | scale={scale:.2f} | '
            f'size_xyz=({max_b[0] - min_b[0]:.4f}, {max_b[1] - min_b[1]:.4f}, {height:.4f})'
        )
        cursor_x += width + gap

    return scene, report


def _parse_xyz(text: str | None) -> np.ndarray:
    if not text:
        return np.zeros(3, dtype=np.float64)
    vals = [float(v) for v in text.split()]
    if len(vals) != 3:
        raise ValueError(f'xyz 需要 3 个数值，实际: {text}')
    return np.asarray(vals, dtype=np.float64)


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _transform_matrix(xyz: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = _rpy_matrix(rpy)
    t[:3, 3] = xyz
    return t


def _resolve_urdf_mesh_path(filename: str, urdf_path: Path) -> Path:
    cleaned = filename.strip()
    urdf_dir = urdf_path.parent
    if cleaned.startswith('package://'):
        pkg_rest = cleaned[len('package://') :]
        parts = pkg_rest.split('/')
        if len(parts) >= 2:
            rel = Path(*parts[1:])
        else:
            rel = Path()
        return (urdf_dir.parent / rel).resolve()
    if cleaned.startswith('file://'):
        return Path(cleaned[len('file://') :]).expanduser().resolve()
    return (urdf_dir / cleaned).resolve()


def _axis_angle_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    n = np.linalg.norm(axis)
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.eye(3, dtype=np.float64)
    a = axis / n
    x, y, z = float(a[0]), float(a[1]), float(a[2])
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    t = 1.0 - c
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )


def _joint_motion_transform(joint_type: str, axis: np.ndarray, value: float) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    if joint_type in ('revolute', 'continuous'):
        t[:3, :3] = _axis_angle_rotation(axis, value)
    elif joint_type == 'prismatic':
        t[:3, 3] = axis * float(value)
    return t


def _fit_scene_geometry(scene: trimesh.Scene, target_size: float) -> tuple[float, float]:
    if not scene.geometry:
        return 0.0, 1.0
    mins = []
    maxs = []
    for geom in scene.geometry.values():
        mins.append(geom.bounds[0])
        maxs.append(geom.bounds[1])
    min_b = np.min(np.asarray(mins), axis=0)
    max_b = np.max(np.asarray(maxs), axis=0)
    extent = max_b - min_b
    max_extent = float(max(np.max(extent), 1e-12))
    scale = float(target_size) / max_extent if target_size > 0 else 1.0
    for geom in scene.geometry.values():
        geom.apply_scale(scale)

    mins = []
    maxs = []
    for geom in scene.geometry.values():
        mins.append(geom.bounds[0])
        maxs.append(geom.bounds[1])
    min_b = np.min(np.asarray(mins), axis=0)
    max_b = np.max(np.asarray(maxs), axis=0)
    center_xy = 0.5 * (min_b[:2] + max_b[:2])
    dz = -float(min_b[2])
    shift = np.array([-center_xy[0], -center_xy[1], dz], dtype=np.float64)
    for geom in scene.geometry.values():
        geom.apply_translation(shift)
    return max_extent, scale


def _mesh_max_extent(meshes: list[trimesh.Trimesh]) -> float:
    mins = []
    maxs = []
    for mesh in meshes:
        b = mesh.bounds
        mins.append(b[0])
        maxs.append(b[1])
    min_b = np.min(np.asarray(mins), axis=0)
    max_b = np.max(np.asarray(maxs), axis=0)
    return float(max(np.max(max_b - min_b), 1e-12))


def _estimate_mesh_unit_scale(
    link_visuals: dict[str, list[tuple[Path, np.ndarray, np.ndarray, np.ndarray | None]]],
    joint_by_child: dict[str, dict[str, object]],
) -> float:
    mesh_extents: list[float] = []
    checked_paths: set[Path] = set()
    for visuals in link_visuals.values():
        for mesh_path, _v_xyz, _v_rpy, _scale in visuals:
            if mesh_path in checked_paths:
                continue
            checked_paths.add(mesh_path)
            try:
                meshes = _load_file_as_mesh_list(mesh_path)
                mesh_extents.append(_mesh_max_extent(meshes))
            except Exception:
                continue

    joint_offsets: list[float] = []
    for j in joint_by_child.values():
        j_xyz = j.get('xyz')
        if isinstance(j_xyz, np.ndarray):
            norm = float(np.linalg.norm(j_xyz))
            if norm > 1e-6:
                joint_offsets.append(norm)

    if not mesh_extents or not joint_offsets:
        return 1.0

    med_mesh = float(np.median(np.asarray(mesh_extents)))
    med_joint = float(np.median(np.asarray(joint_offsets)))
    if med_mesh <= 1e-12:
        return 1.0
    ratio = med_joint / med_mesh
    if ratio < 20.0:
        return 1.0
    pow10 = int(round(np.log10(ratio)))
    scale = float(10**pow10)
    return float(min(max(scale, 1.0), 1e6))


def _parse_urdf_model(urdf_path: Path) -> dict[str, object]:
    if not urdf_path.exists():
        raise FileNotFoundError(f'URDF 文件不存在: {urdf_path}')

    tree = ET.parse(urdf_path)
    root = tree.getroot()
    if root.tag != 'robot':
        raise ValueError(f'不是有效 URDF(robot) 根标签: {root.tag}')

    link_visuals: dict[str, list[tuple[Path, np.ndarray, np.ndarray, np.ndarray | None]]] = {}
    parent_to_children: dict[str, list[str]] = {}
    joint_by_child: dict[str, dict[str, object]] = {}
    joint_states: dict[str, float] = {}
    joint_limits: dict[str, tuple[float, float]] = {}
    joint_order: list[str] = []
    mimic_joints: dict[str, tuple[str, float, float]] = {}

    for link in root.findall('link'):
        link_name = link.get('name')
        if not link_name:
            continue
        visuals: list[tuple[Path, np.ndarray, np.ndarray, np.ndarray | None]] = []
        for visual in link.findall('visual'):
            origin = visual.find('origin')
            v_xyz = _parse_xyz(origin.get('xyz') if origin is not None else None)
            v_rpy = _parse_xyz(origin.get('rpy') if origin is not None else None)
            mesh = visual.find('./geometry/mesh')
            if mesh is None:
                continue
            filename = mesh.get('filename')
            if not filename:
                continue
            scale_attr = mesh.get('scale')
            scale = _parse_xyz(scale_attr) if scale_attr else None
            mesh_path = _resolve_urdf_mesh_path(filename, urdf_path)
            visuals.append((mesh_path, v_xyz, v_rpy, scale))
        link_visuals[link_name] = visuals

    child_links: set[str] = set()
    for joint in root.findall('joint'):
        joint_name = joint.get('name')
        if not joint_name:
            continue
        joint_type = str(joint.get('type') or 'fixed').strip()
        parent_tag = joint.find('parent')
        child_tag = joint.find('child')
        if parent_tag is None or child_tag is None:
            continue
        parent_name = parent_tag.get('link')
        child_name = child_tag.get('link')
        if not parent_name or not child_name:
            continue
        origin = joint.find('origin')
        j_xyz = _parse_xyz(origin.get('xyz') if origin is not None else None)
        j_rpy = _parse_xyz(origin.get('rpy') if origin is not None else None)
        axis_tag = joint.find('axis')
        axis = _parse_xyz(axis_tag.get('xyz') if axis_tag is not None else '0 0 1')
        if np.linalg.norm(axis) < 1e-12:
            axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        limit_tag = joint.find('limit')
        lower = float(limit_tag.get('lower')) if (limit_tag is not None and limit_tag.get('lower') is not None) else -1.0
        upper = float(limit_tag.get('upper')) if (limit_tag is not None and limit_tag.get('upper') is not None) else 1.0
        if lower > upper:
            lower, upper = upper, lower

        mimic_tag = joint.find('mimic')
        if mimic_tag is not None and mimic_tag.get('joint'):
            tgt = str(mimic_tag.get('joint'))
            mul = float(mimic_tag.get('multiplier')) if mimic_tag.get('multiplier') is not None else 1.0
            off = float(mimic_tag.get('offset')) if mimic_tag.get('offset') is not None else 0.0
            mimic_joints[joint_name] = (tgt, mul, off)

        parent_to_children.setdefault(parent_name, []).append(child_name)
        joint_by_child[child_name] = {
            'name': joint_name,
            'type': joint_type,
            'parent': parent_name,
            'child': child_name,
            'xyz': j_xyz,
            'rpy': j_rpy,
            'axis': axis,
            'lower': lower,
            'upper': upper,
        }
        child_links.add(child_name)

        if joint_type in ('revolute', 'continuous', 'prismatic'):
            joint_limits[joint_name] = (lower, upper)
            init = 0.0
            if init < lower:
                init = lower
            if init > upper:
                init = upper
            joint_states[joint_name] = init
            if joint_name not in mimic_joints:
                joint_order.append(joint_name)

    all_links = set(link_visuals.keys())
    roots = sorted(all_links - child_links)
    if not roots and all_links:
        roots = [sorted(all_links)[0]]

    return {
        'link_visuals': link_visuals,
        'parent_to_children': parent_to_children,
        'joint_by_child': joint_by_child,
        'roots': roots,
        'joint_limits': joint_limits,
        'joint_states': joint_states,
        'joint_order': joint_order,
        'mimic_joints': mimic_joints,
    }


def _build_scene_from_urdf(
    urdf_path: Path,
    joint_positions: dict[str, float] | None = None,
    fit_target_size: float = 0.35,
) -> tuple[trimesh.Scene, list[str]]:
    model = _parse_urdf_model(urdf_path)
    link_visuals = model['link_visuals']  # type: ignore[assignment]
    parent_to_children = model['parent_to_children']  # type: ignore[assignment]
    joint_by_child = model['joint_by_child']  # type: ignore[assignment]
    roots = model['roots']  # type: ignore[assignment]
    joint_limits = model['joint_limits']  # type: ignore[assignment]
    base_joint_states = model['joint_states']  # type: ignore[assignment]
    mimic_joints = model['mimic_joints']  # type: ignore[assignment]
    mesh_unit_scale = _estimate_mesh_unit_scale(link_visuals, joint_by_child)

    states: dict[str, float] = dict(base_joint_states)
    if joint_positions:
        for name, value in joint_positions.items():
            if name in states:
                lo, hi = joint_limits.get(name, (-1e9, 1e9))
                states[name] = float(min(max(value, lo), hi))

    for mimic_name, (src, mul, off) in mimic_joints.items():
        states[mimic_name] = float(states.get(src, 0.0) * mul + off)

    link_world: dict[str, np.ndarray] = {}
    for root_link in roots:
        link_world[root_link] = np.eye(4, dtype=np.float64)
        queue = [root_link]
        while queue:
            parent = queue.pop(0)
            parent_tf = link_world[parent]
            for child in parent_to_children.get(parent, []):
                j_info = joint_by_child[child]
                j_xyz = j_info['xyz']
                j_rpy = j_info['rpy']
                j_type = str(j_info['type'])
                j_axis = j_info['axis']
                j_name = str(j_info['name'])
                j_val = float(states.get(j_name, 0.0))
                link_world[child] = (
                    parent_tf
                    @ _transform_matrix(j_xyz, j_rpy)
                    @ _joint_motion_transform(j_type, j_axis, j_val)
                )
                queue.append(child)

    scene = trimesh.Scene()
    report: list[str] = []
    added = 0
    mesh_cache: dict[Path, list[trimesh.Trimesh]] = {}
    for link_name, visuals in link_visuals.items():
        link_tf = link_world.get(link_name, np.eye(4, dtype=np.float64))
        for v_i, (mesh_path, v_xyz, v_rpy, scale) in enumerate(visuals):
            if mesh_path not in mesh_cache:
                mesh_cache[mesh_path] = _load_file_as_mesh_list(mesh_path)
            meshes = [m.copy() for m in mesh_cache[mesh_path]]
            visual_tf = _transform_matrix(v_xyz, v_rpy)
            world_tf = link_tf @ visual_tf
            for m_i, mesh in enumerate(meshes):
                m = mesh.copy()
                if mesh_unit_scale != 1.0:
                    m.apply_scale(mesh_unit_scale)
                if scale is not None:
                    s_tf = np.eye(4, dtype=np.float64)
                    s_tf[0, 0] = float(scale[0])
                    s_tf[1, 1] = float(scale[1])
                    s_tf[2, 2] = float(scale[2])
                    m.apply_transform(s_tf)
                m.apply_transform(world_tf)
                scene.add_geometry(m, node_name=f'{link_name}_{v_i}_{m_i}')
                added += 1
            report.append(f'{link_name} <- {mesh_path.name} | meshes={len(meshes)}')

    if added == 0:
        raise RuntimeError(f'URDF 未解析到可视化网格: {urdf_path}')
    raw_extent, fit_scale = _fit_scene_geometry(scene, target_size=float(fit_target_size))
    report.insert(0, f'[fit] raw_max_extent={raw_extent:.6f} | scene_scale={fit_scale:.2f} | mesh_unit_scale={mesh_unit_scale:.0f}')
    return scene, report


def _launch_tk_ui(
    initial_files: list[Path],
    input_path: Path,
    urdf_path: Path,
    recursive: bool,
) -> None:
    import tkinter as tk
    from tkinter import filedialog, ttk

    from matplotlib import rc_context
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    bg, panel, viewport = '#0C1422', '#152234', '#101C2C'
    border, ink, muted, accent = '#30445C', '#ECF4FD', '#A7BCD1', '#76E7D0'
    font = ('Noto Sans CJK SC', 11)
    mono = ('DejaVu Sans Mono', 11)

    root = tk.Tk()
    root.title('Proj09 · Mesh Inspector')
    root.geometry('1440x900')
    root.minsize(1120, 730)
    root.configure(bg=bg)
    root.columnconfigure(0, weight=1)
    root.rowconfigure(1, weight=1)

    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure(
        'TButton', font=font, padding=(10, 7), background=border, foreground=ink,
        bordercolor=border, lightcolor=border, darkcolor=border, focuscolor=accent,
    )
    style.configure(
        'Primary.TButton', background=accent, foreground=bg, bordercolor=accent,
        lightcolor=accent, darkcolor=accent, focuscolor=bg,
    )
    style.map('TButton', background=[('pressed', '#3E5875'), ('active', '#36506C')])
    style.map('Primary.TButton', background=[('pressed', '#53C5AD'), ('active', '#A3F4E4')])
    style.configure('TEntry', padding=6, fieldbackground=viewport, foreground=ink, insertcolor=ink, bordercolor=border)
    style.configure('TSpinbox', padding=5, fieldbackground=viewport, foreground=ink, insertcolor=ink, background=border,
                    arrowcolor=ink, bordercolor=border)
    style.configure('TCheckbutton', background=panel, foreground=ink, indicatorcolor=viewport)
    style.map('TCheckbutton', background=[('active', panel)], indicatorcolor=[('selected', '#228C7A')])
    style.configure('Horizontal.TScale', background=panel, troughcolor=viewport, bordercolor=border)
    style.configure(
        'Vertical.TScrollbar', background=border, troughcolor=viewport, arrowcolor=muted,
        bordercolor=viewport, lightcolor=border, darkcolor=border,
    )
    style.configure('TNotebook', background=panel, borderwidth=0, tabmargins=0)
    style.configure(
        'TNotebook.Tab', padding=(12, 9), background=viewport, foreground=muted, font=font,
        bordercolor=border, lightcolor=border, darkcolor=border,
    )
    style.map('TNotebook.Tab', background=[('selected', border)], foreground=[('selected', ink)])

    def frame(parent, color=panel):
        return tk.Frame(parent, bg=color)

    def label(parent, text='', *, variable=None, color=ink, size=11, bold=False, fixed=False):
        return tk.Label(
            parent, text=text, textvariable=variable, bg=parent.cget('bg'), fg=color,
            font=mono if fixed else ('Noto Sans CJK SC', size, 'bold' if bold else 'normal'),
            anchor='w', justify='left',
        )

    header = frame(root)
    header.grid(row=0, column=0, sticky='ew')
    tk.Frame(header, width=4, bg=accent).pack(side='left', fill='y')
    label(header, 'Proj09 Mesh Inspector', size=21, bold=True).pack(side='left', padx=22, pady=16)
    label(header, 'DAE  /  URDF', color=accent, fixed=True).pack(side='right', padx=22)

    body = frame(root, bg)
    body.grid(row=1, column=0, sticky='nsew', padx=16, pady=14)
    body.columnconfigure(1, weight=1)
    body.rowconfigure(0, weight=1)

    assets = frame(body)
    assets.grid(row=0, column=0, sticky='ns', padx=(0, 12))
    assets.columnconfigure(0, weight=1, minsize=250)
    assets.rowconfigure(4, weight=1)
    label(assets, '资产', size=15, bold=True).grid(row=0, column=0, sticky='w', padx=14, pady=(14, 8))

    tabs = ttk.Notebook(assets)
    tabs.grid(row=1, column=0, sticky='ew', padx=12)
    mesh_tab, robot_tab = frame(tabs), frame(tabs)
    tabs.add(mesh_tab, text='DAE 网格')
    tabs.add(robot_tab, text='URDF 装配')
    for tab in (mesh_tab, robot_tab):
        tab.columnconfigure(0, weight=1)

    mesh_path = tk.StringVar(value=str(input_path))
    robot_path = tk.StringVar(value=str(urdf_path))
    size = tk.DoubleVar(value=DEFAULT_TARGET_SIZE)
    gap = tk.DoubleVar(value=DEFAULT_GAP)
    auto_preview = tk.BooleanVar(value=True)
    simplify = importlib.util.find_spec('fast_simplification') is not None
    quick_preview = tk.BooleanVar(value=simplify)
    status = tk.StringVar()
    selection = tk.StringVar()
    view_title = tk.StringVar(value='3D 预览')
    view_source = tk.StringVar()
    mesh_count, face_count, dimensions = (tk.StringVar(value='—') for _ in range(3))
    scale_details = tk.StringVar()
    files = initial_files
    joint_path = None
    joint_values = {}
    joint_defaults = {}
    pending_preview = None
    active_scene = None

    def set_status(message, *, error=False):
        status.set(message)
        status_label.configure(fg='#FFAEAB' if error else accent)

    def browse(kind):
        options = {
            'mesh': (filedialog.askopenfilename, mesh_path, {'filetypes': [('Collada DAE', '*.dae')]}),
            'folder': (filedialog.askdirectory, mesh_path, {}),
            'robot': (filedialog.askopenfilename, robot_path, {'filetypes': [('URDF', '*.urdf *.xml')]}),
        }
        dialog, variable, kwargs = options[kind]
        selected = dialog(parent=root, initialdir=Path(variable.get()).expanduser().parent, **kwargs)
        if selected:
            variable.set(selected)
            (preview if kind == 'robot' else reload_meshes)()

    def source_entry(tab, variable, callback):
        entry = ttk.Entry(tab, textvariable=variable, width=20)
        entry.grid(row=0, column=0, sticky='ew', padx=2, pady=(10, 6))
        entry.bind('<Return>', lambda _event: callback())

    source_entry(mesh_tab, mesh_path, lambda: reload_meshes())
    source_entry(robot_tab, robot_path, lambda: preview())
    for tab, choices in (
        (mesh_tab, [('目录…', lambda: browse('folder')), ('文件…', lambda: browse('mesh')), ('刷新', lambda: reload_meshes())]),
        (robot_tab, [('打开…', lambda: browse('robot')), ('恢复默认', lambda: restore_urdf())]),
    ):
        controls = frame(tab)
        controls.grid(row=1, column=0, sticky='w')
        for title, command in choices:
            ttk.Button(controls, text=title, command=command, width=6).pack(side='left', padx=(2, 3))

    file_tools = frame(assets)
    file_tools.grid(row=2, column=0, sticky='ew', padx=12, pady=(14, 4))
    ttk.Button(file_tools, text='全选', command=lambda: select_meshes(True), width=5).pack(side='left')
    ttk.Button(file_tools, text='清空', command=lambda: select_meshes(False), width=5).pack(side='left', padx=6)
    ttk.Button(file_tools, text='默认目录', command=lambda: restore_meshes(), width=8).pack(side='left')
    label(assets, variable=selection, color=muted).grid(row=3, column=0, sticky='w', padx=14, pady=(0, 4))

    file_panel = frame(assets, viewport)
    file_panel.grid(row=4, column=0, sticky='nsew', padx=12, pady=(0, 12))
    file_list = tk.Listbox(
        file_panel, selectmode='extended', exportselection=False, bg=viewport, fg=ink, font=mono, width=1,
        selectbackground='#235D64', selectforeground='#FFFFFF', activestyle='none',
        highlightthickness=1, highlightbackground=border, highlightcolor=accent, borderwidth=0,
    )
    scroll = ttk.Scrollbar(file_panel, orient='vertical', command=file_list.yview)
    scroll.pack(side='right', fill='y')
    file_list.pack(side='left', fill='both', expand=True)
    file_list.configure(yscrollcommand=scroll.set)
    ttk.Button(assets, text='更新预览', style='Primary.TButton', command=lambda: preview()).grid(
        row=5, column=0, sticky='ew', padx=12, pady=(0, 12),
    )

    robot_links = tk.Listbox(
        file_panel, bg=viewport, fg=ink, disabledforeground=muted, font=mono,
        width=1, highlightthickness=1, highlightbackground=border, borderwidth=0,
    )

    view = frame(body, viewport)
    view.grid(row=0, column=1, sticky='nsew')
    view.columnconfigure(0, weight=1)
    view.rowconfigure(1, weight=1)
    toolbar = frame(view)
    toolbar.grid(row=0, column=0, sticky='ew')
    label(toolbar, variable=view_title, size=14, bold=True).pack(side='left', padx=12, pady=8)

    figure = Figure(facecolor=viewport, dpi=100)
    figure.subplots_adjust(left=0.015, right=0.985, bottom=0.025, top=0.985)
    with rc_context({'grid.color': '#30445C', 'grid.linewidth': 0.65, 'axes.edgecolor': border}):
        axes = figure.add_subplot(projection='3d', facecolor=viewport, proj_type='ortho')
    canvas = FigureCanvasTkAgg(figure, master=view)
    canvas.get_tk_widget().configure(highlightthickness=0)
    canvas.get_tk_widget().grid(row=1, column=0, sticky='nsew')

    def camera(elev, azim):
        axes.view_init(elev=elev, azim=azim)
        canvas.draw_idle()

    for title, angles in (('俯视', (90, -90)), ('正视', (0, -90)), ('等轴', (22, -58))):
        ttk.Button(toolbar, text=title, width=4, command=lambda a=angles: camera(*a)).pack(
            side='right', padx=(0, 6), pady=6,
        )
    ttk.Button(toolbar, text='原材质', width=6, command=lambda: open_material_view()).pack(
        side='right', padx=(0, 6), pady=6,
    )
    camera(22, -58)
    hint = frame(view)
    hint.grid(row=2, column=0, sticky='ew')
    label(hint, '左键旋转   ·   中键平移   ·   右键缩放', color=muted, size=10).pack(
        side='right', padx=10, pady=6,
    )
    label(hint, variable=view_source, color=accent, fixed=True).pack(side='left', padx=10, pady=6)

    inspector = frame(body)
    inspector.grid(row=0, column=2, sticky='ns', padx=(12, 0))
    inspector.columnconfigure(0, weight=1, minsize=260)
    inspector.rowconfigure(4, weight=1)
    label(inspector, '检查器', size=15, bold=True).grid(row=0, column=0, sticky='w', padx=14, pady=(14, 8))

    metrics = frame(inspector, viewport)
    metrics.grid(row=1, column=0, sticky='ew', padx=12)
    for title, variable in (('网格', mesh_count), ('三角面', face_count), ('XYZ 尺寸 (m)', dimensions)):
        line = frame(metrics, viewport)
        line.pack(fill='x', padx=10, pady=4)
        label(line, title, color=muted, size=10).pack(side='left')
        label(line, variable=variable, color=accent, fixed=True).pack(side='right')

    settings = frame(inspector)
    settings.grid(row=2, column=0, sticky='ew', padx=12, pady=(10, 4))
    settings.columnconfigure(0, weight=1)
    for row, (title, variable, low, high) in enumerate((
        ('适配尺寸 (m)', size, 0.01, 2.0),
        ('网格间距 (m)', gap, 0.0, 1.0),
    )):
        label(settings, title, color=muted).grid(row=row, column=0, sticky='w', pady=3)
        spinbox = ttk.Spinbox(settings, from_=low, to=high, increment=0.01, width=7, textvariable=variable)
        spinbox.grid(row=row, column=1, sticky='e', pady=3)
        spinbox.bind('<Return>', lambda _event: preview())
    label(settings, variable=scale_details, color=muted, size=10).grid(
        row=2, column=0, columnspan=2, sticky='w', pady=(3, 0),
    )
    if simplify:
        ttk.Checkbutton(settings, text='简化预览', variable=quick_preview, command=lambda: preview()).grid(
            row=3, column=0, sticky='w', pady=(7, 0),
        )

    joint_header = frame(inspector)
    joint_header.grid(row=3, column=0, sticky='ew', padx=12, pady=(8, 4))
    label(joint_header, '关节', size=13, bold=True).pack(side='left')
    ttk.Button(joint_header, text='重置', width=5, command=lambda: reset_joints()).pack(side='right')
    joint_panel = frame(inspector)
    joint_panel.grid(row=4, column=0, sticky='nsew', padx=12)
    joint_canvas = tk.Canvas(joint_panel, bg=panel, width=1, height=1, highlightthickness=0)
    joint_scroll = ttk.Scrollbar(joint_panel, orient='vertical', command=joint_canvas.yview)
    joint_scroll.pack(side='right', fill='y')
    joint_canvas.pack(side='left', fill='both', expand=True)
    joint_canvas.configure(yscrollcommand=joint_scroll.set)
    joint_rows = frame(joint_canvas)
    joint_window = joint_canvas.create_window(0, 0, window=joint_rows, anchor='nw')
    joint_rows.bind('<Configure>', lambda _event: joint_canvas.configure(scrollregion=joint_canvas.bbox('all')))
    joint_canvas.bind('<Configure>', lambda event: joint_canvas.itemconfigure(joint_window, width=event.width))
    auto_preview_check = ttk.Checkbutton(inspector, text='拖动后自动更新装配', variable=auto_preview)
    auto_preview_check.grid(row=5, column=0, sticky='w', padx=12, pady=12)

    footer = frame(root)
    footer.grid(row=2, column=0, sticky='ew')
    status_label = label(footer, variable=status, color=accent)
    status_label.pack(fill='x', padx=16, pady=7)

    def open_material_view():
        if active_scene is None:
            set_status('先加载网格或 URDF 装配。')
            return
        try:
            active_scene.show()
        except (ImportError, RuntimeError) as exc:
            set_status(str(exc), error=True)

    def render(scene, title, source, *, preserve_view):
        nonlocal active_scene
        active_scene = scene
        previous_limits = (axes.get_xlim3d(), axes.get_ylim3d(), axes.get_zlim3d())
        axes.clear()
        axes.set_axis_on()
        mesh_colors = np.array([
            [0.34, 0.69, 0.77], [0.67, 0.79, 0.90], [0.38, 0.79, 0.66],
            [0.53, 0.64, 0.81], [0.93, 0.67, 0.42],
        ])
        triangles, colors = [], []
        total_faces = sum(len(mesh.faces) for mesh in scene.geometry.values())
        light = np.array([-0.4, -0.6, 0.69])
        for index, mesh in enumerate(scene.geometry.values()):
            if quick_preview.get():
                face_limit = max(300, round(26000 * len(mesh.faces) / total_faces))
                if len(mesh.faces) > face_limit:
                    # Weld coincident vertices across DAE normals and UV seams before reducing faces.
                    welded = trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces)
                    mesh = welded.simplify_quadric_decimation(face_count=face_limit)
            triangles.append(mesh.triangles)
            brightness = (0.57 + 0.43 * np.abs(mesh.face_normals @ light))[:, None]
            colors.append(np.clip(mesh_colors[index % len(mesh_colors)] * brightness, 0, 1))
        axes.add_collection3d(Poly3DCollection(
            np.concatenate(triangles), facecolors=np.concatenate(colors), linewidths=0,
        ))

        # Matching box aspect to axis ranges keeps real proportions in both views.
        max_extent = max(float(scene.extents.max()), 0.01)
        spans = np.maximum(scene.extents, max_extent * 0.30) + max_extent * 0.16
        limits = previous_limits if preserve_view else zip(
            scene.bounds.mean(axis=0) - spans / 2, scene.bounds.mean(axis=0) + spans / 2,
        )
        axes.set_box_aspect(spans, zoom=1.08)
        for setter, limits_for_axis in zip((axes.set_xlim3d, axes.set_ylim3d, axes.set_zlim3d), limits):
            setter(*limits_for_axis)
        for axis, name in zip((axes.xaxis, axes.yaxis, axes.zaxis), 'XYZ'):
            axis.set_label_text(name, color=muted, fontsize=9)
            axis.set_major_locator(MaxNLocator(5))
            axis.set_tick_params(colors=muted, labelsize=8)
            axis.set_pane_color((*[channel / 255 for channel in (19, 32, 49)], 1))
        axes.grid(True)
        mesh_count.set(str(len(triangles)))
        face_count.set(f'{total_faces:,}')
        dimensions.set(' × '.join(f'{extent:.3f}' for extent in scene.extents))
        view_title.set(title)
        view_source.set(source + ('  ·  简化显示' if sum(map(len, triangles)) < total_faces else ''))
        canvas.draw_idle()

    def selection_changed(_event=None):
        selection.set(f'已选 {len(file_list.curselection())} / {len(files)} 个网格文件')

    def select_meshes(selected):
        if selected:
            file_list.selection_set(0, 'end')
        else:
            file_list.selection_clear(0, 'end')
        selection_changed()

    def populate_meshes():
        file_list.delete(0, 'end')
        for file in files:
            file_list.insert('end', file.name)
        select_meshes(True)

    def reload_meshes():
        nonlocal files
        path = Path(mesh_path.get()).expanduser().resolve()
        try:
            files = _collect_dae_files(path, recursive=recursive)
        except (OSError, ValueError) as exc:
            set_status(str(exc), error=True)
            return
        populate_meshes()
        preview()

    def restore_meshes():
        mesh_path.set(str(DEFAULT_PROJ09_MESH_DIR))
        reload_meshes()

    def restore_urdf():
        robot_path.set(str(_default_urdf()))
        preview()

    def schedule_preview():
        nonlocal pending_preview
        if auto_preview.get():
            if pending_preview is not None:
                root.after_cancel(pending_preview)
            pending_preview = root.after(260, lambda: preview(preserve_view=True))

    def reset_joints():
        for name, value in joint_values.items():
            value.set(joint_defaults[name])
        if joint_values:
            preview(preserve_view=True)

    def populate_joints(model):
        robot_links.configure(state='normal')
        robot_links.delete(0, 'end')
        for name in model['link_visuals']:
            robot_links.insert('end', name)
        robot_links.configure(state='disabled')
        selection.set(f"{len(model['link_visuals'])} 个 URDF 链接")
        joint_values.clear()
        joint_defaults.clear()
        for widget in joint_rows.winfo_children():
            widget.destroy()
        if not model['joint_order']:
            label(joint_rows, '没有可调关节', color=muted).pack(anchor='w', pady=4)
            return
        for name in model['joint_order']:
            low, high = model['joint_limits'][name]
            initial = model['joint_states'][name]
            joint_defaults[name] = initial
            value = joint_values[name] = tk.DoubleVar(value=initial)
            row = frame(joint_rows)
            row.pack(fill='x', pady=(0, 9))
            label(row, name, size=10, bold=True).pack(anchor='w')
            reading = tk.StringVar()
            value.trace_add('write', lambda *_args, v=value, s=reading: s.set(f'{v.get():.4f}'))
            reading.set(f'{initial:.4f}')
            label(row, variable=reading, color=accent, fixed=True).pack(side='right')
            ttk.Scale(row, from_=low, to=high, variable=value, command=lambda _value: schedule_preview()).pack(
                side='left', fill='x', expand=True, padx=(0, 6), pady=6,
            )
        joint_canvas.yview_moveto(0)

    def preview(*, preserve_view=False):
        nonlocal joint_path, pending_preview
        if pending_preview is not None:
            root.after_cancel(pending_preview)
            pending_preview = None
        robot_mode = tabs.select() == str(robot_tab)
        set_status('正在加载装配…' if robot_mode else '正在加载网格…')
        root.update_idletasks()
        try:
            if robot_mode:
                path = Path(robot_path.get()).expanduser().resolve()
                if path != joint_path:
                    populate_joints(_parse_urdf_model(path))
                    joint_path = path
                scene, report = _build_scene_from_urdf(
                    path, {name: value.get() for name, value in joint_values.items()}, fit_target_size=size.get(),
                )
                scales = dict(part.strip().split('=', 1) for part in report[0][6:].split('|'))
                scale_details.set(f"单位 ×{scales['mesh_unit_scale']}   适配 ×{scales['scene_scale']}")
                render(scene, 'URDF 装配', path.name, preserve_view=preserve_view)
            else:
                paths = [files[index] for index in file_list.curselection()]
                if not paths:
                    set_status('请打开并选择至少一个 DAE 网格，或切换到 URDF 装配。')
                    return
                scene, report = _build_gallery_scene(paths, gap=gap.get(), target_size=size.get())
                scale_details.set('')
                render(scene, 'DAE 网格', f'{len(paths)} 个文件', preserve_view=False)
            print('\n'.join(report), flush=True)
            set_status('预览已更新')
        except (OSError, ValueError, RuntimeError, ET.ParseError, tk.TclError) as exc:
            set_status(str(exc), error=True)

    def mode_changed(_event):
        robot_mode = tabs.select() == str(robot_tab)
        if robot_mode:
            file_tools.grid_remove()
            file_list.pack_forget()
            robot_links.pack(side='left', fill='both', expand=True)
            robot_links.configure(yscrollcommand=scroll.set)
            scroll.configure(command=robot_links.yview)
            selection.set(f'{robot_links.size()} 个 URDF 链接')
        else:
            file_tools.grid()
            robot_links.pack_forget()
            file_list.pack(side='left', fill='both', expand=True)
            file_list.configure(yscrollcommand=scroll.set)
            scroll.configure(command=file_list.yview)
            selection_changed()
        for widget in (joint_header, joint_panel, auto_preview_check):
            if robot_mode:
                widget.grid()
            else:
                widget.grid_remove()
        preview()

    file_list.bind('<<ListboxSelect>>', selection_changed)
    file_list.bind('<Double-Button-1>', lambda _event: preview())
    file_list.bind('<Return>', lambda _event: preview())
    populate_meshes()
    axes.set_axis_off()
    if urdf_path.is_file():
        tabs.select(robot_tab)
    root.update()
    tabs.bind('<<NotebookTabChanged>>', mode_changed)
    root.after_idle(lambda: mode_changed(None))
    root.mainloop()


def main() -> None:
    """Load DAE mesh files and show them in an interactive viewer."""
    parser = argparse.ArgumentParser(description='可视化 proj09 的 DAE 网格文件与 URDF 装配')
    parser.add_argument(
        '--input',
        type=str,
        default=str(DEFAULT_PROJ09_MESH_DIR),
        help='DAE 文件路径或目录路径。默认使用 proj09/meshes。',
    )
    parser.add_argument('--urdf', type=Path, default=_default_urdf(), help='预览装配所用的 URDF。')
    parser.add_argument('--recursive', action='store_true', help='当 --input 为目录时递归查找 *.dae。')
    parser.add_argument('--list', action='store_true', help='仅列出将要加载的 DAE 文件，不打开窗口。')
    parser.add_argument('--no-show', action='store_true', help='仅执行加载自检，不打开可视化窗口。')
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    try:
        dae_files = _collect_dae_files(input_path, recursive=args.recursive)
    except FileNotFoundError:
        if args.list or args.no_show or input_path != DEFAULT_PROJ09_MESH_DIR:
            raise
        dae_files = []

    print(f'[info] input={input_path}')
    print(f'[info] detected {len(dae_files)} dae file(s)')
    for i, file in enumerate(dae_files):
        print(f'  - {i:02d}: {file}')

    if args.list:
        return

    if args.no_show:
        _, report = _build_gallery_scene(
            dae_files,
            gap=float(DEFAULT_GAP),
            target_size=float(DEFAULT_TARGET_SIZE),
        )
        print('\n[info] load report')
        for line in report:
            print(' ', line)
        print('\n[info] --no-show enabled, finished loading test.')
        return

    _launch_tk_ui(dae_files, input_path, args.urdf.expanduser().resolve(), args.recursive)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f'[error] {e}', file=sys.stderr)
        sys.exit(1)
