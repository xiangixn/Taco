"""OpenGL renderer for the real_plus test-tube scene RGB cameras.

Renders the third-person (``agentview_cam``) and wrist (``eye_in_hand_cam``)
RGB streams for the ``real_plus`` test-tube scene with translucent glass
shading, while leaving physics, tactile depth sensors, forces, and all other
tasks untouched.
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors import TiledCamera
from scipy.spatial.transform import Rotation

# --- Shaders for the test-tube scene ---

_VERT_SHADER = b"""#version 330
uniform mat4 world[20], vp, sun;
in vec3 p,normal,col;
in float joint,kind;
out vec3 P,N,C,shadowpos;
flat out int material;
void main() {
    mat4 M=world[int(joint+0.1)];
    vec4 w=M*vec4(p,1.0); P=w.xyz;
    N=mat3(M)*normal; C=col; material=int(kind+0.1);
    gl_Position=vp*w;
    shadowpos=(sun*w).xyz*.5+.5;
}
"""

_FRAG_SHADER = b"""#version 330
uniform sampler2DShadow depth;
uniform vec3 eye, light;
in vec3 P,N,C,shadowpos;
flat in int material;
out vec4 frag;
float softshadow(float nl){
    vec3 pos=shadowpos;
    if(any(greaterThan(abs(pos.xy-.5), vec2(.49))))return 1.;
    pos.z-=.00021+.00032*(1.-nl);
    float acc=0.;
    const int count=20;
    float dd=material==5?.0034:.00115;
    for(int j=0;j<count;j++){
        float a=2.399963*float(j);
        float r=sqrt((float(j)+.5)/float(count));
        acc+=texture(depth,vec3(pos.xy+dd*r*vec2(cos(a),sin(a)),pos.z));
    }
    return acc/float(count);
}
void main(){
    vec3 v=normalize(eye-P);
    vec3 n=normalize(N);
    if(dot(n,v)<0.)n=-n;
    vec3 r=reflect(-v,n);
    float nl=max(dot(n,light),0.);
    float vis=softshadow(nl);
    float glow=pow(1.-max(dot(n,v),0.),3.);
    float sky=.5+.5*n.z;
    vec3 horizon=vec3(.33,.39,.46);
    vec3 base=mix(vec3(.98,.98,1.),vec3(.90,.945,1.0),sky)*(.176+.19*sky);
    base+=vec3(.98,.99,1.)*max(dot(n,normalize(vec3(-.3,1.,.2))),0.)*.17;
    base+=vec3(1.,.958,.886)*nl*(.15+.48*vis);
    vec3 c=C*base;
    float s=material==0?.055:.085;
    float b=max(dot(r,normalize(vec3(-1.,-.45,.69))),0.);
    float e=max(dot(r,normalize(vec3(.3,.2,1.))),0.);
    float box=pow(max(dot(r,light),0.),42.);
    float line=smoothstep(.965,.997,1.-abs(r.y+.43))*smoothstep(.0,.3,r.z);
    c+=s*(vec3(1.,.97,.91)*(box*vis*1.5+pow(e,26.)) + vec3(.77,.91,1.)*(pow(b,16.)*2.+glow*1.2+line*.85));
    if(material==5){
        c=C*vec3(.994,.997,1.)*(.951-.184*(1.-vis)-.060*length(P.xy));
        float occ=exp(-pow(length((P.xy-vec2(-.027,.110))*vec2(18.,8.5)),2.));
        c*=1.-.17*occ;
    }
    if(material==1){
        c*=.72+.28*smoothstep(.708,.76,P.z);
        c+=vec3(.035,.10,.13)*glow;
    }
    if(material==3)c+=.085;
    float a=1.;
    if(material==4){
        a=.24+.40*glow+.18*line;
        c=vec3(.25,.46,.56)*(.42+.35*sky+.20*vis)+vec3(.35,.42,.50)*(box+pow(b,12.)+line*.8);
        c=mix(c,vec3(.018,.10,.15),.68*glow);
    }
    frag=vec4(pow(clamp(c,.0,1.),vec3(1./2.2)),a);
}
"""

_SHADOW_VERT = b"""#version 330
uniform mat4 world[20],sun;
in vec3 p; in float joint;
void main(){gl_Position=sun*world[int(joint+.1)]*vec4(p,1.);}
"""

_SHADOW_FRAG = b"#version 330\nvoid main(){}\n"

# EGL / OpenGL constants
_EGL_SURFACE_TYPE = 0x3033
_EGL_PBUFFER_BIT = 0x0001
_EGL_RED_SIZE = 0x3024
_EGL_GREEN_SIZE = 0x3023
_EGL_BLUE_SIZE = 0x3022
_EGL_DEPTH_SIZE = 0x3025
_EGL_RENDERABLE_TYPE = 0x3040
_EGL_OPENGL_BIT = 0x0008
_EGL_NONE = 0x3038
_EGL_WIDTH = 0x3057
_EGL_HEIGHT = 0x3056
_EGL_DRAW = 0x3059
_EGL_READ = 0x305A
_EGL_OPENGL_API = 0x30A2
_EGL_CONTEXT_MAJOR_VERSION = 0x3098
_EGL_CONTEXT_MINOR_VERSION = 0x30FB
_EGL_CONTEXT_OPENGL_PROFILE_MASK = 0x30FD
_EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT = 0x0001
_EGL_PLATFORM_DEVICE_EXT = 0x313F

_GL_DEPTH_BUFFER_BIT = 0x0100
_GL_COLOR_BUFFER_BIT = 0x4000
_GL_TRIANGLES = 0x0004
_GL_LEQUAL = 0x0203
_GL_SRC_ALPHA = 0x0302
_GL_ONE_MINUS_SRC_ALPHA = 0x0303
_GL_FRONT = 0x0404
_GL_BACK = 0x0405
_GL_CULL_FACE = 0x0B44
_GL_DEPTH_TEST = 0x0B71
_GL_BLEND = 0x0BE2
_GL_PACK_ALIGNMENT = 0x0D05
_GL_TEXTURE_2D = 0x0DE1
_GL_UNSIGNED_BYTE = 0x1401
_GL_FLOAT = 0x1406
_GL_DEPTH_COMPONENT = 0x1902
_GL_RGB = 0x1907
_GL_RENDERER = 0x1F01
_GL_LINEAR = 0x2601
_GL_TEXTURE_MAG_FILTER = 0x2800
_GL_TEXTURE_MIN_FILTER = 0x2801
_GL_TEXTURE_WRAP_S = 0x2802
_GL_TEXTURE_WRAP_T = 0x2803
_GL_RGBA8 = 0x8058
_GL_CLAMP_TO_EDGE = 0x812F
_GL_DEPTH_COMPONENT24 = 0x81A6
_GL_TEXTURE0 = 0x84C0
_GL_TEXTURE_COMPARE_MODE = 0x884C
_GL_TEXTURE_COMPARE_FUNC = 0x884D
_GL_COMPARE_REF_TO_TEXTURE = 0x884E
_GL_ARRAY_BUFFER = 0x8892
_GL_STATIC_DRAW = 0x88E4
_GL_FRAGMENT_SHADER = 0x8B30
_GL_VERTEX_SHADER = 0x8B31
_GL_COMPILE_STATUS = 0x8B81
_GL_LINK_STATUS = 0x8B82
_GL_FRAMEBUFFER_COMPLETE = 0x8CD5
_GL_COLOR_ATTACHMENT0 = 0x8CE0
_GL_DEPTH_ATTACHMENT = 0x8D00
_GL_FRAMEBUFFER = 0x8D40
_GL_RENDERBUFFER = 0x8D41


def _unit(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return a / np.maximum(np.sqrt((a * a).sum(-1, keepdims=True)), 1e-11)


def _viewmat(rot: np.ndarray, eye: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = rot
    m[:3, 3] = -rot @ eye
    return m


def _look_at(eye: np.ndarray, target: np.ndarray, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    z = _unit(np.subtract(eye, target))
    x = _unit(np.cross(up, z))
    y = _unit(np.cross(z, x))
    return _viewmat(np.stack([x, y, z]), eye)


def _perspective(aspect: float, f: float, near: float, far: float) -> np.ndarray:
    return np.array(
        [
            [f, 0.0, 0.0, 0.0],
            [0.0, f * aspect, 0.0, 0.0],
            [0.0, 0.0, (near + far) / (near - far), 2.0 * near * far / (near - far)],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )


def _triangulate_faces(fvc: np.ndarray, fvi: np.ndarray) -> np.ndarray:
    if np.all(fvc == 3):
        return fvi.reshape(-1, 3)
    tris = []
    offset = 0
    for count in fvc:
        c = int(count)
        v0 = fvi[offset]
        for k in range(1, c - 1):
            tris.append((v0, fvi[offset + k], fvi[offset + k + 1]))
        offset += c
    return np.asarray(tris, dtype=np.int32)


def _smooth_mesh(
    verts: np.ndarray, faces: np.ndarray, color: tuple[float, float, float], joint: int, kind: int, angle: float = 0.9
) -> np.ndarray:
    p = verts[faces]
    norm = _unit(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    nb: list[list[int]] = [[] for _ in range(len(verts))]
    for i, tri in enumerate(faces):
        for v_idx in tri:
            nb[int(v_idx)].append(i)
    vn = []
    for i, tri in enumerate(faces):
        ni = norm[i]
        for v_idx in tri:
            rows = norm[nb[int(v_idx)]]
            vn.append(_unit(rows[(rows @ ni) > angle].sum(axis=0)))
    return np.c_[p.reshape(-1, 3), np.asarray(vn, dtype=np.float64), np.tile([*color, joint, kind], (3 * len(faces), 1))]


def _usd_material_color(mat) -> tuple[float, float, float]:
    from pxr import UsdShade

    if not mat:
        return (0.8, 0.8, 0.8)
    for child in mat.GetPrim().GetChildren():
        shader = UsdShade.Shader(child)
        if not shader:
            continue
        for attr_name in ("diffuseColor", "diffuse_color_constant", "diffuse_tint"):
            inp = shader.GetInput(attr_name)
            if inp and inp.Get() is not None:
                val = inp.Get()
                return (float(val[0]), float(val[1]), float(val[2]))
    return (0.8, 0.8, 0.8)


def _load_robot_geometry(usd_path: str | Path, link_names: list[str]) -> np.ndarray:
    """Extract robot link visual meshes in link-local coordinates from xarm_umi.usd."""
    from pxr import Usd, UsdGeom, UsdShade

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise FileNotFoundError(f"Failed to open robot USD: {usd_path}")
    xcache = UsdGeom.XformCache()
    link_to_idx = {name: idx for idx, name in enumerate(link_names)}
    body_prims = {}
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        name = prim.GetName()
        if name in link_to_idx and name not in body_prims:
            body_prims[name] = prim

    parts = []
    for name in link_names:
        bprim = body_prims.get(name)
        if bprim is None:
            continue
        vis = bprim.GetChild("visuals")
        if not vis:
            continue

        # Align the tactile pad front dome with its collision surface.
        col_shift_scale = None
        if name in ("left_tactile_pad", "right_tactile_pad"):
            col_root = bprim.GetChild("collisions")
            if col_root:
                for cp in Usd.PrimRange(col_root, Usd.TraverseInstanceProxies()):
                    if cp.GetName() == "node_STL_BINARY_":
                        tr = sc = None
                        for op in UsdGeom.Xformable(cp).GetOrderedXformOps():
                            op_name = op.GetOpName()
                            if "translate" in op_name:
                                tr = op.Get()
                            elif "scale" in op_name:
                                sc = op.Get()
                        if tr is not None and sc is not None:
                            col_shift_scale = (float(tr[2]), float(sc[2]))
                            break

        m_body_inv = np.linalg.inv(np.array(xcache.GetLocalToWorldTransform(bprim), dtype=np.float64))
        body_idx = link_to_idx[name]
        for prim in Usd.PrimRange(vis, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            fvc = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
            fvi = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
            tris = _triangulate_faces(fvc, fvi)
            flat_idx = tris.ravel()

            m_rel = np.array(xcache.GetLocalToWorldTransform(prim), dtype=np.float64) @ m_body_inv
            pts_b = pts @ m_rel[:3, :3] + m_rel[3, :3]
            p_tri = pts_b[flat_idx]

            nrms_attr = mesh.GetNormalsAttr().Get()
            if nrms_attr is not None:
                nmat = np.linalg.inv(m_rel[:3, :3]).T
                nrms_b = _unit(np.asarray(nrms_attr, dtype=np.float64) @ nmat)
                if len(nrms_b) == len(pts):
                    nrms_tri = nrms_b[flat_idx]
                elif len(nrms_b) == len(flat_idx):
                    nrms_tri = nrms_b
                else:
                    face_n = _unit(np.cross(p_tri[1::3] - p_tri[0::3], p_tri[2::3] - p_tri[0::3]))
                    nrms_tri = np.repeat(face_n, 3, axis=0)
            else:
                face_n = _unit(np.cross(p_tri[1::3] - p_tri[0::3], p_tri[2::3] - p_tri[0::3]))
                nrms_tri = np.repeat(face_n, 3, axis=0)

            if col_shift_scale is not None:
                z_shift, z_scale = col_shift_scale
                back_z = p_tri[:, 2].max() if name == "left_tactile_pad" else p_tri[:, 2].min()
                dome_mask = np.abs(p_tri[:, 2] - back_z) > 1e-4
                p_tri = p_tri.copy()
                p_tri[dome_mask, 2] = z_shift + z_scale * p_tri[dome_mask, 2]
                nrms_tri = nrms_tri.copy()
                nrms_tri[dome_mask, 2] /= z_scale
                nrms_tri[dome_mask] = _unit(nrms_tri[dome_mask])

            n_poly = len(fvc)
            base_mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            poly_colors = np.tile(np.array(_usd_material_color(base_mat), dtype=np.float32), (n_poly, 1))
            for subset in UsdGeom.Subset.GetAllGeomSubsets(mesh):
                smat, _ = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()
                if smat:
                    s_idx = np.asarray(subset.GetIndicesAttr().Get(), dtype=np.int32)
                    poly_colors[s_idx] = _usd_material_color(smat)
            if np.all(fvc == 3):
                face_colors = poly_colors
            else:
                face_colors = np.repeat(poly_colors, fvc - 2, axis=0)
            clipped = face_colors.clip(0.022, 0.99)
            n_tris = len(tris)
            cols = np.hstack(
                [clipped, np.full((n_tris, 1), body_idx, dtype=np.float32), np.zeros((n_tris, 1), dtype=np.float32)]
            )
            parts.append(np.c_[p_tri, nrms_tri, np.repeat(cols, 3, axis=0)])

    if not parts:
        raise RuntimeError(f"No robot visual meshes found in {usd_path}")
    return np.concatenate(parts, axis=0).astype(np.float32)


def _load_prop_geometry(assets_dir: str | Path, n_links: int) -> tuple[np.ndarray, np.ndarray]:
    """Load Rack, Tube, and table meshes for the test-tube scene."""
    from pxr import Usd, UsdGeom

    assets_root = Path(assets_dir)
    prop_spec = {
        "Support": ((0.007, 0.29, 0.62), n_links, 1),
        "Sheet": ((0.012, 0.35, 0.68), n_links + 1, 1),
        "Cap": ((0.98, 0.108, 0.004), n_links + 2, 2),
        "Label": ((0.9, 0.93, 0.925), n_links + 2, 3),
        "Body": ((0.40, 0.68, 0.78), n_links + 2, 4),
    }
    solid_parts = []
    glass = None
    for name in ("Rack", "Tube"):
        usd_file = next(
            (assets_root / name / f"{name}{ext}" for ext in (".usda", ".usdc", ".usd")
             if (assets_root / name / f"{name}{ext}").is_file()),
            None,
        )
        if usd_file is None:
            raise FileNotFoundError(f"Missing {name} USD asset under {assets_root / name}")
        stage = Usd.Stage.Open(str(usd_file))
        if stage is None:
            raise RuntimeError(f"Failed to open prop USD: {usd_file}")
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            key = prim.GetName()
            if key not in prop_spec:
                continue
            mesh = UsdGeom.Mesh(prim)
            xyz = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
            fvc = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
            fvi = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
            faces = _triangulate_faces(fvc, fvi)
            geo = _smooth_mesh(xyz, faces, *prop_spec[key], angle=0.82)
            if key == "Body":
                glass = geo
            else:
                solid_parts.append(geo)

    if glass is None:
        raise RuntimeError(f"Tube USD under {assets_root} is missing the 'Body' mesh")
    table = np.array([[-0.6, -0.8, 0.709], [0.6, -0.8, 0.709], [0.6, 0.8, 0.709], [-0.6, 0.8, 0.709]], dtype=np.float64)
    solid_parts.append(_smooth_mesh(table, np.array([[0, 1, 2], [0, 2, 3]]), (0.883, 0.882, 0.878), n_links + 3, 5))
    return np.concatenate(solid_parts, axis=0).astype(np.float32), glass.astype(np.float32)


class _EGLContext:
    """Headless EGL + OpenGL 3.3 Core context with save/restore isolation."""

    def __init__(self):
        c_void_p = ctypes.c_void_p
        c_int = ctypes.c_int
        c_uint = ctypes.c_uint
        c_char_p = ctypes.c_char_p

        self._egl = ctypes.CDLL("libEGL.so.1")
        self._gl = ctypes.CDLL("libGL.so.1")

        self._egl.eglGetProcAddress.argtypes = [c_char_p]
        self._egl.eglGetProcAddress.restype = c_void_p
        self._egl.eglGetDisplay.argtypes = [c_void_p]
        self._egl.eglGetDisplay.restype = c_void_p
        self._egl.eglInitialize.argtypes = [c_void_p, ctypes.POINTER(c_int), ctypes.POINTER(c_int)]
        self._egl.eglInitialize.restype = c_uint
        self._egl.eglChooseConfig.argtypes = [
            c_void_p, ctypes.POINTER(c_int), ctypes.POINTER(c_void_p), c_int, ctypes.POINTER(c_int),
        ]
        self._egl.eglChooseConfig.restype = c_uint
        self._egl.eglBindAPI.argtypes = [c_uint]
        self._egl.eglBindAPI.restype = c_uint
        self._egl.eglCreateContext.argtypes = [c_void_p, c_void_p, c_void_p, ctypes.POINTER(c_int)]
        self._egl.eglCreateContext.restype = c_void_p
        self._egl.eglCreatePbufferSurface.argtypes = [c_void_p, c_void_p, ctypes.POINTER(c_int)]
        self._egl.eglCreatePbufferSurface.restype = c_void_p
        self._egl.eglMakeCurrent.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p]
        self._egl.eglMakeCurrent.restype = c_uint
        self._egl.eglGetCurrentDisplay.restype = c_void_p
        self._egl.eglGetCurrentSurface.argtypes = [c_int]
        self._egl.eglGetCurrentSurface.restype = c_void_p
        self._egl.eglGetCurrentContext.restype = c_void_p
        self._egl.eglDestroySurface.argtypes = [c_void_p, c_void_p]
        self._egl.eglDestroyContext.argtypes = [c_void_p, c_void_p]
        self._egl.eglTerminate.argtypes = [c_void_p]

        self._gl.glGetString.argtypes = [c_uint]
        self._gl.glGetString.restype = c_char_p

        self._display = None
        self._surface = None
        self._context = None
        self._prev_state = None
        self.renderer_name = ""
        self._create_context()

    def _try_display(self, display) -> tuple[object, object, str] | None:
        c_void_p = ctypes.c_void_p
        c_int = ctypes.c_int
        maj, minv = c_int(), c_int()
        if not display or not self._egl.eglInitialize(display, ctypes.byref(maj), ctypes.byref(minv)):
            return None
        cfg_attribs = (c_int * 15)(
            _EGL_SURFACE_TYPE, _EGL_PBUFFER_BIT,
            _EGL_RED_SIZE, 8,
            _EGL_GREEN_SIZE, 8,
            _EGL_BLUE_SIZE, 8,
            _EGL_DEPTH_SIZE, 24,
            _EGL_RENDERABLE_TYPE, _EGL_OPENGL_BIT,
            _EGL_NONE,
        )
        cfg = c_void_p()
        ncfg = c_int(0)
        if not self._egl.eglChooseConfig(display, cfg_attribs, ctypes.byref(cfg), 1, ctypes.byref(ncfg)) or ncfg.value < 1:
            self._egl.eglTerminate(display)
            return None
        if not self._egl.eglBindAPI(_EGL_OPENGL_API):
            self._egl.eglTerminate(display)
            return None
        ctx_attribs = (c_int * 7)(
            _EGL_CONTEXT_MAJOR_VERSION, 3,
            _EGL_CONTEXT_MINOR_VERSION, 3,
            _EGL_CONTEXT_OPENGL_PROFILE_MASK, _EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
            _EGL_NONE,
        )
        ctx = self._egl.eglCreateContext(display, cfg, None, ctx_attribs)
        surf = self._egl.eglCreatePbufferSurface(display, cfg, (c_int * 5)(_EGL_WIDTH, 1, _EGL_HEIGHT, 1, _EGL_NONE))
        if not ctx or not surf:
            if surf:
                self._egl.eglDestroySurface(display, surf)
            if ctx:
                self._egl.eglDestroyContext(display, ctx)
            self._egl.eglTerminate(display)
            return None

        prev = self._save_current()
        try:
            if not self._egl.eglMakeCurrent(display, surf, surf, ctx):
                self._egl.eglDestroySurface(display, surf)
                self._egl.eglDestroyContext(display, ctx)
                self._egl.eglTerminate(display)
                return None
            raw = self._gl.glGetString(_GL_RENDERER)
            name = raw.decode("utf-8", errors="replace") if raw else ""
        finally:
            self._restore_current(prev, fallback_display=display)
        return surf, ctx, name

    def _create_context(self) -> None:
        c_void_p = ctypes.c_void_p
        c_int = ctypes.c_int
        c_uint = ctypes.c_uint

        candidates = []
        q_ptr = self._egl.eglGetProcAddress(b"eglQueryDevicesEXT")
        p_ptr = self._egl.eglGetProcAddress(b"eglGetPlatformDisplayEXT")
        if q_ptr and p_ptr:
            query_devices = ctypes.CFUNCTYPE(c_uint, c_int, ctypes.POINTER(c_void_p), ctypes.POINTER(c_int))(q_ptr)
            get_platform = ctypes.CFUNCTYPE(c_void_p, c_uint, c_void_p, ctypes.POINTER(c_int))(p_ptr)
            devices = (c_void_p * 32)()
            num = c_int(0)
            if query_devices(32, devices, ctypes.byref(num)) and num.value > 0:
                env_idx = os.getenv("TACO_EGL_DEVICE_INDEX")
                if env_idx is not None and env_idx.strip() != "":
                    order = [int(env_idx)]
                else:
                    order = list(range(num.value))
                for idx in order:
                    if 0 <= idx < num.value:
                        candidates.append(get_platform(_EGL_PLATFORM_DEVICE_EXT, devices[idx], None))

        fallback_soft = None
        for dpy in candidates:
            res = self._try_display(dpy)
            if res is None:
                continue
            surf, ctx, name = res
            lower = name.lower()
            is_soft = any(tok in lower for tok in ("llvmpipe", "softpipe", "swrast"))
            if not is_soft:
                if fallback_soft is not None:
                    self._destroy_tuple(*fallback_soft)
                self._display, self._surface, self._context, self.renderer_name = dpy, surf, ctx, name
                return
            if fallback_soft is None:
                fallback_soft = (dpy, surf, ctx, name)
            else:
                self._destroy_tuple(dpy, surf, ctx)

        if fallback_soft is not None:
            self._display, self._surface, self._context, self.renderer_name = fallback_soft
            return

        default_dpy = self._egl.eglGetDisplay(None)
        res = self._try_display(default_dpy)
        if res is None:
            raise RuntimeError("Failed to initialize headless EGL OpenGL 3.3 Core context.")
        self._display, self._surface, self._context, self.renderer_name = default_dpy, *res

    def _destroy_tuple(self, dpy, surf, ctx, *_rest) -> None:
        if dpy and surf:
            self._egl.eglDestroySurface(dpy, surf)
        if dpy and ctx:
            self._egl.eglDestroyContext(dpy, ctx)
        if dpy:
            self._egl.eglTerminate(dpy)

    def _save_current(self):
        return (
            self._egl.eglGetCurrentDisplay(),
            self._egl.eglGetCurrentSurface(_EGL_DRAW),
            self._egl.eglGetCurrentSurface(_EGL_READ),
            self._egl.eglGetCurrentContext(),
        )

    def _restore_current(self, prev, fallback_display=None) -> None:
        prev_dpy, prev_draw, prev_read, prev_ctx = prev
        if prev_dpy and prev_ctx:
            self._egl.eglMakeCurrent(prev_dpy, prev_draw, prev_read, prev_ctx)
        else:
            dpy = fallback_display or self._display
            if dpy:
                self._egl.eglMakeCurrent(dpy, None, None, None)

    def proc(self, name: str, restype, *argtypes):
        ptr = self._egl.eglGetProcAddress(name.encode("ascii"))
        if ptr:
            return ctypes.CFUNCTYPE(restype, *argtypes)(ptr)
        fn = getattr(self._gl, name)
        fn.restype = restype
        fn.argtypes = list(argtypes)
        return fn

    def __enter__(self):
        self._prev_state = self._save_current()
        if not self._egl.eglMakeCurrent(self._display, self._surface, self._surface, self._context):
            raise RuntimeError("eglMakeCurrent failed for tube OpenGL renderer.")
        return self

    def __exit__(self, exc_type, exc, tb):
        prev = self._prev_state
        self._prev_state = None
        if prev is not None:
            self._restore_current(prev)

    def close(self) -> None:
        if self._display is not None:
            self._destroy_tuple(self._display, self._surface, self._context)
            self._display = self._surface = self._context = None


class TubeRenderer:
    """Offscreen OpenGL renderer for the xArm UMI test-tube scene."""

    def __init__(self, robot_usd_path: str | Path, assets_dir: str | Path, link_names: Sequence[str]):
        self.link_names = list(link_names)
        if len(self.link_names) + 4 > 20:
            raise ValueError(f"Expected at most 16 robot links for world[20], got {len(self.link_names)}")
        self._link7_idx = self.link_names.index("link7")
        self._closed = False
        self._last_shadow_key: bytes | None = None
        self._fbos: dict[tuple[int, int], tuple[int, int, int, np.ndarray]] = {}

        robot_geo = _load_robot_geometry(robot_usd_path, self.link_names)
        prop_geo, glass_geo = _load_prop_geometry(assets_dir, len(self.link_names))
        solid_geo = np.concatenate([robot_geo, prop_geo], axis=0).astype(np.float32)
        caster_geo = solid_geo[solid_geo[:, -1] != 5][:, [0, 1, 2, 9]].astype(np.float32)

        self._egl = _EGLContext()
        with self._egl:
            self._bind_gl_functions()
            self._prog = self._compile_program(_VERT_SHADER, _FRAG_SHADER)
            self._sprog = self._compile_program(_SHADOW_VERT, _SHADOW_FRAG)
            layout_full = (("p", 3), ("normal", 3), ("col", 3), ("joint", 1), ("kind", 1))
            self._solid_vao, self._solid_vbo, self._solid_n = self._create_vao(self._prog, solid_geo, layout_full)
            self._glass_vao, self._glass_vbo, self._glass_n = self._create_vao(self._prog, glass_geo, layout_full)
            self._cast_vao, self._cast_vbo, self._cast_n = self._create_vao(
                self._sprog, caster_geo, (("p", 3), ("joint", 1))
            )

            # 2048x2048 PCF shadow map
            dep = ctypes.c_uint()
            self._glGenTextures(1, ctypes.byref(dep))
            self._dep_tex = dep.value
            self._glBindTexture(_GL_TEXTURE_2D, self._dep_tex)
            self._glTexImage2D(_GL_TEXTURE_2D, 0, _GL_DEPTH_COMPONENT24, 2048, 2048, 0, _GL_DEPTH_COMPONENT, _GL_FLOAT, None)
            self._glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_MIN_FILTER, _GL_LINEAR)
            self._glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_MAG_FILTER, _GL_LINEAR)
            self._glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_WRAP_S, _GL_CLAMP_TO_EDGE)
            self._glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_WRAP_T, _GL_CLAMP_TO_EDGE)
            self._glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_COMPARE_MODE, _GL_COMPARE_REF_TO_TEXTURE)
            self._glTexParameteri(_GL_TEXTURE_2D, _GL_TEXTURE_COMPARE_FUNC, _GL_LEQUAL)

            smap = ctypes.c_uint()
            self._glGenFramebuffers(1, ctypes.byref(smap))
            self._smap = smap.value
            self._glBindFramebuffer(_GL_FRAMEBUFFER, self._smap)
            self._glFramebufferTexture2D(_GL_FRAMEBUFFER, _GL_DEPTH_ATTACHMENT, _GL_TEXTURE_2D, self._dep_tex, 0)
            self._glDrawBuffer(0)
            self._glReadBuffer(0)
            if self._glCheckFramebufferStatus(_GL_FRAMEBUFFER) != _GL_FRAMEBUFFER_COMPLETE:
                raise RuntimeError("Tube OpenGL renderer shadow framebuffer is incomplete.")

            light = _unit(np.array([0.50, -0.40, 1.0], dtype=np.float64))
            center = np.array([-0.06, 0.06, 0.80], dtype=np.float64)
            sun = np.ascontiguousarray(
                (np.diag([2.2, 2.2, -0.81, 1.0]) @ _look_at(center, center - light)).T, dtype=np.float32
            )

            self._glUseProgram(self._prog)
            self._glUniform3f(self._glGetUniformLocation(self._prog, b"light"), float(light[0]), float(light[1]), float(light[2]))
            self._glUniformMatrix4fv(self._glGetUniformLocation(self._prog, b"sun"), 1, 0, sun.ctypes.data)
            self._glUniform1i(self._glGetUniformLocation(self._prog, b"depth"), 0)

            self._glUseProgram(self._sprog)
            self._glUniformMatrix4fv(self._glGetUniformLocation(self._sprog, b"sun"), 1, 0, sun.ctypes.data)

            self._u_world_p = self._glGetUniformLocation(self._prog, b"world")
            self._u_world_s = self._glGetUniformLocation(self._sprog, b"world")
            self._u_vp = self._glGetUniformLocation(self._prog, b"vp")
            self._u_eye = self._glGetUniformLocation(self._prog, b"eye")

            self._glEnable(_GL_DEPTH_TEST)
            self._glBlendFunc(_GL_SRC_ALPHA, _GL_ONE_MINUS_SRC_ALPHA)

    def _bind_gl_functions(self) -> None:
        c_void_p = ctypes.c_void_p
        c_int = ctypes.c_int
        c_uint = ctypes.c_uint
        c_ubyte = ctypes.c_ubyte
        c_char_p = ctypes.c_char_p
        c_float = ctypes.c_float
        c_ssize_t = ctypes.c_ssize_t
        p = self._egl.proc

        self._glCreateShader = p("glCreateShader", c_uint, c_uint)
        self._glShaderSource = p("glShaderSource", None, c_uint, c_int, ctypes.POINTER(c_char_p), ctypes.POINTER(c_int))
        self._glCompileShader = p("glCompileShader", None, c_uint)
        self._glGetShaderiv = p("glGetShaderiv", None, c_uint, c_uint, ctypes.POINTER(c_int))
        self._glGetShaderInfoLog = p("glGetShaderInfoLog", None, c_uint, c_int, ctypes.POINTER(c_int), c_char_p)
        self._glCreateProgram = p("glCreateProgram", c_uint)
        self._glAttachShader = p("glAttachShader", None, c_uint, c_uint)
        self._glLinkProgram = p("glLinkProgram", None, c_uint)
        self._glGetProgramiv = p("glGetProgramiv", None, c_uint, c_uint, ctypes.POINTER(c_int))
        self._glGetProgramInfoLog = p("glGetProgramInfoLog", None, c_uint, c_int, ctypes.POINTER(c_int), c_char_p)
        self._glDeleteShader = p("glDeleteShader", None, c_uint)
        self._glDeleteProgram = p("glDeleteProgram", None, c_uint)
        self._glUseProgram = p("glUseProgram", None, c_uint)
        self._glGetUniformLocation = p("glGetUniformLocation", c_int, c_uint, c_char_p)
        self._glGetAttribLocation = p("glGetAttribLocation", c_int, c_uint, c_char_p)
        self._glUniformMatrix4fv = p("glUniformMatrix4fv", None, c_int, c_int, c_ubyte, c_void_p)
        self._glUniform3f = p("glUniform3f", None, c_int, c_float, c_float, c_float)
        self._glUniform1i = p("glUniform1i", None, c_int, c_int)
        self._glGenVertexArrays = p("glGenVertexArrays", None, c_int, ctypes.POINTER(c_uint))
        self._glDeleteVertexArrays = p("glDeleteVertexArrays", None, c_int, ctypes.POINTER(c_uint))
        self._glBindVertexArray = p("glBindVertexArray", None, c_uint)
        self._glGenBuffers = p("glGenBuffers", None, c_int, ctypes.POINTER(c_uint))
        self._glDeleteBuffers = p("glDeleteBuffers", None, c_int, ctypes.POINTER(c_uint))
        self._glBindBuffer = p("glBindBuffer", None, c_uint, c_uint)
        self._glBufferData = p("glBufferData", None, c_uint, c_ssize_t, c_void_p, c_uint)
        self._glEnableVertexAttribArray = p("glEnableVertexAttribArray", None, c_uint)
        self._glVertexAttribPointer = p("glVertexAttribPointer", None, c_uint, c_int, c_uint, c_ubyte, c_int, c_void_p)
        self._glGenTextures = p("glGenTextures", None, c_int, ctypes.POINTER(c_uint))
        self._glDeleteTextures = p("glDeleteTextures", None, c_int, ctypes.POINTER(c_uint))
        self._glActiveTexture = p("glActiveTexture", None, c_uint)
        self._glBindTexture = p("glBindTexture", None, c_uint, c_uint)
        self._glTexImage2D = p("glTexImage2D", None, c_uint, c_int, c_int, c_int, c_int, c_int, c_uint, c_uint, c_void_p)
        self._glTexParameteri = p("glTexParameteri", None, c_uint, c_uint, c_int)
        self._glGenFramebuffers = p("glGenFramebuffers", None, c_int, ctypes.POINTER(c_uint))
        self._glDeleteFramebuffers = p("glDeleteFramebuffers", None, c_int, ctypes.POINTER(c_uint))
        self._glBindFramebuffer = p("glBindFramebuffer", None, c_uint, c_uint)
        self._glFramebufferTexture2D = p("glFramebufferTexture2D", None, c_uint, c_uint, c_uint, c_uint, c_int)
        self._glDrawBuffer = p("glDrawBuffer", None, c_uint)
        self._glReadBuffer = p("glReadBuffer", None, c_uint)
        self._glGenRenderbuffers = p("glGenRenderbuffers", None, c_int, ctypes.POINTER(c_uint))
        self._glDeleteRenderbuffers = p("glDeleteRenderbuffers", None, c_int, ctypes.POINTER(c_uint))
        self._glBindRenderbuffer = p("glBindRenderbuffer", None, c_uint, c_uint)
        self._glRenderbufferStorage = p("glRenderbufferStorage", None, c_uint, c_uint, c_int, c_int)
        self._glFramebufferRenderbuffer = p("glFramebufferRenderbuffer", None, c_uint, c_uint, c_uint, c_uint)
        self._glCheckFramebufferStatus = p("glCheckFramebufferStatus", c_uint, c_uint)
        self._glViewport = p("glViewport", None, c_int, c_int, c_int, c_int)
        self._glClearColor = p("glClearColor", None, c_float, c_float, c_float, c_float)
        self._glClear = p("glClear", None, c_uint)
        self._glEnable = p("glEnable", None, c_uint)
        self._glDisable = p("glDisable", None, c_uint)
        self._glBlendFunc = p("glBlendFunc", None, c_uint, c_uint)
        self._glCullFace = p("glCullFace", None, c_uint)
        self._glDrawArrays = p("glDrawArrays", None, c_uint, c_int, c_int)
        self._glPixelStorei = p("glPixelStorei", None, c_uint, c_int)
        self._glReadPixels = p("glReadPixels", None, c_int, c_int, c_int, c_int, c_uint, c_uint, c_void_p)

    def _compile_program(self, vs_src: bytes, fs_src: bytes) -> int:
        def compile_shader(stage: int, src: bytes) -> int:
            shader = self._glCreateShader(stage)
            ptr = ctypes.c_char_p(src)
            self._glShaderSource(shader, 1, ctypes.byref(ptr), None)
            self._glCompileShader(shader)
            ok = ctypes.c_int(0)
            self._glGetShaderiv(shader, _GL_COMPILE_STATUS, ctypes.byref(ok))
            if not ok.value:
                log = ctypes.create_string_buffer(4096)
                self._glGetShaderInfoLog(shader, 4096, None, log)
                raise RuntimeError(f"Shader compile error: {log.value.decode('utf-8', errors='replace')}")
            return shader

        vs = compile_shader(_GL_VERTEX_SHADER, vs_src)
        fs = compile_shader(_GL_FRAGMENT_SHADER, fs_src)
        prog = self._glCreateProgram()
        self._glAttachShader(prog, vs)
        self._glAttachShader(prog, fs)
        self._glLinkProgram(prog)
        ok = ctypes.c_int(0)
        self._glGetProgramiv(prog, _GL_LINK_STATUS, ctypes.byref(ok))
        if not ok.value:
            log = ctypes.create_string_buffer(4096)
            self._glGetProgramInfoLog(prog, 4096, None, log)
            raise RuntimeError(f"Program link error: {log.value.decode('utf-8', errors='replace')}")
        self._glDeleteShader(vs)
        self._glDeleteShader(fs)
        return prog

    def _create_vao(self, prog: int, arr: np.ndarray, layout: Sequence[tuple[str, int]]) -> tuple[int, int, int]:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        vao = ctypes.c_uint()
        vbo = ctypes.c_uint()
        self._glGenVertexArrays(1, ctypes.byref(vao))
        self._glBindVertexArray(vao.value)
        self._glGenBuffers(1, ctypes.byref(vbo))
        self._glBindBuffer(_GL_ARRAY_BUFFER, vbo.value)
        self._glBufferData(_GL_ARRAY_BUFFER, arr.nbytes, arr.ctypes.data, _GL_STATIC_DRAW)
        stride = arr.shape[1] * 4
        offset = 0
        for name, count in layout:
            loc = self._glGetAttribLocation(prog, name.encode("ascii"))
            if loc >= 0:
                self._glEnableVertexAttribArray(loc)
                self._glVertexAttribPointer(loc, count, _GL_FLOAT, 0, stride, ctypes.c_void_p(offset))
            offset += count * 4
        self._glBindVertexArray(0)
        return vao.value, vbo.value, len(arr)

    def _get_color_fbo(self, width: int, height: int) -> tuple[int, np.ndarray]:
        key = (width, height)
        if key not in self._fbos:
            fbo = ctypes.c_uint()
            crb = ctypes.c_uint()
            drb = ctypes.c_uint()
            self._glGenFramebuffers(1, ctypes.byref(fbo))
            self._glBindFramebuffer(_GL_FRAMEBUFFER, fbo.value)
            self._glGenRenderbuffers(1, ctypes.byref(crb))
            self._glBindRenderbuffer(_GL_RENDERBUFFER, crb.value)
            self._glRenderbufferStorage(_GL_RENDERBUFFER, _GL_RGBA8, width, height)
            self._glFramebufferRenderbuffer(_GL_FRAMEBUFFER, _GL_COLOR_ATTACHMENT0, _GL_RENDERBUFFER, crb.value)
            self._glGenRenderbuffers(1, ctypes.byref(drb))
            self._glBindRenderbuffer(_GL_RENDERBUFFER, drb.value)
            self._glRenderbufferStorage(_GL_RENDERBUFFER, _GL_DEPTH_COMPONENT24, width, height)
            self._glFramebufferRenderbuffer(_GL_FRAMEBUFFER, _GL_DEPTH_ATTACHMENT, _GL_RENDERBUFFER, drb.value)
            if self._glCheckFramebufferStatus(_GL_FRAMEBUFFER) != _GL_FRAMEBUFFER_COMPLETE:
                raise RuntimeError(f"Tube OpenGL renderer color framebuffer {width}x{height} is incomplete.")
            buf = np.empty((height, width, 3), dtype=np.uint8)
            self._fbos[key] = (fbo.value, crb.value, drb.value, buf)
        fbo_id, _crb, _drb, buf = self._fbos[key]
        return fbo_id, buf

    def _extract_models(self, scene, env_id: int) -> np.ndarray:
        """Read live env-local transforms for robot links, rack, rack_deck, and tube."""
        origin = scene.env_origins[env_id].detach().cpu().numpy().astype(np.float64)

        robot = scene["robot"]
        if getattr(robot, "root_physx_view", None) is not None:
            links_raw = robot.root_physx_view.get_link_transforms()[env_id].detach().cpu().numpy().astype(np.float64)
            # PhysX returns (x, y, z, qx, qy, qz, qw)
            link_pos = links_raw[:, :3] - origin
            link_quat_xyzw = links_raw[:, 3:7]
        else:
            links_raw = robot.data.body_link_state_w[env_id, :, :7].detach().cpu().numpy().astype(np.float64)
            link_pos = links_raw[:, :3] - origin
            link_quat_xyzw = links_raw[:, [4, 5, 6, 3]]

        def rigid_pose_xyzw(asset_name: str):
            obj = scene[asset_name]
            if getattr(obj, "root_physx_view", None) is not None:
                raw = obj.root_physx_view.get_transforms()[env_id].detach().cpu().numpy().astype(np.float64)
                return raw[:3] - origin, raw[3:7]
            raw = obj.data.root_pose_w[env_id].detach().cpu().numpy().astype(np.float64)
            return raw[:3] - origin, raw[[4, 5, 6, 3]]

        rack_pos, rack_q = rigid_pose_xyzw("rack")
        if "rack_deck" in scene.keys():
            deck_pos, deck_q = rigid_pose_xyzw("rack_deck")
        else:
            deck_pos, deck_q = rack_pos, rack_q
        tube_pos, tube_q = rigid_pose_xyzw("tube")

        n = len(self.link_names)
        pos_all = np.vstack([link_pos, rack_pos[None], deck_pos[None], tube_pos[None]])
        quat_all = np.vstack([link_quat_xyzw, rack_q[None], deck_q[None], tube_q[None]])

        models = np.tile(np.eye(4, dtype=np.float32), (20, 1, 1))
        models[: n + 3, :3, 3] = pos_all.astype(np.float32)
        models[: n + 3, :3, :3] = Rotation.from_quat(quat_all).as_matrix().astype(np.float32)
        return models

    def render_camera(self, scene, env_id: int, cam_cfg, view_name: str, aa: int = 2) -> np.ndarray:
        """Render one RGB uint8 frame (H, W, 3) for ``agentview`` or ``eye_in_hand``."""
        models = self._extract_models(scene, env_id)
        m_col = np.ascontiguousarray(models.swapaxes(-1, -2), dtype=np.float32)
        shadow_key = m_col.tobytes()

        w = int(cam_cfg.width)
        h = int(cam_cfg.height)
        f = 2.0 * float(cam_cfg.spawn.focal_length) / float(cam_cfg.spawn.horizontal_aperture)
        off_pos = np.asarray(cam_cfg.offset.pos, dtype=np.float64)
        q_wxyz = np.asarray(cam_cfg.offset.rot, dtype=np.float64)
        off_rot = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix()

        if view_name == "agentview":
            eye = off_pos
            rot = off_rot
            near, far = 0.024, 4.0
        elif view_name == "eye_in_hand":
            link_from_cam = np.eye(4, dtype=np.float64)
            link_from_cam[:3, :3] = off_rot
            link_from_cam[:3, 3] = off_pos
            pose = models[self._link7_idx].astype(np.float64) @ link_from_cam
            eye = pose[:3, 3]
            rot = pose[:3, :3]
            near, far = float(cam_cfg.spawn.clipping_range[0]), float(cam_cfg.spawn.clipping_range[1])
        else:
            raise ValueError(f"Unsupported tube camera view: {view_name!r}")

        vp = np.ascontiguousarray((_perspective(w / h, f, near=near, far=far) @ _viewmat(rot.T, eye)).T, dtype=np.float32)
        render_w, render_h = w * aa, h * aa

        with self._egl:
            if shadow_key != self._last_shadow_key:
                self._glUseProgram(self._prog)
                self._glUniformMatrix4fv(self._u_world_p, 20, 0, m_col.ctypes.data)
                self._glUseProgram(self._sprog)
                self._glUniformMatrix4fv(self._u_world_s, 20, 0, m_col.ctypes.data)
                self._glBindFramebuffer(_GL_FRAMEBUFFER, self._smap)
                self._glViewport(0, 0, 2048, 2048)
                self._glClear(_GL_DEPTH_BUFFER_BIT)
                self._glBindVertexArray(self._cast_vao)
                self._glDrawArrays(_GL_TRIANGLES, 0, self._cast_n)
                self._last_shadow_key = shadow_key

            fbo_id, buf = self._get_color_fbo(render_w, render_h)
            self._glBindFramebuffer(_GL_FRAMEBUFFER, fbo_id)
            self._glViewport(0, 0, render_w, render_h)
            self._glClearColor(0.018, 0.023, 0.03, 1.0)
            self._glClear(_GL_COLOR_BUFFER_BIT | _GL_DEPTH_BUFFER_BIT)

            self._glUseProgram(self._prog)
            self._glUniformMatrix4fv(self._u_vp, 1, 0, vp.ctypes.data)
            self._glUniform3f(self._u_eye, float(eye[0]), float(eye[1]), float(eye[2]))
            self._glActiveTexture(_GL_TEXTURE0)
            self._glBindTexture(_GL_TEXTURE_2D, self._dep_tex)

            self._glBindVertexArray(self._solid_vao)
            self._glDrawArrays(_GL_TRIANGLES, 0, self._solid_n)

            self._glEnable(_GL_BLEND)
            self._glEnable(_GL_CULL_FACE)
            try:
                self._glCullFace(_GL_FRONT)
                self._glBindVertexArray(self._glass_vao)
                self._glDrawArrays(_GL_TRIANGLES, 0, self._glass_n)
                self._glCullFace(_GL_BACK)
                self._glDrawArrays(_GL_TRIANGLES, 0, self._glass_n)
            finally:
                self._glDisable(_GL_BLEND)
                self._glDisable(_GL_CULL_FACE)

            self._glPixelStorei(_GL_PACK_ALIGNMENT, 1)
            self._glReadPixels(0, 0, render_w, render_h, _GL_RGB, _GL_UNSIGNED_BYTE, buf.ctypes.data)

        flipped = buf[::-1]
        if aa != 1:
            return cv2.resize(flipped, (w, h), interpolation=cv2.INTER_AREA)
        return flipped.copy()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            with self._egl:
                for fbo_id, crb, drb, _buf in self._fbos.values():
                    self._glDeleteFramebuffers(1, ctypes.byref(ctypes.c_uint(fbo_id)))
                    self._glDeleteRenderbuffers(1, ctypes.byref(ctypes.c_uint(crb)))
                    self._glDeleteRenderbuffers(1, ctypes.byref(ctypes.c_uint(drb)))
                self._fbos.clear()
                self._glDeleteFramebuffers(1, ctypes.byref(ctypes.c_uint(self._smap)))
                self._glDeleteTextures(1, ctypes.byref(ctypes.c_uint(self._dep_tex)))
                for vao, vbo in (
                    (self._solid_vao, self._solid_vbo),
                    (self._glass_vao, self._glass_vbo),
                    (self._cast_vao, self._cast_vbo),
                ):
                    self._glDeleteVertexArrays(1, ctypes.byref(ctypes.c_uint(vao)))
                    self._glDeleteBuffers(1, ctypes.byref(ctypes.c_uint(vbo)))
                self._glDeleteProgram(self._prog)
                self._glDeleteProgram(self._sprog)
        except Exception:
            pass
        finally:
            self._egl.close()


class TubeCamera(TiledCamera):
    """TiledCamera whose RGB output is rendered by the test-tube OpenGL renderer."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self._tube_renderer: TubeRenderer | None = None
        self._tube_scene = None
        self._tube_view_name: str | None = None

    def attach_tube_renderer(self, renderer: TubeRenderer, scene, view_name: str) -> None:
        self._tube_renderer = renderer
        self._tube_scene = scene
        self._tube_view_name = view_name
        if self._is_initialized:
            self._is_outdated[:] = True

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        super()._update_buffers_impl(env_ids)
        if self._tube_renderer is None or self._tube_scene is None or self._tube_view_name is None:
            return
        rgba_buf = self._data.output.get("rgba")
        if rgba_buf is None:
            return

        if isinstance(env_ids, slice):
            indices = range(*env_ids.indices(self._num_envs))
        elif isinstance(env_ids, torch.Tensor):
            indices = [int(i) for i in env_ids.detach().cpu().tolist()]
        else:
            indices = [int(i) for i in env_ids]

        for env_id in indices:
            rgb = self._tube_renderer.render_camera(self._tube_scene, env_id, self.cfg, self._tube_view_name)
            rgba_buf[env_id, :, :, :3] = torch.from_numpy(rgb).to(device=rgba_buf.device, dtype=torch.uint8)
            rgba_buf[env_id, :, :, 3] = 255
        if "rgb" in self.cfg.data_types:
            self._data.output["rgb"] = rgba_buf[..., :3]


class RealPlusTubeRLEnv(ManagerBasedRLEnv):
    """ManagerBasedRLEnv that binds the shared OpenGL renderer for the test-tube scene."""

    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        self._tube_renderer: TubeRenderer | None = None
        super().__init__(cfg, render_mode=render_mode, **kwargs)

        rw_cfg = getattr(self.cfg, "realworld_config", None)
        if not (rw_cfg is not None and getattr(rw_cfg, "is_tube", False)):
            return

        cam_views: list[tuple[str, TubeCamera]] = []
        for view_name in ("agentview", "eye_in_hand"):
            sensor = self.scene.sensors.get(f"{view_name}_cam")
            if isinstance(sensor, TubeCamera):
                cam_views.append((view_name, sensor))
        if not cam_views:
            return

        renderer = TubeRenderer(
            robot_usd_path=self.cfg.scene.robot.spawn.usd_path,
            assets_dir=rw_cfg.assets_dir,
            link_names=list(self.scene["robot"].body_names),
        )
        self._tube_renderer = renderer
        for view_name, sensor in cam_views:
            sensor.attach_tube_renderer(renderer, self.scene, view_name)
        print(
            f"[TubeCamera] OpenGL renderer active ({renderer._egl.renderer_name}) "
            f"for {', '.join(name for name, _ in cam_views)}.",
            flush=True,
        )

    def close(self):
        if getattr(self, "_tube_renderer", None) is not None:
            self._tube_renderer.close()
            self._tube_renderer = None
        super().close()
