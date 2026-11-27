---
name: taberox-build-replay-scene
description: 为 Tabero X 回放配置场景，手调任务物体比例和摆放，设置质量和接触摩擦，导入扫描刚体或 URDF，匹配相机。
---

# 构建回放场景

从仓库根目录打开 `benchmarks/datasets/realworld/config/<task-suite>.json`。加载器将共享的 `scene` 与选中 task 的同名字段合并，task 的字段优先。改场景时可把配置复制到工作目录，用 `REALWORLD_CONFIG_DIR` 指向该目录后再启动 Isaac。

## Seed3D 或扫描刚体

1. 保留原始导出，将 OBJ/GLB 等交换格式和纹理导入 USD。核对坐标轴、pivot 和碰撞面。物体加载器依次寻找 `assets/USD/<type>/<type>.usda`、同名 `.usdc` 和 `.usd`。资产工作副本可用 `REALWORLD_ASSETS_DATA_DIR` 指定；保留场景所需的其他物体、被引用文件和纹理。
2. 在 JSON 里手调 `scale: [sx, sy, sz]`。例如 `pick_and_place.json` 的 `scene.objects.target_object_2` 是可口可乐，比例为 `[0.06, 0.0704, 0.06]`。从第三视角和腕部视角对照实物和夹爪净空，必要时单独改一个轴。
3. 沿对象的 `initial_region` 找到对应 `scene.regions`。可口可乐使用 `main_table_target_object_region_coca_cola.pose_range`。手调 `x/y/z`（米）和 `roll/pitch/yaw`（弧度）；同一轴两端相等会固定该轴的复位值。先放稳，再用同一段接近、闭合、抬起和放下的回放微调。
4. 新物体要参与左右指垫的 FOTS marker 跟踪时，把对象名称加入 `tactile_targets`。缺省时加载器使用 `obj_of_interest`。要在生成对象时启用接触传感器，则加入 `targets`。

### 替换已有物体或篮子

保留 `scene.objects` 的对象键时，可以在同一任务里对比新旧资产。例如 task 2 和 3 都抓 `target_object_2`。将新 USD 放入对应 `type` 的资产目录，再手调这一项的 `scale` 与 `initial_region`。如果改了对象键，跟着更新 task 的 `object_name`、`goals[].ref_obj/target`，以及引用旧键的 `targets`、`tactile_targets` 和 `unchanged_objects`。复用旧轨迹时从原轨迹的接近、闭合、抬起三个位置看抓取净空。

换篮子或改变篮子比例后，在篮子局部坐标的实际内壁之间重新量 `placement_xy_bounds: [[x_min, y_min], [x_max, y_max]]`，单位为最终缩放后的米。物体和篮子根节点的高度差还要满足任务的 `height_threshold` 与 `height_diff` 设置。用一次放入篮内、一次靠近外壁的回放检查成功判定。

### 质量和摩擦改在哪里

| 参数 | 配置位置 |
|---|---|
| 扫描物体质量 | 对象 USDA 的刚体根 prim 上，`PhysicsMassAPI` 的 `physics:mass`。可口可乐为 `assets/USD/Coca-Cola/Coca-Cola.usda` 的 `/Coca_Cola`，当前 0.20 kg。 |
| 盒体、圆柱体质量和几何 | 任务 JSON 对象的 `mass`，盒体尺寸用 `size`，圆柱体用 `radius` 和 `height`。加载器还读取 `contact_offset` 和 `rest_offset`。 |
| 物体表面摩擦 | 在对象 USDA 新建带 `PhysicsMaterialAPI` 的材质，设置 `physics:staticFriction` 和 `physics:dynamicFriction`，通过 `material:binding:physics` 绑定碰撞 mesh。当前可口可乐没有单独的物理摩擦材质。 |
| 左右指垫摩擦 | `source/tac_manip/tac_manip/assets/data/Robots/xarm_umi/tacumi_from_dae.usd` 的 `/tacumi/PhysicsMaterial_GelPad`。整机 `xarm_umi.usd` 引用它，左右 pad 的碰撞 mesh 共用这一材质。当前静摩擦 0.1、动摩擦 0.2。 |

抓起后滑落时，先确认左右 pad 都碰到了物体。物体偏重可以小幅降低质量。有双侧接触仍滑动时，保持同一组夹爪 PD，分别试调物体或指垫的静、动摩擦。用同一条轨迹比较抬起后的物体位移和双侧力。例如在同一条 task 2 可乐轨迹上，0.20 kg 的物体成功入篮，仅把质量改为 2.00 kg 后物体留在起始位置附近。夹爪参数见[回放力度配置](../taberox-run-replay/SKILL.md#firmgentle-夹爪配置)。

### 为扫描物体生成物理 overlay

下面用独立的 OpenUSD 环境处理 cup 工作副本，在源 USDC 旁生成 USDA。已有能导入 `pxr` 的 Python 环境可直接运行生成器。

```bash
ASSET_WORK=$(mktemp -d)
python -m venv "$ASSET_WORK/usd-env"
"$ASSET_WORK/usd-env/bin/python" -m pip install usd-core
cp -R assets/USD/cup "$ASSET_WORK/"
"$ASSET_WORK/usd-env/bin/python" scripts/tools/assets/generate_realworld_object_overlay.py \
  --asset-dir "$ASSET_WORK/cup" --usdc-name cup.usdc \
  --approximation convexDecomposition --force
```

`--force` 替换工作副本里已有的 overlay。工具使用源 stage 的 `defaultPrim`，默认只给其下第一个 mesh 加 collider；多部件物体需检查实际 mesh，可用 `--mesh-path` 选择。生成器添加 `PhysicsMassAPI`，具体质量须另写 `physics:mass`。纹理路径默认尝试修复；`--no-fix-textures` 保留源路径。近似名称区分大小写，常用 `convexDecomposition` 或 `convexHull`。

## proj09 关节机器人

发布资产提供 `xarm_umi.usd` 整机和 `tacumi_from_dae.usd` 子资产，回放可直接使用。重新导入需要另备 proj09 的原始 URDF 与它引用的 DAE/STL。把 `PROJ09_URDF` 设为该 URDF 的路径，输出到新目录。

```bash
USD_WORK=$(mktemp -d)
python scripts/tools/assets/convert_urdf_to_usd.py \
  --profile proj09 "${PROJ09_URDF:?请先设置原始 URDF 路径}" "$USD_WORK/tacumi_from_dae.usd" \
  --collision-mesh-format stl --color-mode dae --headless
```

`stl` 保留 URDF 的碰撞 mesh 引用，`dae` 从可用的 DAE 材质提取颜色。随输出保留 `configuration/` 引用层。检查关节、limits、drives 和 mimic，再用整机加载子资产。

- 初次导入时，大多数 link 和左右手指用 `convexDecomposition`，`left/right_xense_case` 和 `left/right_tactile_pad` 在子资产中用 `none` 保留三角网格。对实际碰撞 mesh 检查 `PhysicsCollisionAPI`、`PhysicsMeshCollisionAPI` 和 `physics:collisionEnabled`。
- visual 和 collider 尺寸差 1000 倍时，先查 DAE 与 STL 的单位，再查 `node_STL_BINARY_` 等父子节点是否重复应用比例。对 base、手指和指垫，分别把两类 mesh 的顶点变换到世界坐标，比较中心差、包围盒和轮廓。单独打开子资产和用整机加载时都要吻合。属于子资产的位姿补偿写在子资产层。
- 实例 proxy 无法直接写属性时，对目标分支执行 `SetInstanceable(False)` 再编辑。改材质后外观未变时，检查 mesh 或 `GeomSubset` 实际绑定的材质，以及父级是否覆盖了子级绑定。

导入器配置碰撞近似和显示材质。重新导入后须给左右 pad 添加物理材质并核对绑定。分别打开子资产和最终使用的整机。当前两侧 pad 在子资产的碰撞近似为 `none`，compliant stiffness/damping 为 10/1；整机覆盖为 `convexDecomposition` 和 5000/200。用 `UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial("physics")` 检查每侧 collider 的有效物理材质，并确认材质挂载了 `PhysicsMaterialAPI`。刚体导入、渲染材质及整机上的仿真接触应分别验收。

### 检查指垫碰撞体和材质

下面从整机 USD 读取左右实际用到的 pad collider。复制工程或排查导入结果时，也可把 `ROBOT_USD` 改成子资产路径，比对两次输出。用能导入 `pxr` 的 Python，命令只读 USD。

```bash
ROBOT_USD=source/tac_manip/tac_manip/assets/data/Robots/xarm_umi/xarm_umi.usd
python - "$ROBOT_USD" <<'PY'
import sys

from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

stage = Usd.Stage.Open(sys.argv[1])
cache = UsdGeom.XformCache()
meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
    path = str(prim.GetPath())
    if not prim.IsA(UsdGeom.Mesh) or "/collisions/" not in path or "_tactile_pad/" not in path:
        continue
    points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
    transform = cache.GetLocalToWorldTransform(prim)
    world = [transform.Transform(Gf.Vec3d(*point)) for point in points]
    bounds_mm = [
        (min(p[axis] for p in world) * meters_per_unit * 1000,
         max(p[axis] for p in world) * meters_per_unit * 1000)
        for axis in range(3)
    ]
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
    print(path)
    print("collision enabled:", UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())
    print("approximation:", UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get())
    print("world XYZ bounds (mm):", bounds_mm)
    print("physics material:", material.GetPath() if material else "-")
PY
```

这套整机资产的检查值是左右原始 mesh 局部 Z 厚度约 3.00 mm。经过父级变换，在整机坐标的 Y 方向，左侧约 4.00 mm，右侧约 3.25 mm。换资产时重新量两侧，先确认哪一轴是指垫法向。整机绑定的 gel 材质当前静摩擦 0.1、动摩擦 0.2、反弹系数 1.0，compliant stiffness/damping 是 5000/200，acceleration spring 为 false。接触测试时固定同一条轨迹和夹爪参数，比较首次接触位置和抬起后的滑移。

修改二进制 USD 前保存原文件及 `sha256sum`。需要恢复时用原文件或原始 LFS 对象，用 `cmp -s "$BACKUP_USD" "$ROBOT_USD"` 确认字节一致，再读一次整机有效几何和材质。

## 第三视角与腕部相机

在 `source/tac_manip/tac_manip/tasks/manipulation/realworld/config/xarm_umi/realworld_env_cfg.py` 调整 `REALWORLD_AGENTVIEW_CAM_POS`、`REALWORLD_AGENTVIEW_CAM_ROT_WXYZ` 以及 `_eye_in_hand_cam_pos`、`_eye_in_hand_cam_rot`。前者是环境中的第三视角，后者是相对腕部 link 的偏移；两台 RGB-D 相机的 offset 使用 OpenGL 约定，四元数顺序是 wxyz。

先调相机位置和旋转匹配视差和朝向，再用 `focal_length`、`horizontal_aperture` 调视场角，用 `width/height` 调分辨率。目标相机有内参 `fx` 时，可用 `focal_length = fx × horizontal_aperture / width` 起算。当前两路为 640 × 480，焦距约 16.92 mm，水平光圈 18 mm，深度裁剪 0.1–10 m。把试好的位姿写回 Python 配置，使相机和对应 FrameTransformer 共用位姿。重启后先比较同姿态下的原始 RGB，再检查下游裁剪、缩放和光照。
