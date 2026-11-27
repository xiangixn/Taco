# proj09 DAE2USD 转换手册（最终版）

本文是 `proj09` 从 `URDF + DAE/STL` 转 `USD` 的完整踩坑复盘与可复用操作手册，重点覆盖：
- 碰撞体策略（`STL`/`DAE`、凸分解/三角网格）
- 可视与碰撞错位
- 尺寸缩放异常（tiny visual / collider 放大）
- 材质绑定与实例化不可写问题
- tactile pad 对齐 GelSight 的“软接触”参数

---

## 1. 目标与最终产物

目标：
- 结构拼装正确（URDF 关节链、mimic/被动关节关系可用）
- 可视模型与碰撞模型一致
- 颜色与材质在 `Isaac Sim`/`usdview` 可接受
- 碰撞行为稳定且可按 link 精细配置

当前主要资产：
- `source/tac_manip/tac_manip/assets/data/Robots/xarm_umi/tacumi_from_dae.usd`
- `source/tac_manip/tac_manip/assets/data/Robots/xarm_umi/xarm_umi.usd`
- 转换脚本：`scripts/tools/assets/convert_urdf_to_usd.py`

---

## 2. 推荐转换命令（当前稳定）

```bash
conda activate isaac5
python scripts/tools/assets/convert_urdf_to_usd.py \
  --profile proj09 \
  source/tac_manip/tac_manip/assets/data/Robots/proj09/urdf/tacumi.urdf \
  source/tac_manip/tac_manip/assets/data/Robots/xarm_umi/tacumi_from_dae.usd \
  --collision-mesh-format stl \
  --color-mode dae \
  --headless
```

关键说明：
- `--collision-mesh-format stl`：当前最终策略使用 STL 做碰撞输入。
- 导入器仍以 `convex_decomposition` 为默认，再通过后处理对特定 link 覆盖。

---

## 2.1 查看 DAE 网格和 URDF 装配

在支持 Tk 的 Python 环境中安装 `trimesh`、`matplotlib` 和 `pycollada`，然后在仓库根目录运行：

```bash
python scripts/tools/assets/visualize_proj09_dae.py --input /path/to/meshes --urdf /path/to/robot.urdf
```

安装可选依赖 `fast-simplification` 后，可用「简化预览」加速大网格渲染。关闭后即查看完整网格。原材质窗口使用 `pyglet<2`。

## 3. 碰撞策略（最终决策）

### 3.1 默认策略
- 对大多数 link 使用 `convexDecomposition`（稳定、速度与精度平衡）。

### 3.2 tactile 相关 link 的例外策略（已验证）
- `left_finger` / `right_finger`：`convexDecomposition`
- `left_xense_case` / `right_xense_case`：`none`（三角网格）
- `left_tactile_pad` / `right_tactile_pad`：`none`（三角网格）

原因：
- case/pad 几何细节对接触区域影响大，三角网格更贴形状。
- finger 用凸分解可兼顾稳定性。

---

## 4. 这次最关键的坑与修复

## 4.1 坑：有 `collisions` 几何，但仿真里像“没碰撞”

现象：
- USD 中能看到 collision mesh，但接触不生效或明显异常。

根因：
- 只导入了几何，未完整 author 物理碰撞 schema/属性。

修复要点：
- 对 collision mesh 显式写入：
  - `PhysicsCollisionAPI`
  - `PhysicsMeshCollisionAPI`
  - `physics:collisionEnabled = True`
  - `physics:approximation = ...`

---

## 4.2 坑：左右指碰撞看起来“被放大”

现象：
- finger/case/pad 碰撞体明显比可视体大，接触位置离谱。

根因：
- STL 与可视网格单位不一致（常见 1000 倍）。
- collision 分支与 visual 分支被同时或错误放大，导致叠加错误。

修复要点：
- tiny visual 放大逻辑与 collision 归一化逻辑分离。
- 对 `node_STL_BINARY_` 这类 collision 节点做尺度归一化（避免重复放大）。
- 最终验证用“世界坐标中心差”而不是仅看局部 scale。

---

## 4.3 坑：`xarm_umi` 对了，但 `tacumi_from_dae` 单独打开错位

现象：
- 引用到整机时看起来对，单独打开子资产时 base_link 与手指不装配。

根因：
- 补偿位姿写在外层引用层，而不是源资产内部，导致“单看子资产”不一致。

修复要点：
- 把真正应属于 `tacumi_from_dae.usd` 的补偿写回该文件。
- 外层（`xarm_umi.usd`）尽量保持 identity，避免双重补偿。

---

## 4.4 坑：可视与碰撞错位（尤其 base_link）

现象：
- 某些 link（典型是 `base_link`）可视和碰撞在同文件内不重合。

根因：
- 仅改了 visual 或仅改了 collision 的局部 `xformOp`。
- 或者 `Scene`/`node_STL_BINARY_` 层级不同，误改了错误层。

修复要点：
- 以 collision 为基准，修正 visual 的 `Scene` 平移（或反过来，但必须统一基准）。
- 用 mesh 顶点质心的世界坐标做差分验证：
  - 目标是 delta 接近 `0`。

---

## 4.5 坑：`Cannot create property spec ... authoring to an instance proxy is not allowed`

现象：
- 写材质/写 xform 时抛 `instance proxy` 不可写错误。

根因：
- 正在编辑实例原型中的代理 prim。

修复要点：
- 先对目标分支去实例化（`SetInstanceable(False)`）。
- 再 author 属性和绑定。

---

## 4.6 坑：材质改了“没效果”

现象：
- 调了材质参数但画面不变。

根因：
- 改的是未实际绑定的材质（候选材质），不是最终生效材质。

修复要点：
- 先追踪 mesh/subset 的真实 `material:binding`（含继承）。
- 再改被绑定材质，不要只按名字猜。

---

## 5. tactile pad 对齐 GelSight 的做法

需求：
- pad 触感更接近 GelSight（软接触行为）。

已落地方案（rigid + compliant contact）：
- 新建 `PhysicsMaterial_GelPad`（挂 `PhysicsMaterialAPI`）
- 关键参数对齐 GelSight mini 资产：
  - `physics:staticFriction = 0.1`
  - `physics:dynamicFriction = 0.2`
  - `physics:restitution = 1.0`
  - `physxMaterial:compliantContactAccelerationSpring = False`
  - `physxMaterial:compliantContactDamping = 1.0`
  - `physxMaterial:compliantContactStiffness = 10.0`
- 绑定到左右 pad 的 collision mesh：
  - `material:binding:physics -> /.../PhysicsMaterial_GelPad`

说明：
- 这是“接触柔顺”近似，不是可形变软体（deformable body）。

---

## 6. 转换脚本建议保留的后处理能力

`scripts/tools/assets/convert_urdf_to_usd.py` 建议至少保留：
- collision mesh API 补齐
- link 级碰撞近似覆盖（finger/case/pad）
- tiny visual 缩放修复
- STL collision 缩放归一化
- 必要的去实例化（visual/collision 分支）

原则：
- 先“让结构和碰撞正确”，再做材质细节优化。

---

## 7. 每次转换后的最小验收清单

1) 结构与显示
- `tacumi_from_dae.usd` 可单独打开，link 装配正确
- `xarm_umi.usd` 引用后装配仍正确

2) 碰撞
- 所有目标碰撞 mesh 都有 `physics:collisionEnabled=True`
- `finger/case/pad` 的 `physics:approximation` 符合策略

3) 对齐
- `base_link`、`left/right_finger`、`left/right_pad` 的可视-碰撞中心差接近 0

4) 材质
- 灰/黑/白关键区域颜色与目标版本一致
- 避免父层强绑定覆盖 `GeomSubset`

---

## 8. 一句话结论

`proj09` 的 DAE2USD 链路可稳定复现：  
**“先保证装配和碰撞正确，再按 link 精细化碰撞近似，最后做材质与触感参数对齐”**，可显著降低反复回归成本。
