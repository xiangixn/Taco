# RealWorld 通用物体 Overlay 手册

本文档说明如何为通用物体生成非破坏式物理 overlay：输入“包含物体 usdc 的目录”，生成同名的 `*.usda`。

## 1. 目标
用于修复扫描导出的通用物体 USD 资产在动态体场景中的常见问题：

- 缺少刚体 API（`Failed to find a rigid body ...`）
<!-- - 动态体使用三角网格碰撞导致回退（`falling back to convexHull`） -->

修复方式为：新建同名 `*.usda` 覆盖层引用原始 `*.usdc`，不直接修改源文件。

---

## 2. 环境依赖（仅文档提示，不做自动安装）
脚本依赖 `pxr`（OpenUSD Python 绑定）。请在你自己的运行环境中提前安装并验证。

验证命令：

```bash
python -c "from pxr import Usd, UsdPhysics; print('pxr ok')"
```

---

## 3. 生成工具

脚本路径：`scripts/tools/assets/generate_realworld_object_overlay.py`

脚本会自动完成：

1. 读取资产目录中的 `*.usdc`（或使用你指定的 usdc 文件）
2. 读取 `defaultPrim`，并定位目标 mesh（默认取根下第一个 Mesh）
3. 生成同名 `*.usda` 覆盖层并注入：
   - 根 prim：`PhysicsRigidBodyAPI`、`PhysicsMassAPI`
   - mesh prim：`PhysicsCollisionAPI`、`PhysicsMeshCollisionAPI`
   - `physics:approximation`（默认 `convexDecomposition`）
   - 自动修复失效贴图路径到 `textures/<filename>`（默认开启）

---

## 4. 用法
最简用法（目录里只有一个 usdc）：

```bash
python scripts/tools/assets/generate_realworld_object_overlay.py \
  --asset-dir assets/USD/cup
```

常用参数：

- `--asset-dir`：必填，物体资产目录
- `--usdc-name`：可选，目录里有多个 usdc 时指定文件名
- `--mesh-path`：可选，指定绝对 mesh prim 路径（如 `/ObjectCapture/Geometry/Mesh`）
- `--approximation`：可选，默认 `convexDecomposition`
- `--fix-textures` / `--no-fix-textures`：可选，默认开启自动贴图修复
- `--output`：可选，自定义输出 usda 路径（默认 `<usdc_stem>.usda`）
- `--force`：可选，覆盖已有输出

---

## 5. 示例
以 `cup` 为例：

```bash
python scripts/tools/assets/generate_realworld_object_overlay.py \
  --asset-dir assets/USD/cup \
  --force
```

典型输出：

- 源文件：`assets/USD/cup/cup.usdc`
- 结果文件：`assets/USD/cup/cup.usda`

---

## 6. 说明与建议
- 日志中的 `falling back to convexHull` 通常是运行时回退行为，不代表推荐配置。
- 对多数扫描物体，动态体碰撞首选 `convexDecomposition`。
- `convexHull` 仍是兼容可用选项，但形状拟合通常不如凸分解。
- 若物体显示为黑色，通常是贴图路径失效；使用默认参数运行脚本会自动补充 `Materials/Texture` 的路径覆盖。
- RealWorld 任务对象加载优先级建议为：`{obj}.usda` -> `{obj}.usdc` -> `{obj}.usd`，因此需确保同名 `*.usda` 已生成。

---

## 7. 相关文档
- [OpenUSD UsdPhysicsRigidBodyAPI](https://openusd.org/dev/api/class_usd_physics_rigid_body_a_p_i.html)
- [OpenUSD UsdPhysicsCollisionAPI](https://openusd.org/release/api/class_usd_physics_collision_a_p_i.html)
