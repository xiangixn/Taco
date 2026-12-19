# Xense 视触觉仿真

RealWorld 的 xArm UMI 默认用 XenSim 生成左右指触觉 RGB。用 `scripts/tools/replay/replay_realworld.py` 回放下表任务时，20 Hz 绝对末端位姿加二值开合指令会自动启用 **Xense 指尖力估计器**。输入动作是八维的，依次为 XYZ、四元数 WXYZ 和开合指令。

## 1. 总览

### 1.1 支持的模拟方案

| 后端 | 使用方式 | 图像与墨点 |
| --- | --- | --- |
| `xensim`（默认） | 有限元仿真，需单独安装 XenSim | `tactile_rgb`、`marker_motion`、`markers_rgb` |
| `taxim_fots`（可选） | 使用仓库内的 Taxim 和 FOTS 实现 | `tactile_rgb`、`marker_motion`、`markers_rgb` |

| 物体 | `--task_suite` | `--task_id` |
| --- | --- | --- |
| 牛奶 | pick_and_place | 0 / 1 |
| 可乐 | pick_and_place | 2 / 3 |
| 饼干盒 | pick_and_place | 4 / 5 |
| 试管插架 | real_plus | 3 |

入篮任务每一对编号依次对应 Firm 和 Gentle。试管沿用 `real_plus.json` 的任务 3。

#### 回放试管

在 Taco 根目录运行，使用已安装 Isaac Lab 和 XenSim 的 Python 环境。

```bash
export PYTHONPATH="$PWD/source/tac_manip:$PWD:${PYTHONPATH:-}"
export HDF5_TRAJ_SOURCE_DIR="$PWD/benchmarks/datasets/realworld/assembled_hdf5"
run=$(mktemp -d)
export OUTPUT_REPLAYED_VIDEOS_DIR="$run/video"
python scripts/tools/replay/replay_realworld.py --task_suite real_plus --task_id 3 --demo_id 3 \
  --headless --video --dump_data --output_file "$run/real_plus_task3_tube_replayed_demo.hdf5"
echo "$run"
```

这条命令回放 36 条记录中的第 4 条。试管资产在 `assets/real_plus/`，物理计算默认使用 CPU。加 `--video` 会导出第三视角、腕部相机和左右指触觉 RGB（`tactile_rgb`）四路视频；其中试管场景的第三视角与腕部 RGB 使用 OpenGL 离屏渲染呈现半透明管身，触觉深度相机仍由 RTX 渲染。只跑物理时，保留 `--headless`，把 `--video --dump_data --output_file ...` 换成 `--physics_only`。

牛奶、可乐和饼干盒按单次抓取分文件保存。选好任务后，用 `--dataset_file` 指定一条 HDF5，传 `--demo_id 0`。

- 回放默认使用 `xensim`。需要带运动标记的图像时传 `--tactile_output_type markers_rgb`，切换到 Taxim/FOTS 时传 `--tactile_backend taxim_fots`。只想关闭指尖力估计时设置 `TACO_SDK_ESTIMATE=0`。
- 标准 LeRobot 转换优先读取触觉 RGB 和指尖力估计值。旧记录缺少这些通道时，分别回退到墨点图和物理力。`--force-alignment xense` 要求有估计值，缺失就报错。`--force-alignment raw` 读取物理力。试管用 `--task-suite real_plus`。替换物体的增强数据默认使用物理力。
- [OpenPI 仿真](../benchmarks/openpi/README.md)的 RealWorld 策略输入和预览默认使用触觉 RGB。闭环使用原有控制力通道和所选的方向映射。

直接创建仿真环境时，可用 `TACTILE_BACKEND=taxim_fots` 切换后端。回放命令行显式传入的 `--tactile_backend` 优先。

### 1.2 核心代码入口

- Xense 指尖力估计器见 `source/tac_manip/tac_manip/core/sensors/tacex/xense_force.py`，四份权重在同级 `models/xense_force/`。
- XENSE 共享标定：`source/tac_manip/tac_manip/assets/sensors/xense/xense_calibration.py`
- XENSE Taxim+FOTS 资产配置：`source/tac_manip/tac_manip/assets/sensors/xense/xense_taxim_fots.py`
- XENSE XenSim 资产配置：`source/tac_manip/tac_manip/assets/sensors/xense/xense_xensim.py`
- XENSE 相机和运行时 spawn：`source/tac_manip/tac_manip/core/sensors/tacex/xense_sensor.py`
- Taxim 配置类：`source/tac_manip/tac_manip/core/sensors/tacex/simulation_approaches/gpu_taxim/taxim_sim_cfg.py`
- FOTS 配置类：`source/tac_manip/tac_manip/core/sensors/tacex/simulation_approaches/fots/fots_marker_sim_cfg.py`
- XenSim 配置类：`source/tac_manip/tac_manip/core/sensors/tacex/simulation_approaches/xensim/xensim_sim_cfg.py`
- XenSim wrapper：`source/tac_manip/tac_manip/core/sensors/tacex/simulation_approaches/xensim/xensim_sim.py`
- policy observation：`source/tac_manip/tac_manip/tasks/manipulation/realworld/mdp/observations.py`

### 1.3 通用传感器数据流

XENSE 继承 `GelSightSensor` 的主流程，但会在运行时把相机 spawn 到 tactile pad 下，而不是依赖 USD 中预先存在的 camera prim。

通用数据流：

```text
Isaac depth camera
  -> height_map
  -> compute_indentation_depth()
  -> optical_simulation()       -> tactile_rgb
  -> marker_motion_simulation() -> marker_motion
  -> marker_motion_rendering()  -> markers_rgb
```

`GelSightSensor._update_buffers_impl()` 中的关键顺序是：

1. 更新相机 depth。
2. 从 depth 得到 `height_map`。
3. 用后端的 `compute_indentation_depth()` 计算压痕深度。
4. 调用 optical simulator 生成 `tactile_rgb`。
5. 调用 marker simulator 生成 `marker_motion` 和 `markers_rgb`。
6. XenSim 后端额外读取 `xensim_force`。

## 2. 安装与运行环境

### 2.1 基础环境

推荐在 Isaac Lab 对应环境中运行：

```bash
conda activate isaac5
. ~/.isaaclab_env
python -m pip install -e source/tac_manip
```

`source/tac_manip/setup.py` 中会安装 TacManip 的最小依赖，包括：

- `debugpy`
- `psutil`
- `nvidia-ml-py`
- `pre-commit`
- `torch_scatter`，当前指向 PyTorch 2.7 + CUDA 12.8 的 wheel

TacManip 本身依赖 Isaac Sim / Isaac Lab 提供的 `torch`、`torchvision`、相机和传感器 API。触觉仿真还会使用 `numpy`、`cv2` 等库，这些通常已在 Isaac 环境或相关依赖中提供。

### 2.2 Taxim+FOTS 后端安装要求

`taxim_fots` 是可选后端，不需要安装 XenSim。它使用仓库内的 Taxim/FOTS 实现：

- Taxim：`tac_manip.core.sensors.tacex.simulation_approaches.gpu_taxim`
- FOTS：`tac_manip.core.sensors.tacex.simulation_approaches.fots`

需要确保 XENSE 标定文件存在：

```text
source/tac_manip/tac_manip/assets/data/Sensors/Xense/calibs/OG001939
source/tac_manip/tac_manip/assets/data/Sensors/Xense/calibs/OG001940
```

每个标定目录应至少包含：

- `dataPack.npz`
- `polycalib.npz`
- `shadowTable.npz`
- `gelmap.npy`
- `params.json`

### 2.3 XenSim 后端安装要求

`xensim` 是 RealWorld 的默认后端。TacManip 不在 `setup.py` 中自动安装它，只有在选择 `TACTILE_BACKEND=xensim` 并初始化 `XenSimSimulator` 时才会懒加载：

```python
from xensim.core import FemSensor, make_transform
```

如果未安装，会报错并提示：

```bash
pip install /path/to/xensim-1.0.0-cp311-*.whl
```

安装步骤建议：

```bash
conda activate isaac5
. ~/.isaaclab_env
python -m pip install /path/to/xensim-1.0.0-cp311-*.whl
python - <<'PY'
from xensim.core import FemSensor, make_transform
print("xensim import ok")
PY
```

XenSim wheel 中的 FEM 网格和通用参考表如下。当前 Xense 运行时只从 wheel 读取网格，两侧参考表由项目资产提供。

```text
xensim/assets/fem/g1-ws_table.npz
xensim/assets/fem/g1-ws.npz
```

通用 `XenSimSimulatorCfg` 的 `calibrate_file` 和 `fem_file` 默认留空，此时会通过 `importlib.resources` 从已安装的 `xensim` 包中自动查找上述资产。当前 Xense 资产配置会覆盖 `calibrate_file`，使用项目内左右独立的 `xensim_table.npz`；`fem_file` 仍从 wheel 自动查找。若 wheel 中没有这些资产，或需要指定自定义 FEM 文件，可以显式设置：

```python
XenSimSimulatorCfg(
    calibrate_file="/abs/path/to/xensim_table.npz",
    fem_file="/abs/path/to/g1-ws.npz",
)
```

TacManip 会为每个 env 创建一个 `FemSensor`，多 env 时顺序循环，适合回放和评估；大规模 RL 训练可能较慢。

## 3. 传感器：XENSE

### 3.1 挂载方式

XENSE 当前挂载在 UMI 夹爪的 tactile pad 上。realworld 配置中使用：

```text
{ENV_REGEX_NS}/Robot/tacumi_from_dae/left_tactile_pad
{ENV_REGEX_NS}/Robot/tacumi_from_dae/right_tactile_pad
```

不要沿用旧 `gsmini` 的 case 或 gelpad prim：

| 项目 | `gsmini` | `xense` |
| --- | --- | --- |
| 左侧传感器 | `Robot/gelsight_mini_case_left` | `Robot/tacumi_from_dae/left_tactile_pad` |
| 右侧传感器 | `Robot/gelsight_mini_case_right` | `Robot/tacumi_from_dae/right_tactile_pad` |
| gelpad 跟踪 | `Robot/gelpad_left/right` | `left_tactile_pad/right_tactile_pad` |

`XenseSensor` 会把配置中的 `left_tactile_camera_link` / `right_tactile_camera_link` 转换为 tactile pad mount path，并在运行时 spawn camera：

- 左侧：`left_tactile_pad/LeftCam`
- 右侧：`right_tactile_pad/RightCam`

### 3.2 相机参数

以下是 `xense_sensor.py` 中的基础配置。默认 XenSim 启用 `align_pad_collision` 后，`_pad_camera_profile` 将左右相机的 `offset_pos` 分别改为 `(0, -0.0142, 0.03025)` 和 `(0, -0.0142, -0.02925)` 米，使光学范围超出碰撞面 0.10 mm，胶层厚度保持 2 mm。

左侧：

- `offset_pos`: `(0.0, -0.014, 0.03)`
- `offset_rot`: RPY `(180.0, 0.0, 0.0)` degrees 转 quaternion
- `offset_convention`: `ros`
- `focal_length`: `40.0`
- `focus_distance`: `400.0`
- `horizontal_aperture`: `20.955`
- `clipping_range`: `(0.03035, 0.03235)`

右侧：

- `offset_pos`: `(0.0, -0.014, -0.03)`
- `offset_rot`: RPY `(0.0, 0.0, 0.0)` degrees 转 quaternion
- `offset_convention`: `ros`
- `focal_length`: `40.0`
- `focus_distance`: `400.0`
- `horizontal_aperture`: `20.955`
- `clipping_range`: `(0.0306, 0.0326)`

相机 resolution：

- `sensor_camera_cfg.resolution`: `(400, 700)`，含义为 `(width, height)`
- `sensor_camera_cfg.data_types`: `['depth']`
- `sensor_camera_cfg.update_period`: `0`

### 3.3 共享标定参数

共享标定在 `xense_calibration.py` 中定义，同时供 Taxim+FOTS 和 XenSim 使用。

左侧 `OG001939`：

- 标定目录：`source/tac_manip/tac_manip/assets/data/Sensors/Xense/calibs/OG001939`
- `f0_file_path`: `dataPack.npz`
- `tactile_img_res`: `(400, 700)`
- `gelpad_height`: `0.0020 m`
- `gelpad_to_camera_min_distance`: `0.03035 m`
- `input_color_format`: `rgb`
- `marker_mm_to_pixel`: `19.58 px/mm`
- marker grid: `11 x 20 = 220`
- `x0`: `31.1983 px`
- `y0`: `48.0891 px`
- `dx`: `34.0288 px`
- `dy`: `31.7009 px`

右侧 `OG001940`：

- 标定目录：`source/tac_manip/tac_manip/assets/data/Sensors/Xense/calibs/OG001940`
- `f0_file_path`: `dataPack.npz`
- `tactile_img_res`: `(400, 700)`
- `gelpad_height`: `0.0020 m`
- `gelpad_to_camera_min_distance`: `0.0306 m`
- `input_color_format`: `rgb`
- `marker_mm_to_pixel`: `19.58 px/mm`
- marker grid: `11 x 20 = 220`
- `x0`: `29.6901 px`
- `y0`: `47.9258 px`
- `dx`: `33.8643 px`
- `dy`: `31.7256 px`

注意：`params.json` 中的 `pixmm=0.042918...` 对应约 `23.30 px/mm`。当前 TacManip 源码没有用它覆盖 FOTS / XenSim 的 marker scale，而是在共享标定中显式使用 `19.58 px/mm`。除非重新完成标定并同步验证 marker motion，否则不要只根据 `pixmm` 反推并替换 `marker_mm_to_pixel`。

### 3.4 几何参数

XENSE sensor cfg 的通用几何：

- `case_dimensions`: `width=0.0175 m`, `length=0.0293 m`, `height=0.002 m`
- `gelpad_dimensions`: `width=0.0175 m`, `length=0.0293 m`, `height=0.0020 m`
- `compute_indentation_depth_class`: `optical_sim`
- `device`: `cuda`
- `debug_vis`: `False`
- `update_period`: `0.01`

这些参数直接影响压痕深度、深度裁剪和光学/marker 模拟输入。

## 4. 方案一：Taxim+FOTS

### 4.1 数据流

`taxim_fots` 使用两个模拟器：

```text
height_map
  -> TaximSimulator
  -> tactile_rgb

height_map + target relative motion
  -> FOTSMarkerSimulator
  -> marker_motion
  -> markers_rgb
```

Taxim 负责光学触觉图，FOTS 负责 marker 运动。两者共享 XENSE camera 得到的 `height_map` 和同一套 XENSE 标定参数。

### 4.2 Taxim 参数

XENSE 左右两侧均使用：

- `simulation_approach_class`: `TaximSimulator`
- `calib_folder_path`: 对应左右 XENSE 标定目录
- `gelpad_height`: `0.0020 m`
- `gelpad_to_camera_min_distance`: 左 `0.03035 m`，右 `0.0306 m`
- `with_shadow`: `False`
- `input_color_format`: `rgb`
- `swap_poly_rb`: `False`
- `use_poly_coord_norm`: `True`
- `tactile_img_res`: `(400, 700)`
- `device`: `cuda`
- `backend`: `auto`

Taxim 基类默认值和 XENSE 覆盖值的关键差异：

| 参数 | Taxim 默认 | XENSE 当前值 | 原因 |
| --- | --- | --- | --- |
| `input_color_format` | `bgr` | `rgb` | 当前 XENSE 标定图按 RGB 解释 |
| `swap_poly_rb` | `True` | `False` | 当前 XENSE `polycalib.npz` 不需要 R/B 互换 |
| `use_poly_coord_norm` | `False` | `True` | 当前 `polycalib.npz` 包含坐标归一化字段 |
| `tactile_img_res` | `(320, 240)` | `(400, 700)` | XENSE 输出分辨率 |

Taxim 使用的标定文件：

- `dataPack.npz['f0']`：无接触背景图
- `polycalib.npz`：多项式光学校准表
- `shadowTable.npz`：阴影表，当前 `with_shadow=False` 所以不使用
- `gelmap.npy`：gel map，当前左右文件均为全零
- `params.json`：Taxim sensor/simulator 参数

### 4.3 Taxim 原理要点

相机 depth 转换为高度图：

```text
H(u, v) = 1000 * D(u, v)
```

其中 `D` 单位为 m，`H` 单位为 mm。

Taxim 的压痕估计使用整张高度图的最近点：

```text
d_min = min(H) / 1000
dist_raw = d_min - gelpad_to_camera_min_distance
dist = max(0, dist_raw)
indent_mm = (gelpad_height - dist) * 1000, if dist <= gelpad_height
indent_mm = 0, otherwise
```

高度图平移可理解为：

```text
H'(u, v) = H(u, v) - min(H) - indent_mm
```

该平移结果进入 Taxim 的 gel deformation 和光学渲染。

颜色相关参数：

- `input_color_format` 决定 `dataPack.npz` 和 `shadowTable.npz` 的输入通道顺序。
- `swap_poly_rb` 决定 `polycalib.npz` 中 `grad_r/grad_b` 是否互换。
- `use_poly_coord_norm` 决定多项式特征是否使用 `x_center/y_center/x_scale/y_scale` 归一化坐标。

调试顺序：

1. 背景图整体偏蓝/偏红：先检查 `input_color_format`。
2. 背景正确但接触区域 R/B 反：检查 `swap_poly_rb`。
3. 图像中心正常、边缘颜色漂移：检查 `use_poly_coord_norm` 和 `polycalib.npz` 来源。

### 4.4 FOTS 参数

XENSE 左右两侧均使用：

- `simulation_approach_class`: `FOTSMarkerSimulator`
- `backend`: `numpy`
- `lamb`: `[0.0003, 0.00018, 0.00038]`
- `pyramid_kernel_size`: `[51, 21, 11, 5]`
- `kernel_size`: `5`
- `tactile_img_res`: `(400, 700)`
- `device`: `cuda`
- `with_shadow`: `False`
- `mm_to_pixel`: `19.58`
- `ball_radius`: `2.35 mm`
- `target_select_mode`: `auto_distance`
- `distance_metric`: `3d`
- `switch_margin`: `0.005 m`
- `switch_hysteresis_steps`: `3`

FOTS 的 `frame_transformer_cfg` 只在 `TACTILE_BACKEND=taxim_fots` 时由 realworld env 动态赋值。XenSim 不需要该 FrameTransformer。

Marker 网格：

```text
x_i = x0 + i * dx
y_j = y0 + j * dy
```

左侧：

- `num_markers_col`: `11`
- `num_markers_row`: `20`
- `num_markers`: `220`
- `x0`: `31.1983`
- `y0`: `48.0891`
- `dx`: `34.0288`
- `dy`: `31.7009`

右侧：

- `num_markers_col`: `11`
- `num_markers_row`: `20`
- `num_markers`: `220`
- `x0`: `29.6901`
- `y0`: `47.9258`
- `dx`: `33.8643`
- `dy`: `31.7256`

### 4.5 FOTS 原理要点

FOTS 使用 marker 网格、接触高度图和目标相对运动估计 marker 位移。核心尺度由 `mm_to_pixel`、`lamb` 和 marker grid 共同决定。

高斯衰减：

```text
g(x, y; cx, cy, lambda) = exp(-lambda * ((x - cx)^2 + (y - cy)^2))
```

`lambda` 与影响半径近似关系：

```text
R_px ~= 1 / sqrt(lambda)
```

当前参数在 `mm_to_pixel=19.58` 下的近似 `e^-1` 半径：

| 参数 | 像素半径 | 物理半径 |
| --- | --- | --- |
| `lamb[0]=0.0003` | `57.7 px` | `2.95 mm` |
| `lamb[1]=0.00018` | `74.5 px` | `3.81 mm` |
| `lamb[2]=0.00038` | `51.3 px` | `2.62 mm` |

调参规则：

- 增大 `lambda`：影响范围变窄，marker 运动更局部。
- 减小 `lambda`：影响范围变宽，marker 运动更整体。
- `lamb[0]` 主要影响法向压入导致的扩张。
- `lamb[1]` 主要影响剪切位移扩散。
- `lamb[2]` 主要影响扭转扰动扩散。

调 `lamb` 前应先确认相机几何、`gelpad_to_camera_min_distance`、`clipping_range` 和 marker scale。否则 marker motion 的调参会掩盖前序几何误差。

## 5. 方案二：XenSim FEM

### 5.1 数据流

XenSim 用一个 `XenSimSimulator` 同时替代 Taxim 和 FOTS：

```text
height_map
  -> _depth_to_xensim()
  -> _DepthContact.update()
  -> FemSensor.step()
  -> FemSensor.get_image() + XenseReference.render() -> tactile_rgb
  -> FemSensor.get_marker() -> marker_motion
  -> FemSensor.get_force()  -> xensim_force
```

`xense_xensim.py` 中让 `optical_sim_cfg` 和 `marker_motion_sim_cfg` 指向同一个 `XenSimSimulatorCfg` 对象。`GelSightSensor` 初始化时会共享同一个 simulator instance，避免每个 sensor update 跑两次 FEM。

### 5.2 XenSim 参数

左右两侧共享：

- `simulation_approach_class`: `XenSimSimulator`
- `calibrate_file`: 左右分别指向各自标定目录中的 `xensim_table.npz`
- `fem_file`: `''`，默认从 `xensim` wheel 自动查找 `assets/fem/g1-ws.npz`
- `depth_size`: `(100, 175)`，含义为 `(width, height)`
- `render_size`: `(400, 700)`，含义为 `(width, height)`
- `tactile_img_res`: `(400, 700)`，含义为 `(width, height)`
- `gelpad_height`: `0.0020 m`
- `marker_mm_to_pixel`: `19.58`
- `marker_texture_radius`: `2`
- `num_force_nodes`: `700`
- `use_depth_centroid_pose`: `True`
- `device`: `cuda`
- `visible`: `False`

左侧：

- `calibrate_file`: `.../OG001939/xensim_table.npz`，其 `ref` 已嵌入左侧真实无接触图
- `gelpad_to_camera_min_distance`: `0.03035 m`
- marker grid: `20 rows x 11 cols = 220`
- `marker_x0_pix`: `31.1983`
- `marker_y0_pix`: `48.0891`
- `marker_dx_pix`: `34.0288`
- `marker_dy_pix`: `31.7009`
- 传给 `FemSensor` 的 `marker_row_col`: `(20, 11)`
- 传给 `FemSensor` 的 `marker_dx_dy_mm`: `(34.0288 / 19.58, 31.7009 / 19.58) ~= (1.738, 1.619) mm`

右侧：

- `calibrate_file`: `.../OG001940/xensim_table.npz`，其 `ref` 已嵌入右侧真实无接触图
- `gelpad_to_camera_min_distance`: `0.0306 m`
- marker grid: `20 rows x 11 cols = 220`
- `marker_x0_pix`: `29.6901`
- `marker_y0_pix`: `47.9258`
- `marker_dx_pix`: `33.8643`
- `marker_dy_pix`: `31.7256`
- 传给 `FemSensor` 的 `marker_row_col`: `(20, 11)`
- 传给 `FemSensor` 的 `marker_dx_dy_mm`: `(33.8643 / 19.58, 31.7256 / 19.58) ~= (1.730, 1.620) mm`

### 5.3 深度转换

TacManip 的 `height_map` 是相机距离，单位 mm。XenSim 的 depth 约定为：

- `depth < 0`：发生压入/contact
- `depth >= 0`：无接触

转换公式：

```text
reference_no_contact_mm = (gelpad_to_camera_min_distance + gelpad_height) * 1000
xensim_depth = height_map_mm - reference_no_contact_mm
```

当 `height_map` 全零时，深度转换先返回全零。随后 `_DepthContact.update()` 用 −0.02 mm 阈值判定接触。没有接触时，它向 FEM 传入 0.10 mm 的间隙并保留上一帧的切向位置，避免在松开瞬间把接触消失解释成反向滑移。

`depth_size` 以 `(width, height)` 配置，但传给 `FemSensor.step()` 的 numpy 图像 shape 是 `(height, width)`。

### 5.4 RGB 输出

默认配置启用 `use_reference_ink` 和 `use_pad_compliance`。每侧使用各自 `xensim_table.npz` 中的空载参考图。初始化时，`XenseReference` 将参考图分成背景照明和墨点纹理两层。每帧先由 `FemSensor.get_image()` 触发渲染，再用光照变化和变形后的墨点纹理合成 `tactile_rgb`。这样背景上不会残留一套静止的墨点。

### 5.5 Marker motion 转换

XenSim API 返回：

```text
FemSensor.get_marker() -> (rows, cols, 3), unit = mm
```

TacManip 转换流程：

1. 第一次使用时，对 zero depth 调用 `FemSensor.step()`，记录 no-contact 参考 marker 3D 坐标。
2. 当前 displacement 为 `current_marker_3d - reference_marker_3d`。
3. X 位移映射到图像 x：`dx_mm * marker_mm_to_pixel`。
4. Y 位移映射到图像 y：`-dy_mm * marker_mm_to_pixel`，因为图像 y 轴向下。
5. 输出格式对齐 FOTS：`(num_envs, 2, 220, 2)`，dim 1 为 `[initial, current]`。

默认路径按左右指各自的实测墨点位置提取纹理，规则网格用于匹配。关闭 `use_reference_ink` 后，规则纹理才使用 `marker_texture_radius` 指定点半径。

### 5.6 Force 输出

XenSim API 返回：

```text
FemSensor.get_force() -> (700, 3)
```

TacManip sensor 输出：

- `xensim_force`: `(num_envs, 700, 3)`, dtype `float32`

`mdp.xensim_net_force_data` 对每根手指的节点力求和，写入 `xensim_force_raw`。该值未标定，仅用于检查 FEM 输出。控制器从 `gripper_net_force` 读取物理反馈。

PhysX 计算每根手指与物体之间的接触反力和摩擦力。估计器根据夹持位姿估算夹稳时的读数，再用当前指令、提起距离和两侧指垫反力逐帧修正，按左右指各自的接触强度平滑输出。它预测真机 SDK 的读数，不能当作独立测力计的实测值。控制器继续使用物理反馈。

| HDF5 中的观测 | 含义 |
| --- | --- |
| `obs/gripper_sdk_force_estimate_N` | Xense 指尖力估计值，按左、右各 XYZ 排列，压缩时两侧 Z 都为负 |
| `obs/physx_pad_force_N` | 同帧 PhysX 指垫反力，单位 N，压缩时左 Z 正、右 Z 负 |
| `obs/xensim_force_raw` | XenSim 未标定的节点合力，仅供诊断 |

回放力图优先显示指尖力估计值。HDF5 保留对应的物体标签、权重摘要和单位。力和图像取自当前动作执行前的观测。新物体仍可生成触觉图，缺少匹配权重时沿用物理力。关节、连续位置和力位混合控制保留各自的反馈方式。

### 5.7 使用限制

- XenSim 包需要单独安装，TacManip 不自动安装。
- 运行时 FEM 文件 `g1-ws.npz` 默认来自 `xensim` wheel；左右参考表来自项目内各自的 `xensim_table.npz`。
- 通用表 `g1-ws_table.npz` 与左右指的参考图不同。安装后应检查两侧的 `calibrate_file`。
- `num_force_nodes=700` 必须和 FEM asset 返回的 force 节点数一致，不一致会直接报错。
- 多 env 顺序执行，性能不适合大规模并行训练。
- `use_depth_centroid_pose=True` 使用相邻帧接触区域变化近似切向运动，无法恢复完整物体位姿。

### 5.8 XenSim Xense 原生参考图标定

按[资产说明](hf_assets.md)准备两侧标定目录。左侧为 `OG001939`，右侧为 `OG001940`，与 `xense_calibration.py` 中的配置一致。每侧的 `xensim_table.npz` 包含光学响应权重 `weights` 和空载参考图 `ref`，与指尖力估计器的物体权重分开存放。

下面的命令只读检查两侧文件。

```bash
python - <<'PY'
from pathlib import Path
import numpy as np

root = Path("source/tac_manip/tac_manip/assets/data/Sensors/Xense/calibs")
for side in ("OG001939", "OG001940"):
    with np.load(root / side / "xensim_table.npz", allow_pickle=False) as table:
        assert table["ref"].shape == (700, 400, 3)
        assert np.isfinite(table["weights"]).all()
        print(side, table["ref"].shape, table["weights"].shape)
PY
```

#### 完整 `weights` 标定边界

替换 `ref` 只更新无接触参考图，不等价于重新拟合 XenSim 的 `weights`。完整 `weights` 标定至少需要：

- 几何尺寸已知的压头，以及准确的压头位姿；
- 覆盖传感器有效视野的多位置采样；
- 多个压入深度；
- 多种接触法向和表面曲率；
- 同步采集的真实 RGB、压头位姿与接触几何。

当前 项目复用光学表中的 `weights`，更换空载图只会更新背景参考。

## 6. 输出数据格式

### 6.1 Sensor data

Taxim+FOTS：

- `tactile_rgb`: `(N, 700, 400, 3)`, dtype `uint8`
- `marker_motion`: `(N, 2, 220, 2)`, floating tensor
- `markers_rgb`: `(N, 700, 400, 3)`, dtype `uint8`

XenSim：

- `tactile_rgb`: `(N, 700, 400, 3)`, dtype `uint8`
- `marker_motion`: `(N, 2, 220, 2)`, dtype `float32`
- `markers_rgb`: `(N, 700, 400, 3)`, dtype `uint8`
- `xensim_force`: `(N, 700, 3)`, dtype `float32`

### 6.2 Policy observations

通用的 `gripper_marker_motion` 形状为 `(N, 2, 2, 220, 2)`。下表中 N 表示并行环境数，导出到单条轨迹后首维为帧数 T。力数据的最后两维按左、右指和 XYZ 排列。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `gripper_net_force` | `(N, 1, 2, 3)` | 物理反馈。默认 XenSim 有命名刚体目标时，包含指垫与目标之间的接触反力和摩擦力。没有命名目标时沿用法向接触观测 |
| `gripper_sdk_force_estimate_N` | `(N, 1, 2, 3)` | 已标定物体的 Xense 指尖力估计值 |
| `physx_pad_force_N` | `(T, 2, 3)` | 启用估计时随 HDF5 导出的同帧 PhysX 反力 |
| `xensim_force_raw` | `(N, 1, 2, 3)` | XenSim 节点合力，未标定 |

## 7. 标定文件内容

### 7.1 `params.json`

当前左右 XENSE 的 `params.json` 相同。

Sensor parameters：

- `pixmm`: `0.04291845493562232`
- `num_bins`: `125`
- `w`: `400`
- `h`: `700`

Simulator parameters：

- `initial_frame_sigma_rel`: `[0.125, 0.07142857142857142]`
- `diff_threshold`: `5`
- `frame_mixing_percentage`: `0.15`
- `shadow_step_rel`: `[0.003125, 0.0017857142857142857]`
- `discretize_precision`: `0.1`
- `height_precision`: `0.1`
- `fan_angle`: `0.1`
- `fan_precision`: `0.05`
- `contact_scale`: `0.4`
- `deform_pyramid_sigma_rel`:
  - width axis: `[0.1275, 0.0525, 0.0275, 0.0125, 0.0125, 0.0075]`
  - height axis: `[0.07285714285714286, 0.03, 0.015714285714285715, 0.007142857142857143, 0.007142857142857143, 0.004285714285714286]`
- `deform_final_sigma_rel`: `[0.0125, 0.007142857142857143]`
- `shadow_blur_sigma_rel`: `[0.0043749999999999995, 0.0024999999999999996]`
- `shadow_attachment_kernel_size_rel`: `[0.0125, 0.007142857142857143]`

### 7.2 `dataPack.npz`

Left `OG001939`：

- `f0`: `(700, 400, 3)`, dtype `uint8`
- `imgs`: `(62, 700, 400, 3)`, dtype `uint8`
- `touch_center`: `(62, 2)`, dtype `float64`
- `touch_radius`: `(62,)`, dtype `float64`
- `names`: `(62,)`, dtype `object`
- `img_size`: `(3,)`, dtype `int64`

Right `OG001940`：

- `f0`: `(700, 400, 3)`, dtype `uint8`
- `imgs`: `(74, 700, 400, 3)`, dtype `uint8`
- `touch_center`: `(74, 2)`, dtype `float64`
- `touch_radius`: `(74,)`, dtype `float64`
- `names`: `(74,)`, dtype `object`
- `img_size`: `(3,)`, dtype `int64`

### 7.3 `polycalib.npz`

左右相同字段：

- `bins`: scalar `int64`
- `grad_r`: `(125, 125, 6)`, dtype `float64`
- `grad_g`: `(125, 125, 6)`, dtype `float64`
- `grad_b`: `(125, 125, 6)`, dtype `float64`
- `x_center`: scalar `float64`
- `y_center`: scalar `float64`
- `x_scale`: scalar `float64`
- `y_scale`: scalar `float64`

### 7.4 `shadowTable.npz`

Left `OG001939`：

- `shadowDirections`: `(63,)`, dtype `float64`
- `shadowTable`: `(3, 63, 54)`, dtype `object`

Right `OG001940`：

- `shadowDirections`: `(63,)`, dtype `float64`
- `shadowTable`: `(3, 63, 45)`, dtype `object`

### 7.5 `gelmap.npy`

左右均为：

- shape: `(700, 400)`
- dtype: `float64`
- min: `0.0`
- max: `0.0`

## 8. `gsmini` 到 `xense` 迁移要点

迁移不是只替换传感器名称，而是同步更新几何、相机、标定、marker grid 和 observation shape。

关键变化：

| 项目 | `gsmini` | `xense` |
| --- | --- | --- |
| Sensor cfg | `GelSightMiniCfg` | `XenseSensorCfg` |
| Sensor class | `GelSightSensor` | `XenseSensor` |
| 相机分辨率 | `(160, 120)` | `(400, 700)` |
| tactile image | `(320, 240)` | `(400, 700)` |
| gelpad height | `4.5 mm` | `2.7 mm` |
| marker grid | `11 x 9 = 99` | `11 x 20 = 220` |
| 标定目录 | `Sensors/GelSight_Mini/calibs/640x480` | 左右独立 XENSE 标定目录 |

迁移顺序：

1. 更新 prim 挂载路径到 `left_tactile_pad/right_tactile_pad`。
2. 更新相机分辨率、外参、内参和 `clipping_range`。
3. 更新 `gelpad_height` 与 `gelpad_to_camera_min_distance`。
4. 切换 Taxim 标定目录、颜色格式和多项式参数。
5. 更新 FOTS marker grid、`mm_to_pixel` / `marker_mm_to_pixel` 和 `lamb`。
6. 检查下游策略、观测 wrapper、日志解析是否仍假设 99 个 marker。

最小检查清单：

- `GelSightMiniCfg` 已替换为 `XenseSensorCfg`。
- `GelSightSensor` 已替换为 `XenseSensor`。
- `gelsight_mini_case_left/right` 已替换为 `left_tactile_pad/right_tactile_pad`。
- `calib_folder_path` 已指向左右独立 XENSE 标定目录。
- `resolution` / `tactile_img_res` 已设置为 `400 x 700`。
- `clipping_range` 已覆盖 `d_ref` 到 `d_ref + h_gel`。
- `gelpad_height` 已设置为 `0.0020 m`。
- `gelpad_to_camera_min_distance` 已设置为左 `0.03035 m`、右 `0.0306 m`。
- `input_color_format='rgb'`。
- `swap_poly_rb=False`。
- `use_poly_coord_norm=True`。
- marker grid 已设置为 `11 x 20`。
- 当前 marker scale 与代码一致：`marker_mm_to_pixel=19.58`。
- `lamb` 已设置为 `[0.0003, 0.00018, 0.00038]`。
- 下游已适配 `marker_motion` 从 99 个 marker 变为 220 个 marker。

## 9. 参数联调与排查

### 9.1 `clipping_range`、`d_ref` 和 gel 厚度

定义：

```text
d_ref = gelpad_to_camera_min_distance
h_gel = gelpad_height
d_min = min(height_map) / 1000
```

压痕关系：

| 状态 | 条件 | 结果 |
| --- | --- | --- |
| 无接触或刚好接触外表面 | `d_min >= d_ref + h_gel` | `indent_mm = 0` |
| 发生压入 | `d_ref < d_min < d_ref + h_gel` | `indent_mm > 0` |
| 最大压入或 near clip 截断 | `d_min <= d_ref` | `indent_mm ~= h_gel * 1000` |

`clipping_range` 应满足：

```text
z_near <= d_ref
z_far > d_ref + h_gel
```

当前 XENSE 左侧：

```text
d_ref = 0.03035 m
h_gel = 0.0020 m
d_ref + h_gel = 0.03235 m
clipping_range = (0.03035, 0.03235)
```

右侧：

```text
d_ref = 0.0306 m
h_gel = 0.0020 m
d_ref + h_gel = 0.0326 m
clipping_range = (0.0306, 0.0326)
```

调参症状：

| 现象 | 可能原因 | 调整方向 |
| --- | --- | --- |
| 无接触时已有明显 `indent_mm` | `d_ref` 偏大，或 `z_far` 太小导致深度被截断 | 减小 `d_ref`，或增大 `z_far` |
| 轻接触没有压痕 | `d_ref` 偏小，或接触点仍大于 `d_ref + h_gel` | 增大 `d_ref`，或检查相机外参与几何 |
| 压痕经常达到最大值 | `d_ref` 偏大，或 `z_near` 太大造成 near clip | 减小 `d_ref`，或减小 `z_near` |
| 接触区域不稳定、跳变 | `clipping_range` 太窄或 depth 中存在大量无效值 | 增大 far 侧余量，检查相机是否拍到有效 gel 区域 |

可通过 `TAXIM_DIAG=1` 启用诊断输出，重点观察 `min_dist_m`、`case_dist_m` 和 `contact_ratio`。

### 9.2 Taxim 图像调试

优先顺序：

1. 检查无接触背景 `f0` 是否颜色正确。
2. 检查简单球压入图中接触区域颜色响应。
3. 检查不同位置接触是否有边缘漂移或空间伪影。
4. 最后再调 Taxim kernel 和 shadow 相关参数。

常见问题：

| 现象 | 优先检查 |
| --- | --- |
| 背景整体偏蓝/偏红 | `input_color_format` |
| 接触区域 R/B 反相 | `swap_poly_rb` |
| 边缘颜色漂移 | `use_poly_coord_norm` 和 `polycalib.npz` |
| 接触边缘过度平滑 | `pyramid_kernel_size` / `kernel_size` |

### 9.3 FOTS marker 调试

优先顺序：

1. 确认 marker grid 的 `x0/y0/dx/dy` 能覆盖真实 marker。
2. 确认 marker 数量和下游 shape 一致。
3. 确认 `marker_mm_to_pixel` / `mm_to_pixel` 与当前代码和标定策略一致。
4. 确认 `frame_transformer_cfg` 只在 `taxim_fots` 后端启用。
5. 最后调 `lamb`。

常见问题：

| 现象 | 可能原因 |
| --- | --- |
| marker 数量不对 | grid 行列或下游 shape 没同步 |
| marker 位移整体过大/过小 | scale 或 `lamb` 不匹配 |
| marker target 跳变 | `target_select_mode`、`switch_margin`、`switch_hysteresis_steps` |
| 无 marker motion | `frame_transformer_cfg` 未注入或 target frames 不正确 |

### 9.4 XenSim 调试

安装检查：

```bash
python - <<'PY'
from xensim.core import FemSensor, make_transform
print("xensim ok")
PY
```

资产检查：

```bash
python - <<'PY'
from importlib.resources import files
import xensim
for name in ["g1-ws_table.npz", "g1-ws.npz"]:
    p = files("xensim") / "assets" / "fem" / name
    print(name, p, p.is_file())
PY
```

常见问题：

| 现象 | 可能原因 | 处理 |
| --- | --- | --- |
| `ImportError: XenSim is not installed` | 未安装 `xensim` wheel | 在 Isaac Python 环境中安装 wheel |
| 运行时 FEM asset not found | wheel 中没有默认 `g1-ws.npz` | 安装含 FEM 资产的 wheel，或显式指定 `fem_file` |
| Xense 参考表不存在 | 左右 `xensim_table.npz` 缺失或路径错误 | 按第 5.8 节核对资产和该侧 `calibrate_file` |
| force node mismatch | `num_force_nodes` 与 FEM asset 不一致 | 根据 asset 返回节点数更新配置 |
| RGB 无接触背景异常 | 参考图与当前传感器不匹配 | 核对左右指目录，恢复与当前传感器匹配的光学参考表 |
| 多 env 很慢 | XenSim per-env 顺序运行 | 使用 1 env 回放/评估，或降低调用频率 |

## 10. 当前已知假设

- RealWorld 默认使用 `xensim` 和 `tactile_rgb`。
- XENSE 左右手标定目录固定为 `OG001939` 和 `OG001940`。
- 当前 XENSE `gelmap.npy` 是全零。
- 当前 Taxim+FOTS 配置 `with_shadow=False`，所以 `shadowTable.npz` 暂不参与渲染。
- 当前共享 marker scale 是 `19.58 px/mm`，不是从 `params.json.pixmm` 自动反推。
- XenSim wheel 提供运行时 FEM 文件 `g1-ws.npz`，项目资产提供两侧的光学参考表。
- XenSim `num_force_nodes=700` 匹配当前测试 FEM asset。
- XenSim `use_depth_centroid_pose=True` 是基于 depth centroid 的近似 pose 估计。
- FOTS 的 `frame_transformer_cfg` 只在 `TACTILE_BACKEND=taxim_fots` 时注入。
