---
name: taberox-calibrate-tactile
description: 标定 Tabero X 的 Xense 传感器，检查左右光学校准、触觉相机、marker、压入深度及夹爪接触。
---

# 标定 Xense 触觉传感器

## 确认左右标定

从仓库根目录运行。仿真采用 `source/tac_manip/tac_manip/assets/sensors/xense/xense_calibration.py` 选择的标定。资产包里也有历史标定，换设备时先核对左右序列号。

| 仿真侧 | 当前目录 | 图像宽 × 高 | marker 行 × 列 | 相机近、远裁剪面 |
|---|---|---|---|---|
| 左 | `OG001939` | 400 × 700 | 20 × 11 | 30.35、32.35 mm |
| 右 | `OG001940` | 400 × 700 | 20 × 11 | 30.60、32.60 mm |

诊断脚本从当前仓库读取左侧标定。检查右侧或自定义标定时，传入对应目录。报告列出文件完整性、基线尺寸、接触图像数、触点覆盖率和标定表响应。

```bash
CALIB_ROOT=source/tac_manip/tac_manip/assets/data/Sensors/Xense/calibs
python scripts/tools/debug/diagnose_xense_calib.py
python scripts/tools/debug/diagnose_xense_calib.py --calib_dir "$CALIB_ROOT/OG001940"
```

在 NumPy 环境下运行。比较两次标定时，可加 `--save_json "$REPORT_DIR/$sensor.json"` 保存报告，用 `sha256sum "$CALIB_ROOT/$sensor"/{dataPack.npz,polycalib.npz,params.json}` 记录输入版本，`sensor` 取上表的目录名。切换 checkout 后，先用 `importlib.util.find_spec("tac_manip").origin` 核对来源，启动 AppLauncher 后再导入 `tac_manip`。

### 配置与当前参考值

`xense_calibration.py` 管理左右标定目录、图像尺寸、gel 和 marker 网格。每侧触觉相机装在哪、朝哪、能看到多深由 `source/tac_manip/tac_manip/core/sensors/tacex/xense_sensor.py` 的 `LEFT_CAMERA_PROFILE` / `RIGHT_CAMERA_PROFILE` 设置。

| 参数 | 左 `OG001939` | 右 `OG001940` |
|---|---:|---:|
| marker 原点 `x0, y0`（像素） | 31.1983, 48.0891 | 29.6901, 47.9256 |
| marker 间距 `dx, dy`（像素） | 34.0288, 31.7009 | 33.8643, 31.7256 |
| gel 厚度（mm） | 2.0 | 2.0 |
| 基准距离 `gelpad_to_camera_min_distance`（mm） | 30.35 | 30.60 |

`params.json` 的 `pixmm` 是光学校准中的毫米/像素。marker 位移换算目前两种后端均为 19.58 像素/mm，分别由 FOTS 的 `FOTSMarkerSimulatorCfg.mm_to_pixel` 与 XenSim 的 `XenseCalibrationCfg.marker_mm_to_pixel` 传入。调整 marker 时用已知方向和位移的接触对照，先改对应后端的值，再复核位移幅值。

### 看诊断报告

`dataPack` 的 `resolution` 是宽、高。检查 `f0`、`imgs`、`touch_center` 和 `touch_radius` 的条数与图像尺寸。看报告时可以按下面的信号排查。

| 指标 | 提示与排查 |
|---|---|
| `touch_center_bbox_ratio` | 小于 0.08 为高风险，小于 0.16 为中风险。触点都在一小块时，补采不同区域。 |
| `touch_center_border_margin_px` | 小于 8 px 为高风险，小于 20 px 为中风险。打开边缘样本检查接触圆是否被裁掉。 |
| RGB 饱和与拟合响应 | 单色接近黑白端的比例超过 30% 或拟合响应 p99 大于 120 会被标为高风险。先查曝光和参考图，再核对球半径、标注半径及像素比例。 |
| `coeff norm p99` | 筛出过大的多项式系数，结合中心和边缘预览判断接触颜色是否失真。 |

这些指标供离线筛选。换文件前后用同一条测试、同一侧、同一颗小球比较空载和接触结果。

## 1. 用 Xense 采图

每次只处理一侧。记录左/右、传感器序列号、SDK 版本、校正图尺寸、球直径、曝光和白平衡。项目用 Python 3.10、`xensesdk 2.1.1` 检查过 Xense 输出。先用启动采图的 Python 检查 `python -m pip show xensesdk`，安装见 [XenseSDK](https://xensesdk-cn.readthedocs.io/zh-cn/latest/XenseSDK/usr/Installation.html)。可以用 `Sensor.scanSerialNumber()` 找 USB 传感器。

1. 保持胶垫完全无接触，固定曝光与白平衡。开启预览后，等画面稳定再保存背景图。
2. 用表面干净、尺寸已知的小球轻按胶垫，覆盖中心、四周和近边缘。逐次移开小球再换点，保存边缘清楚、有不同压入程度的独立接触图。使用手持小球或独立夹具即可完成。
3. 背景和接触图都用 Xense 的校正图，保持同一分辨率和颜色设置。当前配置为 400 × 700，PNG 可直接交给下节的打包脚本。直接存 NPY 时保存 RGB `uint8`，形状为 `(700, 400, 3)`。

下面在有桌面、支持 OpenCV 显示窗口的 Xense 采集环境运行。把 `XENSE_SN` 设为本次传感器序列号。启动时胶垫保持空载，SDK 用这一状态更新参考图。按 S 第一次保存 `f0.png`，之后每按一次保存一张接触图，按 Q 退出。[XenseSDK API](https://docs.xenserobotics.com/en/docs/1.0.0/sdk/xensesdk/api/)

```bash
SESSION="$PWD/calib-capture/${XENSE_SN:?请填写传感器序列号}_$(date +%Y%m%d_%H%M%S)"
python - "$XENSE_SN" "$SESSION" <<'PY'
from pathlib import Path
import sys

import cv2
from xensesdk import Sensor

serial, output = sys.argv[1:]
session = Path(output)
(session / "imgs").mkdir(parents=True)
sensor = Sensor.create(serial)
saved = 0
try:
    sensor.calibrateSensor()
    while True:
        image = sensor.selectSensorInfo(Sensor.OutputType.Rectify)
        if image is not None:
            cv2.imshow("Xense: S save, Q quit", image)
        key = cv2.waitKey(10) & 0xff
        if key == ord("q"):
            break
        if key != ord("s") or image is None:
            continue
        path = session / ("f0.png" if saved == 0 else f"imgs/contact_{saved:03d}.png")
        if not cv2.imwrite(str(path), image):
            raise OSError(f"Cannot save {path}")
        saved += 1
        print(f"{path} {image.shape} {image.dtype}", flush=True)
finally:
    sensor.release()
    cv2.destroyAllWindows()
PY
```

更换实物 SDK 版本时，用同一帧读取 `Rectify`、`Marker2D` 和 `ForceResultant` 核对尺寸与方向。已检查过的 2.1.1 采集配置返回 640 × 480 原图、400 × 700 校正图、`(35, 20, 2)` 原始 marker 和六分量合力。VRPlus 后处理的 marker 是 `(20, 11, 2)`，Pick and Place 历史录制里也有 `(26, 14, 2)`。用实际读到的形状检查采集和下游配置。

## 2. 标注接触点并生成仿真标定

在独立的 Python 3.11 环境安装标定工具。Poly 标定脚本在 [FOTS_Tactile 的 isaac 分支](https://github.com/NathanWu7/FOTS_Tactile/tree/isaac/Calib)，以下命令在版本 `ef250dbe` 核对。继续使用上一步 `SESSION` 的绝对路径。换机器时复制整个采集目录，并在标定机上重新设置该路径。

```bash
git clone --branch isaac --single-branch https://github.com/NathanWu7/FOTS_Tactile.git
cd FOTS_Tactile
python3.11 -m venv .venv-calib
source .venv-calib/bin/activate
python -m pip install 'numpy<2' 'opencv-python-headless<4.12' pandas scipy matplotlib PyQt5
```

在 FOTS 工作副本根目录的 `params.py` 改 `sensor_w/sensor_h`、`mm_to_pixel`（像素/毫米）及 `ball_radius`（小球实际半径，毫米）。用已知毫米长度与图上像素距离求比例。标注 CSV 的 `radius` 是每张接触斑的像素半径。把比例写入 `params.py`，这样拟合和最后写出的 `params.json` 取到同一值。Tabero X 的 marker 位移比例单独在 marker 配置里核对。

```bash
CALIB_OUT="$SESSION/calib"
python Calib/label_data_qt.py --folder "$SESSION/imgs" --csv "$SESSION/annotate.csv"
python Calib/build_data_pack.py --image_dir "$SESSION/imgs" \
  --annot_csv "$SESSION/annotate.csv" --f0_path "$SESSION/f0.png" --out_dir "$CALIB_OUT"
python Calib/poly_table_calib.py --data_path "$CALIB_OUT"
python Calib/generate_shadow_masks.py --data_path "$CALIB_OUT"
python Calib/write_sim_calib.py --calib_dir "$CALIB_OUT"
python Calib/visualize_calib.py --calib_dir "$CALIB_OUT" --out_dir "$SESSION/preview" --no_show
```

在标注窗口先点接触斑中心，再点圆周，检查预览圆后切到下一张，最后点「保存 CSV」。已有标注时可直接提供 `img_names,center_x,center_y,radius` 四列。先看预览里的圆是否贴住接触斑，检查边缘图和背景色彩。背景、接触图与标注坐标使用同一尺寸。需要只检查圆和原图时给可视化命令加 `--data_only`。合成压入预览可用 `--sphere_cx`、`--sphere_cy`、`--sphere_radius`、`--sphere_depth` 指定中心、半径和压入深度，数值单位为像素。

| 输出 | 用途 |
|---|---|
| `dataPack.npz` | 背景 `f0`、接触图、圆心与半径 |
| `polycalib.npz` | RGB 多项式拟合表和坐标归一化参数 |
| `shadowTable.npz` | 光学阴影表 |
| `gelmap.npy`、`params.json` | gel 图和仿真传感器元数据 |

## 3. 安装到 Tabero X 或恢复上一版

在 Tabero X 根目录操作。先把现有左右配置和版本记下来。候选目录按「序列号 + 标定版本」命名，每个传感器单独一份。下面以 `CALIB_OUT` 和 `SESSION` 指向上一节的输出为例，先核对诊断，再拷入新目录。

```bash
CALIB_ROOT=source/tac_manip/tac_manip/assets/data/Sensors/Xense/calibs
NEW_CALIB="$CALIB_ROOT/${XENSE_SN}_$(date +%Y%m%d_%H%M%S)"
python scripts/tools/debug/diagnose_xense_calib.py \
  --calib_dir "$CALIB_OUT" --save_json "$SESSION/diagnostic.json"
mkdir "$NEW_CALIB" && cp "$CALIB_OUT"/{dataPack.npz,polycalib.npz,shadowTable.npz,gelmap.npy,params.json} "$NEW_CALIB/"
sha256sum "$NEW_CALIB"/{dataPack.npz,polycalib.npz,shadowTable.npz,gelmap.npy,params.json}
```

1. 在诊断中确认背景为 400 × 700、接触图数量和标注数对得上，再看触点覆盖、过曝、拟合响应。保留报告和文件校验值。
2. 打开 `source/tac_manip/tac_manip/assets/sensors/xense/xense_calibration.py`。左侧改 `LEFT_XENSE_CALIBRATION`，右侧改 `RIGHT_XENSE_CALIBRATION`，将该侧的 `calib_folder_path` 指到新目录，例如 `_ASSETS_DATA_DIR / 'Sensors/Xense/calibs/<新目录名>'`。同尺寸同硬件重新标定时，先换目录测试。换了 gel、光学结构或网格时，再按采集结果更新尺寸、gel 厚度和 marker 网格。用该侧 `f0` 拟合 `x0/y0/dx/dy`。
3. 重新启动仿真，用[下面的调试命令](#4-核对接触与成像)先看空载基线，再小步接触。保存左右力、深度、RGB 和 marker。用同侧、同形状压头及接近的位置对照真实图和仿真图。
4. 想恢复上一版时，把对应侧的路径及本次一并调整的尺寸、网格和相机参数改回原值，重启 Isaac 后确认加载了原目录。

在其他机器部署时，将整套候选标定目录与对应的 Python 配置一起交付，并核对文件校验值。

### XenSim 单侧换背景

启用 XenSim 时，把生成的 `xensim_table.npz` 放到候选目录。有相同尺寸的基础表时，用它的 `weights` 和候选 `dataPack.npz["f0"]` 生成新表。指定 `BASE_TABLE` 为旧侧可用的表或受信的同尺寸基础表，下面只写本次的候选目录。完整的双侧刷新入口为 `scripts/tools/debug/build_xensim_xense_reference.py --base-table "$BASE_TABLE"`，会写当前配置中两侧的目录。

```bash
python - "$BASE_TABLE" "$NEW_CALIB" <<'PY'
from pathlib import Path
from runpy import run_path
import sys

base, candidate = map(Path, sys.argv[1:])
build = run_path("scripts/tools/debug/build_xensim_xense_reference.py")["build_reference_table"]
build(base, candidate / "dataPack.npz", candidate / "xensim_table.npz")
PY
```

新 `ref` 应与该侧 `f0` 相同，`weights` 沿用基础表。更换传感器型号时，另找适配该传感器的 XenSim 权重并做接触验证。

## 4. 核对接触与成像

在有桌面显示的 Isaac 环境运行。O 小步张开，P 小步闭合，`--position_gripper_step` 调节每次的归一化步长，默认 0.05。

```bash
python scripts/tools/debug/force_debug_playground.py \
  --robot xarm_umi --task_domain realworld --task_suite gentle_grasp --task_id 0 \
  --gripper_mode position --control_source keyboard --tactile_backend taxim_fots \
  --viz --viz_tactile --viz_tactile_depth
```

无显示器时去掉三个 `--viz*` 开关，加 `--headless --max_steps 4 --save_npz "$REPORT_DIR/forces.npz"`，其中 `REPORT_DIR` 是已创建的输出目录。打开 NPZ 的 `forces_local_lr` 检查左右实际力。交互窗口和按键效果需在桌面上检查。

### 按症状调参

1. **物体实际滑动或穿过指垫。** 先减小闭合步长或力目标，用第三视角和左右力确认接触。薄 gel 从低力开始，从 30–40 N 起步容易造成穿透或深度饱和。出现力突升、几何穿透或深度持续饱和时张开夹爪。检查物体和左右 pad 的 collider 是否启用、有无初始重叠，再核对各侧 collider 厚度、位置和碰撞近似。亚毫米厚度变化也会移动首次接触点。用 `UsdGeom.XformCache` 检查父级变换后的包围盒，分别测左右侧。质量、摩擦和碰撞材质位置见[场景指南](../taberox-build-replay-scene/SKILL.md)。
2. **实际接触正常，深度图却满白或始终为黑。** 在 `core/sensors/tacex/xense_sensor.py` 先确认各侧 `offset_pos/offset_rot` 能拍到对应指垫，再在 `xense_calibration.py` 调该侧 `gelpad_to_camera_min_distance` 检查无接触零点。相机位姿和基准距离分轮调。当前 gel 厚 2 mm，裁剪近面约为该侧基准距离，远面比近面远 2 mm。Taxim 用每帧最小深度，压入量为 `clip(gel厚度 − max(最小深度 − 基准距离, 0), 0, gel厚度)`。左侧深度 30.35、31.35、32.35 mm 分别对应 2、1、0 mm 压入。先看空载接近零，再检查接触后是否平滑升高。
3. **RGB 或 marker 偏移。** 整张网格同方向偏移时先看 `x0/y0`，误差越靠边越大时检查 `dx/dy`，位移大小不对时检查 `marker_mm_to_pixel`。接触斑变形时核对 `focal_length/horizontal_aperture` 和标定图尺寸，色差先核对颜色通道及同侧 `f0`。用同一颗小球比较接触斑方向、大小和位移。

每次只改一项。疑似碰撞体位置或厚度有问题时，用[指垫碰撞体检查](../taberox-build-replay-scene/SKILL.md#检查指垫碰撞体和材质)量每侧有效尺寸，保持相机和光学参数固定。

| 验收 | 保存什么 |
|---|---|
| 文件和加载 | 左右序列号、目录、校验值、参数前后值和实际导入的 checkout。 |
| 空载 | 左右参考图的方向、通道、图像尺寸、边缘暗区、marker 原点和间距，以及接近零的压入深度。 |
| 接触 | 压入前后 RGB、深度、左右力、标记位移方向及幅值。用同侧同小球的图比较接触斑位置、半径、亮度和形态。 |
| 任务回放 | 同一段闭合和抬起动作的指力、滑落、穿透及入篮结果。 |

光学文件、物理传感器归零、夹爪 PD 和数据集力对齐分别记录。实物力响应以受控小球接触的观测为准。
