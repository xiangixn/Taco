#!/usr/bin/env python3
# ruff: noqa
# flake8: noqa
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""键盘或 Quest 遥操作 + 指尖力 / 触觉 / 相机可视化；默认纯仿真，不支持 HDF5 回放。"""

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from isaaclab.app import AppLauncher

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


class RateLimiter:
    def __init__(self, hz: int):
        self.hz = hz
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz
        self.render_period = min(0.033, self.sleep_duration)

    def sleep(self, env):
        next_wakeup = self.last_time + self.sleep_duration
        while time.time() < next_wakeup:
            time.sleep(self.render_period)
            env.sim.render()
        self.last_time += self.sleep_duration
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration


class LocalForcePlotter:
    def __init__(self, title: str = "Local finger forces", interactive: bool = True):
        if not interactive and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
            import matplotlib
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if interactive:
            plt.ion()
        self.plt = plt
        self._interactive = interactive
        self.fig, self.axs = plt.subplots(2, 3, figsize=(14, 6), sharex=True)
        self.fig.suptitle(title)
        self.t = []
        self.series = {"Lx": [], "Ly": [], "Lz": [], "Rx": [], "Ry": [], "Rz": []}

    def update(self, f_local_lr: np.ndarray):
        self.t.append(len(self.t) + 1)
        t = np.asarray(self.t, dtype=np.int32)
        L, R = f_local_lr[0], f_local_lr[1]
        for i, k in enumerate(["Lx", "Ly", "Lz", "Rx", "Ry", "Rz"]):
            self.series[k].append(float((L if "L" in k else R)[i % 3]))
        keys_left = ["Lx", "Ly", "Lz"]
        keys_right = ["Rx", "Ry", "Rz"]
        for j in range(3):
            self.axs[0, j].cla()
            self.axs[0, j].plot(t, self.series[keys_left[j]], "b-")
            self.axs[0, j].set_title(f"Left F{['x','y','z'][j]}")
            self.axs[0, j].grid(True, alpha=0.2)
        for j in range(3):
            self.axs[1, j].cla()
            self.axs[1, j].plot(t, self.series[keys_right[j]], "g-")
            self.axs[1, j].set_title(f"Right F{['x','y','z'][j]}")
            self.axs[1, j].grid(True, alpha=0.2)
        self.fig.tight_layout()
        if self._interactive:
            try:
                self.plt.pause(0.001)
            except Exception:
                pass

    def save(self, path: str):
        self.fig.savefig(path, dpi=150)

    def close(self):
        try:
            self.plt.ioff()
            self.plt.close(self.fig)
        except Exception:
            pass


# 支持的任务集名称与对应场景配置的文件名（不含扩展名）一致。
LIBERO_TASK_SUITES = frozenset(
    {"libero_goal", "libero_object", "libero_spatial", "libero_10", "libero_tactile"}
)
REALWORLD_TASK_SUITES = frozenset({"gentle_grasp", "pick_and_place"})


def validate_task_suite(task_domain: str, task_suite: str) -> str:
    """按 task_domain 校验 task_suite，返回规范小写名（供 TASK_SUITE 环境变量）。"""
    s = str(task_suite).lower().strip()
    if task_domain == "libero":
        if s in LIBERO_TASK_SUITES:
            return s
        if s in REALWORLD_TASK_SUITES:
            raise ValueError(
                f"task_suite={task_suite!r} 属于 realworld（{sorted(REALWORLD_TASK_SUITES)}）。"
                "请使用 --task_domain realworld。"
            )
        raise ValueError(
            f"libero 下无效的 task_suite={task_suite!r}。允许: {sorted(LIBERO_TASK_SUITES)}"
        )
    if task_domain == "realworld":
        if s in REALWORLD_TASK_SUITES:
            return s
        if s in LIBERO_TASK_SUITES:
            raise ValueError(
                f"task_suite={task_suite!r} 属于 libero 配置（{sorted(LIBERO_TASK_SUITES)}）。"
                "请使用 --task_domain libero。"
            )
        raise ValueError(
            f"realworld 下无效的 task_suite={task_suite!r}。允许: {sorted(REALWORLD_TASK_SUITES)}"
        )
    return s


def resolve_gym_task_id(robot: str, task_domain: str, task_suite: str, task_id: int, gripper_mode: str) -> str:
    """默认 tactile；返回用于键盘 / VR IK / Position 遥操作的 gym 注册名。"""
    pos = gripper_mode == "position"
    xarm_cam_suffix = "Position-Tactile-v0" if pos else "IK-Camera-Tactile-v0"

    if task_domain == "libero":
        if robot == "xarm_umi":
            return f"Isaac-Libero-XarmUmi-{xarm_cam_suffix}"
        if robot == "franka":
            return "Isaac-Libero-Franka-IK-Camera-Tactile-v0"
        raise ValueError(f"Unsupported robot for libero: {robot}")

    if task_domain == "realworld":
        if robot != "xarm_umi":
            raise ValueError("realworld 仅支持 xarm_umi。")
        suite = validate_task_suite(task_domain, task_suite)
        env_suite = "PickAndPlace" if suite == "pick_and_place" else "GentleGrasp"
        return f"Isaac-RealWorld-{env_suite}-XarmUmi-{xarm_cam_suffix}"

    raise ValueError(f"Unsupported task_domain: {task_domain}")


def build_argparser():
    p = argparse.ArgumentParser(description="键盘/Quest 遥操作 + 力/触觉/相机调试（默认纯仿真）。")
    p.add_argument("--robot", choices=["franka", "xarm_umi"], default="franka")
    p.add_argument(
        "--task_domain",
        choices=["libero", "realworld"],
        default="libero",
    )
    p.add_argument(
        "--task_suite",
        default="libero_goal",
        help=(
            "libero: libero_goal | libero_object | libero_spatial | libero_10 | libero_tactile；"
            "realworld: gentle_grasp | pick_and_place"
        ),
    )
    p.add_argument("--task_id", type=int, default=None, help="写入 TASK_ID / REALWORLD_TASK_ID，选场景内第几条任务")
    p.add_argument("--step_hz", type=int, default=30)
    p.add_argument("--keyboard_pos_sensitivity", type=float, default=0.005)
    p.add_argument("--keyboard_rot_sensitivity", type=float, default=0.05)
    p.add_argument(
        "--gripper_mode",
        choices=["binary", "position"],
        default="position",
        help="xarm_umi：夹爪为连续量 (position) 或 键盘二值 (binary)",
    )
    p.add_argument("--position_gripper_step", type=float, default=0.05, help="position 模式下 O/P 步长")
    p.add_argument(
        "--control_source",
        choices=["keyboard", "vr", "vr_hardware"],
        default="keyboard",
        help=(
            "控制来源：keyboard=原键盘纯仿真；vr=Quest 控臂 + O/P 控仿真夹爪；"
            "vr_hardware=Quest 控臂 + 实体夹爪。"
        ),
    )
    p.add_argument(
        "--motor_port",
        default="/dev/ttyACM0",
        help="vr_hardware 模式下的 DM4310 串口。",
    )
    p.add_argument(
        "--servo_port",
        default="/dev/ttyUSB0",
        help="vr_hardware 模式下的外部舵机串口。",
    )
    p.add_argument("--viz", action="store_true", help="在线力曲线")
    p.add_argument("--print_every", type=int, default=10)
    p.add_argument(
        "--max_steps",
        type=int,
        default=0,
        help=">0 时跑满该步数后自动退出；0=一直跑至 Ctrl+C",
    )
    p.add_argument("--save_npz", default=None)
    p.add_argument("--save_plot", default=None)
    p.add_argument("--viz_tactile", action="store_true")
    p.add_argument(
        "--viz_tactile_depth",
        action="store_true",
        help="Show per-frame tactile indentation depth: black=no contact, white=max gel penetration.",
    )
    p.add_argument("--tactile_sensor_list", nargs="*", default=None)
    p.add_argument("--tactile_output_type", default="markers_rgb", choices=["markers_rgb", "tactile_rgb"])
    p.add_argument("--viz_camera", action="store_true")
    p.add_argument("--camera_view_list", nargs="*", default=None)
    p.add_argument(
        "--tactile_backend",
        type=str,
        default="taxim_fots",
        choices=["taxim_fots", "xensim"],
        help="Tactile simulation backend: taxim_fots (default) or xensim (FEM-based).",
    )
    AppLauncher.add_app_launcher_args(p)
    return p


def _set_task_env_vars(task_suite: str, task_id: int):
    os.environ["TASK_SUITE"] = str(task_suite)
    os.environ["TASK_ID"] = str(int(task_id))


def _validate_control_source_args(args) -> None:
    if args.control_source == "keyboard":
        return
    if args.robot != "xarm_umi":
        raise ValueError("VR 控制当前仅支持 --robot xarm_umi。")
    if args.gripper_mode != "position":
        raise ValueError("VR 控制需要 --gripper_mode position。")


def _map_range(
    value: float,
    input_min: float,
    input_max: float,
    output_min: float,
    output_max: float,
) -> float:
    clamped = max(min(float(value), float(input_max)), float(input_min))
    ratio = (clamped - float(input_min)) / (float(input_max) - float(input_min))
    return ratio * (float(output_max) - float(output_min)) + float(output_min)


def _servo_raw_to_motor_position(servo_raw: float) -> float:
    return _map_range(servo_raw, 2770.0, 2824.0, -4.8, 0.0)


def _motor_position_to_gripper_command(motor_position: float) -> float:
    return _map_range(motor_position, -4.8, 0.0, 0.0, 1.0)


def _gripper_joint_position_to_command(
    joint_position: float,
    open_position: float,
    close_position: float,
) -> float:
    command = (float(close_position) - float(joint_position)) / (
        float(close_position) - float(open_position)
    )
    return max(0.0, min(1.0, command))


def _motor_torque_to_servo_feedback(motor_torque: float) -> int:
    feedback = _map_range(abs(float(motor_torque)), 0.0, 1.0, 2.0, 9.0)
    return max(2, min(9, int(round(feedback))))


def _apply_quest_pose_delta(
    current_quest_pose: np.ndarray,
    last_quest_pose: np.ndarray,
    world_target_pos: np.ndarray,
    world_target_quat_wxyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    from scipy.spatial.transform import Rotation

    delta_pos = (
        np.asarray(current_quest_pose[:3], dtype=np.float32)
        - np.asarray(last_quest_pose[:3], dtype=np.float32)
    )
    last_rotation = Rotation.from_quat(last_quest_pose[3:7])
    current_rotation = Rotation.from_quat(current_quest_pose[3:7])
    delta_rotation = current_rotation * last_rotation.inv()
    target_rotation = Rotation.from_quat(
        [
            world_target_quat_wxyz[1],
            world_target_quat_wxyz[2],
            world_target_quat_wxyz[3],
            world_target_quat_wxyz[0],
        ]
    )
    new_target_rotation = delta_rotation * target_rotation
    quat_xyzw = new_target_rotation.as_quat()
    new_target_quat_wxyz = np.asarray(
        [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]],
        dtype=np.float32,
    )
    new_target_pos = np.asarray(world_target_pos, dtype=np.float32) + delta_pos
    return new_target_pos, new_target_quat_wxyz


def _connect_quest(
    *,
    quest_factory=None,
    ready_timeout_s: float = 5.0,
    sample_count: int = 20,
    min_valid_samples: int = 15,
    sleep_fn=time.sleep,
):
    if quest_factory is None:
        from quest_pose import QuestPose

        quest_factory = QuestPose

    quest = quest_factory()
    try:
        if not quest.start():
            raise RuntimeError("Quest 左手柄连接启动失败。")
        deadline = time.monotonic() + float(ready_timeout_s)
        while not quest.ready():
            if time.monotonic() >= deadline:
                raise RuntimeError("Quest 左手柄连接超时。")
            sleep_fn(0.01)

        valid_samples = 0
        for _ in range(int(sample_count)):
            if quest.get_left() is not None:
                valid_samples += 1
            sleep_fn(0.02)
        if valid_samples < int(min_valid_samples):
            raise RuntimeError(
                f"Quest 左手柄数据不稳定：{valid_samples}/{sample_count} 帧有效。"
            )
        return quest
    except Exception as connect_error:
        try:
            quest.stop()
        except Exception as stop_error:
            raise RuntimeError(
                f"{connect_error} Quest 停止失败：{stop_error}"
            ) from connect_error
        raise


class _QuestPoseWatchdog:
    def __init__(self, timeout_s: float = 1.0, *, monotonic_fn=time.monotonic):
        self.timeout_s = float(timeout_s)
        self._monotonic = monotonic_fn
        self._last_valid_time = self._monotonic()

    def observe(self, pose) -> np.ndarray | None:
        current_time = self._monotonic()
        if pose is not None:
            candidate = np.asarray(pose, dtype=np.float32)
            if (
                candidate.ndim == 1
                and candidate.shape[0] >= 7
                and np.isfinite(candidate[:7]).all()
                and np.linalg.norm(candidate[3:7]) > 1e-6
            ):
                self._last_valid_time = current_time
                return candidate[:7]
        if current_time - self._last_valid_time >= self.timeout_s:
            raise RuntimeError(
                f"Quest 位姿数据连续中断 {self.timeout_s:.1f}s，停止控制。"
            )
        return None


class _HardwareGripper:
    def __init__(
        self,
        motor_port: str,
        servo_port: str,
        *,
        dm_module=None,
        serial_module=None,
    ):
        if dm_module is None or serial_module is None:
            import importlib

            if dm_module is None:
                dm_module = importlib.import_module("DM_CAN")
            if serial_module is None:
                serial_module = importlib.import_module("serial")

        self.motor = None
        self.motor_serial = None
        self.motor_control = None
        self.servo_serial = None
        self._disable_required = False

        try:
            self.motor = dm_module.Motor(
                dm_module.DM_Motor_Type.DM4310,
                0x01,
                0x02,
            )
            self.motor_serial = serial_module.Serial(
                motor_port,
                115200,
                timeout=0.5,
            )
            self.motor_control = dm_module.MotorControl(self.motor_serial)
            self.motor_control.addMotor(self.motor)
            if not self.motor_control.switchControlMode(
                self.motor,
                dm_module.Control_Type.Torque_Pos,
            ):
                raise RuntimeError("DM4310 切换 Torque_Pos 模式失败。")

            self.servo_serial = serial_module.Serial(
                servo_port,
                115200,
                timeout=0.1,
            )
            # enable() 可能在设备已使能后才抛错；调用前就标记，确保异常路径也尝试 disable。
            self._disable_required = True
            self.motor_control.enable(self.motor)
        except Exception as init_error:
            try:
                self.close()
            except Exception as cleanup_error:
                raise RuntimeError(
                    f"硬件夹爪初始化失败且清理未完成：{cleanup_error}"
                ) from init_error
            raise

    def _read_servo_raw(self) -> int | None:
        if self.servo_serial is None or self.servo_serial.in_waiting <= 0:
            return None
        try:
            return int(self.servo_serial.readline().decode().strip())
        except (UnicodeDecodeError, ValueError) as exc:
            raise RuntimeError("舵机数据无效，停止硬件夹爪控制。") from exc

    def update(self) -> float:
        servo_raw = self._read_servo_raw()
        if servo_raw is not None:
            motor_position = _servo_raw_to_motor_position(servo_raw)
            self.motor_control.control_pos_force(
                self.motor,
                motor_position,
                9900.0,
                1000.0,
            )

        motor_position = self.motor.getPosition()
        motor_torque = self.motor.getTorque()
        if motor_torque is None:
            raise RuntimeError("电机力矩反馈不可用，停止硬件夹爪控制。")
        feedback = _motor_torque_to_servo_feedback(motor_torque)
        self.servo_serial.write(f"{feedback}\n".encode())

        if motor_position is None:
            raise RuntimeError("电机位置反馈不可用，停止硬件夹爪控制。")
        return _motor_position_to_gripper_command(motor_position)

    def close(self) -> None:
        errors = []
        if self._disable_required and self.motor_control is not None and self.motor is not None:
            try:
                self.motor_control.disable(self.motor)
            except Exception as exc:
                errors.append(f"disable failed: {exc}")
            self._disable_required = False
        serial_ports = (self.servo_serial, self.motor_serial)
        self.servo_serial = None
        self.motor_serial = None
        for serial_port in serial_ports:
            if serial_port is not None:
                try:
                    serial_port.close()
                except Exception as exc:
                    errors.append(f"serial close failed: {exc}")
        if errors:
            raise RuntimeError("；".join(errors))


def _finalize_vr_resources(
    *,
    quest,
    hardware_gripper,
    args,
    recorded_forces,
    task: str,
    step: int,
    force_plotter,
    had_active_error: bool,
) -> None:
    errors = []
    if hardware_gripper is not None:
        try:
            hardware_gripper.close()
        except Exception as exc:
            errors.append(f"实体夹爪清理失败：{exc}")
        else:
            print("[ForceDebug][VR] 实体夹爪资源已释放。")
    if quest is not None:
        try:
            quest.stop()
        except Exception as exc:
            errors.append(f"Quest 停止失败：{exc}")
    if args.save_npz and recorded_forces:
        try:
            np.savez_compressed(
                args.save_npz,
                forces_local_lr=np.asarray(recorded_forces, dtype=np.float32),
                env=task,
                steps=step,
                control_source=args.control_source,
            )
        except Exception as exc:
            errors.append(f"力数据保存失败：{exc}")
    if args.save_plot and force_plotter:
        try:
            force_plotter.save(args.save_plot)
        except Exception as exc:
            errors.append(f"力曲线保存失败：{exc}")
    if force_plotter:
        try:
            force_plotter.close()
        except Exception as exc:
            errors.append(f"力曲线窗口关闭失败：{exc}")
    if errors:
        message = "；".join(errors)
        print(f"[ForceDebug][VR][ERROR] {message}", file=sys.stderr)
        if not had_active_error:
            raise RuntimeError(message)


def extract_local_gripper_force(obs):
    try:
        f = obs["policy"]["gripper_net_force"]
        return f[0, -1].detach().cpu().numpy()
    except Exception:
        return None


def _get_tactile_sensor_list(args, task: str):
    if getattr(args, "tactile_sensor_list", None) and len(args.tactile_sensor_list) > 0:
        return list(args.tactile_sensor_list)
    if "Tactile" not in task:
        return []
    if "XarmUmi" in task:
        return ["xense_left", "xense_right"]
    if "Franka" in task:
        return ["gsmini_left", "gsmini_right"]
    return []


def _get_camera_view_list(args, task: str):
    if getattr(args, "camera_view_list", None) and len(args.camera_view_list) > 0:
        return list(args.camera_view_list)
    if "Libero" in task or "RealWorld" in task:
        return ["agentview", "eye_in_hand"]
    return []


def _show_sensor_frame(title: str, images):
    import matplotlib.pyplot as plt

    frame = np.hstack(images)
    figure = plt.figure(num=title)
    axes = figure.gca()
    if axes.images:
        axes.images[0].set_data(frame)
    else:
        axes.set_axis_off()
        axes.imshow(frame, cmap="gray")
        figure.show()
    figure.canvas.draw_idle()
    figure.canvas.flush_events()


def _update_tactile_display(env, sensor_list, output_type: str, env_id: int = 0):
    if not sensor_list:
        return
    images = []
    for name in sensor_list:
        if name not in env.scene.sensors or env.scene.sensors[name] is None:
            continue
        out = getattr(env.scene.sensors[name].data, "output", None)
        if out is None or output_type not in out:
            continue
        img = out[output_type].cpu().numpy()[env_id]
        images.append(img)
    if images:
        _show_sensor_frame("ForceDebug Tactile", images)


def _tactile_depth_to_grayscale(height_map_mm: np.ndarray, d_ref_m: float, gel_h_m: float) -> np.ndarray:
    """Convert camera height map to uint8 indentation image.

    Black means no gel penetration; white means penetration reached the gel thickness.
    This mirrors the scalar Taxim indentation relation, but applies it per pixel.
    """
    h_mm = np.asarray(height_map_mm, dtype=np.float32)
    if h_mm.size == 0:
        return np.zeros(h_mm.shape, dtype=np.uint8)

    d_ref_mm = float(d_ref_m) * 1000.0
    gel_h_mm = max(float(gel_h_m) * 1000.0, 1e-6)
    dist_mm = np.maximum(0.0, h_mm - d_ref_mm)
    indent_mm = np.where(dist_mm <= gel_h_mm, gel_h_mm - dist_mm, 0.0)
    depth_u8 = np.clip(indent_mm / gel_h_mm, 0.0, 1.0) * 255.0
    return depth_u8.astype(np.uint8)


def _update_tactile_depth_display(env, sensor_list, env_id: int = 0):
    if not sensor_list:
        return
    try:
        import cv2
    except ImportError:
        return

    images = []
    for name in sensor_list:
        if name not in env.scene.sensors or env.scene.sensors[name] is None:
            continue
        sensor = env.scene.sensors[name]
        out = getattr(sensor.data, "output", None)
        if out is None or "height_map" not in out:
            continue
        optical_cfg = getattr(sensor.cfg, "optical_sim_cfg", None)
        d_ref_m = getattr(optical_cfg, "gelpad_to_camera_min_distance", None)
        gel_h_m = getattr(optical_cfg, "gelpad_height", None)
        if d_ref_m is None or gel_h_m is None:
            gel_dims = getattr(sensor.cfg, "gelpad_dimensions", None)
            gel_h_m = getattr(gel_dims, "height", None)
        if d_ref_m is None or gel_h_m is None:
            continue

        height_map = out["height_map"][env_id].detach().cpu().numpy()
        gray = _tactile_depth_to_grayscale(height_map, float(d_ref_m), float(gel_h_m))
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.putText(
            gray_bgr,
            name,
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        images.append(gray_bgr)

    if images:
        _show_sensor_frame("ForceDebug Tactile Depth", images)


def _update_camera_display(env, camera_view_list, env_id: int = 0):
    if not camera_view_list:
        return
    images = []
    for view in camera_view_list:
        sensor_name = f"{view}_cam"
        if sensor_name not in env.scene.sensors or env.scene.sensors[sensor_name] is None:
            continue
        out = getattr(env.scene.sensors[sensor_name].data, "output", None)
        if out is None or "rgb" not in out:
            continue
        img = out["rgb"].cpu().numpy()[env_id]
        if img.ndim == 3 and img.shape[-1] == 4:
            img = img[..., :3]
        images.append(img)
    if images:
        _show_sensor_frame("ForceDebug Camera", images)


def _teleop_7d_to_8d(
    env,
    action_7d: torch.Tensor,
    world_target_pos: np.ndarray | None,
    world_target_quat_wxyz: np.ndarray | None,
    gripper_override: float | None = None,
):
    from scipy.spatial.transform import Rotation
    obs = env.observation_manager.compute(update_history=True)
    policy = obs.get("policy") or obs
    eef = policy["eef_pose"][0].cpu().numpy()
    current_pos, current_quat_wxyz = eef[:3].copy(), eef[3:7].copy()
    dp = action_7d[0, :3].cpu().numpy()
    dr = action_7d[0, 3:6].cpu().numpy()
    g = float(action_7d[0, 6].cpu().numpy())

    if world_target_pos is None:
        world_target_pos = current_pos.copy()
    if world_target_quat_wxyz is None:
        world_target_quat_wxyz = current_quat_wxyz.copy()

    new_world_pos = world_target_pos + dp
    world_rot = Rotation.from_quat([
        world_target_quat_wxyz[1], world_target_quat_wxyz[2],
        world_target_quat_wxyz[3], world_target_quat_wxyz[0],
    ])
    if np.linalg.norm(dr) > 1e-6:
        rot_delta = Rotation.from_rotvec(dr)
        world_rot = world_rot * rot_delta
    quat_xyzw = world_rot.as_quat()
    new_world_quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=np.float32)

    gripper = float(gripper_override) if gripper_override is not None else (1.0 if g > 0 else 0.0)
    action_8d = torch.tensor(
        [[
            new_world_pos[0], new_world_pos[1], new_world_pos[2],
            new_world_quat_wxyz[0], new_world_quat_wxyz[1], new_world_quat_wxyz[2], new_world_quat_wxyz[3],
            gripper,
        ]],
        device=env.device,
        dtype=torch.float32,
    )
    return action_8d, new_world_pos, new_world_quat_wxyz


def _setup_keyboard_teleop(env_cfg, args, callbacks=None):
    from isaaclab.devices import Se3Keyboard, Se3KeyboardCfg
    from isaaclab.devices.teleop_device_factory import create_teleop_device
    callbacks = callbacks or {}
    if hasattr(env_cfg, "teleop_devices") and "keyboard" in getattr(env_cfg.teleop_devices, "devices", {}):
        try:
            dev_cfg = env_cfg.teleop_devices.devices["keyboard"]
            dev_cfg.pos_sensitivity = float(args.keyboard_pos_sensitivity)
            dev_cfg.rot_sensitivity = float(args.keyboard_rot_sensitivity)
            print(
                f"[ForceDebug] keyboard: pos={dev_cfg.pos_sensitivity:.4f}, rot={dev_cfg.rot_sensitivity:.4f}"
            )
        except Exception:
            pass
        return create_teleop_device("keyboard", env_cfg.teleop_devices.devices, callbacks)
    teleop = Se3Keyboard(Se3KeyboardCfg(
        pos_sensitivity=float(args.keyboard_pos_sensitivity),
        rot_sensitivity=float(args.keyboard_rot_sensitivity),
        sim_device=args.device,
    ))
    for key, callback in callbacks.items():
        teleop.add_callback(key, callback)
    return teleop


def _run_keyboard_loop(env, env_cfg, task: str, args, simulation_app):
    rate = RateLimiter(int(args.step_hz))
    position_mode = "XarmUmi-Position-Tactile-v0" in task
    gripper_step = float(args.position_gripper_step)
    gripper_cmd = 0.0

    def _clamp01(x: float) -> float:
        return max(0.0, min(1.0, x))

    def _gripper_open_step():
        nonlocal gripper_cmd
        gripper_cmd = _clamp01(gripper_cmd + gripper_step)
        print(f"[ForceDebug] Position gripper -> {gripper_cmd:.2f} (open step)")

    def _gripper_close_step():
        nonlocal gripper_cmd
        gripper_cmd = _clamp01(gripper_cmd - gripper_step)
        print(f"[ForceDebug] Position gripper -> {gripper_cmd:.2f} (close step)")

    teleop_callbacks = {"O": _gripper_open_step, "P": _gripper_close_step} if position_mode else {}
    teleop = _setup_keyboard_teleop(env_cfg, args, teleop_callbacks)
    env.reset()
    teleop.reset()

    action_dim = int(env.action_space.shape[-1])
    force_plotter = LocalForcePlotter(title=f"Keyboard | {task}", interactive=bool(args.viz)) if (args.viz or args.save_plot) else None
    tactile_list = _get_tactile_sensor_list(args, task) if (args.viz_tactile or args.viz_tactile_depth) else []
    camera_view_list = _get_camera_view_list(args, task) if args.viz_camera else []
    recorded_forces = []
    step = 0
    world_target_pos = None
    world_target_quat_wxyz = None
    tactile_type = args.tactile_output_type

    if position_mode:
        obs0 = env.observation_manager.compute(update_history=True)
        policy0 = obs0.get("policy") or obs0
        gp0 = policy0.get("gripper_pos")
        if gp0 is not None and gp0.shape[-1] >= 1:
            close_position = float(getattr(env_cfg, "gripper_open_val", 0.048))
            if abs(close_position) > 1e-8:
                gripper_cmd = _gripper_joint_position_to_command(
                    float(gp0[0, 0].cpu().item()),
                    open_position=0.0,
                    close_position=close_position,
                )
        print(
            "[ForceDebug] 键盘: W/S A/D Q/E 平移, Z/X T/G C/V 旋转. Position 夹爪: O 开, P 关. Ctrl+C 退出."
        )
    else:
        print("[ForceDebug] 键盘: W/S A/D Q/E 平移, Z/X T/G C/V 旋转, K 夹爪. Ctrl+C 退出.")
    if camera_view_list:
        print(f"[ForceDebug] 相机: {camera_view_list}")
    if int(getattr(args, "max_steps", 0) or 0) > 0:
        print(f"[ForceDebug] --max_steps={int(args.max_steps)}：达到后将自动退出（无需 Ctrl+C）。")

    try:
        while simulation_app.is_running():
            raw_action = teleop.advance()
            if raw_action.dim() == 1:
                raw_action = raw_action.unsqueeze(0)
            action = raw_action
            if action.shape[-1] == 7 and action_dim == 8:
                action, world_target_pos, world_target_quat_wxyz = _teleop_7d_to_8d(
                    env, action, world_target_pos, world_target_quat_wxyz,
                    gripper_override=(gripper_cmd if position_mode else None),
                )
            elif position_mode and action.shape[-1] == action_dim and action_dim >= 1:
                action = action.clone()
                action[:, -1] = gripper_cmd
            actions = action.repeat(env.num_envs, 1)
            obs, *_ = env.step(actions)
            step += 1

            if args.print_every > 0 and step % args.print_every == 0:
                policy = obs.get("policy") or obs
                if "eef_pose" in policy:
                    eef = policy["eef_pose"][0].cpu().numpy()
                    pos, quat = eef[:3], eef[3:7]
                    gp = policy.get("gripper_pos")
                    gp_str = f" gripper={float(gp[0, 0].cpu()):.3f}" if gp is not None else ""
                    print(
                        f"[ForceDebug] step {step:04d} eef_pos=[{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}] "
                        f"eef_quat(wxyz)=[{quat[0]:.4f}, {quat[1]:.4f}, {quat[2]:.4f}, {quat[3]:.4f}]{gp_str}"
                    )
                raw = raw_action[0].cpu().numpy()
                if len(raw) == 7:
                    if position_mode:
                        print(
                            f"            cmd: delta_pos=[{raw[0]:.4f}, {raw[1]:.4f}, {raw[2]:.4f}] "
                            f"rotvec=[{raw[3]:.4f}, {raw[4]:.4f}, {raw[5]:.4f}] gripper_pos={gripper_cmd:.2f}"
                        )
                    else:
                        print(
                            f"            cmd: delta_pos=[{raw[0]:.4f}, {raw[1]:.4f}, {raw[2]:.4f}] "
                            f"rotvec=[{raw[3]:.4f}, {raw[4]:.4f}, {raw[5]:.4f}] gripper={raw[6]:.2f}"
                        )
                else:
                    print(
                        f"            cmd: pos=[{raw[0]:.4f}, {raw[1]:.4f}, {raw[2]:.4f}] "
                        f"quat(wxyz)=[{raw[3]:.4f}, {raw[4]:.4f}, {raw[5]:.4f}, {raw[6]:.4f}] gripper={raw[7]:.2f}"
                    )

            f = extract_local_gripper_force(obs)
            if f is not None:
                recorded_forces.append(f.copy())
                if args.print_every > 0 and step % args.print_every == 0:
                    print(f"            force_local L={f[0].tolist()} R={f[1].tolist()} N")
                if force_plotter:
                    force_plotter.update(f)
            if tactile_list:
                if args.viz_tactile:
                    _update_tactile_display(env, tactile_list, tactile_type)
                if args.viz_tactile_depth:
                    _update_tactile_depth_display(env, tactile_list)
            if camera_view_list:
                _update_camera_display(env, camera_view_list)
            rate.sleep(env)
            max_steps = int(getattr(args, "max_steps", 0) or 0)
            if max_steps > 0 and step >= max_steps:
                print(f"\n[ForceDebug] --max_steps={max_steps} 已达，正常退出。")
                break
    except KeyboardInterrupt:
        print("\n[ForceDebug] 已中断.")
    finally:
        if args.save_npz and recorded_forces:
            np.savez_compressed(
                args.save_npz,
                forces_local_lr=np.asarray(recorded_forces, dtype=np.float32),
                env=task,
                steps=step,
            )
        if args.save_plot and force_plotter:
            force_plotter.save(args.save_plot)
        if force_plotter:
            force_plotter.close()


def _run_vr_control_loop(
    env,
    env_cfg,
    task: str,
    args,
    simulation_app,
    *,
    use_hardware_gripper: bool,
):
    action_dim = int(env.action_space.shape[-1])
    if action_dim != 8:
        raise RuntimeError(
            f"VR 控制需要 8D absolute action，当前 action_dim={action_dim}。"
        )

    env.reset()
    initial_obs = env.observation_manager.compute(update_history=True)
    initial_policy = initial_obs.get("policy") or initial_obs
    if "eef_pose" not in initial_policy:
        raise RuntimeError("VR 控制需要 policy observation 中的 eef_pose。")
    eef_pose = initial_policy["eef_pose"][0].detach().cpu().numpy()
    if eef_pose.shape[0] < 7:
        raise RuntimeError(f"eef_pose 维度不足：{eef_pose.shape}。")

    world_target_pos = np.asarray(eef_pose[:3], dtype=np.float32).copy()
    world_target_quat_wxyz = np.asarray(eef_pose[3:7], dtype=np.float32).copy()
    gripper_cmd = 0.0
    gripper_pos = initial_policy.get("gripper_pos")
    if gripper_pos is not None and gripper_pos.shape[-1] >= 1:
        close_position = float(getattr(env_cfg, "gripper_open_val", 0.048))
        if abs(close_position) > 1e-8:
            gripper_cmd = _gripper_joint_position_to_command(
                float(gripper_pos[0, 0].detach().cpu().item()),
                open_position=0.0,
                close_position=close_position,
            )

    gripper_step = float(args.position_gripper_step)

    def _gripper_open_step():
        nonlocal gripper_cmd
        gripper_cmd = max(0.0, min(1.0, gripper_cmd + gripper_step))
        print(f"[ForceDebug][VR] Position gripper -> {gripper_cmd:.2f} (open step)")

    def _gripper_close_step():
        nonlocal gripper_cmd
        gripper_cmd = max(0.0, min(1.0, gripper_cmd - gripper_step))
        print(f"[ForceDebug][VR] Position gripper -> {gripper_cmd:.2f} (close step)")

    rate = RateLimiter(int(args.step_hz))
    force_plotter = (
        LocalForcePlotter(
            title=f"{args.control_source} | {task}",
            interactive=bool(args.viz),
        )
        if (args.viz or args.save_plot)
        else None
    )
    tactile_list = (
        _get_tactile_sensor_list(args, task)
        if (args.viz_tactile or args.viz_tactile_depth)
        else []
    )
    camera_view_list = _get_camera_view_list(args, task) if args.viz_camera else []
    tactile_type = args.tactile_output_type
    recorded_forces = []
    step = 0
    last_quest_pose = None
    quest = None
    hardware_gripper = None
    gripper_keyboard = None

    try:
        print("[ForceDebug][VR] 正在连接 Quest 左手柄...")
        quest = _connect_quest()
        pose_watchdog = _QuestPoseWatchdog()
        print("[ForceDebug][VR] Quest 左手柄连接成功。")

        if use_hardware_gripper:
            print(
                "[ForceDebug][VR] 正在连接实体夹爪："
                f"motor={args.motor_port}, servo={args.servo_port}"
            )
            hardware_gripper = _HardwareGripper(
                args.motor_port,
                args.servo_port,
            )
            print("[ForceDebug][VR] 实体夹爪已启用。")
        else:
            gripper_keyboard = _setup_keyboard_teleop(
                env_cfg,
                args,
                {
                    "O": _gripper_open_step,
                    "P": _gripper_close_step,
                },
            )
            gripper_keyboard.reset()
            print(
                "[ForceDebug][VR] Quest 控制机械臂；"
                "键盘 O/P 控制仿真夹爪。"
            )

        if camera_view_list:
            print(f"[ForceDebug][VR] 相机: {camera_view_list}")
        max_steps = int(getattr(args, "max_steps", 0) or 0)
        if max_steps > 0:
            print(f"[ForceDebug][VR] --max_steps={max_steps}")

        while simulation_app.is_running():
            if gripper_keyboard is not None:
                # 只处理 O/P 回调；键盘产生的机械臂动作不会送入 env.step。
                gripper_keyboard.advance()

            # 与 Quest 位姿更新解耦：短暂跟踪丢失期间仍持续同步实体夹爪；
            # 任一硬件反馈缺失会抛错并进入 finally 清理。
            if hardware_gripper is not None:
                gripper_cmd = hardware_gripper.update()

            current_quest_pose = pose_watchdog.observe(quest.get_left())
            if current_quest_pose is None:
                # 恢复跟踪后从新位姿重新锚定，避免把掉线期间的位姿跳变当成动作。
                last_quest_pose = None
                rate.sleep(env)
                continue

            if last_quest_pose is None:
                last_quest_pose = current_quest_pose.copy()
                rate.sleep(env)
                continue

            world_target_pos, world_target_quat_wxyz = _apply_quest_pose_delta(
                current_quest_pose,
                last_quest_pose,
                world_target_pos,
                world_target_quat_wxyz,
            )
            last_quest_pose = current_quest_pose.copy()

            action = torch.tensor(
                [
                    [
                        world_target_pos[0],
                        world_target_pos[1],
                        world_target_pos[2],
                        world_target_quat_wxyz[0],
                        world_target_quat_wxyz[1],
                        world_target_quat_wxyz[2],
                        world_target_quat_wxyz[3],
                        gripper_cmd,
                    ]
                ],
                dtype=torch.float32,
                device=env.device,
            )
            actions = action.repeat(env.num_envs, 1)
            obs, *_ = env.step(actions)
            step += 1

            if args.print_every > 0 and step % args.print_every == 0:
                policy = obs.get("policy") or obs
                actual_eef = policy.get("eef_pose")
                if actual_eef is not None:
                    actual = actual_eef[0].detach().cpu().numpy()
                    print(
                        f"[ForceDebug][VR] step {step:04d} "
                        f"eef_pos=[{actual[0]:.4f}, {actual[1]:.4f}, {actual[2]:.4f}] "
                        f"target_pos=[{world_target_pos[0]:.4f}, "
                        f"{world_target_pos[1]:.4f}, {world_target_pos[2]:.4f}] "
                        f"gripper={gripper_cmd:.3f}"
                    )

            force = extract_local_gripper_force(obs)
            if force is not None:
                recorded_forces.append(force.copy())
                if args.print_every > 0 and step % args.print_every == 0:
                    print(
                        f"            force_local "
                        f"L={force[0].tolist()} R={force[1].tolist()} N"
                    )
                if force_plotter:
                    force_plotter.update(force)

            if tactile_list:
                if args.viz_tactile:
                    _update_tactile_display(env, tactile_list, tactile_type)
                if args.viz_tactile_depth:
                    _update_tactile_depth_display(env, tactile_list)
            if camera_view_list:
                _update_camera_display(env, camera_view_list)

            rate.sleep(env)
            if max_steps > 0 and step >= max_steps:
                print(f"[ForceDebug][VR] --max_steps={max_steps} 已达。")
                break
    except KeyboardInterrupt:
        print("\n[ForceDebug][VR] 已中断。")
    finally:
        had_active_error = sys.exc_info()[0] is not None
        _finalize_vr_resources(
            quest=quest,
            hardware_gripper=hardware_gripper,
            args=args,
            recorded_forces=recorded_forces,
            task=task,
            step=step,
            force_plotter=force_plotter,
            had_active_error=had_active_error,
        )


def _run_vr_loop(env, env_cfg, task: str, args, simulation_app):
    return _run_vr_control_loop(
        env,
        env_cfg,
        task,
        args,
        simulation_app,
        use_hardware_gripper=False,
    )


def _run_vr_hardware_loop(env, env_cfg, task: str, args, simulation_app):
    return _run_vr_control_loop(
        env,
        env_cfg,
        task,
        args,
        simulation_app,
        use_hardware_gripper=True,
    )


def _dispatch_control_loop(env, env_cfg, task: str, args, simulation_app):
    if args.control_source == "keyboard":
        return _run_keyboard_loop(env, env_cfg, task, args, simulation_app)
    if args.control_source == "vr":
        return _run_vr_loop(env, env_cfg, task, args, simulation_app)
    return _run_vr_hardware_loop(env, env_cfg, task, args, simulation_app)


def main():
    args = build_argparser().parse_args()
    args.enable_cameras = True

    args.task_suite = validate_task_suite(args.task_domain, args.task_suite)
    if args.task_id is None:
        args.task_id = 0 if args.task_domain == "realworld" else 5
    _validate_control_source_args(args)

    simulation_app = None
    env = None
    try:
        app_launcher = AppLauncher(args)
        simulation_app = app_launcher.app

        try:
            import tac_manip  # noqa: F401
        except Exception as e:
            print(f"[ForceDebug] Warning: {e}")

        task = resolve_gym_task_id(
            args.robot, args.task_domain, args.task_suite, args.task_id, args.gripper_mode
        )
        if args.task_domain in {"libero", "realworld"}:
            _set_task_env_vars(args.task_suite, args.task_id)
        if args.task_domain == "realworld":
            os.environ["REALWORLD_TASK_SUITE"] = str(args.task_suite)
            os.environ["REALWORLD_TASK_ID"] = str(int(args.task_id))

        os.environ["TACTILE_BACKEND"] = args.tactile_backend
        print(f"[TactileBackend] TACTILE_BACKEND={args.tactile_backend}")

        import gymnasium as gym
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

        env_cfg = parse_env_cfg(task, device=args.device, num_envs=1)
        env_cfg.env_name = task
        if hasattr(env_cfg.terminations, "time_out"):
            env_cfg.terminations.time_out = None
        env_cfg.observations.policy.concatenate_terms = False
        env_cfg.sim.physx.enable_ccd = True

        env = gym.make(task, cfg=env_cfg).unwrapped
        _dispatch_control_loop(env, env_cfg, task, args, simulation_app)
    except Exception:
        if simulation_app is not None:
            # Kit can terminate the interpreter inside close(), before Python reports the error.
            traceback.print_exc()
            simulation_app.app.post_quit(1)
        raise
    finally:
        if (plt := sys.modules.get("matplotlib.pyplot")) is not None:
            for title in ("ForceDebug Tactile", "ForceDebug Tactile Depth", "ForceDebug Camera"):
                plt.close(title)
        if env is not None:
            try:
                from scripts.tools.common.camera_teardown import detach_camera_annotators

                detach_camera_annotators(env)
                env.close()
            except Exception as exc:
                print(f"[ForceDebug][ERROR] env.close failed: {exc}", file=sys.stderr)
        if simulation_app is not None:
            try:
                simulation_app.close()
            except Exception as exc:
                print(
                    f"[ForceDebug][ERROR] simulation_app.close failed: {exc}",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    main()
