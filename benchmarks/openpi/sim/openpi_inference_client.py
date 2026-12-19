# Copyright (c) 2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import re
import threading
import time
from datetime import datetime
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional

if TYPE_CHECKING:
    import gymnasium as gym
    from isaaclab.envs import ManagerBasedRLEnvCfg

# Add project root to Python path
project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Vendored client (benchmarks/openpi/openpi-client); needed when not installed via pip.
_openpi_client_src = project_root / "benchmarks" / "openpi" / "openpi-client" / "src"
if _openpi_client_src.is_dir() and str(_openpi_client_src) not in sys.path:
    sys.path.insert(0, str(_openpi_client_src))


def _openpi_websocket_client_policy():
    """Import lazily so ``import benchmarks.openpi.sim.openpi_inference_client`` works before ``SimulationApp``."""
    from openpi_client import websocket_client_policy

    return websocket_client_policy


import cv2
import numpy as np
import torch
import tyro
from isaaclab.app import AppLauncher
from isaacsim import SimulationApp

from benchmarks.common.metrics import (
    compute_contact_force_series_from_lr_forces,
    compute_topk_mean,
    is_stable_closed_gripper,
)
from benchmarks.common.tabero_eef_pose import OnlineWxyzRotvecTracker
from benchmarks.common.tactile_image_layout import (
    TACTILE_IMAGE_LAYOUT_CURRENT_LR,
    TACTILE_IMAGE_LAYOUT_MOSAIC_4X4,
    canonical_tactile_image_layout,
)
from benchmarks.common.pick_and_place_force_alignment import (
    FORCE_ALIGNMENT_PICK_AND_PLACE,
    PICK_AND_PLACE_FORCE_PROJECTION_BY_TASK_ID,
    align_pick_and_place_force_to_model,
)
from benchmarks.openpi import SIM_RESULTS_DIR
from benchmarks.openpi.sim import close_simulation_resources
from benchmarks.openpi.sim.closedloop_policy_inference import (
    ClosedLoopArguments,
    ClosedLoopPolicyInference,
)
from benchmarks.openpi.temporal_action_buffer import TemporalActionBuffer
from benchmarks.common.gripper_action_mapping import (
    XARM_SIM_GRIPPER_TRAVEL_M,
    PickAndPlaceForceAlignmentActionMapper,
    XarmSimActionChunkFilter,
    map_gripper_observation_to_model,
    map_model_gripper_unit_to_xarm_sim,
    map_model_actions_to_xarm_sim,
    select_model_action_chunk,
)


TARGET_IMAGE_HW = (224, 224)

_SAFE_DIR_RE = re.compile(r"[^a-zA-Z0-9._-]+")


CONTROL_MODE_TO_ENV = {
    "diffik": "Isaac-Libero-Franka-IK-v0",
    "osc": "Isaac-Libero-Franka-OscPose-v0",
    "hybrid": "Isaac-Libero-Franka-Hybrid-ContactForce-v0",
    "hybrid_tactile": "Isaac-Libero-Franka-Hybrid-Tactile-v0",
    "binary": "Isaac-Libero-Franka-IK-Camera-Tactile-v0",
}


LIBERO_TASK_SUITES = frozenset({"libero_goal", "libero_object", "libero_spatial", "libero_10", "libero_tactile"})


REALWORLD_TASK_SUITE = "pick_and_place"
REALWORLD_ENV_SUFFIX_BY_MODE = {
    "diffik": "Position-Tactile-v0",
    "osc": "Position-Tactile-v0",
    "hybrid": "Hybrid-Tactile-v0",
    "hybrid_tactile": "Hybrid-Tactile-v0",
}
PICK_AND_PLACE_BINARY_ENV = "Isaac-RealWorld-PickAndPlace-XarmUmi-IK-Camera-Tactile-v0"


def _normalize_task_suite(task_suite: str) -> str:
    suite = str(task_suite).lower().strip().replace("-", "_")
    return REALWORLD_TASK_SUITE if suite == "pickandplace" else suite


def validate_task_suite(task_domain: str, task_suite: str) -> str:
    domain = str(task_domain).lower().strip()
    suite = _normalize_task_suite(task_suite)
    if domain == "libero":
        if suite in LIBERO_TASK_SUITES:
            return suite
        if suite == REALWORLD_TASK_SUITE:
            raise ValueError(f"task_suite={task_suite!r} belongs to realworld. Use task_domain='realworld'.")
        raise ValueError(f"Invalid libero task_suite={task_suite!r}. Allowed: {sorted(LIBERO_TASK_SUITES)}")
    if domain == "realworld":
        if suite == REALWORLD_TASK_SUITE:
            return suite
        if suite in LIBERO_TASK_SUITES:
            raise ValueError(f"task_suite={task_suite!r} belongs to libero. Use task_domain='libero'.")
        raise ValueError(f"Invalid realworld task_suite={task_suite!r}. Use {REALWORLD_TASK_SUITE!r}.")
    raise ValueError(f"Unsupported task_domain={task_domain!r}. Allowed: ['libero', 'realworld']")


def set_task_env_vars(task_domain: str, task_suite: str, task_id: int) -> None:
    os.environ["TASK_SUITE"] = str(task_suite)
    os.environ["TASK_ID"] = str(int(task_id))
    if str(task_domain).lower().strip() == "realworld":
        os.environ.setdefault("TACTILE_BACKEND", "xensim")
        os.environ["REALWORLD_TASK_SUITE"] = str(task_suite)
        os.environ["REALWORLD_TASK_ID"] = str(int(task_id))


class _AsyncSimulationPolicy:
    """Latest observation/result slots; only the caller may touch Isaac state.

    Steps are env.step() ticks, never wall time. The worker consumes a copied CPU
    observation and performs only RPC/validation. The simulation admits new chunks
    before every step and samples the reference TemporalActionBuffer on its clock.
    """

    def __init__(
        self,
        client,
        *,
        min_steps: int,
        action_dt: float,
        clock: Callable[[], float],
        action_dim: int,
        startup_timeout: float,
        timeout: float,
        is_running: Callable[[], bool],
    ) -> None:
        self.client = client
        if not np.isfinite(action_dt) or action_dt <= 0:
            raise ValueError("Simulation action_dt must be positive and finite")
        self.min_steps, self.action_dim = min_steps, action_dim
        self.action_dt, self.clock = float(action_dt), clock
        self._trajectory = TemporalActionBuffer(action_dt=self.action_dt, max_chunk_steps=None)
        self._clock_origin: float | None = None
        self._element: dict | None = None
        self._chunk_id = 0
        self._last_executed_generation = -1
        self._pending_generation = -1
        self.startup_timeout, self.timeout, self.is_running = startup_timeout, timeout, is_running
        self._condition = threading.Condition()
        self._episode = 0
        self._observation: tuple[int, int, dict] | None = None
        self._result: tuple[int, dict, np.ndarray] | None = None
        self._last_sent_step: int | None = None
        self._last_published_step = -1
        self._error: Exception | None = None
        self._stopped = False
        self._first_result = True
        self._worker = threading.Thread(target=self._infer_loop, name="openpi-sim-infer", daemon=True)

    def __enter__(self):
        self._worker.start()
        return self

    def begin_episode(self) -> None:
        with self._condition:
            self._episode += 1
            self._observation = self._result = None
            self._last_sent_step = None
            self._last_published_step = -1
            self._first_result = True
            self._clock_origin = None
            self._element = None
            self._trajectory.stop()
            self._trajectory = TemporalActionBuffer(action_dt=self.action_dt, max_chunk_steps=None)
            self._last_executed_generation = self._pending_generation = -1

    def _sim_time(self, step: int) -> float:
        """Normalize numerical clock drift; never hide an extra or missing step."""
        raw = float(self.clock())
        if not np.isfinite(raw):
            raise RuntimeError("Non-finite simulator clock")
        if self._clock_origin is None:
            if step != 0:
                raise RuntimeError("Simulation clock must be anchored before execution")
            self._clock_origin = raw
        elapsed, expected = raw - self._clock_origin, step * self.action_dt
        tolerance = min(self.action_dt * 0.001, max(1e-6, abs(expected) * 1e-6))
        if abs(elapsed - expected) > tolerance:
            raise RuntimeError(f"Unexpected simulation clock: {elapsed} != {expected}")
        return expected

    def wants_observation(self, step: int) -> bool:
        with self._condition:
            if self._error is not None:
                raise RuntimeError("Asynchronous simulation inference failed") from self._error
            return step > self._last_published_step and (
                self._last_sent_step is None or step - self._last_sent_step >= self.min_steps
            )

    def publish(self, step: int, element: dict) -> None:
        # Deepcopy preserves aliases but detaches all NumPy views from live sensors.
        now = self._sim_time(step)
        snapshot = copy.deepcopy(element)
        with self._condition:
            # The worker can start a newer queued request while deepcopy runs.
            # Recheck under the same lock used to admit RPCs.
            if step <= self._last_published_step or (
                self._last_sent_step is not None and step - self._last_sent_step < self.min_steps
            ):
                return
            self._observation = (self._episode, step, snapshot)
            self._last_published_step = step
            self._condition.notify_all()
        if step == 0:
            anchor = np.zeros(self.action_dim, dtype=np.float32)
            anchor[:7] = np.asarray(snapshot["state"])[:7]
            self._trajectory.record_sent(now, anchor)

    def _infer_loop(self) -> None:
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._stopped or self._observation is not None)
                    if self._stopped:
                        return
                    episode, step, element = self._observation
                    self._observation = None
                    self._last_sent_step = step
                # The reference async path fuses the complete returned horizon.
                # replan_steps remains the synchronous prefix and episode-budget unit.
                actions = np.asarray(self.client.infer(element)["actions"], dtype=np.float32)
                if actions.ndim != 2 or actions.shape[1] < self.action_dim:
                    raise ValueError(f"Invalid asynchronous action chunk: {actions.shape}")
                actions = actions[:, : self.action_dim].copy()
                if not np.isfinite(actions).all():
                    raise ValueError("Non-finite asynchronous action chunk")
                if len(actions) <= self.min_steps:
                    raise ValueError("Action chunk must be longer than async_min_sim_steps")
                with self._condition:
                    if self._stopped:
                        return
                    if episode == self._episode:
                        self._result = (step, element, actions.copy())
                        self._condition.notify_all()
        except Exception as exc:
            with self._condition:
                self._error = exc
                self._condition.notify_all()

    def take(self, step: int) -> tuple[dict, np.ndarray, bool]:
        """Incorporate the latest result and fuse the next simulator target."""
        now = self._sim_time(step)
        deadline = time.monotonic() + (self.startup_timeout if self._first_result else self.timeout)
        while True:
            with self._condition:
                if self._error is not None:
                    raise RuntimeError("Asynchronous simulation inference failed") from self._error
                if self._stopped or not self.is_running():
                    raise RuntimeError("Simulation stopped while waiting for asynchronous inference")
                result, self._result = self._result, None
            if result is not None:
                obs_step, element, actions = result
                if obs_step > step:
                    raise RuntimeError("Inference observation is ahead of the simulator")
                admitted = self._trajectory.add_chunk(
                    actions,
                    master_ts=obs_step * self.action_dt,
                    chunk_id=self._chunk_id,
                    admitted_at=now,
                )
                self._chunk_id += 1
                if admitted:
                    self._element = element
            sample = self._trajectory.sample(now + self.action_dt)
            if sample.status == "active":
                self._first_result = False
                self._pending_generation = sample.generation
                return (
                    self._element,
                    sample.action.astype(np.float32)[None],
                    sample.generation != self._last_executed_generation,
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Asynchronous inference timed out; simulator clock is paused")
            with self._condition:
                if self._result is None and self._error is None and not self._stopped:
                    self._condition.wait(min(remaining, 0.1))

    def record_executed(self, step: int, model_action: np.ndarray) -> None:
        # The next interpolation starts at the target actually sent, including
        # pose filtering; gripper/force coordinates remain in model space.
        self._trajectory.record_sent(self._sim_time(step), model_action)
        self._last_executed_generation = self._pending_generation

    def __exit__(self, exc_type, exc, tb):
        with self._condition:
            self._stopped = True
            self._observation = self._result = None
            self._condition.notify_all()
        self._trajectory.stop()
        # Closing the socket wakes a worker blocked in recv(), including on Ctrl+C.
        try:
            self.client.close()
        finally:
            self._worker.join(timeout=5.0)
        if self._worker.is_alive():
            raise RuntimeError("Asynchronous inference worker did not stop after connection close")


def _should_enable_force_position_visualizer(
    *,
    debug_mode: int,
    task_domain: str,
    control_mode: str,
    num_envs: int,
) -> bool:
    """Return whether mode 4 supports the resolved runtime configuration."""
    return (
        debug_mode == 4
        and task_domain in {"libero", "realworld"}
        and control_mode in {"hybrid", "hybrid_tactile"}
        and num_envs == 1
    )


def _sanitize_dirname(name: str) -> str:
    """Sanitize a string to be safe as a single path component."""
    s = (name or "").strip()
    if not s:
        return "none"
    s = s.replace(" ", "_")
    s = _SAFE_DIR_RE.sub("_", s)
    s = s.strip("._-")
    return s or "none"


def _build_mode6_run_dir(
    debug_path: str | Path,
    timestamp: str,
    exact_run_dir: str | Path = "",
) -> Path:
    """Return an exact evaluator run directory or the direct-client fallback."""
    if str(exact_run_dir).strip():
        return Path(exact_run_dir)
    return Path(debug_path) / timestamp


def _to_uint8_rgb(img) -> np.ndarray:
    """Convert an image tensor/ndarray to uint8 RGB numpy array."""
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()
    img = np.asarray(img)
    if img.dtype in (np.float32, np.float64):
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = img.astype(np.uint8)
    return img


def _force_scalars_from_13d_action(action: object) -> tuple[float | None, float | None]:
    """Return squeeze/applied-force scalars for one 13D action."""

    try:
        values = np.asarray(action, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError):
        return None, None
    if values.size < 13 or not np.all(np.isfinite(values[7:13])):
        return None, None
    series = compute_contact_force_series_from_lr_forces(
        fL=values[None, 7:10],
        fR=values[None, 10:13],
    )
    return float(series.squeeze[0]), float(series.external_norm[0])


def _resize_rgb_image_area(
    img,
    *,
    target_hw: tuple[int, int] = TARGET_IMAGE_HW,
) -> np.ndarray:
    """Convert one RGB image to uint8, then resize it with INTER_AREA."""
    target_h, target_w = target_hw
    return cv2.resize(
        _to_uint8_rgb(img),
        (target_w, target_h),
        interpolation=cv2.INTER_AREA,
    )


def _resize_rgb_batch_area(
    frames,
    *,
    target_hw: tuple[int, int] = TARGET_IMAGE_HW,
) -> np.ndarray:
    """Resize a batch of RGB images like the Tabero converter."""
    if isinstance(frames, torch.Tensor):
        frames = frames.detach().cpu().numpy()
    frames = np.asarray(frames)
    if frames.ndim != 4:
        raise ValueError(f"Expected batched RGB frames with 4 dimensions, got {frames.shape}.")
    return np.stack([_resize_rgb_image_area(frame, target_hw=target_hw) for frame in frames], axis=0)


def _pad_history_front(items: list[np.ndarray], target_len: int) -> list[np.ndarray]:
    """Pad a history list by repeating the earliest item (front-padding)."""
    if target_len <= 0:
        return []
    if len(items) == 0:
        raise ValueError('Cannot pad empty history.')
    if len(items) >= target_len:
        return items[-target_len:]
    pad_n = target_len - len(items)
    return [items[0]] * pad_n + items


def _build_tactile_mosaic(
    left_hist: list[np.ndarray],
    right_hist: list[np.ndarray],
    *,
    out_hw: tuple[int, int] = TARGET_IMAGE_HW,
) -> np.ndarray:
    """Build the converter-aligned 4x4 tactile mosaic (left 4x2 + right 4x2)."""
    H_out, W_out = out_hw
    cell_h, cell_w = H_out // 4, W_out // 4
    canvas = np.zeros((H_out, W_out, 3), dtype=np.uint8)

    # Layout:
    # - Left finger: 4x2 grid in columns 0..1
    # - Right finger: 4x2 grid in columns 2..3
    for k in range(8):
        r = k // 2  # 0..3
        c = k % 2  # 0..1
        y0, y1 = r * cell_h, (r + 1) * cell_h

        # left
        x0, x1 = c * cell_w, (c + 1) * cell_w
        canvas[y0:y1, x0:x1] = cv2.resize(
            left_hist[k],
            (cell_w, cell_h),
            interpolation=cv2.INTER_AREA,
        )

        # right
        x0, x1 = (c + 2) * cell_w, (c + 3) * cell_w
        canvas[y0:y1, x0:x1] = cv2.resize(
            right_hist[k],
            (cell_w, cell_h),
            interpolation=cv2.INTER_AREA,
        )

    return canvas


def _build_tactile_current_lr(
    left_frame: np.ndarray,
    right_frame: np.ndarray,
    *,
    out_hw: tuple[int, int] = TARGET_IMAGE_HW,
) -> np.ndarray:
    """Converter-aligned current left/right side-by-side layout (final 224x224)."""
    h_out, w_out = out_hw
    half_w = w_out // 2
    canvas = np.zeros((h_out, w_out, 3), dtype=np.uint8)
    canvas[:, :half_w] = cv2.resize(
        left_frame,
        (half_w, h_out),
        interpolation=cv2.INTER_AREA,
    )
    canvas[:, half_w:] = cv2.resize(
        right_frame,
        (w_out - half_w, h_out),
        interpolation=cv2.INTER_AREA,
    )
    return canvas


class _OnlineTactileBuffer:
    """Maintain online tactile/force/marker histories to match Tabero dataset fields."""

    def __init__(
        self,
        *,
        tactile_sensors: tuple[str, str],
        tactile_output_type: str,
        tactile_history_len: int = 8,
        force_history_len: int = 8,
        marker_history_len: int = 8,
        tactile_image_layout: str = TACTILE_IMAGE_LAYOUT_MOSAIC_4X4,
        force_alignment_task_id: int | None = None,
    ) -> None:
        tactile_image_layout = canonical_tactile_image_layout(tactile_image_layout)
        if tactile_image_layout == TACTILE_IMAGE_LAYOUT_MOSAIC_4X4 and tactile_history_len != 8:
            raise ValueError('tactile_history_len must be 8 to match the 4x4 mosaic layout.')
        self.tactile_sensors = tactile_sensors
        self.tactile_output_type = tactile_output_type
        self.tactile_image_layout = tactile_image_layout
        self.force_history_len = force_history_len
        self.marker_history_len = marker_history_len
        self.force_alignment_task_id = force_alignment_task_id
        if force_alignment_task_id is not None:
            align_pick_and_place_force_to_model(np.zeros((1, 6)), task_id=force_alignment_task_id)
        self.reset()

    def reset(self) -> None:
        self._left_frames: deque[np.ndarray] = deque(maxlen=8)
        self._right_frames: deque[np.ndarray] = deque(maxlen=8)
        self._force_hist: deque[np.ndarray] = deque(maxlen=self.force_history_len)
        self._marker_hist: deque[np.ndarray] = deque(maxlen=self.marker_history_len)
        self._marker_init: np.ndarray | None = None
        self._open_force_samples: deque[np.ndarray] = deque(maxlen=32)
        self._open_force_baseline = np.zeros(6, dtype=np.float32)
        self._force_baseline_frozen = False

    def update_tactile_frames(self, env, env_id: int = 0) -> None:
        left_name, right_name = self.tactile_sensors
        left_img = env.unwrapped.scene.sensors[left_name].data.output[self.tactile_output_type][env_id]
        right_img = env.unwrapped.scene.sensors[right_name].data.output[self.tactile_output_type][env_id]
        self._left_frames.append(_resize_rgb_image_area(left_img, target_hw=TARGET_IMAGE_HW))
        self._right_frames.append(_resize_rgb_image_area(right_img, target_hw=TARGET_IMAGE_HW))

    def update_force(self, obs: dict) -> None:
        policy_obs = obs.get('policy', {}) if isinstance(obs, dict) else {}
        if not isinstance(policy_obs, dict) or 'gripper_net_force' not in policy_obs:
            return
        gnf = policy_obs['gripper_net_force']
        if isinstance(gnf, torch.Tensor):
            gnf = gnf.detach().cpu().numpy()
        gnf = np.asarray(gnf)
        gnf0 = np.squeeze(gnf, axis=0)
        if gnf0.ndim == 2:
            # (2,3)
            inst = gnf0.reshape(6).astype(np.float32)
        else:
            # (H,2,3): take current step at index 0
            inst = gnf0[0].reshape(6).astype(np.float32)
        if self.force_alignment_task_id is not None:
            # Estimate the same open-phase offset as conversion, using only past
            # open observations. Freeze it when closing/contact begins.
            gripper = policy_obs.get('gripper_pos')
            if isinstance(gripper, torch.Tensor):
                gripper = gripper.detach().cpu().numpy()
            is_open = (
                gripper is not None
                and abs(float(np.asarray(gripper).reshape(-1)[0])) <= 0.1 * XARM_SIM_GRIPPER_TRAVEL_M
            )
            no_compression = max(float(inst[2]), -float(inst[5])) < 0.5
            if not self._force_baseline_frozen:
                if is_open and no_compression:
                    self._open_force_samples.append(inst.copy())
                    self._open_force_baseline = np.median(self._open_force_samples, axis=0)
                else:
                    self._force_baseline_frozen = True
            inst = align_pick_and_place_force_to_model(
                inst[None], task_id=self.force_alignment_task_id,
                open_force_baseline=self._open_force_baseline,
            )[0]
        self._force_hist.append(inst)

    def update_marker_motion(self, obs: dict) -> None:
        policy_obs = obs.get('policy', {}) if isinstance(obs, dict) else {}
        if not isinstance(policy_obs, dict) or 'gripper_marker_motion' not in policy_obs:
            return
        gmm = policy_obs['gripper_marker_motion']
        if isinstance(gmm, torch.Tensor):
            gmm = gmm.detach().cpu().numpy()
        gmm = np.asarray(gmm)
        gmm0 = np.squeeze(gmm, axis=0)
        if gmm0.ndim != 4:
            return
        # (2,2,M,2): sensor, (init/current), marker, xy
        init_pos = gmm0[:, 0, :, :].reshape(-1, 2).astype(np.float32)  # (2*M,2)
        curr_pos = gmm0[:, 1, :, :].reshape(-1, 2).astype(np.float32)  # (2*M,2)
        if self._marker_init is None:
            self._marker_init = init_pos
        self._marker_hist.append(curr_pos)

    def get_tactile_image(self) -> np.ndarray | None:
        if len(self._left_frames) == 0 or len(self._right_frames) == 0:
            return None
        if self.tactile_image_layout == TACTILE_IMAGE_LAYOUT_CURRENT_LR:
            return _build_tactile_current_lr(
                self._left_frames[-1],
                self._right_frames[-1],
                out_hw=TARGET_IMAGE_HW,
            )
        left_hist = _pad_history_front(list(self._left_frames), 8)
        right_hist = _pad_history_front(list(self._right_frames), 8)
        return _build_tactile_mosaic(left_hist, right_hist, out_hw=TARGET_IMAGE_HW)

    def get_force_history(self) -> np.ndarray | None:
        if len(self._force_hist) == 0:
            return None
        hist = _pad_history_front([x.astype(np.float32) for x in self._force_hist], self.force_history_len)
        return np.stack(hist, axis=0).astype(np.float32)  # (H,6)

    def get_marker_motion(self) -> np.ndarray | None:
        if self._marker_init is None or len(self._marker_hist) == 0:
            return None
        hist = _pad_history_front([x.astype(np.float32) for x in self._marker_hist], self.marker_history_len)
        out = np.zeros((1 + self.marker_history_len, self._marker_init.shape[0], 2), dtype=np.float32)
        out[0] = self._marker_init
        out[1:] = np.stack(hist, axis=0)
        return out


class OnlineTactileHistoryUpdater:
    """Seed once per episode, then append model-facing histories after every step."""

    def __init__(self, buffer, *, control_mode: str) -> None:
        self._buffer = buffer
        self._include_tactile = str(control_mode) in {"hybrid_tactile", "binary"}
        self._seeded = False

    def reset(self) -> None:
        self._buffer.reset()
        self._seeded = False

    def _append(self, env, obs: dict) -> None:
        self._buffer.update_force(obs)
        if not self._include_tactile:
            return
        try:
            self._buffer.update_tactile_frames(env, env_id=0)
        except Exception:
            pass
        self._buffer.update_marker_motion(obs)

    def before_inference(self, env, obs: dict) -> None:
        if self._seeded:
            return
        self._append(env, obs)
        self._seeded = True

    def after_step(self, env, obs: dict) -> None:
        self._append(env, obs)
        self._seeded = True


def _json_float_list(values, ndigits: int = 6) -> list[float]:
    return [round(float(x), ndigits) for x in values]


def snapshot_task_object_poses(env, env_id: int = 0) -> dict[str, dict[str, list[float]]]:
    """Record task-object root poses in the env frame: ``{name: {pos, quat_wxyz}}``."""
    unwrapped = env.unwrapped
    scene = unwrapped.scene
    names: list[str] = []
    cfg = getattr(unwrapped, "cfg", None)
    for attr in ("realworld_config", "libero_config"):
        task_cfg = getattr(cfg, attr, None)
        objects = getattr(task_cfg, "objects", None)
        if isinstance(objects, dict) and objects:
            names = list(objects.keys())
            break
    if not names:
        rigid_objects = getattr(scene, "rigid_objects", None)
        if rigid_objects is not None:
            names = list(rigid_objects.keys())

    origin = None
    env_origins = getattr(scene, "env_origins", None)
    if env_origins is not None:
        origin = env_origins[env_id]

    poses: dict[str, dict[str, list[float]]] = {}
    for name in names:
        try:
            asset = scene[name]
        except Exception:
            continue
        data = getattr(asset, "data", None)
        if data is None or not hasattr(data, "root_pos_w") or not hasattr(data, "root_quat_w"):
            continue
        pos_w = data.root_pos_w[env_id]
        pos = pos_w - origin if origin is not None else pos_w
        quat = data.root_quat_w[env_id]
        if hasattr(pos, "detach"):
            pos = pos.detach().cpu().tolist()
        if hasattr(quat, "detach"):
            quat = quat.detach().cpu().tolist()
        poses[name] = {
            "pos": _json_float_list(pos),
            "quat_wxyz": _json_float_list(quat),
        }
    return poses


@dataclass
class OpenpiClientArguments(ClosedLoopArguments):

    record_images: bool = False
    record_videos: bool = False
    num_envs: int = 1
    background_env_usd_path: str | None = None
    record_camera_output_path: str | None = None

    # Server connection parameters
    server_host: str = "127.0.1.1"
    server_port: int = 8000
    target_image_size: tuple[int, int, int] = (224, 224, 3)

    # Simulator specific parameters
    # Default to headless to avoid X11/GLX BadMatch crashes on servers or misconfigured displays.
    # If you want a GUI window, pass: --no-headless
    headless: bool = True
    seed: int = 11
    # Exact result path. Defaults to a new inference run directory under evaluation_results/sim.
    eval_result_path: Path | None = None
    # RealWorld Isaac simulation only; Tyro flag: --randomize-light.
    randomize_light: bool = False
    # debug_mode:
    #   0: 关闭额外调试输出，仅保存基础评测结果
    #   1: 在 0 的基础上额外保存动作 (action_XXXX.npy)
    #   2: 在 1 的基础上额外保存相机帧到 debug_path
    #   3: 在 2 的基础上额外 dump 关节状态 / 图像序列
    #   4: 在 0 的基础上开启 Hybrid 力–位混合可视化（不依赖 1-3 的其它 dump）
    #   5: 保存逐帧挤压力（预测/实测）到 <debug_path>/gripper_force/。
    #   6: 逐帧保存：
    #        - 双相机 RGB（第三人称 agentview + 腕部 eye_in_hand）
    #        - 左右指触觉图像（RealWorld 跟随 tactile_output_type，LIBERO 保留 markers_rgb）
    #        - 夹持/外力的预测量与实测量（含 3D 向量与 squeeze/ap 派生指标）
    #      输出目录：<debug_run_dir>/exp_XXX/...；未指定时回退到 <debug_path>/<timestamp>/exp_XXX/...
    #   7: 实时绘制当前 experiment 内 gripper 指令、实际执行值与跟踪误差，不保存文件
    debug_mode: int = 0
    # Debug output directory. Defaults to a debug subdirectory beside result.json.
    debug_path: str = ""
    # Optional exact mode-6 run directory supplied by a batch evaluator.
    debug_run_dir: str = ""

    camera_names: tuple[str] = ("agentview_cam", "eye_in_hand_cam")
    tactile_sensor_names: tuple[str, str] | None = None
    tactile_output_type: str = "tactile_rgb"  # or "markers_rgb"
    tactile_image_layout: str = TACTILE_IMAGE_LAYOUT_MOSAIC_4X4
    tactile_history_len: int = 8
    force_history_len: int = 8
    marker_history_len: int = 8
    num_steps_wait: int = 5  # Number of steps to wait for objects to stabilize i n sim
    replan_steps: int = 10  # For each action, will execute replan_steps times
    max_inference_steps: int = 30  # max number of inference steps to run
    # Async keeps the same simulation-step budget: max_inference_steps * replan_steps.
    # --inference-mode sync restores sequential RPC/execution.
    inference_mode: str = "async"
    async_min_sim_steps: int = 5  # Minimum env.step() ticks between requests, not seconds.
    async_startup_timeout_sec: float = 600.0
    async_timeout_sec: float = 30.0
    num_success_steps: int = 8  # continuous success steps to consider the policy as successful
    num_total_experiments: int = 50  # total number of experiments to do policy evaluation

    # Simulation domain: Libero or realworld XArm UMI.
    task_domain: str = "libero"

    # Control mode parameters
    # Supported modes:
    #   - "diffik": Task-space control via Differential IK
    #   - "osc":    Task-space control via OSC
    #   - "hybrid":  Hybrid force–position control (ContactForce)
    #   - "hybrid_tactile": Hybrid force–position + tactile observations (GelSight)
    #   - "binary": LIBERO only, IK + tactile observations with a binary gripper
    #
    # OpenPI server always returns a 32D action vector (padded), but:
    #   - For "diffik"/"osc": we use the first 7D
    #       (x, y, z, rx, ry, rz, gripper) - axis-angle + gripper
    #       and convert it to 8D quaternion before sending to the env:
    #       (x, y, z, qw, qx, qy, qz, gripper)
    #   - For "hybrid"/"hybrid_tactile": we use the first 13D **directly** as the Hybrid action:
    #       (x, y, z, rx, ry, rz, gripper, fL(3), fR(3))  -- no zero padding on the client side
    control_mode: str = ""
    task: str = ""  # Will be auto-set based on control_mode if not provided

    # Ablation (short flag): tactile obs/model branch, but execute absolute 7D task-space actions.
    # - Env still expects 13D in tactile mode: pad force dims with zeros
    # - Disable pos_kp/squeeze_kp corrections at runtime
    abs7d: bool = False

    # Task setup parameters
    task_suite: str = ""
    task_id: int | None = None
    task_config_path: Path | None = None
    language_instruction: str = ""

    # Realworld XArm UMI simulation options. These are ignored for Libero.
    relax_missing_hdf5: bool = True
    squeeze_method: Literal["min", "sum"] = "min"
    # Auto enables Pick and Place force alignment for hybrid simulation.
    # Use "none" for policies trained on unaligned forces.
    force_alignment: str | None = "auto"
    force_alignment_task_id: int | None = None
    invert_gripper_output: bool = True
    abs_gripper_output: bool = False
    smooth_action_chunks: bool = True
    action_transition_steps: int = 3
    max_position_step_m: float = 0.008
    max_position_delta_change_m: float = 0.006
    max_orientation_step_deg: float = 2.0
    max_orientation_delta_change_deg: float = 1.5

    # Optional: prompt adverb augmentation (Tabero-style).
    # Keep CLI flags compatible with benchmarks/openpi/sim/openpi_task_eval.py:
    #   --prompt-adverb, --prompt-adverbs, --prompt-seed
    prompt_adverb: str = ""
    prompt_adverbs: tuple[str, ...] = ()
    prompt_seed: int = 0

    # HDF5 dataset parameters for initial state loading
    hdf5_folder: Optional[Path] = None  # Direct path to HDF5 folder, will be set from environment or default
    # Alternative: use data_root + hdf5_folder_path if you prefer structured approach
    data_root: Optional[Path] = None  # Optional: root directory for all data
    hdf5_folder_path: Optional[str] = None  # Optional: relative path from data_root to HDF5 folder


_BLACKLIST_PKGS = ["utils", ".mdp", "pick_place"]


def resolve_openpi_runtime(args: OpenpiClientArguments) -> None:
    """Resolve domain-specific defaults before launching Isaac."""
    if args.inference_mode not in {"sync", "async"}:
        raise ValueError("inference_mode must be sync or async")
    if args.replan_steps < 1 or args.max_inference_steps < 1:
        raise ValueError("replan_steps and max_inference_steps must be positive")
    if args.inference_mode == "async":
        if os.environ.get("USE_RELATIVE_MODE", "false").strip().lower() in {"true", "1"}:
            raise ValueError("Async simulation inference requires absolute pose control (USE_RELATIVE_MODE=False)")
        if args.num_envs != 1:
            raise ValueError("Async simulation inference requires num_envs=1")
        if args.async_min_sim_steps < 1:
            raise ValueError("async_min_sim_steps must be positive")
        for value in (args.async_startup_timeout_sec, args.async_timeout_sec):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Async timeouts must be finite and positive")
    domain = str(args.task_domain).lower().strip()
    if domain not in {"libero", "realworld"}:
        raise ValueError("task_domain must be 'libero' or 'realworld'")
    args.task_domain = domain

    args.control_mode = str(args.control_mode).lower().strip()
    if not args.control_mode:
        args.control_mode = "diffik" if domain == "libero" else "hybrid_tactile"
    environment_modes = CONTROL_MODE_TO_ENV if domain == "libero" else REALWORLD_ENV_SUFFIX_BY_MODE
    if args.control_mode not in environment_modes:
        raise ValueError(
            f"Invalid control_mode for task_domain={domain!r}: {args.control_mode!r}. "
            f"Allowed: {sorted(environment_modes)}"
        )
    if args.task == PICK_AND_PLACE_BINARY_ENV:
        raise ValueError("The pick_and_place binary gripper environment is only used for replay.")

    if not args.task_suite:
        args.task_suite = "libero_goal" if domain == "libero" else REALWORLD_TASK_SUITE
    args.task_suite = validate_task_suite(domain, args.task_suite)
    if args.task_id is None:
        args.task_id = 1 if domain == "libero" else 0

    if args.force_alignment == "auto":
        args.force_alignment = (
            FORCE_ALIGNMENT_PICK_AND_PLACE
            if domain == "realworld"
            and args.task_suite == REALWORLD_TASK_SUITE
            and args.task_id in PICK_AND_PLACE_FORCE_PROJECTION_BY_TASK_ID
            and args.control_mode in {"hybrid", "hybrid_tactile"}
            and not args.abs7d
            and args.invert_gripper_output
            else None
        )
    elif args.force_alignment == "none":
        args.force_alignment = None
    if args.force_alignment == FORCE_ALIGNMENT_PICK_AND_PLACE and args.force_alignment_task_id is None:
        args.force_alignment_task_id = args.task_id

    if args.task_config_path is None:
        args.task_config_path = project_root / "benchmarks" / "datasets" / domain / "config"
    if args.tactile_sensor_names is None:
        args.tactile_sensor_names = (
            ("gsmini_left", "gsmini_right")
            if domain == "libero"
            else ("xense_left", "xense_right")
        )

    if domain == "libero":
        args.task = args.task or CONTROL_MODE_TO_ENV[args.control_mode]
        return

    suffix = REALWORLD_ENV_SUFFIX_BY_MODE[args.control_mode]
    args.task = args.task or f"Isaac-RealWorld-PickAndPlace-XarmUmi-{suffix}"
    set_task_env_vars(domain, args.task_suite, args.task_id)
    if args.relax_missing_hdf5 and args.hdf5_folder is None:
        if not os.environ.get("TACMANIP_HDF5_FOLDER"):
            if not (
                os.environ.get("TACMANIP_DATA_ROOT")
                and os.environ.get("TACMANIP_HDF5_FOLDER_PATH")
            ):
                args.hdf5_folder = project_root
                print("[OpenPI] realworld relax_missing_hdf5: using repo root.")


def build_openpi_action_mapper(
    args: OpenpiClientArguments,
    env,
) -> Callable[..., np.ndarray] | None:
    """Build the realworld XArm action mapper without mutating module globals."""
    if args.force_alignment is not None:
        if args.force_alignment != FORCE_ALIGNMENT_PICK_AND_PLACE:
            raise ValueError(
                f"Unknown force alignment mode: {args.force_alignment!r}; "
                f"expected {FORCE_ALIGNMENT_PICK_AND_PLACE!r}"
            )
        if args.force_alignment_task_id is None:
            raise ValueError("--force-alignment requires --force-alignment-task-id 0..5")
        if args.task_domain != "realworld" or args.control_mode not in {
            "hybrid",
            "hybrid_tactile",
        }:
            raise ValueError(
                "--force-alignment is only supported for realworld hybrid/hybrid_tactile control"
            )
        if args.abs7d:
            raise ValueError("--force-alignment cannot be combined with --abs7d")
    elif args.force_alignment_task_id is not None:
        raise ValueError("--force-alignment-task-id requires --force-alignment")
    if args.task_domain != "realworld" or args.control_mode not in {"hybrid", "hybrid_tactile"}:
        return None
    if args.control_mode == "hybrid_tactile" and args.abs7d:
        return None
    if not args.invert_gripper_output:
        if args.smooth_action_chunks:
            raise ValueError("--smooth-action-chunks requires --invert-gripper-output")
        if args.force_alignment is not None:
            raise ValueError("--force-alignment requires --invert-gripper-output")
        return None

    mapper: Callable[..., np.ndarray] = map_model_actions_to_xarm_sim
    if args.smooth_action_chunks:
        mapper = XarmSimActionChunkFilter(
            episode_step_getter=lambda: int(env.unwrapped.episode_length_buf[0].item()),
            executed_steps=1 if args.inference_mode == "async" else args.replan_steps,
            transition_steps=args.action_transition_steps,
            max_position_step_m=args.max_position_step_m,
            max_position_delta_change_m=args.max_position_delta_change_m,
            max_orientation_step_deg=args.max_orientation_step_deg,
            max_orientation_delta_change_deg=args.max_orientation_delta_change_deg,
        )
        print(
            "[ActionFilter] enabled: "
            f"transition_steps={args.action_transition_steps}, "
            f"max_position_step={args.max_position_step_m * 1000.0:.1f} mm, "
            f"max_position_delta_change={args.max_position_delta_change_m * 1000.0:.1f} mm, "
            f"max_orientation_step={args.max_orientation_step_deg:.1f} deg, "
            f"max_orientation_delta_change={args.max_orientation_delta_change_deg:.1f} deg"
        )
    if args.force_alignment is not None:
        mapper = PickAndPlaceForceAlignmentActionMapper(
            task_id=args.force_alignment_task_id,
            base_mapper=mapper,
        )
        print(
            "[ForceAlignment] pick_and_place observation + action mapping enabled: "
            f"scene_task_id={args.task_id}, "
            f"force_alignment_task_id={args.force_alignment_task_id}, "
            "restoring replay left +Fz/right -Fz from per-finger XYZ norms"
        )
    return mapper


def bootstrap_openpi_simulation(args: OpenpiClientArguments) -> SimulationApp:
    """Launch ``SimulationApp``, resolve HDF5 path on ``args``, run ``setup_task_objects``, register task cfgs.

    Must be called before :func:`run_closed_loop_policy` / :meth:`ClosedLoopPolicyInference.create_sim_environment`.
    """
    os.environ["REALWORLD_RANDOMIZE_LIGHT"] = "1" if args.randomize_light else "0"
    resolve_openpi_runtime(args)

    if "USE_RELATIVE_MODE" not in os.environ:
        os.environ["USE_RELATIVE_MODE"] = "False"
        print("Set USE_RELATIVE_MODE=False for absolute pose control (OpenPI default)")

    print(f"Using task environment: {args.task} for control mode: {args.control_mode}")

    if args.hdf5_folder is None:
        hdf5_folder_env = os.environ.get("TACMANIP_HDF5_FOLDER")
        if hdf5_folder_env:
            args.hdf5_folder = Path(hdf5_folder_env)
            print(f"Using HDF5 folder from TACMANIP_HDF5_FOLDER environment variable: {args.hdf5_folder}")
        else:
            if args.data_root is None:
                data_root_env = os.environ.get("TACMANIP_DATA_ROOT")
                if data_root_env:
                    args.data_root = Path(data_root_env)
            if args.hdf5_folder_path is None:
                args.hdf5_folder_path = os.environ.get("TACMANIP_HDF5_FOLDER_PATH")

            if args.data_root is None or not args.hdf5_folder_path:
                raise ValueError(
                    "Missing HDF5 folder configuration for OpenPI inference.\n"
                    "Strict mode requires one of:\n"
                    "  A) export TACMANIP_HDF5_FOLDER=/path/to/replayed_demos\n"
                    "  B) export TACMANIP_DATA_ROOT=/path/to/data_root AND export TACMANIP_HDF5_FOLDER_PATH=<relative_path>\n"
                    "Example:\n"
                    "  export TACMANIP_HDF5_FOLDER=\"$PWD/benchmarks/datasets/realworld/assembled_hdf5\"\n"
                )

            args.hdf5_folder = args.data_root / str(args.hdf5_folder_path)
            print(
                f"Using HDF5 folder constructed from data_root ({args.data_root}) "
                f"+ hdf5_folder_path ({args.hdf5_folder_path}): {args.hdf5_folder}"
            )
    else:
        print(f"Using HDF5 folder from command line: {args.hdf5_folder}")

    app_launcher = AppLauncher(headless=args.headless, enable_cameras=True, num_envs=1)
    simulation_app = app_launcher.app

    try:
        if args.task_suite is not None:
            from tac_manip.utils.task_configs import setup_task_objects

            setup_task_objects(args.task_suite, args.task_id)

        from isaaclab_tasks.utils import import_packages

        import_packages("isaaclab_tasks", _BLACKLIST_PKGS)
    except Exception:
        close_simulation_resources(None, simulation_app)
        raise
    return simulation_app


def _choose_adverb(seed: int, key: str, adverbs: tuple[str, ...]) -> str:
    """Deterministically choose one adverb from a list (match convert_libero_to_lerobot.py --profile tabero)."""
    if not adverbs:
        return ""
    digest = hashlib.blake2b(f"{int(seed)}:{key}".encode("utf-8"), digest_size=8).digest()
    idx = int.from_bytes(digest, "big") % len(adverbs)
    return (adverbs[idx] or "").strip()


def _rewrite_instruction(instruction: str, adverb: str, seed: int, key: str) -> str:
    """Rewrite instruction with an adverb in a more natural English style (deterministic).

    Strategy (deterministic per key):
    - randomly choose between:
      * prefix:  "{adverb} {instruction}"   (e.g. "gently open the drawer")
      * suffix:  "{instruction} {adverb}"   (e.g. "open the drawer gently")
    """
    instruction = (instruction or "").strip()
    adverb = (adverb or "").strip()
    if not adverb:
        return instruction
    if not instruction:
        return adverb

    lower = instruction.lower()
    if lower.startswith(f"{adverb} "):
        return instruction
    if lower.endswith(f" {adverb}"):
        return instruction

    style = _choose_adverb(int(seed), f"{key}:style", ("prefix", "suffix"))
    if style == "suffix":
        return f"{instruction} {adverb}"
    return f"{adverb} {instruction}"


def _add_bytes_key_aliases(d: dict, keys: tuple[str, ...]) -> None:
    """Add bytes-key aliases for servers that decode msgpack map keys as bytes."""
    for k in keys:
        if k in d and isinstance(k, str):
            d[k.encode("utf-8")] = d[k]


def get_episode_map(names):
    """Get a mapping of episode indices to their names.

    Args:
        names: List or dict of episode names

    Returns:
        dict: Mapping of episode indices to their names (e.g., {0: 'episode_0', 2: 'episode_2', 5: 'episode_5'})
    """
    import re

    def extract_episode_index(name):
        """Extract the episode index from the name."""
        match = re.search(r"(\d+)", name)
        if match:
            return int(match.group(1))
        return 0

    # Create a mapping of episode index to episode name
    episode_map = {}
    for name in names:
        idx = extract_episode_index(name)
        episode_map[idx] = name

    return episode_map


def find_hdf5_file(hdf5_folder: Path, task_suite: str, task_id: int) -> Path | None:
    """Find the HDF5 file for the given task_suite and task_id.

    Args:
        hdf5_folder: Path to the folder containing HDF5 files
        task_suite: Task suite name (e.g., "libero_10", "xhumanoid")
        task_id: Task ID number

    Returns:
        Path to the HDF5 file if found, None otherwise
    """
    if not hdf5_folder.exists():
        print(f"HDF5 folder does not exist: {hdf5_folder}")
        return None

    # Create pattern to match the HDF5 file
    pattern = f"{task_suite}_task{task_id}_*_demo.hdf5"

    # Find matching files
    matching_files = list(hdf5_folder.glob(pattern))

    if matching_files:
        hdf5_file = matching_files[0]
        print(f"Found HDF5 file: {hdf5_file}")
        return hdf5_file
    else:
        print(f"No HDF5 file found matching pattern: {pattern}")
        print(f"Searched in: {hdf5_folder}")
        # List available files for debugging
        available_files = list(hdf5_folder.glob("*.hdf5"))
        if available_files:
            print("Available HDF5 files:")
            for file in available_files:
                print(f"  - {file.name}")
        return None


def axisangle2quat(axisangle):
    """
    Converts axis-angle format to quaternion.

    Args:
        axisangle (np.array): (ax, ay, az) axis-angle exponential coordinates

    Returns:
        np.array: (w, x, y, z) quaternion
    """
    angle = np.linalg.norm(axisangle)
    if math.isclose(angle, 0.0):
        # Zero rotation quaternion
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = axisangle / angle
    half_angle = angle / 2.0
    w = math.cos(half_angle)
    xyz = axis * math.sin(half_angle)
    return np.array([w, xyz[0], xyz[1], xyz[2]])


def quat2axisangle(quat):
    """
    Copied and modified from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    Args:
        quat (np.array): (w,x,y,z) vec4 float angles

    Returns:
        np.array: (ax,ay,az) axis-angle exponential coordinates
    """
    # clip quaternion
    if quat[0] > 1.0:
        quat[0] = 1.0
    elif quat[0] < -1.0:
        quat[0] = -1.0

    den = np.sqrt(1.0 - quat[0] * quat[0])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[1:] * 2.0 * math.acos(quat[0])) / den


# Preview video and gripper plots.
PREVIEW_WIDTH = 640
PREVIEW_HEIGHT = 480
TILE_WIDTH = PREVIEW_WIDTH // 2
TILE_HEIGHT = PREVIEW_HEIGHT // 2
END_REASONS = ("success", "terminated", "truncated", "max_steps")
DEFAULT_VIDEO_FPS = 20


def _finite_scalar(value: object) -> float | None:
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if array.size == 0 or not np.isfinite(array[0]):
        return None
    return float(array[0])


def _finite_mean(value: object) -> float | None:
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else None


def _z_component(value: object) -> float | None:
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    return _finite_scalar(array[2]) if array.size >= 3 else None


def _finite_vector3(value: object) -> list[float] | None:
    try:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if array.size < 3 or not np.all(np.isfinite(array[:3])):
        return None
    return [float(component) for component in array[:3]]


def build_mode6_force_record(
    *,
    task_suite: str,
    task_id: int,
    exp_idx: int,
    action_idx: int,
    replan_i: int,
    frame: int,
    model_action: object,
    executed_action: object,
    debug_info: Mapping[str, Any] | None,
    gripper_observation: object,
    measured_force: object,
    gripper_closed: bool,
    squeeze_pred: object,
    squeeze_pred_convert: object,
    squeeze_meas: object,
    ap_pred: object,
    ap_pred_convert: object,
    ap_meas: object,
) -> dict[str, object]:
    """Build one compact, JSON-serializable mode-6 control/force record."""

    debug = debug_info or {}
    try:
        raw_action = np.asarray(model_action, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raw_action = np.empty(0, dtype=np.float64)
    try:
        action = np.asarray(executed_action, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        action = np.empty(0, dtype=np.float64)

    raw_left_force = _finite_vector3(raw_action[7:10]) if raw_action.size >= 13 else None
    raw_right_force = _finite_vector3(raw_action[10:13]) if raw_action.size >= 13 else None

    if action.size >= 13:
        gripper_cmd = _finite_scalar(action[6])
        action_left_fz = _finite_scalar(action[9])
        action_right_fz = _finite_scalar(action[12])
    elif action.size >= 8:
        gripper_cmd = _finite_scalar(action[7])
        action_left_fz = action_right_fz = None
    elif action.size >= 7:
        gripper_cmd = _finite_scalar(action[6])
        action_left_fz = action_right_fz = None
    else:
        gripper_cmd = action_left_fz = action_right_fz = None
    if gripper_cmd is None:
        gripper_cmd = _finite_scalar(debug.get("d_pred"))

    gripper_cmd_adjusted = _finite_scalar(debug.get("d_cmd"))
    if gripper_cmd_adjusted is None:
        gripper_cmd_adjusted = gripper_cmd
    gripper_meas = _finite_scalar(debug.get("d_actual"))
    if gripper_meas is None:
        gripper_meas = _finite_mean(gripper_observation)

    converted_left_force = _finite_vector3(debug.get("fL_pred_local"))
    converted_right_force = _finite_vector3(debug.get("fR_pred_local"))
    if converted_left_force is None and action.size >= 13:
        converted_left_force = _finite_vector3(action[7:10])
    if converted_right_force is None and action.size >= 13:
        converted_right_force = _finite_vector3(action[10:13])

    left_fz_pred = raw_left_force[2] if raw_left_force is not None else None
    right_fz_pred = raw_right_force[2] if raw_right_force is not None else None
    left_fz_pred_convert = (
        converted_left_force[2] if converted_left_force is not None else action_left_fz
    )
    right_fz_pred_convert = (
        converted_right_force[2] if converted_right_force is not None else action_right_fz
    )

    try:
        force = np.asarray(measured_force, dtype=np.float64)
    except (TypeError, ValueError):
        force = np.empty(0, dtype=np.float64)
    measured_left_fz = _finite_scalar(force[0, 2]) if force.shape == (2, 3) else None
    measured_right_fz = _finite_scalar(force[1, 2]) if force.shape == (2, 3) else None
    left_fz_meas = _z_component(debug.get("fL_meas_local_raw"))
    right_fz_meas = _z_component(debug.get("fR_meas_local_raw"))
    if left_fz_meas is None:
        left_fz_meas = measured_left_fz
    if right_fz_meas is None:
        right_fz_meas = measured_right_fz

    return {
        "force_prediction_schema": "raw-and-pick-and-place-convert-v1",
        "task_suite": task_suite,
        "task_id": int(task_id),
        "exp_idx": int(exp_idx),
        "action_idx": int(action_idx),
        "replan_i": int(replan_i),
        "frame": int(frame),
        "gripper_cmd": gripper_cmd,
        "gripper_cmd_adjusted": gripper_cmd_adjusted,
        "gripper_meas": gripper_meas,
        "left_force_pred": raw_left_force,
        "right_force_pred": raw_right_force,
        "left_force_pred_convert": converted_left_force,
        "right_force_pred_convert": converted_right_force,
        "left_fz_pred": left_fz_pred,
        "right_fz_pred": right_fz_pred,
        "left_fz_pred_convert": left_fz_pred_convert,
        "right_fz_pred_convert": right_fz_pred_convert,
        "left_fz_meas": left_fz_meas,
        "right_fz_meas": right_fz_meas,
        "gripper_closed": bool(gripper_closed),
        "squeeze_pred": _finite_scalar(squeeze_pred),
        "squeeze_pred_convert": _finite_scalar(squeeze_pred_convert),
        "squeeze_meas": _finite_scalar(squeeze_meas),
        "ap_pred": _finite_scalar(ap_pred),
        "ap_pred_convert": _finite_scalar(ap_pred_convert),
        "ap_meas": _finite_scalar(ap_meas),
    }


def _to_rgb_u8(frame: np.ndarray) -> np.ndarray:
    image = np.asarray(frame)
    if image.ndim != 3 or image.shape[-1] < 3:
        raise ValueError(f"Expected an HxWx3 RGB frame, got shape {image.shape}")
    image = image[..., :3]
    if image.dtype == np.uint8:
        return image
    image = image.astype(np.float32)
    if image.size and float(np.nanmax(image)) <= 1.0:
        image = image * 255.0
    return np.clip(image, 0.0, 255.0).astype(np.uint8)


def _make_tile(frame: np.ndarray | None, label: str) -> np.ndarray:
    tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    display_label = label
    if frame is None:
        display_label = f"{label} (missing)"
    else:
        image = _to_rgb_u8(frame)
        height, width = image.shape[:2]
        if height <= 0 or width <= 0:
            raise ValueError(f"Expected a non-empty frame for {label}, got shape {image.shape}")
        scale = min(TILE_WIDTH / width, TILE_HEIGHT / height)
        resized_width = max(1, min(TILE_WIDTH, round(width * scale)))
        resized_height = max(1, min(TILE_HEIGHT, round(height * scale)))
        resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
        x0 = (TILE_WIDTH - resized_width) // 2
        y0 = (TILE_HEIGHT - resized_height) // 2
        tile[y0 : y0 + resized_height, x0 : x0 + resized_width] = resized

    cv2.putText(tile, display_label, (9, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(tile, display_label, (9, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def compose_preview_frame(
    agentview: np.ndarray | None,
    eye_in_hand: np.ndarray | None,
    left_markers: np.ndarray | None,
    right_markers: np.ndarray | None,
    tactile_output_type: str = "markers_rgb",
) -> np.ndarray:
    top = np.hstack((_make_tile(agentview, "agentview"), _make_tile(eye_in_hand, "eye_in_hand")))
    bottom = np.hstack(
        (
            _make_tile(left_markers, f"left {tactile_output_type}"),
            _make_tile(right_markers, f"right {tactile_output_type}"),
        )
    )
    return np.vstack((top, bottom))


@dataclass(frozen=True)
class PreviewVideoStatus:
    output_path: Path
    frame_count: int
    complete: bool
    error: str | None
    fps: int = DEFAULT_VIDEO_FPS

    def as_metadata(self) -> dict[str, object]:
        return {
            "video_file": self.output_path.name,
            "video_codec": "h264",
            "video_encoder": "libx264",
            "video_pixel_format": "yuv420p",
            "video_fps": self.fps,
            "video_resolution": [PREVIEW_WIDTH, PREVIEW_HEIGHT],
            "video_frame_count": self.frame_count,
            "video_complete": self.complete,
            "video_error": self.error,
        }


class DebugPreviewVideoWriter:
    def __init__(
        self,
        output_path: Path,
        *,
        fps: int = DEFAULT_VIDEO_FPS,
        ffmpeg_path: str = "/usr/bin/ffmpeg",
        tactile_output_type: str = "markers_rgb",
    ) -> None:
        self.output_path = Path(output_path)
        self.tactile_output_type = tactile_output_type
        self.fps = int(fps)
        self.frame_count = 0
        self._process: subprocess.Popen[bytes] | None = None
        self._error: str | None = None
        self._closed = False

        if self.fps <= 0:
            self._error = f"Video FPS must be positive, got {self.fps}"
            return

        command = [
            ffmpeg_path,
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{PREVIEW_WIDTH}x{PREVIEW_HEIGHT}",
            "-r",
            str(self.fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.output_path),
        ]
        try:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except Exception as exc:
            self._error = f"Failed to start FFmpeg: {exc}"

    def write(
        self,
        *,
        agentview: np.ndarray | None,
        eye_in_hand: np.ndarray | None,
        left_markers: np.ndarray | None,
        right_markers: np.ndarray | None,
    ) -> bool:
        if self._closed or self._process is None or self._process.stdin is None or self._error is not None:
            return False
        try:
            preview = compose_preview_frame(
                agentview, eye_in_hand, left_markers, right_markers, self.tactile_output_type
            )
            self._process.stdin.write(preview.tobytes())
            self.frame_count += 1
            return True
        except Exception as exc:
            self._error = f"Failed to write preview frame {self.frame_count}: {exc}"
            return False

    def close(self) -> PreviewVideoStatus:
        if self._closed:
            return self._status()
        self._closed = True

        if self._process is not None:
            try:
                if self._process.stdin is not None:
                    self._process.stdin.close()
                return_code = self._process.wait(timeout=30)
                stderr = b""
                if self._process.stderr is not None:
                    stderr = self._process.stderr.read()
                if return_code != 0 and self._error is None:
                    detail = stderr.decode("utf-8", errors="replace").strip()
                    self._error = f"FFmpeg exited with code {return_code}: {detail[-500:]}"
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
                if self._error is None:
                    self._error = "FFmpeg did not finish within 30 seconds"
            except Exception as exc:
                if self._error is None:
                    self._error = f"Failed to finalize FFmpeg: {exc}"

        if self.frame_count == 0 and self._error is None:
            self._error = "No preview frames were written"
        return self._status()

    def _status(self) -> PreviewVideoStatus:
        complete = (
            self._closed
            and self._error is None
            and self.frame_count > 0
            and self.output_path.is_file()
            and self.output_path.stat().st_size > 0
        )
        return PreviewVideoStatus(
            output_path=self.output_path,
            frame_count=self.frame_count,
            complete=complete,
            error=self._error,
            fps=self.fps,
        )


def summarize_experiment_results(end_reasons: Sequence[str]) -> dict[str, object]:
    counts = {reason: 0 for reason in END_REASONS}
    for reason in end_reasons:
        if reason not in counts:
            raise ValueError(f"Unsupported experiment end reason: {reason!r}")
        counts[reason] += 1

    completed = len(end_reasons)
    successful = counts["success"]
    return {
        "completed_experiments": completed,
        "successful_experiments": successful,
        "failed_experiments": completed - successful,
        "success_rate_percent": (successful / completed * 100.0) if completed else 0.0,
        "end_reason_counts": counts,
    }


def resolve_gripper_action_index(control_mode: str) -> int:
    """Return the gripper column in the action actually sent to the environment."""

    return 6 if control_mode in ("hybrid", "hybrid_tactile") else 7


def resolve_executed_gripper_target(
    *,
    control_mode: str,
    action_gripper: float,
    processed_gripper_targets=None,
) -> float:
    """Return the physical gripper target that corresponds to the observation."""

    if control_mode in ("hybrid", "hybrid_tactile"):
        return float(action_gripper)
    if processed_gripper_targets is None:
        raise ValueError(
            f"control_mode={control_mode!r} requires processed gripper targets"
        )

    targets = np.asarray(processed_gripper_targets).reshape(-1)
    if targets.size == 0:
        raise ValueError("processed gripper targets must not be empty")
    return float(targets[0])


class GripperDebugVisualizer:
    """Accumulate and plot executed gripper commands, observations, and errors."""

    def __init__(self) -> None:
        import matplotlib.pyplot as plt

        plt.ion()
        self.plt = plt
        self.fig, (self.ax_values, self.ax_error) = plt.subplots(
            2,
            1,
            figsize=(11, 7),
            sharex=True,
        )
        self._interactive_backend = (
            self.fig.canvas.required_interactive_framework is not None
        )
        (self.command_line,) = self.ax_values.plot(
            [],
            [],
            color="tab:blue",
            marker=".",
            label="executed command",
        )
        (self.actual_line,) = self.ax_values.plot(
            [],
            [],
            color="tab:orange",
            marker=".",
            label="actual after step",
        )
        (self.current_points_line,) = self.ax_values.plot(
            [],
            [],
            linestyle="none",
            marker="o",
            markerfacecolor="none",
            color="black",
            label="current before inference",
        )
        (self.error_line,) = self.ax_error.plot(
            [],
            [],
            color="tab:red",
            marker=".",
            label="actual - command",
        )
        self.ax_error.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        self.ax_values.set_ylabel("Gripper value")
        self.ax_error.set_ylabel("Tracking error")
        self.ax_error.set_xlabel("Executed step")
        self.ax_values.legend(loc="best")
        self.ax_error.legend(loc="best")
        self.fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

        self._boundary_artists = []
        self.reset(experiment_index=0)

    def reset(self, *, experiment_index: int) -> None:
        self.experiment_index = int(experiment_index)
        self.inference_index: int | None = None
        self.executed_steps = 0
        self.chunk_boundaries: list[int] = []
        self.command_steps: list[int] = []
        self.commands: list[float] = []
        self.actual_steps: list[int] = []
        self.actuals: list[float] = []
        self.error_steps: list[int] = []
        self.errors: list[float] = []
        self.current_steps: list[int] = []
        self.current_values: list[float] = []
        for artist in self._boundary_artists:
            artist.remove()
        self._boundary_artists.clear()
        self._refresh()

    def begin_chunk(self, *, inference_index: int, current_gripper: float) -> None:
        self.inference_index = int(inference_index)
        boundary = self.executed_steps
        current = float(current_gripper)
        self.chunk_boundaries.append(boundary)
        self.current_steps.append(boundary)
        self.current_values.append(current)
        if not self.actual_steps:
            self.actual_steps.append(boundary)
            self.actuals.append(current)
        self._boundary_artists.extend(
            (
                self.ax_values.axvline(
                    boundary,
                    color="0.5",
                    linestyle="--",
                    alpha=0.5,
                ),
                self.ax_error.axvline(
                    boundary,
                    color="0.5",
                    linestyle="--",
                    alpha=0.5,
                ),
            )
        )
        self._refresh()

    def update(self, *, predicted_gripper: float, actual_gripper: float) -> None:
        self.executed_steps += 1
        predicted = float(predicted_gripper)
        actual = float(actual_gripper)
        self.command_steps.append(self.executed_steps)
        self.commands.append(predicted)
        self.actual_steps.append(self.executed_steps)
        self.actuals.append(actual)
        self.error_steps.append(self.executed_steps)
        self.errors.append(actual - predicted)
        self._refresh()

    def _refresh(self) -> None:
        self.command_line.set_data(self.command_steps, self.commands)
        self.actual_line.set_data(self.actual_steps, self.actuals)
        self.current_points_line.set_data(self.current_steps, self.current_values)
        self.error_line.set_data(self.error_steps, self.errors)
        for axis in (self.ax_values, self.ax_error):
            axis.relim()
            axis.autoscale_view()
        inference_text = "-" if self.inference_index is None else str(self.inference_index + 1)
        self.fig.suptitle(
            f"Experiment {self.experiment_index + 1} | "
            f"Inference {inference_text} | Executed steps {self.executed_steps}"
        )
        self.fig.canvas.draw_idle()
        if self._interactive_backend:
            self.plt.pause(0.001)
        else:
            self.fig.canvas.draw()

    def close(self) -> None:
        self.plt.ioff()
        self.plt.close(self.fig)


def run_closed_loop_policy(  # noqa: C901
    args: OpenpiClientArguments,
    simulation_app: SimulationApp,
    env: gym.Env,
    env_cfg: ManagerBasedRLEnvCfg,
    success_term: Callable[[gym.Env], bool] | None,
    action_mapper: Callable[..., np.ndarray] | None = None,
) -> dict[str, object]:
    """Run one task and return its evaluation metrics."""
    video_tactile_output_type = args.tactile_output_type if args.task_domain == "realworld" else "markers_rgb"
    tactile_buf = _OnlineTactileBuffer(
        tactile_sensors=args.tactile_sensor_names,
        tactile_output_type=args.tactile_output_type,
        tactile_history_len=args.tactile_history_len,
        force_history_len=args.force_history_len,
        marker_history_len=args.marker_history_len,
        tactile_image_layout=args.tactile_image_layout,
        force_alignment_task_id=(
            args.force_alignment_task_id
            if args.force_alignment == FORCE_ALIGNMENT_PICK_AND_PLACE else None
        ),
    )
    history_updater = OnlineTactileHistoryUpdater(
        tactile_buf,
        control_mode=args.control_mode,
    )
    rotvec_tracker = OnlineWxyzRotvecTracker()

    # debug_mode=1/2/3 才使用 debug_path 做本地 dump
    if args.debug_mode in (1, 2, 3):
        os.makedirs(args.debug_path, exist_ok=True)

    # debug_mode=5: 逐帧挤压力记录目录
    force_dump_dir: Path | None = None
    if args.debug_mode == 5:
        # 统一副词：推荐用 --prompt-adverb firmly/gently；若使用 --prompt-adverbs，则标记为 mixed
        adverb_tag = "mixed" if args.prompt_adverbs else _sanitize_dirname(args.prompt_adverb)
        force_dump_dir = (
            Path(args.debug_path)
            / "gripper_force"
            / _sanitize_dirname(str(args.task_suite))
            / f"task_{int(args.task_id)}"
            / adverb_tag
        )
        force_dump_dir.mkdir(parents=True, exist_ok=True)

    # debug_mode=6: 保存 2x2 preview.mp4 + 预测/实测夹持力（逐帧）
    capture_mode6_root: Path | None = None
    mode6_run_meta_path: Path | None = None
    mode6_run_meta: dict[str, object] | None = None
    completed_end_reasons: list[str] = []
    if args.debug_mode == 6:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        capture_mode6_root = _build_mode6_run_dir(args.debug_path, ts, args.debug_run_dir)
        capture_mode6_root.mkdir(parents=True, exist_ok=True)
        print(f"[DebugMode 6] Run artifacts: {capture_mode6_root.resolve()}")
        # 写一份 run 级别 meta，方便回溯配置
        try:
            mode6_run_meta = {
                "task_suite": args.task_suite,
                "task_id": int(args.task_id),
                "scene_task_id": int(args.task_id),
                "force_alignment": getattr(args, "force_alignment", None),
                "force_alignment_task_id": getattr(args, "force_alignment_task_id", None),
                "force_prediction_schema": "raw-and-pick-and-place-convert-v1",
                "task": args.task,
                "control_mode": args.control_mode,
                "num_total_experiments": int(args.num_total_experiments),
                "max_inference_steps": int(args.max_inference_steps),
                "inference_mode": args.inference_mode,
                "async_min_sim_steps": int(args.async_min_sim_steps),
                "max_sim_steps": int(args.max_inference_steps * args.replan_steps),
                "replan_steps": int(args.replan_steps),
                "num_success_steps": int(args.num_success_steps),
                "server_host": args.server_host,
                "server_port": int(args.server_port),
                "seed": int(args.seed),
                "camera_names": list(args.camera_names),
                "tactile_sensor_names": list(args.tactile_sensor_names),
                "tactile_output_type": args.tactile_output_type,
                "model_tactile_output_type": args.tactile_output_type,
                "video_tactile_output_type": video_tactile_output_type,
                "tactile_backend": os.environ.get("TACTILE_BACKEND"),
                "debug_mode": int(args.debug_mode),
                "debug_path": str(args.debug_path),
                "debug_run_dir": str(args.debug_run_dir),
                "prompt_adverb": (args.prompt_adverb or "").strip(),
                "prompt_adverbs": list(args.prompt_adverbs) if args.prompt_adverbs else [],
                "prompt_seed": int(args.prompt_seed),
                "timestamp": ts,
                "video_layout": [
                    "agentview", "eye_in_hand", f"left_{video_tactile_output_type}", f"right_{video_tactile_output_type}"
                ],
                "video_codec": "h264",
                "video_encoder": "libx264",
                "video_pixel_format": "yuv420p",
                "video_fps": DEFAULT_VIDEO_FPS,
                "video_resolution": [PREVIEW_WIDTH, PREVIEW_HEIGHT],
            }
            mode6_run_meta_path = capture_mode6_root / "run_meta.json"
            with open(mode6_run_meta_path, "w", encoding="utf-8") as f:
                json.dump(mode6_run_meta, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[DebugMode 6] Failed to write run_meta.json: {e}")

    # Hybrid 力–位混合在线可视化（仅在 debug_mode == 4 时启用）
    force_viz = None
    if _should_enable_force_position_visualizer(
        debug_mode=args.debug_mode,
        task_domain=args.task_domain,
        control_mode=args.control_mode,
        num_envs=args.num_envs,
    ):
        try:
            # 复用 scripts/tools 中的调试可视化工具
            # 注意：此处从工程根目录下的 scripts.tools.common 导入，而不是相对路径的 common。
            from scripts.tools.common.force_position_debug_viz import ForcePositionDebugVisualizer

            force_viz = ForcePositionDebugVisualizer()
            print("[DebugMode 4] Enabled Hybrid force-position debug visualizer.")
        except Exception as e:
            print(f"[DebugMode 4] Failed to initialize ForcePositionDebugVisualizer: {e}")
            force_viz = None
    elif args.debug_mode == 4:
        print(
            "[DebugMode 4] Force-position visualization requires task_domain=libero/realworld, "
            "control_mode=hybrid/hybrid_tactile, and num_envs=1. Skipping visualizer initialization."
        )

    successful_experiments = 0

    # 统计：跨所有成功 experiment 的夹爪挤压力均值（仅在 Hybrid 环境中有效）
    succ_squeeze_pred_sum = 0.0
    succ_squeeze_pred_convert_sum = 0.0
    succ_squeeze_meas_sum = 0.0
    succ_squeeze_count = 0

    # 统计：跨所有成功 experiment 的挤压力 / 加持力 metrics（仅在 Hybrid + 13D action 时有效）
    succ_metrics_count = 0
    succ_squeeze_max_sum = 0.0
    succ_squeeze_max_convert_sum = 0.0
    succ_app_max_sum = 0.0
    succ_app_max_convert_sum = 0.0
    succ_app_mean_sum = 0.0
    succ_app_mean_convert_sum = 0.0

    # 统计：跨所有成功 experiment 的「实测」Top5% 最大挤压力 / 加持力及平均加持力
    succ_squeeze_max_meas_sum = 0.0
    succ_squeeze_max_meas_count = 0
    succ_ap_mean_meas_sum = 0.0
    succ_ap_mean_meas_count = 0
    succ_ap_max_meas_sum = 0.0
    succ_ap_max_meas_count = 0

    # Find HDF5 file based on task_suite and task_id
    hdf5_file = find_hdf5_file(args.hdf5_folder, args.task_suite, args.task_id)

    # Load dataset and episode information if HDF5 file is found
    episode_indices_to_use = []
    episode_map = {}
    dataset_file_handler = None

    if hdf5_file and hdf5_file.exists():
        from isaaclab.utils.datasets import HDF5DatasetFileHandler

        dataset_file_handler = HDF5DatasetFileHandler()
        dataset_file_handler.open(str(hdf5_file))
        episode_count = dataset_file_handler.get_num_episodes()
        episode_map = get_episode_map(dataset_file_handler.get_episode_names())
        # Use actual episode indices from episode_map instead of assuming they're consecutive
        episode_indices_to_use = sorted(episode_map.keys())
        print(f"Loaded {episode_count} initial_states of episodes from dataset: {hdf5_file}")
        print(f"Available episode indices: {episode_indices_to_use}")
    else:
        print(
            f"No valid HDF5 file found for {args.task_suite}_task{args.task_id}, will use default reset for all"
            " experiments"
        )

    # Read language instruction from task_suite_config as a fallback.
    # If the user provided --language-instruction, do NOT override it.
    task_config_path = args.task_config_path / f"{args.task_suite}.json"
    if not task_config_path.exists():
        raise FileNotFoundError(f"Task config file not found: {task_config_path}")
    with open(task_config_path) as f:
        task_suite_config = json.load(f)

    cli_instruction = (args.language_instruction or "").strip()
    if cli_instruction:
        print(f"\nUsing language instruction (from CLI): {cli_instruction}")
        args.language_instruction = cli_instruction
    else:
        for task in task_suite_config["tasks"]:
            task_id = task["task_id"]
            if task_id == args.task_id:
                args.language_instruction = task["language_instruction"]
                print(f"\nUsing language instruction (from task config): {args.language_instruction}")
                break

    _wcp = _openpi_websocket_client_policy()
    client = _wcp.WebsocketClientPolicy(args.server_host, args.server_port)
    gripper_viz = None
    if args.debug_mode == 7:
        try:
            gripper_viz = GripperDebugVisualizer()
        except Exception as exc:
            print(f"[DebugMode 7] Failed to initialize gripper visualizer: {exc}")
            gripper_viz = None
    gripper_viz_context = (
        contextlib.closing(gripper_viz)
        if gripper_viz is not None
        else contextlib.nullcontext()
    )
    model_action_dim = (
        13
        if args.control_mode in ("hybrid", "hybrid_tactile")
        and not (args.control_mode == "hybrid_tactile" and args.abs7d)
        else 7
    )
    async_policy = (
        _AsyncSimulationPolicy(
            client, min_steps=args.async_min_sim_steps, action_dt=float(env.unwrapped.step_dt),
            clock=lambda: float(env.unwrapped.sim.current_time),
            action_dim=model_action_dim, startup_timeout=args.async_startup_timeout_sec,
            timeout=args.async_timeout_sec, is_running=simulation_app.is_running,
        )
        if args.inference_mode == "async" else None
    )
    print(
        f"[OpenPI] inference_mode={args.inference_mode}"
        + (f", minimum request gap={args.async_min_sim_steps} simulation steps" if async_policy else "")
    )
    policy_context = async_policy if async_policy is not None else contextlib.closing(client)
    with torch.inference_mode(), gripper_viz_context, policy_context:
        for exp_idx in range(args.num_total_experiments):
            print(f"\n[{exp_idx + 1}/{args.num_total_experiments}] Starting experiment...", end=" ", flush=True)
            success_step_count = 0
            experiment_success = False
            total_steps_taken = 0

            if gripper_viz is not None:
                try:
                    gripper_viz.reset(experiment_index=exp_idx)
                except Exception:
                    with contextlib.suppress(Exception):
                        gripper_viz.close()
                    gripper_viz = None

            # 当前 experiment 的挤压力统计（均值）
            exp_fsq_pred_sum = 0.0
            exp_fsq_pred_convert_sum = 0.0
            exp_fsq_meas_sum = 0.0
            exp_fsq_count = 0

            # 当前 experiment 的稳定闭合帧挤压力 / 加持力记录（用于均值和 Top5% 统计）
            exp_fsq_pred_values: list[float] = []
            exp_fsq_pred_convert_values: list[float] = []
            exp_fsq_meas_values: list[float] = []
            exp_ap_pred_values: list[float] = []
            exp_ap_pred_convert_values: list[float] = []
            exp_ap_meas_values: list[float] = []
            # debug_mode=5 保留全程逐帧序列；它不参与闭合阶段指标聚合。
            exp_fsq_pred_all_values: list[float] = []
            exp_fsq_pred_convert_all_values: list[float] = []
            exp_fsq_meas_all_values: list[float] = []
            exp_ap_pred_all_values: list[float] = []
            exp_ap_pred_convert_all_values: list[float] = []
            exp_ap_meas_all_values: list[float] = []
            exp_gripper_abs_errors: list[float] = []

            # debug_mode=6: per-experiment preview video + force log (JSONL)
            mode6_exp_dir: Path | None = None
            mode6_exp_meta_path: Path | None = None
            mode6_exp_meta: dict[str, object] | None = None
            mode6_force_fh = None
            mode6_video_writer: DebugPreviewVideoWriter | None = None
            if capture_mode6_root is not None:
                try:
                    mode6_exp_dir = capture_mode6_root / f"exp_{exp_idx:03d}"
                    mode6_exp_dir.mkdir(parents=True, exist_ok=True)
                    mode6_force_fh = open(mode6_exp_dir / "forces.jsonl", "w", encoding="utf-8")
                    mode6_video_writer = DebugPreviewVideoWriter(
                        mode6_exp_dir / "preview.mp4", tactile_output_type=video_tactile_output_type
                    )
                except Exception as e:
                    print(f"[DebugMode 6] Failed to init exp dir/log for exp_{exp_idx:03d}: {e}")
                    mode6_force_fh = None

            # 每个 experiment 开始时重置力–位可视化
            if force_viz is not None:
                try:
                    force_viz.reset()
                except Exception:
                    pass

            # reset environment with initial state from HDF5 if available
            if episode_indices_to_use:
                # Use episode index from the list (cycling through all episodes)
                episode_index = episode_indices_to_use[exp_idx % len(episode_indices_to_use)]
                episode_data = dataset_file_handler.load_episode(episode_map[episode_index], env.unwrapped.device)

                if "initial_state" in episode_data.data:
                    # reset environment
                    obs, info = env.reset()
                    # Set initial state for the environment
                    initial_state = episode_data.get_initial_state()
                    # print("---- initial_state: ", initial_state)
                    obs, info = env.reset_to(
                        initial_state, torch.arange(args.num_envs, device=env.unwrapped.device), is_relative=True
                    )

                else:
                    # Fallback to default reset if no initial state available
                    obs, info = env.reset()
            else:
                # Fallback to default reset if no dataset file specified or doesn't exist
                obs, info = env.reset()

            # Reset online histories and seed the Pick and Place rotation-vector branch from the reset observation.
            history_updater.reset()
            rotvec_tracker.reset()
            if args.task_domain == "realworld":
                reset_eef_pose = obs["policy"]["eef_pose"].cpu().numpy()
                reset_eef_pose = np.squeeze(reset_eef_pose, axis=0)
                rotvec_tracker.update(reset_eef_pose[3:7])

            frame_count = 0
            terminated = torch.tensor([False])  # Initialize to handle case where inner loop doesn't execute
            truncated = torch.tensor([False])

            # Build prompt once per experiment (Tabero-style adverb augmentation).
            base_instruction = (args.language_instruction or "").strip()
            exp_adv = ""
            if args.prompt_adverbs:
                # Deterministic per experiment; include task identifiers for stability.
                key = f"{args.task_suite}:{args.task_id}:{exp_idx}"
                exp_adv = _choose_adverb(int(args.prompt_seed), key, tuple(args.prompt_adverbs))
            else:
                exp_adv = (args.prompt_adverb or "").strip()
            exp_prompt = _rewrite_instruction(
                base_instruction, exp_adv, seed=int(args.prompt_seed), key=f"{args.task_suite}:{args.task_id}:{exp_idx}"
            )

            object_poses_init: dict[str, dict[str, list[float]]] = {}
            try:
                object_poses_init = snapshot_task_object_poses(env)
            except Exception:
                object_poses_init = {}

            # debug_mode=6: write per-experiment meta once prompt is decided
            if mode6_exp_dir is not None:
                try:
                    mode6_exp_meta = {
                        "task_suite": args.task_suite,
                        "task_id": int(args.task_id),
                        "scene_task_id": int(args.task_id),
                        "force_alignment": getattr(args, "force_alignment", None),
                        "force_alignment_task_id": getattr(args, "force_alignment_task_id", None),
                        "force_prediction_schema": "raw-and-pick-and-place-convert-v1",
                        "exp_idx": int(exp_idx),
                        "prompt_adverb": (args.prompt_adverb or "").strip(),
                        "prompt_adverbs": list(args.prompt_adverbs) if args.prompt_adverbs else [],
                        "adverb_used": exp_adv,
                        "prompt": exp_prompt,
                        "object_poses_init": object_poses_init,
                        "object_poses_end": {},
                        "camera_names": list(args.camera_names),
                        "tactile_sensor_names": list(args.tactile_sensor_names),
                        "tactile_output_type_saved": video_tactile_output_type,
                        "model_tactile_output_type": args.tactile_output_type,
                        "video_tactile_output_type": video_tactile_output_type,
                        "tactile_backend": os.environ.get("TACTILE_BACKEND"),
                        "video_file": "preview.mp4",
                        "video_codec": "h264",
                        "video_encoder": "libx264",
                        "video_pixel_format": "yuv420p",
                        "video_fps": DEFAULT_VIDEO_FPS,
                        "video_resolution": [PREVIEW_WIDTH, PREVIEW_HEIGHT],
                        "video_complete": False,
                        "video_error": None,
                    }
                    mode6_exp_meta_path = mode6_exp_dir / "exp_meta.json"
                    with open(mode6_exp_meta_path, "w", encoding="utf-8") as f:
                        json.dump(mode6_exp_meta, f, ensure_ascii=False, indent=2)
                except Exception:
                    pass

            def build_observation(first_observation: bool = False) -> tuple[dict, np.ndarray]:
                # Seed once before the first inference. Later replans reuse the final sample
                # already appended after the previous env.step(), avoiding a duplicate frame.
                history_updater.before_inference(env, obs)

                # Get camera images from live cameras
                rgbs = []
                for cam_name in list(args.camera_names):
                    cam_id = cam_name.split("_")[0]
                    cam = env.unwrapped.scene[cam_name]
                    rgb = cam.data.output["rgb"]
                    rgb = _resize_rgb_batch_area(rgb, target_hw=args.target_image_size[:2])
                    rgbs.append(rgb)

                    # 仅在 debug_mode=2/3 时保存相机帧到本地
                    if args.debug_mode in (2, 3):
                        rgb_np = (rgb * 255).astype(np.uint8) if rgb.dtype == np.float32 else rgb.copy()
                        cv2.imwrite(
                            str(f"{args.debug_path}/frame_{frame_count:04d}_{cam_id}.png"),
                            cv2.cvtColor(rgb_np[0], cv2.COLOR_RGB2BGR),
                        )

                # pi0-style **task-space** observation for OpenPI:
                #   - base_state: [x, y, z, ax, ay, az, gripper_abs] -> 7D
                #   - hybrid   : base_state plus separate H×6 finger forces (sent via 'observation/gripper_force')
                #
                # Get current EEF pose from policy observations: (x, y, z, qw, qx, qy, qz)
                eef_pose = obs["policy"]["eef_pose"].cpu().numpy()
                eef_pose = np.squeeze(eef_pose, axis=0)  # (7,)
                pos = eef_pose[:3]                       # (3,)
                quat = eef_pose[3:7]                     # (4,) (w,x,y,z)
                axis_angle = (
                    rotvec_tracker.current
                    if args.task_domain == "realworld"
                    else quat2axisangle(quat.copy())
                )

                # Realworld matches the converted Pick and Place dataset: 0=closed, 1=open.
                # Libero keeps its existing native observation coordinate.
                gripper_pos = obs["policy"]["gripper_pos"].cpu().numpy()
                gripper_pos = np.squeeze(gripper_pos, axis=0)
                gripper_scalar = np.asarray(
                    map_gripper_observation_to_model(
                        gripper_pos[0],
                        task_domain=args.task_domain,
                    ),
                    dtype=np.float32,
                ).reshape(1)

                # Base 7D state: [x, y, z, ax, ay, az, gripper_abs]
                task_state_7 = np.concatenate((pos, axis_angle, gripper_scalar), axis=0).astype(np.float32)

                # Anchor the first action of every experiment to the measured post-reset EEF pose.
                if first_observation and action_mapper is not None:
                    reset_action_mapper = getattr(action_mapper, "reset", None)
                    if callable(reset_action_mapper):
                        reset_action_mapper(task_state_7)

                # All modes: state is pure task-space 7D; forces are sent separately for hybrid
                eef_pose_states = task_state_7

                image = _to_uint8_rgb(np.squeeze(rgbs[0], axis=0))
                wrist_image = _to_uint8_rgb(np.squeeze(rgbs[1], axis=0))

                # Print modified instruction once so you can verify what is sent to the server.
                if first_observation and (exp_idx == 0 or args.debug_mode > 0):
                    if exp_adv:
                        print(f"[Prompt] {exp_prompt}   (adverb='{exp_adv}')")
                    else:
                        print(f"[Prompt] {exp_prompt}")

                element = {
                    # Top-level keys (image / state) for OpenPI transforms
                    "image": image,
                    "wrist_image": wrist_image,
                    "state": eef_pose_states,
                    # Nested "observation/*" keys to keep Tabero-style compatibility
                    "observation/image": image,
                    "observation/wrist_image": wrist_image,
                    "observation/state": eef_pose_states,
                    "prompt": exp_prompt,
                }
                if args.control_mode == "hybrid":
                    gf = tactile_buf.get_force_history()
                    if gf is not None:
                        # Duplicate both top-level and nested keys
                        element["gripper_force"] = gf
                        element["observation/gripper_force"] = gf
                elif args.control_mode in ("hybrid_tactile", "binary"):
                    tac_img = tactile_buf.get_tactile_image()
                    tac_force = tactile_buf.get_force_history()
                    tac_mm = tactile_buf.get_marker_motion()
                    if tac_img is not None:
                        # OpenPI's Libero tactile policy expects `tactile_image` at top-level
                        element["tactile_image"] = tac_img
                        element["observation/tactile_image"] = tac_img
                    if tac_force is not None:
                        element["tactile_gripper_force"] = tac_force
                        element["observation/tactile_gripper_force"] = tac_force
                    if tac_mm is not None:
                        element["tactile_marker_motion"] = tac_mm
                        element["observation/tactile_marker_motion"] = tac_mm

                # Add bytes-key aliases for server-side msgpack decoders that return bytes keys.
                _add_bytes_key_aliases(
                    element,
                    (
                        "image",
                        "wrist_image",
                        "state",
                        "prompt",
                        "gripper_force",
                        "tactile_image",
                        "tactile_gripper_force",
                        "tactile_marker_motion",
                        "observation/image",
                        "observation/wrist_image",
                        "observation/state",
                        "observation/gripper_force",
                        "observation/tactile_image",
                        "observation/tactile_gripper_force",
                        "observation/tactile_marker_motion",
                    ),
                )

                return element, task_state_7

            if async_policy is not None:
                async_policy.begin_episode()
                element, _ = build_observation(first_observation=True)
                async_policy.publish(0, element)
            # Bound simulation time exactly as before, independent of RPC throughput.
            max_sim_steps = args.max_inference_steps * args.replan_steps
            chunk_limit = max_sim_steps if async_policy is not None else args.max_inference_steps
            for action_idx in range(chunk_limit):
                # Get action predictions from OpenPI
                # The model uses 32D padded actions internally. Tabero's server output transform
                # normally restores absolute pose and slices to 13D; validate/slice again at this boundary:
                #   - diffik/osc: first 7D   (x, y, z, rx, ry, rz, gripper)
                #   - hybrid/hybrid_tactile: first 13D (x, y, z, rx, ry, rz, gripper, fL(3), fR(3))
                mapped_hybrid = None
                model_anchor = None
                if async_policy is not None:
                    element, action_chunk, new_trajectory = async_policy.take(total_steps_taken)
                    task_state_7 = element["state"]
                    model_anchor = action_chunk[0].copy()
                    if action_mapper is not None and hasattr(action_mapper, "map_step"):
                        model_anchor, mapped_step = action_mapper.map_step(
                            model_anchor, new_trajectory=new_trajectory,
                        )
                        mapped_hybrid = mapped_step[None]
                else:
                    element, task_state_7 = build_observation(first_observation=action_idx == 0)
                    raw_action_chunk = client.infer(element)["actions"]
                    action_chunk = select_model_action_chunk(
                        raw_action_chunk,
                        replan_steps=args.replan_steps,
                        action_dim=model_action_dim,
                    )

                if args.control_mode in ("hybrid", "hybrid_tactile"):
                    # Hybrid force–position + binary gripper control:
                    #   [x, y, z, rx, ry, rz, gripper, fL(3), fR(3)]  -> 13D
                    n = action_chunk.shape[0]
                    d = action_chunk.shape[1]
                    if args.control_mode == "hybrid_tactile" and args.abs7d:
                        if d < 7:
                            raise ValueError(
                                f"abs7d expects at least 7D actions from OpenPI, "
                                f"but got shape {action_chunk.shape}."
                            )
                        # Force ablation: ignore force outputs (even if present) and pad zeros to 13D.
                        zeros6 = np.zeros((n, 6), dtype=np.float32)
                        hybrid_actions = np.concatenate([action_chunk[:, :7].astype(np.float32), zeros6], axis=1)
                    else:
                        if d < 13:
                            raise ValueError(
                                f"Hybrid control_mode expects at least 13D actions from OpenPI, "
                                f"but got shape {action_chunk.shape}."
                            )
                        hybrid_actions = action_chunk[:, :13].astype(np.float32)  # (N, 13)
                    if mapped_hybrid is not None:
                        hybrid_actions = mapped_hybrid
                    elif action_mapper is not None and not (
                        args.control_mode == "hybrid_tactile" and args.abs7d
                    ):
                        hybrid_actions = action_mapper(hybrid_actions)
                    elif args.task_domain == "realworld":
                        # abs7d intentionally bypasses pose/force correction, but its model-space
                        # gripper unit still needs the same 0=closed, 1=open -> XArm target mapping.
                        hybrid_actions[:, 6] = map_model_gripper_unit_to_xarm_sim(hybrid_actions[:, 6])
                    elif bool(getattr(args, "abs_gripper_output", False)):
                        hybrid_actions[:, 6] = np.abs(hybrid_actions[:, 6])
                    inference_actions = torch.from_numpy(hybrid_actions).float()
                    inference_actions = inference_actions[: args.replan_steps, :]
                elif args.control_mode == "binary":
                    # IK + tactile (non-hybrid) with **binary** gripper:
                    #   Input from OpenPI: (x, y, z, rx, ry, rz, gripper) - 7D axis-angle
                    #   Output to env:     (x, y, z, qw, qx, qy, qz, gripper_binary) - 8D quaternion
                    if action_chunk.shape[1] < 7:
                        raise ValueError(
                            f"binary control_mode expects at least 7D actions from OpenPI, "
                            f"but got shape {action_chunk.shape}."
                        )
                    action_chunk_7d = action_chunk[:, :7].astype(np.float32)

                    # Binarize gripper:
                    # - If model outputs in [-1, 1], sign() works.
                    # - If model outputs in [0, 1], threshold at 0.5 (open=+1, close=-1).
                    g = action_chunk_7d[:, 6]
                    if np.all(g >= 0.0) and np.all(g <= 1.0):
                        g_bin = np.where(g >= 0.5, 1.0, -1.0).astype(np.float32)
                    else:
                        g_bin = np.where(g >= 0.0, 1.0, -1.0).astype(np.float32)

                    eef_pose_quat = np.array([axisangle2quat(act[3:6]) for act in action_chunk_7d], dtype=np.float32)
                    eef_pose_with_gripper = np.concatenate(
                        (action_chunk_7d[:, :3], eef_pose_quat, g_bin.reshape(-1, 1)), axis=1
                    )  # (N, 8)
                    inference_actions = torch.from_numpy(eef_pose_with_gripper).float()
                    inference_actions = inference_actions[: args.replan_steps, :]
                else:
                    # DiffIK / OSC task-space control:
                    #   Input from OpenPI: (x, y, z, rx, ry, rz, gripper) - 7D axis-angle
                    #   Output to env:     (x, y, z, qw, qx, qy, qz, gripper) - 8D quaternion
                    if action_chunk.shape[1] < 7:
                        raise ValueError(
                            f"diffik/osc control_mode expects at least 7D actions from OpenPI, "
                            f"but got shape {action_chunk.shape}."
                        )
                    action_chunk_7d = action_chunk[:, :7]
                    eef_pose_quat = np.array([axisangle2quat(act[3:6]) for act in action_chunk_7d])
                    eef_pose_with_gripper = np.concatenate(
                        (action_chunk_7d[:, :3], eef_pose_quat, action_chunk_7d[:, 6:7]), axis=1
                    )  # (N, 8)
                    inference_actions = torch.from_numpy(eef_pose_with_gripper).float()
                    inference_actions = inference_actions[: args.replan_steps, :]

                # Execute inference actions
                action = inference_actions

                # 仅在 debug_mode 1/2/3 时保存动作
                if args.debug_mode in (1, 2, 3):
                    np.save(str(f"{args.debug_path}/action_{frame_count:04d}.npy"), action.cpu().numpy())

                # Execute actions step by step
                # NOTE: We limit to the actual number of actions we have (might be less than replan_steps)
                num_actions_to_execute = min(
                    action.shape[0], args.replan_steps, max_sim_steps - total_steps_taken
                )
                gripper_action_index: int | None = None
                if gripper_viz is not None:
                    gripper_action_index = resolve_gripper_action_index(args.control_mode)
                    try:
                        current_gripper = float(task_state_7[6])
                        if bool(getattr(args, "abs_gripper_output", False)):
                            current_gripper = abs(current_gripper)
                        gripper_viz.begin_chunk(
                            inference_index=action_idx,
                            current_gripper=current_gripper,
                        )
                    except Exception:
                        with contextlib.suppress(Exception):
                            gripper_viz.close()
                        gripper_viz = None
                for i in range(num_actions_to_execute):
                    obs, reward, terminated, truncated, info = env.step(action[i].reshape([1, -1]))
                    if async_policy is not None:
                        async_policy.record_executed(total_steps_taken + 1, model_anchor)
                    history_updater.after_step(env, obs)
                    if args.task_domain == "realworld":
                        step_eef_pose = obs["policy"]["eef_pose"].cpu().numpy()
                        step_eef_pose = np.squeeze(step_eef_pose, axis=0)
                        rotvec_tracker.update(step_eef_pose[3:7])

                    if gripper_viz is not None and gripper_action_index is not None:
                        try:
                            gripper_obs = obs["policy"]["gripper_pos"].detach().cpu().numpy()
                            actual_gripper = float(np.asarray(gripper_obs).reshape(-1)[0])
                            if bool(getattr(args, "abs_gripper_output", False)):
                                actual_gripper = abs(actual_gripper)
                            processed_gripper_targets = None
                            if args.control_mode not in ("hybrid", "hybrid_tactile"):
                                gripper_term = env.action_manager.get_term("gripper_action")
                                processed_gripper_targets = (
                                    gripper_term.processed_actions.detach().cpu().numpy()
                                )
                            predicted_gripper = float(
                                action[i, gripper_action_index].detach().cpu().item()
                            )
                            predicted_gripper = resolve_executed_gripper_target(
                                control_mode=args.control_mode,
                                action_gripper=predicted_gripper,
                                processed_gripper_targets=processed_gripper_targets,
                            )
                            gripper_viz.update(
                                predicted_gripper=predicted_gripper,
                                actual_gripper=actual_gripper,
                            )
                        except Exception:
                            with contextlib.suppress(Exception):
                                gripper_viz.close()
                            gripper_viz = None

                    # 从 ForcePositionAction.debug_info 统计当前 step 的挤压力（若可用）
                    try:
                        term = env.action_manager.get_term("arm_action")
                        debug = getattr(term, "debug_info", None)
                    except Exception:
                        debug = None
                    d_pred = None
                    d_cmd = None
                    d_actual = None
                    gripper_closed = False
                    if debug:
                        try:
                            raw_d_pred = debug.get("d_pred", None)
                            raw_d_cmd = debug.get("d_cmd", None)
                            raw_d_actual = debug.get("d_actual", None)
                            if raw_d_pred is not None:
                                d_pred = float(np.asarray(raw_d_pred).reshape(()))
                            if raw_d_cmd is not None:
                                d_cmd = float(np.asarray(raw_d_cmd).reshape(()))
                            if raw_d_actual is not None:
                                d_actual = float(np.asarray(raw_d_actual).reshape(()))
                        except (TypeError, ValueError):
                            d_pred = None
                            d_cmd = None
                            d_actual = None
                    model_action_np = None
                    executed_action_np = None
                    if (
                        args.control_mode in ("hybrid", "hybrid_tactile")
                        and action_chunk.shape[1] >= 13
                    ):
                        model_action_np = action_chunk[i, :13].astype(np.float32).copy()
                    try:
                        executed_action_np = action[i].detach().cpu().numpy().astype(np.float32)
                    except Exception:
                        pass

                    squeeze_pred, ap_pred = _force_scalars_from_13d_action(model_action_np)
                    squeeze_pred_convert, ap_pred_convert = _force_scalars_from_13d_action(
                        executed_action_np
                    )
                    squeeze_meas = None
                    ap_meas = None
                    gripper_observation = None
                    measured_force = None

                    # The controller debug values describe the converted action actually executed.
                    if debug:
                        with contextlib.suppress(TypeError, ValueError):
                            squeeze_pred_convert = float(
                                debug.get("f_sq_pred", squeeze_pred_convert)
                            )
                        with contextlib.suppress(TypeError, ValueError):
                            squeeze_meas = float(debug.get("f_sq_meas"))
                        with contextlib.suppress(TypeError, ValueError):
                            value = debug.get("F_app_norm_pred")
                            if value is not None:
                                ap_pred_convert = float(value)
                        with contextlib.suppress(TypeError, ValueError):
                            value = debug.get("F_app_norm_meas")
                            if value is not None:
                                ap_meas = float(value)
                    elif args.control_mode == "binary":
                        # Binary has no force prediction output; retain explicit zero sentinels.
                        squeeze_pred = squeeze_pred_convert = 0.0
                        ap_pred = ap_pred_convert = 0.0

                    # Observation force is the fallback when controller debug is unavailable.
                    try:
                        policy_obs = obs.get("policy", {}) if isinstance(obs, dict) else {}
                        gp = policy_obs.get("gripper_pos")
                        if gp is not None:
                            gripper_observation = (
                                gp[0].detach().cpu().numpy().astype(np.float32).reshape(-1)
                            )
                        gnf = policy_obs.get("gripper_net_force")
                        if gnf is not None:
                            measured_force = gnf[0, 0].detach().cpu().numpy().astype(np.float32)
                            measured_series = compute_contact_force_series_from_lr_forces(
                                fL=measured_force[None, 0],
                                fR=measured_force[None, 1],
                            )
                            if squeeze_meas is None:
                                squeeze_meas = float(measured_series.squeeze[0])
                            if ap_meas is None:
                                ap_meas = float(measured_series.external_norm[0])
                    except Exception:
                        pass

                    for value, values in (
                        (squeeze_pred, exp_fsq_pred_all_values),
                        (squeeze_pred_convert, exp_fsq_pred_convert_all_values),
                        (squeeze_meas, exp_fsq_meas_all_values),
                        (ap_pred, exp_ap_pred_all_values),
                        (ap_pred_convert, exp_ap_pred_convert_all_values),
                        (ap_meas, exp_ap_meas_all_values),
                    ):
                        if value is not None:
                            values.append(float(value))

                    gripper_closed = is_stable_closed_gripper(
                        d_pred,
                        d_actual,
                        squeeze_meas=squeeze_meas,
                        ap_meas=ap_meas,
                    )
                    if (
                        gripper_closed
                        and squeeze_pred is not None
                        and squeeze_pred_convert is not None
                        and squeeze_meas is not None
                    ):
                        exp_fsq_pred_sum += squeeze_pred
                        exp_fsq_pred_convert_sum += squeeze_pred_convert
                        exp_fsq_meas_sum += squeeze_meas
                        exp_fsq_count += 1
                        exp_fsq_pred_values.append(squeeze_pred)
                        exp_fsq_pred_convert_values.append(squeeze_pred_convert)
                        exp_fsq_meas_values.append(squeeze_meas)
                        if ap_pred is not None:
                            exp_ap_pred_values.append(ap_pred)
                        if ap_pred_convert is not None:
                            exp_ap_pred_convert_values.append(ap_pred_convert)
                        if ap_meas is not None:
                            exp_ap_meas_values.append(ap_meas)

                        # debug_mode=4: 在线更新 Hybrid 力–位混合可视化
                        if force_viz is not None and args.debug_mode == 4:
                            try:
                                force_viz.update(debug)
                            except Exception:
                                # 可视化失败不应中断主流程
                                pass

                    total_steps_taken += 1

                    # debug_mode=6: stream a 2x2 camera/tactile preview directly to MP4.
                    if mode6_video_writer is not None:
                        try:
                            camera_frames: list[np.ndarray | None] = []
                            for cam_name in list(args.camera_names)[:2]:
                                try:
                                    camera_rgb = env.unwrapped.scene[cam_name].data.output["rgb"][0]
                                    camera_frames.append(_to_uint8_rgb(camera_rgb))
                                except Exception:
                                    camera_frames.append(None)
                            camera_frames.extend([None] * (2 - len(camera_frames)))

                            tactile_frames: list[np.ndarray | None] = []
                            for tac_name in list(args.tactile_sensor_names)[:2]:
                                try:
                                    output = env.unwrapped.scene.sensors[tac_name].data.output
                                    tactile_frames.append(_to_uint8_rgb(output[video_tactile_output_type][0]))
                                except Exception:
                                    tactile_frames.append(None)
                            tactile_frames.extend([None] * (2 - len(tactile_frames)))

                            mode6_video_writer.write(
                                agentview=camera_frames[0],
                                eye_in_hand=camera_frames[1],
                                left_markers=tactile_frames[0],
                                right_markers=tactile_frames[1],
                            )
                        except Exception:
                            # Never break evaluation due to debug video capture.
                            pass

                    # debug_mode=6: log one compact force/control record per frame.
                    if mode6_force_fh is not None:
                        try:
                            payload = build_mode6_force_record(
                                task_suite=args.task_suite,
                                task_id=args.task_id,
                                exp_idx=exp_idx,
                                action_idx=action_idx,
                                replan_i=i,
                                frame=frame_count,
                                model_action=model_action_np,
                                executed_action=executed_action_np,
                                debug_info=debug,
                                gripper_observation=gripper_observation,
                                measured_force=measured_force,
                                gripper_closed=gripper_closed,
                                squeeze_pred=squeeze_pred,
                                squeeze_pred_convert=squeeze_pred_convert,
                                squeeze_meas=squeeze_meas,
                                ap_pred=ap_pred,
                                ap_pred_convert=ap_pred_convert,
                                ap_meas=ap_meas,
                            )
                            tracking_command = payload["gripper_cmd_adjusted"]
                            tracking_measured = payload["gripper_meas"]
                            if tracking_command is not None and tracking_measured is not None:
                                exp_gripper_abs_errors.append(
                                    abs(float(tracking_command) - float(tracking_measured))
                                )
                            mode6_force_fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
                        except Exception:
                            # Never break evaluation due to debug capture
                            pass

                    # 仅在 debug_mode=3 时额外 dump 关节状态 / 图像序列
                    if args.debug_mode == 3:
                        # get joint states
                        cam = env.unwrapped.scene["agentview_cam"]
                        rgb = cam.data.output["rgb"][0]
                        # get joint states
                        robot = env.unwrapped.scene["robot"]
                        states = robot.data.joint_pos
                        states = states.cpu().numpy()

                        np.save(str(f"{args.debug_path}/state_{frame_count:04d}_{i:02d}.npy"), states)
                        # Convert to numpy if it's a tensor
                        if isinstance(rgb, torch.Tensor):
                            rgb = rgb.cpu().numpy()
                        # Ensure correct format for saving
                        if rgb.dtype == np.float32:
                            rgb = (rgb * 255).astype(np.uint8)
                        # Save RGB image
                        cv2.imwrite(
                            str(f"{args.debug_path}/frame_{frame_count:04d}_{i:02d}.png"),
                            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                        )
                    frame_count += 1

                    if terminated[0] or truncated[0]:
                        experiment_success = False
                        break

                    if success_term is not None:
                        if bool(success_term.func(env, **success_term.params)[0]):
                            success_step_count += 1
                            if success_step_count >= args.num_success_steps:
                                experiment_success = True
                                break
                        else:
                            success_step_count = 0

                    # Only the simulation thread captures observations, after a real step.
                    # With no remaining actions, take() pauses the simulator while RPC runs.
                    if (
                        async_policy is not None
                        and total_steps_taken < max_sim_steps
                        and async_policy.wants_observation(total_steps_taken)
                    ):
                        element, _ = build_observation()
                        async_policy.publish(total_steps_taken, element)

                if experiment_success:
                    successful_experiments += 1
                    current_sr = (successful_experiments / (exp_idx + 1)) * 100

                    # 累加当前成功 experiment 的平均挤压力
                    if exp_fsq_count > 0:
                        avg_pred = exp_fsq_pred_sum / exp_fsq_count
                        avg_pred_convert = exp_fsq_pred_convert_sum / exp_fsq_count
                        avg_meas = exp_fsq_meas_sum / exp_fsq_count
                        succ_squeeze_pred_sum += avg_pred
                        succ_squeeze_pred_convert_sum += avg_pred_convert
                        succ_squeeze_meas_sum += avg_meas
                        succ_squeeze_count += 1
                        print(
                            f"✓ Success | Current SR: {successful_experiments}/{exp_idx + 1} ({current_sr:.1f}%) "
                            f"| squeeze_pred={avg_pred:.4f}, "
                            f"squeeze_pred_convert={avg_pred_convert:.4f}, "
                            f"squeeze_meas={avg_meas:.4f}"
                        )
                    else:
                        print(f"✓ Success | Current SR: {successful_experiments}/{exp_idx + 1} ({current_sr:.1f}%)")

                    # 对同一批稳定闭合帧分别聚合原始预测、转换后预测和实测值。
                    if args.control_mode in ("hybrid", "hybrid_tactile") and exp_fsq_pred_values:
                        try:
                            squeeze_max = compute_topk_mean(exp_fsq_pred_values, frac=0.05)
                            squeeze_max_convert = compute_topk_mean(
                                exp_fsq_pred_convert_values, frac=0.05
                            )
                            app_max = compute_topk_mean(exp_ap_pred_values, frac=0.05)
                            app_max_convert = compute_topk_mean(
                                exp_ap_pred_convert_values, frac=0.05
                            )
                            if None in (
                                squeeze_max,
                                squeeze_max_convert,
                                app_max,
                                app_max_convert,
                            ):
                                raise ValueError("incomplete raw/converted force metrics")
                            app_mean = float(np.mean(exp_ap_pred_values))
                            app_mean_convert = float(np.mean(exp_ap_pred_convert_values))
                            succ_metrics_count += 1
                            succ_squeeze_max_sum += squeeze_max
                            succ_squeeze_max_convert_sum += squeeze_max_convert
                            succ_app_max_sum += app_max
                            succ_app_max_convert_sum += app_max_convert
                            succ_app_mean_sum += app_mean
                            succ_app_mean_convert_sum += app_mean_convert

                            # 统计当前成功 experiment 的「实测」挤压力 / 加持力指标
                            # 1) 实测挤压力 Top5% 最大值（均值）
                            sq_max_meas_top5 = compute_topk_mean(exp_fsq_meas_values, frac=0.05)
                            if sq_max_meas_top5 is not None:
                                succ_squeeze_max_meas_sum += sq_max_meas_top5
                                succ_squeeze_max_meas_count += 1

                            # 2) 实测加持力平均值（直接在该 demo 内求均值）
                            if exp_ap_meas_values:
                                ap_mean_meas = float(np.mean(exp_ap_meas_values))
                                succ_ap_mean_meas_sum += ap_mean_meas
                                succ_ap_mean_meas_count += 1

                            # 3) 实测加持力 Top5% 最大值（均值）
                            ap_max_meas_top5 = compute_topk_mean(exp_ap_meas_values, frac=0.05)
                            if ap_max_meas_top5 is not None:
                                succ_ap_max_meas_sum += ap_max_meas_top5
                                succ_ap_max_meas_count += 1

                            print(
                                "    [Hybrid-Metrics] "
                                f"squeeze_max_pred={squeeze_max:.4f}, "
                                f"squeeze_max_pred_convert={squeeze_max_convert:.4f}, "
                                f"ap_max_pred={app_max:.4f}, "
                                f"ap_max_pred_convert={app_max_convert:.4f}"
                            )
                        except Exception:
                            # metrics 计算失败不影响主流程
                            pass

                    break

                # Check if we broke out of inner loop due to unexpected termination
                if terminated[0] or truncated[0]:
                    current_sr = (successful_experiments / (exp_idx + 1)) * 100
                    print(f"✗ Failed (terminated) | Current SR: {successful_experiments}/{exp_idx + 1} ({current_sr:.1f}%)")
                    break

                if total_steps_taken >= max_sim_steps or action_idx >= chunk_limit - 1:
                    current_sr = (successful_experiments / (exp_idx + 1)) * 100
                    print(f"✗ Failed (max steps) | Current SR: {successful_experiments}/{exp_idx + 1} ({current_sr:.1f}%)")
                    break

            # debug_mode=5: 每个 experiment 结束后落盘一份逐帧挤压力序列
            if force_dump_dir is not None:
                try:
                    payload = {
                        "task_suite": args.task_suite,
                        "task_id": int(args.task_id),
                        "exp_idx": int(exp_idx),
                        "prompt_adverb": (args.prompt_adverb or "").strip(),
                        "prompt_adverbs": list(args.prompt_adverbs) if args.prompt_adverbs else [],
                        "adverb_used": exp_adv,
                        "prompt": exp_prompt,
                        "success": bool(experiment_success),
                        "terminated": bool(terminated[0]) if hasattr(terminated, "__len__") else bool(terminated),
                        "truncated": bool(truncated[0]) if hasattr(truncated, "__len__") else bool(truncated),
                        "num_frames": int(len(exp_fsq_pred_all_values)),
                        # 逐帧挤压力：原始预测 / 坐标转换后预测 / 实测
                        "squeeze_pred": [float(x) for x in exp_fsq_pred_all_values],
                        "squeeze_pred_convert": [
                            float(x) for x in exp_fsq_pred_convert_all_values
                        ],
                        "squeeze_meas": [float(x) for x in exp_fsq_meas_all_values],
                        # 逐帧加持力模长，与 metrics.py 定义一致。
                        "ap_pred": [float(x) for x in exp_ap_pred_all_values],
                        "ap_pred_convert": [
                            float(x) for x in exp_ap_pred_convert_all_values
                        ],
                        "ap_meas": [float(x) for x in exp_ap_meas_all_values],
                    }
                    out_path = force_dump_dir / f"exp_{exp_idx:03d}.json"
                    with open(out_path, "w", encoding="utf-8") as f:
                        json.dump(payload, f, ensure_ascii=False, indent=2)
                except Exception as e:
                    print(f"[DebugMode 5] Failed to dump gripper force for exp_{exp_idx:03d}: {e}")

            # debug_mode=6: finalize video, force log, and per-experiment metadata.
            terminated_flag = bool(terminated[0]) if hasattr(terminated, "__len__") else bool(terminated)
            truncated_flag = bool(truncated[0]) if hasattr(truncated, "__len__") else bool(truncated)
            if experiment_success:
                experiment_end_reason = "success"
            elif terminated_flag:
                experiment_end_reason = "terminated"
            elif truncated_flag:
                experiment_end_reason = "truncated"
            else:
                experiment_end_reason = "max_steps"

            try:
                if mode6_force_fh is not None:
                    mode6_force_fh.close()
            except Exception:
                pass

            completed_end_reasons.append(experiment_end_reason)
            if capture_mode6_root is not None:
                video_status = mode6_video_writer.close() if mode6_video_writer is not None else None
                if mode6_exp_meta is not None and mode6_exp_meta_path is not None:
                    object_poses_end: dict[str, dict[str, list[float]]] = {}
                    try:
                        object_poses_end = snapshot_task_object_poses(env)
                    except Exception:
                        object_poses_end = {}
                    mode6_exp_meta.update(
                        {
                            "object_poses_init": object_poses_init,
                            "object_poses_end": object_poses_end,
                            "success": bool(experiment_success),
                            "end_reason": experiment_end_reason,
                            "num_frames": int(frame_count),
                            "env_steps": int(frame_count),
                            "closed_frame_count": int(exp_fsq_count),
                            "squeeze_avg_pred": float(np.mean(exp_fsq_pred_values))
                            if exp_fsq_pred_values
                            else None,
                            "squeeze_avg_pred_convert": float(
                                np.mean(exp_fsq_pred_convert_values)
                            )
                            if exp_fsq_pred_convert_values
                            else None,
                            "squeeze_avg_meas": float(np.mean(exp_fsq_meas_values))
                            if exp_fsq_meas_values
                            else None,
                            "squeeze_max_pred": compute_topk_mean(exp_fsq_pred_values, frac=0.05)
                            if exp_fsq_pred_values
                            else None,
                            "squeeze_max_pred_convert": compute_topk_mean(
                                exp_fsq_pred_convert_values, frac=0.05
                            )
                            if exp_fsq_pred_convert_values
                            else None,
                            "squeeze_max_meas": compute_topk_mean(exp_fsq_meas_values, frac=0.05)
                            if exp_fsq_meas_values
                            else None,
                            "ap_avg_pred": float(np.mean(exp_ap_pred_values)) if exp_ap_pred_values else None,
                            "ap_avg_pred_convert": float(
                                np.mean(exp_ap_pred_convert_values)
                            )
                            if exp_ap_pred_convert_values
                            else None,
                            "ap_avg_meas": float(np.mean(exp_ap_meas_values)) if exp_ap_meas_values else None,
                            "ap_max_pred": compute_topk_mean(exp_ap_pred_values, frac=0.05)
                            if exp_ap_pred_values
                            else None,
                            "ap_max_pred_convert": compute_topk_mean(
                                exp_ap_pred_convert_values, frac=0.05
                            )
                            if exp_ap_pred_convert_values
                            else None,
                            "ap_max_meas": compute_topk_mean(exp_ap_meas_values, frac=0.05)
                            if exp_ap_meas_values
                            else None,
                            "gripper_tracking_error_mean_abs": float(np.mean(exp_gripper_abs_errors))
                            if exp_gripper_abs_errors
                            else None,
                        }
                    )
                    if video_status is not None:
                        mode6_exp_meta.update(video_status.as_metadata())
                    else:
                        mode6_exp_meta.update(
                            {
                                "video_frame_count": 0,
                                "video_complete": False,
                                "video_error": "Preview video writer was not initialized",
                            }
                        )
                    try:
                        with open(mode6_exp_meta_path, "w", encoding="utf-8") as f:
                            json.dump(mode6_exp_meta, f, ensure_ascii=False, indent=2)
                    except Exception as e:
                        print(f"[DebugMode 6] Failed to finalize exp_meta.json for exp_{exp_idx:03d}: {e}")

    if mode6_run_meta is not None and mode6_run_meta_path is not None:
        mode6_run_meta.update(summarize_experiment_results(completed_end_reasons))
        try:
            with open(mode6_run_meta_path, "w", encoding="utf-8") as f:
                json.dump(mode6_run_meta, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[DebugMode 6] Failed to finalize run_meta.json: {e}")

    success_rate = (successful_experiments / args.num_total_experiments) * 100
    print("\nEvaluation Results:")
    print(f"Total experiments: {args.num_total_experiments}")
    print(f"Successful experiments: {successful_experiments}")
    print(f"Success rate: {success_rate:.2f}%")

    force_metrics: dict[str, float] = {}
    if succ_squeeze_count > 0:
        task_avg_pred = succ_squeeze_pred_sum / succ_squeeze_count
        task_avg_pred_convert = succ_squeeze_pred_convert_sum / succ_squeeze_count
        task_avg_meas = succ_squeeze_meas_sum / succ_squeeze_count
        force_metrics.update(
            squeeze_avg_pred=task_avg_pred,
            squeeze_avg_pred_convert=task_avg_pred_convert,
            squeeze_avg_meas=task_avg_meas,
        )
        if args.control_mode in ("hybrid", "hybrid_tactile", "binary"):
            print(
                f"[Hybrid] Task avg squeeze_pred={task_avg_pred:.4f}, "
                f"squeeze_pred_convert={task_avg_pred_convert:.4f}, "
                f"squeeze_meas={task_avg_meas:.4f} "
                f"over {succ_squeeze_count} successes"
            )

    # 2) Top5% 最大挤压力 / 最大加持力 + 平均加持力（预测 / 实测）——统一在 Hybrid-Metrics 一行输出
    if succ_metrics_count > 0:
        task_squeeze_max_mean = succ_squeeze_max_sum / succ_metrics_count
        task_squeeze_max_convert_mean = succ_squeeze_max_convert_sum / succ_metrics_count
        task_app_max_mean = succ_app_max_sum / succ_metrics_count
        task_app_max_convert_mean = succ_app_max_convert_sum / succ_metrics_count
        task_app_mean_mean = succ_app_mean_sum / succ_metrics_count
        task_app_mean_convert_mean = succ_app_mean_convert_sum / succ_metrics_count

        # 实测挤压力 / 加持力（若有）
        task_squeeze_max_meas_mean = (
            succ_squeeze_max_meas_sum / succ_squeeze_max_meas_count
            if succ_squeeze_max_meas_count > 0
            else None
        )
        task_ap_mean_meas_mean = (
            succ_ap_mean_meas_sum / succ_ap_mean_meas_count if succ_ap_mean_meas_count > 0 else None
        )
        task_ap_max_meas_mean = (
            succ_ap_max_meas_sum / succ_ap_max_meas_count if succ_ap_max_meas_count > 0 else None
        )

        force_metrics.update(
            squeeze_max_pred=task_squeeze_max_mean,
            squeeze_max_pred_convert=task_squeeze_max_convert_mean,
            ap_max_pred=task_app_max_mean,
            ap_max_pred_convert=task_app_max_convert_mean,
            ap_avg_pred=task_app_mean_mean,
            ap_avg_pred_convert=task_app_mean_convert_mean,
        )
        if task_squeeze_max_meas_mean is not None:
            force_metrics["squeeze_max_meas"] = task_squeeze_max_meas_mean
        if task_ap_max_meas_mean is not None:
            force_metrics["ap_max_meas"] = task_ap_max_meas_mean
        if task_ap_mean_meas_mean is not None:
            force_metrics["ap_avg_meas"] = task_ap_mean_meas_mean
        print(
            "[Hybrid-Metrics] Task contact_metrics "
            + ", ".join(f"{name}={value:.4f}" for name, value in force_metrics.items())
            + f" over {succ_metrics_count} successes"
        )
    # 关闭 Hybrid 力–位可视化窗口
    if force_viz is not None:
        try:
            force_viz.close()
        except Exception:
            pass

    return {
        "schema_version": 1,
        "task_suite": args.task_suite,
        "task_id": args.task_id,
        "seed": args.seed,
        "requested_experiments": args.num_total_experiments,
        "total_experiments": len(completed_end_reasons),
        "successful_experiments": successful_experiments,
        "success_rate": success_rate,
        "force_metrics": {
            name: float(value) for name, value in force_metrics.items() if math.isfinite(value)
        },
        "debug_run_dir": str(capture_mode6_root.resolve()) if capture_mode6_root is not None else None,
    }


def write_eval_result(path: Path, result: dict[str, object]) -> None:
    """Publish a complete result before simulator teardown."""
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    )
    temporary = Path(output.name)
    try:
        with output:
            output.write(contents)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None, *, squeeze_method: Literal["min", "sum"] = "min"):
    args = tyro.cli(OpenpiClientArguments, args=argv, default=OpenpiClientArguments(squeeze_method=squeeze_method))
    result_path = args.eval_result_path
    if result_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir = SIM_RESULTS_DIR / "inference" / timestamp
        run_dir.mkdir(parents=True)
        result_path = run_dir / "result.json"
    else:
        result_path = result_path.expanduser().resolve()

    if not args.debug_path:
        args.debug_path = str(result_path.parent / "debug")
        if args.debug_mode == 6 and not args.debug_run_dir:
            args.debug_run_dir = args.debug_path
    simulation_app = bootstrap_openpi_simulation(args)
    env = None
    try:
        print("args", args)

        env, env_cfg, success_term = ClosedLoopPolicyInference(args).create_sim_environment()
        action_mapper = build_openpi_action_mapper(args, env)

        if args.squeeze_method == "sum":
            from tac_manip.tasks.manipulation.libero.mdp.force_position_action import ForcePositionAction

            manager = env.unwrapped.action_manager
            for name in manager.active_terms:
                term = manager.get_term(name)
                if isinstance(term, ForcePositionAction):
                    term.cfg.squeeze_method = args.squeeze_method

        # Ablation: tactile obs/model, but pure position actions (no force) and no corrections.
        if args.control_mode == "hybrid_tactile" and args.abs7d:
            try:
                term = env.action_manager.get_term("arm_action")
                term.cfg.pos_kp = (0.0, 0.0, 0.0)
                term.cfg.squeeze_kp = 0.0
                print("[Ablation] abs7d enabled: pos_kp=(0,0,0), squeeze_kp=0, force dims zeroed.")
            except Exception as e:
                print(f"[Ablation] Failed to disable pos_kp/squeeze_kp on arm_action: {e}")

        result = run_closed_loop_policy(
            args=args,
            simulation_app=simulation_app,
            env=env,
            env_cfg=env_cfg,
            success_term=success_term,
            action_mapper=action_mapper,
        )
        write_eval_result(result_path, result)
    finally:
        close_simulation_resources(env, simulation_app)


if __name__ == "__main__":
    main()
