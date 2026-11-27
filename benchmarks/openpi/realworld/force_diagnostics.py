# SPDX-License-Identifier: BSD-3-Clause

"""Live force telemetry, diagnostic plots, and offline TCP/base force conversion."""

from __future__ import annotations

import json
import math
import numpy as np
import shutil
import sys
import tempfile
from collections import deque
from dataclasses import asdict
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from typing import Any

from benchmarks.common.tactile_force_filter import PICK_AND_PLACE_FORCE_FILTER_CONFIG, CausalForceFilter

from .force_control import (
    DEFAULT_APPLIED_FORCE_CONTACT_TO_EEF_ROTVEC_RAD,
    DEFAULT_LEFT_FORCE_TO_TCP_ROTVEC_RAD,
    DEFAULT_RIGHT_FORCE_TO_TCP_ROTVEC_RAD,
    FORCE_GRIPPER_SQUEEZE_DEADZONE,
    AppliedForceAdmittanceController,
    _squeeze_force_from_force6_lr,
    split_squeeze_and_applied_from_lr_local,
)
from .robot import map_motor_raw_to_tabero_unit

_FINGER_FORCE_COMPONENTS = ("left_fx", "left_fy", "left_fz", "right_fx", "right_fy", "right_fz")


def _fixed_force_plot_limit_from_prompt(prompt: str) -> float | None:
    txt = prompt.lower()
    if "gentle" in txt:
        return 5.0
    if "firm" in txt or "frim" in txt:
        return 15.0
    return None


def _force_plot_shared_ylim(series_group: Any, *, pad_fraction: float = 0.05) -> tuple[float, float] | None:
    values: list[np.ndarray] = []
    for series in series_group:
        arr = np.asarray(list(series), dtype=np.float64).reshape(-1)
        finite = arr[np.isfinite(arr)]
        if finite.size > 0:
            values.append(finite)
    if not values:
        return None
    merged = np.concatenate(values, axis=0)
    ymin = float(np.min(merged))
    ymax = float(np.max(merged))
    if math.isclose(ymin, ymax):
        pad = max(0.5, abs(ymin) * 0.1)
    else:
        pad = max(1e-6, float(pad_fraction) * (ymax - ymin))
    return ymin - pad, ymax + pad


def _update_force_plot(plot_state: dict[str, Any], *, window_size: int | None = 400) -> None:
    def values(key: str) -> list[float]:
        history = plot_state[key]
        if window_size is None:
            return list(history)
        if isinstance(history, list):
            return history[-window_size:]
        return list(history)[-window_size:]

    x = values("x")
    plotted = {}
    for key, line in plot_state["lines"].items():
        if key in ("dz_pos", "dz_neg"):
            continue
        plotted[key] = values(key)
        line.set_data(x, plotted[key])
    dz = float(plot_state["fsq_deadzone_n"])
    plot_state["lines"]["dz_pos"].set_data(x, [dz] * len(x))
    plot_state["lines"]["dz_neg"].set_data(x, [-dz] * len(x))
    for ax in plot_state["axes_force"]:
        ax.relim()
    for axis_name, (left_ax, right_ax) in plot_state["axis_pairs"].items():
        keys = [f"{prefix}_{side}_{axis_name}" for side in ("left", "right") for prefix in ("pre", "meas")]
        if axis_name == "fz" and plot_state["show_raw_adj_z"]:
            keys.extend(("meas_raw_left_fz", "meas_raw_right_fz"))
        limit = plot_state["fixed_force_limit_n"]
        ylim = (
            plot_state.get("fixed_force_z_ylim", (-limit, 0.0))
            if axis_name == "fz" and limit is not None
            else _force_plot_shared_ylim(plotted[key] for key in keys)
        )
        if ylim is not None:
            left_ax.set_ylim(*ylim)
            right_ax.set_ylim(*ylim)
    plot_state["ax_sum"].relim()
    plot_state["ax_sum"].autoscale_view()
    plot_state["ax_grip"].set_ylim(0.0, 1.0)
    for ax in plot_state["axes_admittance"]:
        ax.relim()
        ax.autoscale_view()
    x0 = float(x[0]) if x else 0.0
    x1 = float(x[-1]) if x else 1.0
    if x1 <= x0:
        x1 = x0 + 1.0
    for ax in (*plot_state["axes_force"], plot_state["ax_sum"], plot_state["ax_grip"], *plot_state["axes_admittance"]):
        ax.set_xlim(x0, x1)


def _applied_force_admittance_plot_sample(
    debug: dict[str, Any] | None,
) -> dict[str, np.ndarray]:
    fields = {
        "force_target_n": ("target_applied_base_n", 1.0),
        "force_measured_n": ("measured_applied_base_n", 1.0),
        "force_error_n": ("force_error_base_n", 1.0),
        "delta_unclipped_mm": ("position_delta_unclipped_base_m", 1000.0),
        "delta_applied_mm": ("position_delta_base_m", 1000.0),
    }
    sample: dict[str, np.ndarray] = {}
    for plot_name, (debug_name, scale) in fields.items():
        values = np.full((3,), np.nan, dtype=np.float64)
        if debug is not None:
            try:
                candidate = np.asarray(debug.get(debug_name), dtype=np.float64).reshape(-1)
            except (TypeError, ValueError):
                candidate = np.empty((0,), dtype=np.float64)
            if candidate.shape == (3,) and np.all(np.isfinite(candidate)):
                values = candidate * scale
        sample[plot_name] = values
    return sample


def _configure_applied_force_admittance_plot(
    axes_grid: Any,
    line_map: dict[str, Any],
    *,
    enabled: bool,
    resultant: bool = False,
) -> tuple[tuple[Any, ...], tuple[str, ...], dict[str, deque[float]]]:
    if not enabled:
        return (), (), {}

    axes_adm_force = tuple(axes_grid[3, :])
    axes_adm_delta = tuple(axes_grid[4, :])
    axes_admittance = (*axes_adm_force, *axes_adm_delta)
    line_keys: list[str] = []
    for axis_index, axis_name in enumerate(("x", "y", "z")):
        force_ax = axes_adm_force[axis_index]
        force_line_specs = (
            (f"adm_force_target_{axis_name}", "target", "tab:purple", "--"),
            (f"adm_force_measured_{axis_name}", "measured", "tab:brown", "-"),
            (f"adm_force_error_{axis_name}", "error", "tab:gray", ":"),
        )
        for key, label, color, linestyle in force_line_specs:
            (line_map[key],) = force_ax.plot([], [], label=label, color=color, linestyle=linestyle)
            line_keys.append(key)
        label = "Resultant force" if resultant else "Applied force"
        force_ax.set_title(f"{label} {axis_name.upper()} (base frame)")
        force_ax.set_ylabel("N")
        force_ax.grid(True, alpha=0.3)
        force_ax.legend(loc="upper right")

        delta_ax = axes_adm_delta[axis_index]
        delta_line_specs = (
            (f"adm_delta_unclipped_{axis_name}", "unclipped", "tab:orange", "--"),
            (f"adm_delta_applied_{axis_name}", "admittance-clipped", "tab:blue", "-"),
        )
        for key, label, color, linestyle in delta_line_specs:
            (line_map[key],) = delta_ax.plot([], [], label=label, color=color, linestyle=linestyle)
            line_keys.append(key)
        delta_ax.set_title(f"EEF correction {axis_name.upper()} (base frame)")
        delta_ax.set_ylabel("mm")
        delta_ax.set_xlabel("step")
        delta_ax.grid(True, alpha=0.3)
        delta_ax.legend(loc="upper right")

    histories = {key: deque(maxlen=400) for key in line_keys}
    return axes_admittance, tuple(line_keys), histories


def _append_applied_force_admittance_plot_sample(
    plot_state: dict[str, Any],
    debug: dict[str, Any] | None,
) -> None:
    sample = _applied_force_admittance_plot_sample(debug)
    for axis_index, axis_name in enumerate(("x", "y", "z")):
        plot_state[f"adm_force_target_{axis_name}"].append(float(sample["force_target_n"][axis_index]))
        plot_state[f"adm_force_measured_{axis_name}"].append(float(sample["force_measured_n"][axis_index]))
        plot_state[f"adm_force_error_{axis_name}"].append(float(sample["force_error_n"][axis_index]))
        plot_state[f"adm_delta_unclipped_{axis_name}"].append(float(sample["delta_unclipped_mm"][axis_index]))
        plot_state[f"adm_delta_applied_{axis_name}"].append(float(sample["delta_applied_mm"][axis_index]))


def _tcp_force_output_paths(directory: Path, mode: str) -> tuple[Path, Path]:
    if mode == "resultant":
        return directory / "forces_base.jsonl", directory / "force_base_plot.png"
    if mode == "legacy":
        return directory / "forces_tcp.jsonl", directory / "force_tcp_plot.png"
    raise ValueError(f"Unknown TCP force mode: {mode!r}")


def _tcp_force_finger_rotations(mode: str, left, right):
    if mode == "resultant":
        left = DEFAULT_LEFT_FORCE_TO_TCP_ROTVEC_RAD if left is None else left
        right = DEFAULT_RIGHT_FORCE_TO_TCP_ROTVEC_RAD if right is None else right
    return left, right


class TcpForceRecorder:
    """Record per-finger forces and render the same diagnostics online and offline.

    Resultant mode sums the rotated fingertip forces in the robot base frame.
    Legacy mode removes common squeeze in the contact frame and reports TCP force.
    Select the force model by its measured behavior on the task.
    """

    FORCE_KEYS = ("force_pre", "force_meas", "force_meas_raw")

    def __init__(
        self,
        output_dir: Path,
        *,
        contact_rotvec,
        left_rotvec=None,
        right_rotvec=None,
        source: str = "online",
        mode: str = "legacy",
        enable_causal_force_filter: bool = False,
        measurement_already_filtered: bool = False,
    ):
        # Check plotting dependencies and all rotations before opening files or hardware.
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        self.resultant = mode == "resultant"
        self.frame = "base" if self.resultant else "tcp"
        self.schema = "realworld-base-resultant-force-v1" if self.resultant else "realworld-tcp-force-v1"
        self.force_prefix = "resultant_force" if self.resultant else "applied_force"
        left_rotvec, right_rotvec = _tcp_force_finger_rotations(mode, left_rotvec, right_rotvec)
        self._figure_class = Figure
        self._canvas_class = FigureCanvasAgg
        self.enable_causal_force_filter = bool(enable_causal_force_filter)
        self.measurement_already_filtered = bool(measurement_already_filtered)
        self._plot_filters = (
            {side: CausalForceFilter(PICK_AND_PLACE_FORCE_FILTER_CONFIG) for side in ("left", "right")}
            if self.enable_causal_force_filter and not self.measurement_already_filtered
            else {}
        )
        self.rotations = {}
        rotation_metadata = {}
        for name, value in (("contact", contact_rotvec), ("left", left_rotvec), ("right", right_rotvec)):
            inherited = value is None
            vector = np.asarray(contact_rotvec if inherited else value, dtype=np.float64)
            if vector.shape != (3,) or not np.all(np.isfinite(vector)):
                raise ValueError(f"TCP {name} rotation must contain three finite radians")
            matrix = R.from_rotvec(vector).as_matrix()
            self.rotations[name] = matrix
            rotation_metadata[name] = {
                "rotvec_rad": vector.tolist(),
                "R_tcp_from_source": matrix.tolist(),
                "inherited_contact_rotation": inherited,
            }
        output_dir = Path(output_dir).expanduser().resolve()
        self.jsonl_path, self.plot_path = _tcp_force_output_paths(output_dir, mode)
        for path in (self.jsonl_path, self.plot_path):
            if path.exists():
                raise FileExistsError(f"Refusing to overwrite {path}; choose --tcp-force-output-dir")
        output_dir.mkdir(parents=True, exist_ok=True)
        self._samples: list[dict[str, Any]] = []
        self._closed = False
        self._file = self.jsonl_path.open("x", encoding="utf-8")
        metadata = {
            "record_type": "metadata",
            "schema": self.schema,
            "source": source,
            "target_frame": self.frame,
            "units": "N",
            "force_order": ["left_fx", "left_fy", "left_fz", "right_fx", "right_fy", "right_fz"],
            "rotations": rotation_metadata,
            "causal_force_filter": {
                "enabled": self.enable_causal_force_filter,
                "mode": (
                    ("reuse_online_measurement" if self.measurement_already_filtered else "filter_logged_raw")
                    if self.enable_causal_force_filter
                    else "disabled"
                ),
                "config": asdict(PICK_AND_PLACE_FORCE_FILTER_CONFIG) if self.enable_causal_force_filter else None,
                "frame": "per-finger source local XYZ, before TCP rotation and applied-force decomposition",
                "input": "force_meas" if self.measurement_already_filtered else "force_meas_raw",
                "predicted_force_filtered": False,
                "sampling_note": (
                    "Offline uses saved row order; it need not reproduce the higher-rate online sensor filter exactly."
                ),
            },
            "frame_assumption": (
                "Fixed source-to-TCP rotations; inherited finger rotations assume aligned Tabero contact axes; mounting"
                " calibration is not verified."
            ),
            "applied_force_definition": (
                "R_tcp_contact @ [Lx+Rx, Ly+Ry, Lz+Rz-min(abs(Lz),abs(Rz))*(sign(Lz)+sign(Rz))]"
            ),
            "timestamp_definition": (
                "measurement_ts copied from source (third-camera-aligned observation time); no resampling"
            ),
            "missing_values": (
                "null is unavailable; a missing component invalidates that rotated finger vector and the applied vector"
            ),
        }
        if self.resultant:
            metadata.pop("applied_force_definition")
            metadata["causal_force_filter"]["frame"] = "per-finger source local XYZ, before per-finger TCP rotation"
            metadata.update(
                intermediate_frame="tcp",
                frame_assumption=(
                    "User-confirmed separate left/right source-to-TCP rotations; each row records SDK feedback"
                    " rotation_base_tcp and its timestamp. Physical calibration is not automatically verified."
                ),
                resultant_force_definition=(
                    "R_base_tcp @ (R_tcp_left @ F_left_source + R_tcp_right @ F_right_source); no squeeze subtraction;"
                    " no overall sign reversal"
                ),
                missing_values=(
                    "null is unavailable; a missing component invalidates that rotated finger vector and the resultant"
                    " vector"
                ),
            )
        self._write(metadata)

    def _write(self, record):
        self._file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        self._file.flush()

    @staticmethod
    def _numbers(values):
        return [float(value) if np.isfinite(value) else None for value in values]

    def _rotate_force(self, force):
        transformed = []
        for side, finger in (("left", force[:3]), ("right", force[3:])):
            transformed.extend(
                self._numbers(self.rotations[side] @ finger) if np.all(np.isfinite(finger)) else [None] * 3
            )
        if self.resultant:
            if all(value is not None for value in transformed):
                return transformed, self._numbers(np.asarray(transformed[:3]) + transformed[3:])
            return transformed, [None] * 3
        if np.all(np.isfinite(force)):
            _, applied = split_squeeze_and_applied_from_lr_local(force)
            applied_tcp = self._numbers(self.rotations["contact"] @ applied)
        else:
            applied_tcp = [None] * 3
        return transformed, applied_tcp

    def record(self, source_row: dict[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("TCP force recorder is closed")
        row = dict(source_row)
        rotation = None
        if self.resultant:
            if row.get("rotation_base_tcp") is None:
                raise ValueError("Base-frame force requires rotation_base_tcp from SDK pose feedback")
            rotation = AppliedForceAdmittanceController._rotation_matrix(
                np.asarray(row["rotation_base_tcp"], dtype=np.float64)
            )
            row["rotation_base_tcp"] = rotation.tolist()
        row.update(record_type="sample", schema=self.schema, tcp_sample_index=len(self._samples))
        for key in ("measurement_ts", "command_ts", "command_lag_sec", "gripper_pre", "gripper_cmd", "gripper_meas"):
            if row.get(key) is not None:
                value = float(row[key])
                row[key] = value if math.isfinite(value) else None
        for key in self.FORCE_KEYS:
            if key not in row or not isinstance(row[key], (list, tuple, np.ndarray)):
                raise ValueError(f"Missing six-component source field {key}")
            force = np.asarray(row[key], dtype=np.float64)
            if force.shape != (6,):
                raise ValueError(f"{key} must have shape (6,), got {force.shape}")
            row[key] = self._numbers(force)
            self._record_force_vectors(row, key, force, rotation, include_norms=True)
        if self.enable_causal_force_filter:
            plot_force = np.asarray(
                row["force_meas" if self.measurement_already_filtered else "force_meas_raw"], dtype=np.float64
            ).copy()
            for side, start in (("left", 0), ("right", 3)):
                if side in self._plot_filters:
                    finger = plot_force[start : start + 3].copy()
                    # The filter's last three slots are TORQUES, not the right finger.
                    filtered = self._plot_filters[side].update(np.r_[finger, np.zeros(3)])[:3]
                    filtered[~np.isfinite(finger)] = np.nan  # Preserve unavailable measurements as gaps.
                    plot_force[start : start + 3] = filtered
            row["force_meas_plot_contact"] = self._numbers(plot_force)
            self._record_force_vectors(row, "force_meas_plot", plot_force, rotation)
        self._write(row)
        self._samples.append(row)

    def _record_force_vectors(self, row, key, force, rotation, *, include_norms=False):
        total_key = key.replace("force_", self.force_prefix + "_", 1)
        fingers, total_tcp = self._rotate_force(force)
        row[key + "_tcp"], row[total_key + "_tcp"] = fingers, total_tcp
        if rotation is None:
            return
        fingers_base = (rotation @ np.asarray(fingers, dtype=np.float64).reshape(2, 3).T).T
        total_base = fingers_base.sum(axis=0)
        row[key + "_base"] = self._numbers(fingers_base.reshape(6))
        row[total_key + "_base"] = self._numbers(total_base)
        if include_norms:
            row[total_key + "_base_norm_n"] = (
                float(np.linalg.norm(total_base)) if np.all(np.isfinite(total_base)) else None
            )
            row[total_key + "_norm_n"] = (
                float(np.linalg.norm(total_tcp)) if all(v is not None for v in total_tcp) else None
            )

    def close(self, *, finish_reason: str = "completed") -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._write(
                {
                    "record_type": "end",
                    "sample_count": len(self._samples),
                    "finish_reason": finish_reason,
                    "plot_filter_stats": {
                        side: {key: value.tolist() for key, value in filt.stats.items()}
                        for side, filt in self._plot_filters.items()
                    },
                }
            )
        finally:
            self._file.close()
        self._save_plot()

    def _save_plot(self) -> None:
        fig = self._figure_class(figsize=(14, 10), constrained_layout=True)
        self._canvas_class(fig)
        axes = fig.subplots(3, 3, sharex=True)
        timestamps = np.array([row.get("measurement_ts") for row in self._samples], dtype=np.float64)
        finite_ts = np.isfinite(timestamps)
        if finite_ts.all() and len(timestamps):
            x = timestamps - timestamps[0]
            xlabel = "Time from first sample (s)"
        else:
            # Historical logs without timestamps use sample indices.
            x = np.arange(len(self._samples))
            xlabel = "Recorded sample index (timestamps incomplete)"
        title_total = "Resultant force (left + right)" if self.resultant else "Applied force (project definition)"
        for row_index, title in enumerate(("Left finger", "Right finger", title_total)):
            prefix = "force" if row_index < 2 else self.force_prefix
            for col, axis in enumerate(("X", "Y", "Z")):
                ax = axes[row_index, col]
                for stage, label, color in (("pre", "Predicted", "tab:orange"), ("meas", "Measured", "tab:blue")):
                    key = f"{prefix}_{stage}_{self.frame}"
                    if stage == "meas" and self.enable_causal_force_filter:
                        key = f"{prefix}_meas_plot_{self.frame}"
                        label = "Measured (causal filtered)"
                    index = row_index * 3 + col if row_index < 2 else col
                    values = np.asarray([sample[key][index] for sample in self._samples], dtype=np.float64)
                    ax.plot(x, values, label=label, color=color, linewidth=1.1)
                frame_label = "Base" if self.resultant else "TCP"
                ax.set_title(f"{title}: {frame_label} F{axis.lower()}")
                ax.set_ylabel("Force (N)")
                ax.axhline(0, color="gray", linewidth=0.5)
                ax.grid(alpha=0.25)
                ax.legend(loc="best", fontsize=8)
                if row_index == 2:
                    ax.set_xlabel(xlabel)
        fig.suptitle(
            "Base resultant force | Left/right -> TCP -> base, then sum (see forces_base.jsonl)"
            if self.resultant
            else "TCP force diagnostics | Fixed mounting rotations (see forces_tcp.jsonl)"
        )
        if not self._samples:
            fig.text(0.5, 0.5, "No force samples recorded", ha="center")
        with self.plot_path.open("xb") as output:
            fig.savefig(output, format="png", dpi=160)
        fig.clear()


def convert_tcp_force_log(
    source: Path,
    *,
    output_dir: Path | None = None,
    contact_rotvec=DEFAULT_APPLIED_FORCE_CONTACT_TO_EEF_ROTVEC_RAD,
    left_rotvec=None,
    right_rotvec=None,
    mode: str = "legacy",
    enable_causal_force_filter: bool = False,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Convert forces.jsonl to a force log and plot, staging both outputs before replacement."""
    source = Path(source).expanduser().resolve()
    if source.is_dir():
        source = source / "forces.jsonl"
    if overwrite:
        destination = Path(output_dir or source.parent).expanduser().resolve()
        outputs = _tcp_force_output_paths(destination, mode)
        for path in outputs:
            if path.resolve() == source or path.is_symlink() or (path.exists() and not path.is_file()):
                raise ValueError(f"Refusing to replace source, symlink or non-file: {path}")
        if not source.is_file():
            raise FileNotFoundError(source)
        destination.mkdir(parents=True, exist_ok=True)
        # Same filesystem for atomic replacement of each file; cleaned on exit.
        with tempfile.TemporaryDirectory(prefix=".tcp-force-", dir=destination) as temporary:
            staging = Path(temporary)
            staged = convert_tcp_force_log(
                source,
                output_dir=staging,
                contact_rotvec=contact_rotvec,
                left_rotvec=left_rotvec,
                right_rotvec=right_rotvec,
                mode=mode,
                enable_causal_force_filter=enable_causal_force_filter,
            )
            backups = {}
            for path in outputs:
                if path.exists():
                    backup = staging / ("previous_" + path.name)
                    shutil.copy2(path, backup)
                    backups[path] = backup
            replaced = []
            try:
                for new, target in zip(staged, outputs):
                    new.replace(target)
                    replaced.append(target)
            except BaseException:
                # Restore already-replaced targets if promotion of the pair fails.
                for target in reversed(replaced):
                    if target in backups:
                        backups[target].replace(target)
                    else:
                        target.unlink()
                raise
        return outputs
    with source.open("r", encoding="utf-8") as input_file:
        recorder = TcpForceRecorder(
            output_dir or source.parent,
            contact_rotvec=contact_rotvec,
            left_rotvec=left_rotvec,
            right_rotvec=right_rotvec,
            source=str(source),
            mode=mode,
            enable_causal_force_filter=enable_causal_force_filter,
        )
        try:
            for line_number, line in enumerate(input_file, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("Expected a JSON object")
                    recorder.record(row)
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"{source}:{line_number}: {exc}") from exc
            if not recorder._samples:
                raise ValueError(f"No force samples in {source}")
        except BaseException:
            recorder.close(finish_reason="conversion_error")
            raise
        else:
            recorder.close()
    return recorder.jsonl_path, recorder.plot_path


def convert_tcp_force_path(
    source: Path,
    *,
    output_dir: Path | None = None,
    skip_existing: bool = True,
    contact_rotvec=DEFAULT_APPLIED_FORCE_CONTACT_TO_EEF_ROTVEC_RAD,
    left_rotvec=None,
    right_rotvec=None,
    mode: str = "legacy",
    enable_causal_force_filter: bool = False,
) -> dict[str, int]:
    """Convert a single run or its sibling task runs, returning completion and failure counts."""
    source = Path(source).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    batch = source.is_dir() and not (source / "forces.jsonl").is_file()
    runs = sorted(path for path in source.glob("task*_run*") if path.is_dir()) if batch else [source]
    if not runs:
        raise ValueError(f"No forces.jsonl or immediate task*_run* directories in {source}")
    counts = {"converted": 0, "skipped": 0, "failed": 0}
    for run in runs:
        if output_dir is None:
            destination = run if run.is_dir() else run.parent
        else:
            destination = Path(output_dir).expanduser()
            if batch:
                destination = destination / run.name
        try:
            outputs = _tcp_force_output_paths(destination, mode)
            if skip_existing and all(path.is_file() and path.stat().st_size > 0 for path in outputs):
                counts["skipped"] += 1
                print(f"[TCP-Force] SKIP {run.name}: both TCP outputs already exist")
                continue
            if skip_existing and any(path.exists() for path in outputs):
                raise FileExistsError(
                    f"Existing or incomplete TCP outputs in {destination}; no files overwritten. "
                    "Use --no-tcp-force-skip-existing to regenerate or choose another --tcp-force-output-dir."
                )
            tcp_jsonl, tcp_plot = convert_tcp_force_log(
                run,
                output_dir=destination,
                contact_rotvec=contact_rotvec,
                left_rotvec=left_rotvec,
                right_rotvec=right_rotvec,
                mode=mode,
                enable_causal_force_filter=enable_causal_force_filter,
                overwrite=not skip_existing,
            )
            counts["converted"] += 1
            print(f"[TCP-Force] saved {tcp_jsonl}\n[TCP-Force] saved {tcp_plot}")
        except Exception as exc:
            counts["failed"] += 1
            print(f"[TCP-Force] FAIL {run.name}: {exc}", file=sys.stderr)
    print("[TCP-Force] " + ", ".join(f"{key}={value}" for key, value in counts.items()))
    return counts


def _consume_async_telemetry(event, args, force_plot_state, realworld_run_logger, tcp_force_recorder=None):
    if not event["auxiliary"]:
        return
    pred_force6 = event["pred_force6"]
    raw_meas_force6 = event["raw_meas_force6"]
    meas_force6 = event["meas_force6"]
    current_gripper_motor = event["current_gripper_motor"]
    gripper_raw_policy = event["gripper_raw_policy"]
    gripper_motor = event["gripper_motor"]
    applied_force_admittance_debug = event["applied_force_admittance_debug"]
    grip_policy_unit = map_motor_raw_to_tabero_unit(
        gripper_raw_policy,
        args.gripper_open_value,
        args.gripper_close_value,
    )
    grip_real_unit = map_motor_raw_to_tabero_unit(
        current_gripper_motor,
        args.gripper_open_value,
        args.gripper_close_value,
    )
    grip_cmd_unit = map_motor_raw_to_tabero_unit(
        gripper_motor,
        args.gripper_target_open,
        args.gripper_target_close,
    )
    action_record = event.get("record") or {}
    metric_alignment = action_record.get("metric_alignment") or {}
    if tcp_force_recorder is not None:
        row = {
            "sample_index": len(tcp_force_recorder._samples),
            "command_step_index": action_record.get("step_idx"),
            "measurement_ts": action_record.get("master_ts"),
            "command_ts": metric_alignment.get("accepted_command_ts"),
            "command_lag_sec": metric_alignment.get("command_lag_sec"),
            "force_pre_stage": "before_squeeze_feedforward",
            "force_pre": np.asarray(pred_force6).tolist(),
            "force_meas": np.asarray(meas_force6).tolist(),
            "force_meas_raw": np.asarray(raw_meas_force6).tolist(),
            "gripper_pre": grip_policy_unit,
            "gripper_cmd": grip_cmd_unit,
            "gripper_meas": grip_real_unit,
            "gripper_convention": "0=closed,1=open",
        }
        if args.tcp_force_mode == "resultant":
            for key in (
                "rotation_base_tcp",
                "rotation_feedback_ts",
                "position_model_base_m",
                "position_correction_base_m",
                "position_command_base_m",
            ):
                row[key] = action_record.get(key)
            row["position_command_ts"] = action_record.get("send_finished_ts")
        tcp_force_recorder.record(row)
    if realworld_run_logger is not None:
        realworld_run_logger.record(
            pred_force6=pred_force6,
            raw_meas_force6=raw_meas_force6,
            meas_force6=meas_force6,
            gripper_unit=grip_real_unit,
            command_step_index=action_record.get("step_idx"),
            measurement_ts=action_record.get("master_ts"),
            command_ts=metric_alignment.get("accepted_command_ts"),
            command_lag_sec=metric_alignment.get("command_lag_sec"),
            gripper_pre_unit=grip_policy_unit,
            gripper_cmd_unit=grip_cmd_unit,
        )
    if force_plot_state is not None:
        plot_pred_force6, plot_meas_force6, plot_raw_meas_force6 = pred_force6, meas_force6, raw_meas_force6
        if args.tcp_force_mode == "resultant":
            rotation = AppliedForceAdmittanceController._rotation_matrix(
                np.asarray(action_record["rotation_base_tcp"], dtype=np.float64)
            )
            mounting = [
                R.from_rotvec(args.tcp_force_contact_rotvec if value is None else value).as_matrix()
                for value in (args.tcp_force_left_rotvec, args.tcp_force_right_rotvec)
            ]

            def plot_in_base(value):
                force = np.asarray(value, dtype=np.float64).reshape(6)
                return np.concatenate([rotation @ mounting[0] @ force[:3], rotation @ mounting[1] @ force[3:6]])

            plot_pred_force6 = plot_in_base(pred_force6)
            plot_meas_force6 = plot_in_base(meas_force6)
            plot_raw_meas_force6 = plot_in_base(raw_meas_force6)
        force_plot_state["k"] += 1
        force_plot_state["x"].append(force_plot_state["k"])
        for prefix, values in (("pre", plot_pred_force6), ("meas", plot_meas_force6)):
            for index, name in enumerate(_FINGER_FORCE_COMPONENTS):
                force_plot_state[f"{prefix}_{name}"].append(float(values[index]) if values.size >= 6 else np.nan)
        if force_plot_state["show_raw_adj_z"]:
            for index, side in ((2, "left"), (5, "right")):
                force_plot_state[f"meas_raw_{side}_fz"].append(
                    float(plot_raw_meas_force6[index]) if plot_raw_meas_force6.size >= 6 else np.nan
                )
        fsq_pred = _squeeze_force_from_force6_lr(pred_force6, args.squeeze_method)
        fsq_meas = _squeeze_force_from_force6_lr(meas_force6, args.squeeze_method)
        fsq_err = fsq_pred - fsq_meas if np.isfinite(fsq_pred) and np.isfinite(fsq_meas) else np.nan
        force_plot_state["fsq_pred"].append(float(fsq_pred))
        force_plot_state["fsq_meas"].append(float(fsq_meas))
        force_plot_state["fsq_err"].append(float(fsq_err))
        force_plot_state["grip_pre"].append(float(grip_policy_unit))
        force_plot_state["grip_real"].append(float(grip_real_unit))
        force_plot_state["grip_after"].append(float(grip_cmd_unit))
        if force_plot_state["show_applied_force_admittance"]:
            _append_applied_force_admittance_plot_sample(force_plot_state, applied_force_admittance_debug)


def _write_async_event(kind, event, args, action_file, inference_file, plot, logger, tcp_force_recorder=None):
    if kind in ("inference", "prompt_change"):
        inference_file.write(json.dumps(event, ensure_ascii=False) + "\n")
        inference_file.flush()
    else:
        if action_file is not None:
            action_file.write(json.dumps(event["record"], ensure_ascii=False) + "\n")
            action_file.flush()
        _consume_async_telemetry(event, args, plot, logger, tcp_force_recorder)


def _create_force_plot(args, prompt: str, run_output_dir: Path, *, show_applied_force_admittance: bool):
    resultant = args.tcp_force_mode == "resultant"
    fixed_force_limit_n = _fixed_force_plot_limit_from_prompt(prompt)
    fsq_deadzone_n = 2.0 * float(FORCE_GRIPPER_SQUEEZE_DEADZONE)
    show_raw_adj_z = bool(args.force_plot_show_raw_z)
    force_plot_state = None
    try:
        if not args.show_force_plot:
            import matplotlib

            matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore

        if args.show_force_plot:
            plt.ion()
        else:
            plt.ioff()
        plot_rows = 5 if show_applied_force_admittance else 3
        fig_height = 15 if show_applied_force_admittance else 10
        fig, axes_grid = plt.subplots(plot_rows, 3, figsize=(16, fig_height), sharex=True)
        ax_left_fx, ax_right_fx, ax_sum = axes_grid[0, 0], axes_grid[0, 1], axes_grid[0, 2]
        ax_left_fy, ax_right_fy, ax_grip = axes_grid[1, 0], axes_grid[1, 1], axes_grid[1, 2]
        ax_left_fz, ax_right_fz, ax_empty = axes_grid[2, 0], axes_grid[2, 1], axes_grid[2, 2]
        ax_empty.axis("off")

        axes_force = {
            "left_fx": ax_left_fx,
            "right_fx": ax_right_fx,
            "left_fy": ax_left_fy,
            "right_fy": ax_right_fy,
            "left_fz": ax_left_fz,
            "right_fz": ax_right_fz,
        }
        force_colors = {"fx": "tab:red", "fy": "tab:green", "fz": "tab:blue"}
        line_map: dict[str, Any] = {}
        for name, ax in axes_force.items():
            color = force_colors[name.rsplit("_", 1)[1]]
            meas_label = f"meas_adj_{name}" if name.endswith("_fz") and show_raw_adj_z else f"meas_{name}"
            (line_map[f"pre_{name}"],) = ax.plot([], [], label=f"pre_{name}", color=color, linestyle="--")
            (line_map[f"meas_{name}"],) = ax.plot([], [], label=meas_label, color=color, linestyle="-")
            if name.endswith("_fz") and show_raw_adj_z:
                (line_map[f"meas_raw_{name}"],) = ax.plot(
                    [],
                    [],
                    label=f"meas_raw_{name}",
                    color="tab:gray",
                    linestyle="-",
                    alpha=0.65,
                )
            ax.set_ylabel(name + " (base, N)" if resultant else name)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper right")

        (line_map["fsq_pred"],) = ax_sum.plot([], [], label="fsq_pred", color="tab:purple", linestyle="--")
        (line_map["fsq_meas"],) = ax_sum.plot([], [], label="fsq_meas", color="tab:brown", linestyle="-")
        (line_map["fsq_err"],) = ax_sum.plot([], [], label="error", color="tab:gray", linestyle=":")
        (line_map["dz_pos"],) = ax_sum.plot([], [], label="deadzone", color="tab:orange", linestyle="-.")
        (line_map["dz_neg"],) = ax_sum.plot([], [], label="_nolegend_", color="tab:orange", linestyle="-.")
        ax_sum.set_title("Squeeze force scalar")
        ax_sum.set_ylabel("N")
        ax_sum.grid(True, alpha=0.3)
        ax_sum.legend(loc="upper right")

        (line_map["grip_pre"],) = ax_grip.plot([], [], label="policy", color="tab:cyan", linestyle="--")
        (line_map["grip_real"],) = ax_grip.plot([], [], label="real", color="tab:olive", linestyle="-")
        (line_map["grip_after"],) = ax_grip.plot([], [], label="command", color="tab:pink", linestyle="-")
        ax_grip.set_title("Gripper opening unit (0=closed, 1=open)")
        ax_grip.set_ylabel("unit")
        ax_grip.set_ylim(0.0, 1.0)
        ax_grip.grid(True, alpha=0.3)
        ax_grip.legend(loc="upper right")

        axes_admittance, admittance_line_keys, admittance_histories = _configure_applied_force_admittance_plot(
            axes_grid,
            line_map,
            enabled=show_applied_force_admittance,
            resultant=resultant,
        )
        if show_applied_force_admittance:
            fig.suptitle(
                "Base-frame forces and position correction | Resultant-force control"
                if resultant
                else "Real-world force diagnostics | Applied-force admittance control"
            )

        if fixed_force_limit_n is not None:
            fixed_force_z_ylim = (-fixed_force_limit_n, fixed_force_limit_n if resultant else 0.0)
            ax_left_fz.set_ylim(*fixed_force_z_ylim)
            ax_right_fz.set_ylim(*fixed_force_z_ylim)

        ax_left_fx.set_title("Left finger force")
        ax_right_fx.set_title("Right finger force")
        if not show_applied_force_admittance:
            ax_left_fz.set_xlabel("step")
            ax_right_fz.set_xlabel("step")
            ax_grip.set_xlabel("step")
        force_plot_state = {
            "plt": plt,
            "fig": fig,
            "axes_force": (ax_left_fx, ax_right_fx, ax_left_fy, ax_right_fy, ax_left_fz, ax_right_fz),
            "axes_admittance": axes_admittance,
            "axis_pairs": {
                "fx": (ax_left_fx, ax_right_fx),
                "fy": (ax_left_fy, ax_right_fy),
                "fz": (ax_left_fz, ax_right_fz),
            },
            "ax_sum": ax_sum,
            "ax_grip": ax_grip,
            "lines": line_map,
            "show_raw_adj_z": show_raw_adj_z,
            "show_applied_force_admittance": show_applied_force_admittance,
            "admittance_line_keys": admittance_line_keys,
            "fixed_force_limit_n": fixed_force_limit_n,
            "fixed_force_z_ylim": fixed_force_z_ylim if fixed_force_limit_n is not None else None,
            "fsq_deadzone_n": fsq_deadzone_n,
            "k": 0,
            "save_path": run_output_dir / "force_plot.png",
        }
        histories = ("x", "fsq_pred", "fsq_meas", "fsq_err", "grip_pre", "grip_real", "grip_after")
        force_histories = tuple(f"{prefix}_{name}" for prefix in ("pre", "meas") for name in _FINGER_FORCE_COMPONENTS)
        if show_raw_adj_z:
            force_histories += ("meas_raw_left_fz", "meas_raw_right_fz")
        force_plot_state.update((key, deque(maxlen=400)) for key in (*histories, *force_histories))
        force_plot_state.update(admittance_histories)
        if args.save_force_plot:
            # Keep the full run for export; redraw only the latest 400 samples live.
            for key, value in force_plot_state.items():
                if isinstance(value, deque):
                    force_plot_state[key] = []
        print(
            (
                "[OpenPI-Real] realtime force plot enabled "
                if args.show_force_plot
                else "[OpenPI-Real] force plot buffered; rendered once after stop "
            )
            + f"({plot_rows}x3: left/right xyz + closure&gripper"
            + (" + applied-force admittance" if show_applied_force_admittance else "")
            + (f"; z fixed 0..{-fixed_force_limit_n:.1f}N" if fixed_force_limit_n is not None else "")
            + ")."
        )
    except Exception as exc:
        print(f"[OpenPI-Real] realtime force plot disabled: {exc}")
    return force_plot_state
