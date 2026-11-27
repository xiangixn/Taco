from __future__ import annotations

import csv
import json
import numpy as np
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

CSV_FILENAME = "force_gripper_log.csv"
JSONL_FILENAME = "forces.jsonl"
SUMMARY_FILENAME = "summary.txt"
PRE_FORCE_HEADER = [
    "pre_left_fx",
    "pre_left_fy",
    "pre_left_fz",
    "pre_right_fx",
    "pre_right_fy",
    "pre_right_fz",
]
MEAS_RAW_FORCE_HEADER = [
    "meas_raw_left_fx",
    "meas_raw_left_fy",
    "meas_raw_left_fz",
    "meas_raw_right_fx",
    "meas_raw_right_fy",
    "meas_raw_right_fz",
]
MEAS_FORCE_HEADER = [
    "meas_left_fx",
    "meas_left_fy",
    "meas_left_fz",
    "meas_right_fx",
    "meas_right_fy",
    "meas_right_fz",
]
CSV_HEADER = [*PRE_FORCE_HEADER, *MEAS_RAW_FORCE_HEADER, *MEAS_FORCE_HEADER, "gripper_unit"]
LEGACY_CSV_HEADER = [
    "raw_left_fx",
    "raw_left_fy",
    "raw_left_fz",
    "raw_right_fx",
    "raw_right_fy",
    "raw_right_fz",
    "adj_left_fx",
    "adj_left_fy",
    "adj_left_fz",
    "adj_right_fx",
    "adj_right_fy",
    "adj_right_fz",
    "gripper_unit",
]


@dataclass(frozen=True)
class RealworldRunInfo:
    model_name: str
    task_index: int
    run_id: int
    run_name: str
    run_dir: Path


def normalize_realworld_model_name(model_name: str) -> str:
    """Return one safe, readable directory component for a served model/checkpoint."""
    raw = str(model_name).strip()
    if not raw:
        raise ValueError("model_name must not be empty")
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")
    if not normalized or normalized in {".", ".."}:
        raise ValueError(f"model_name does not contain a usable directory name: {model_name!r}")
    return normalized


def create_realworld_run_dir(
    root: Path,
    task_index: int,
    model_name: str,
    now: datetime | None = None,
) -> RealworldRunInfo:
    task_index = int(task_index)
    model_name = normalize_realworld_model_name(model_name)
    task_dir = Path(root).resolve() / model_name / f"task_{task_index}"
    task_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"task{task_index}_run"
    pattern = re.compile(rf"^task{task_index}_run(\d{{4}})_")
    max_run_id = 0
    for path in task_dir.iterdir():
        if not path.is_dir() or not path.name.startswith(prefix):
            continue
        match = pattern.match(path.name)
        if match:
            max_run_id = max(max_run_id, int(match.group(1)))

    stamp = (now or datetime.now()).strftime("%m%d_%H%M")
    run_id = max_run_id + 1
    while True:
        run_name = f"task{task_index}_run{run_id:04d}_{stamp}"
        run_dir = task_dir / run_name
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            run_id += 1

    return RealworldRunInfo(
        model_name=model_name,
        task_index=task_index,
        run_id=run_id,
        run_name=run_name,
        run_dir=run_dir,
    )


def _realworld_top5_mean(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    k = max(1, int(np.ceil(float(arr.size) * 0.05)))
    return float(np.sort(arr)[-k:].mean())


def _realworld_max_consecutive_true(mask: np.ndarray) -> int:
    best = 0
    cur = 0
    for flag in np.asarray(mask, dtype=bool).reshape(-1):
        if bool(flag):
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return int(best)


def _realworld_external_force_norm(force_lr: np.ndarray) -> np.ndarray:
    f = np.asarray(force_lr, dtype=np.float64)
    if f.ndim != 2 or f.shape[1] != 6:
        raise ValueError(f"force_lr must have shape (T, 6), got {f.shape}")

    left = f[:, 0:3]
    right = f[:, 3:6]
    fx = left[:, 0] + right[:, 0]
    fy = left[:, 1] + right[:, 1]
    common = np.minimum(np.abs(left[:, 2]), np.abs(right[:, 2]))
    fz = left[:, 2] + right[:, 2] - common * (np.sign(left[:, 2]) + np.sign(right[:, 2]))
    return np.sqrt(fx * fx + fy * fy + fz * fz)


def compute_realworld_force_metrics(
    force_lr: np.ndarray,
    gripper_unit: np.ndarray,
    *,
    contact_force_lr: np.ndarray | None = None,
) -> dict[str, float | int]:
    force = np.asarray(force_lr, dtype=np.float64)
    gripper = np.asarray(gripper_unit, dtype=np.float64).reshape(-1)
    if force.ndim != 2 or force.shape[1] != 6:
        raise ValueError(f"force_lr must have shape (T, 6), got {force.shape}")
    if gripper.shape[0] != force.shape[0]:
        raise ValueError(f"gripper_unit length {gripper.shape[0]} does not match force rows {force.shape[0]}")

    contact_force = force if contact_force_lr is None else np.asarray(contact_force_lr, dtype=np.float64)
    if contact_force.shape != force.shape:
        raise ValueError(f"contact_force_lr shape {contact_force.shape} does not match force_lr shape {force.shape}")

    left = force[:, 0:3]
    right = force[:, 3:6]
    contact_left = contact_force[:, 0:3]
    contact_right = contact_force[:, 3:6]
    contact = (
        np.isfinite(gripper)
        & np.all(np.isfinite(contact_force), axis=1)
        & (gripper < 0.7)
        & (np.maximum(np.abs(contact_left[:, 2]), np.abs(contact_right[:, 2])) > 1.0)
    )
    grasp = 2.0 * np.minimum(np.abs(left[:, 2]), np.abs(right[:, 2]))
    external = _realworld_external_force_norm(force)

    grasp_c = grasp[contact]
    external_c = external[contact]
    max_consec = _realworld_max_consecutive_true(contact)
    success = max_consec >= 100
    total = int(force.shape[0])

    return {
        "success_count": int(success),
        "experiment_count": 1,
        "success_rate": float(success),
        "AG_average_grasp_force": float(np.nanmean(grasp_c)) if np.any(np.isfinite(grasp_c)) else 0.0,
        "MG_Z_top5_grasp_force": _realworld_top5_mean(grasp_c),
        "AA_average_external_force": float(np.nanmean(external_c)) if np.any(np.isfinite(external_c)) else 0.0,
        "MA_top5_external_force": _realworld_top5_mean(external_c),
        "contact_ratio": float(contact.mean()) if total > 0 else 0.0,
        "contact_frames": int(contact.sum()),
        "total_frames": total,
        "max_consecutive_contact_frames": int(max_consec),
    }


def load_realworld_force_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pre_rows: list[list[float]] = []
    meas_raw_rows: list[list[float]] = []
    meas_rows: list[list[float]] = []
    gripper_rows: list[float] = []

    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header not in (CSV_HEADER, LEGACY_CSV_HEADER):
            raise ValueError(f"unexpected CSV header in {csv_path}: {header}")
        legacy = header == LEGACY_CSV_HEADER
        for row in reader:
            expected_len = len(LEGACY_CSV_HEADER) if legacy else len(CSV_HEADER)
            if len(row) != expected_len:
                continue
            try:
                values = [float(v) for v in row]
            except ValueError:
                continue
            if not np.isfinite(values[-1]):
                continue
            if legacy:
                pre_rows.append([float("nan")] * 6)
                meas_raw_rows.append(values[:6])
                meas_rows.append(values[6:12])
            else:
                pre_rows.append(values[:6])
                meas_raw_rows.append(values[6:12])
                meas_rows.append(values[12:18])
            gripper_rows.append(values[-1])

    pre = np.asarray(pre_rows, dtype=np.float64).reshape(-1, 6)
    meas_raw = np.asarray(meas_raw_rows, dtype=np.float64).reshape(-1, 6)
    meas = np.asarray(meas_rows, dtype=np.float64).reshape(-1, 6)
    gripper = np.asarray(gripper_rows, dtype=np.float64).reshape(-1)
    return pre, meas_raw, meas, gripper


def _format_rate(success_count: int, experiment_count: int) -> str:
    rate = 100.0 * float(success_count) / float(experiment_count) if experiment_count > 0 else 0.0
    return f"{success_count} / {experiment_count} = {rate:.2f}%"


def _format_metrics_section(name: str, metrics: dict[str, float | int]) -> list[str]:
    success_count = int(metrics["success_count"])
    experiment_count = int(metrics["experiment_count"])
    return [
        f"[{name}]",
        f"success_count: {success_count}",
        f"experiment_count: {experiment_count}",
        f"success_rate: {_format_rate(success_count, experiment_count)}",
        f"AG_average_grasp_force: {float(metrics['AG_average_grasp_force']):.6f}",
        f"MG_Z_top5_grasp_force: {float(metrics['MG_Z_top5_grasp_force']):.6f}",
        f"AA_average_external_force: {float(metrics['AA_average_external_force']):.6f}",
        f"MA_top5_external_force: {float(metrics['MA_top5_external_force']):.6f}",
        f"contact_ratio: {float(metrics['contact_ratio']):.6f}",
        f"contact_frames: {int(metrics['contact_frames'])}",
        f"total_frames: {int(metrics['total_frames'])}",
        f"max_consecutive_contact_frames: {int(metrics['max_consecutive_contact_frames'])}",
        "success_rule: max_consecutive_contact_frames >= 100",
    ]


def build_realworld_summary_text(
    run_info: RealworldRunInfo,
    pre_metrics: dict[str, float | int],
    meas_raw_metrics: dict[str, float | int],
    meas_metrics: dict[str, float | int],
    *,
    finish_reason: str,
    sample_rows: int,
) -> str:
    lines = [
        f"model_name: {run_info.model_name}",
        f"task_index: {run_info.task_index}",
        f"run_id: {run_info.run_id}",
        f"run_name: {run_info.run_name}",
        f"finish_reason: {finish_reason}",
        f"sample_rows: {int(sample_rows)}",
        "comparison_contact_mask: meas",
        "",
        *_format_metrics_section("pre", pre_metrics),
        "",
        *_format_metrics_section("meas", meas_metrics),
        "",
        *_format_metrics_section("meas_raw", meas_raw_metrics),
        "",
    ]
    return "\n".join(lines)


def write_realworld_run_result(
    run_info: RealworldRunInfo,
    *,
    finish_reason: str,
    manual_result: str | None = None,
) -> Path:
    """Save the operator's task result without changing contact-based force metrics."""
    if manual_result not in (None, "success", "failure"):
        raise ValueError(f"manual_result must be None, 'success', or 'failure', got {manual_result!r}")

    summary_path = run_info.run_dir / SUMMARY_FILENAME
    if summary_path.exists():
        lines = [
            line
            for line in summary_path.read_text(encoding="utf-8").splitlines()
            if line.partition(":")[0].strip() not in ("manual_result", "manual_result_source")
        ]
    else:
        lines = [
            f"model_name: {run_info.model_name}",
            f"task_index: {run_info.task_index}",
            f"run_id: {run_info.run_id}",
            f"run_name: {run_info.run_name}",
            f"finish_reason: {finish_reason}",
        ]
    body = "\n".join(lines).strip("\n")
    text = (
        f"manual_result: {manual_result or 'unlabeled'}\n"
        f"manual_result_source: {'operator' if manual_result is not None else 'unlabeled'}\n\n"
        f"{body}\n"
    )
    tmp_path = summary_path.with_suffix(summary_path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(summary_path)
    return summary_path


def _finite_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if np.isfinite(number) else None


def _vector_or_none(values: np.ndarray) -> list[float | None]:
    return [_finite_or_none(value) for value in values]


class RealworldRunLogger:
    """Stream aligned force/gripper samples and summarize them when the run ends."""

    def __init__(self, run_info: RealworldRunInfo):
        self.run_info = run_info
        self.jsonl_path = run_info.run_dir / JSONL_FILENAME
        self.summary_path = run_info.run_dir / SUMMARY_FILENAME
        self._jsonl_file = self.jsonl_path.open("w", encoding="utf-8")
        self._samples: list[list[float]] = []
        self._record_count = 0
        self._closed = False

    def record(
        self,
        pred_force6: np.ndarray,
        raw_meas_force6: np.ndarray,
        meas_force6: np.ndarray,
        gripper_unit: float,
        *,
        command_step_index: int | None = None,
        measurement_ts: float | None = None,
        command_ts: float | None = None,
        command_lag_sec: float | None = None,
        gripper_pre_unit: float | None = None,
        gripper_cmd_unit: float | None = None,
    ) -> None:
        if self._closed:
            return
        pre = np.asarray(pred_force6, dtype=np.float64).reshape(6)
        meas_raw = np.asarray(raw_meas_force6, dtype=np.float64).reshape(6)
        meas = np.asarray(meas_force6, dtype=np.float64).reshape(6)
        row = [
            *pre.tolist(),
            *meas_raw.tolist(),
            *meas.tolist(),
            float(gripper_unit),
        ]
        if np.isfinite(row[-1]):
            self._samples.append(row)

        payload = {
            "schema": "realworld-force-gripper-v1",
            "sample_index": self._record_count,
            "command_step_index": int(command_step_index) if command_step_index is not None else None,
            "measurement_ts": _finite_or_none(measurement_ts),
            "command_ts": _finite_or_none(command_ts),
            "command_lag_sec": _finite_or_none(command_lag_sec),
            "force_order": ["left_fx", "left_fy", "left_fz", "right_fx", "right_fy", "right_fz"],
            "force_pre_stage": "before_squeeze_feedforward",
            "force_pre": _vector_or_none(pre),
            "force_meas": _vector_or_none(meas),
            "force_meas_raw": _vector_or_none(meas_raw),
            "gripper_pre": _finite_or_none(gripper_pre_unit),
            "gripper_cmd": _finite_or_none(gripper_cmd_unit),
            "gripper_meas": _finite_or_none(gripper_unit),
            "gripper_convention": "0=closed,1=open",
        }
        self._jsonl_file.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
        self._jsonl_file.flush()
        self._record_count += 1

    def close(self, *, finish_reason: str) -> None:
        if self._closed:
            return
        self._closed = True
        self._jsonl_file.close()
        self.write_summary(finish_reason=finish_reason)

    def write_summary(self, *, finish_reason: str) -> None:
        samples = np.asarray(self._samples, dtype=np.float64).reshape(-1, 19)
        pre = samples[:, :6]
        meas_raw = samples[:, 6:12]
        meas = samples[:, 12:18]
        gripper = samples[:, 18]
        pre_metrics = compute_realworld_force_metrics(pre, gripper, contact_force_lr=meas)
        meas_metrics = compute_realworld_force_metrics(meas, gripper, contact_force_lr=meas)
        meas_raw_metrics = compute_realworld_force_metrics(meas_raw, gripper, contact_force_lr=meas)
        text = build_realworld_summary_text(
            self.run_info,
            pre_metrics,
            meas_raw_metrics,
            meas_metrics,
            finish_reason=finish_reason,
            sample_rows=int(gripper.shape[0]),
        )
        tmp_path = self.summary_path.with_suffix(self.summary_path.suffix + ".tmp")
        tmp_path.write_text(text, encoding="utf-8")
        tmp_path.replace(self.summary_path)
