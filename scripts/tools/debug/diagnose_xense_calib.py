# flake8: noqa
"""Diagnose Xense/FOTS tactile calibration artifacts from calib files.

This script only reads calibration artifacts and prints risk diagnostics.
It does NOT launch Isaac Sim / Isaac Lab.

Expected files under --calib_dir:
- dataPack.npz   (f0, imgs, touch_center, touch_radius)
- polycalib.npz  (bins, grad_r/grad_g/grad_b, optional x/y normalization params)
- params.json    (optional, sensor.w/h/pixmm)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from runpy import run_path
from typing import Any

import numpy as np


@dataclass
class RiskFlags:
    coeff_magnitude_risk: str
    center_coverage_risk: str
    border_extrapolation_risk: str
    dataset_saturation_risk: str
    overall: str


def _pct(v: np.ndarray, p: float) -> float:
    return float(np.percentile(v, p))


def _level_by_threshold(x: float, low: float, high: float) -> str:
    if x >= high:
        return "high"
    if x >= low:
        return "medium"
    return "low"


def _get_poly_coeff_norm_stats(poly: dict[str, Any]) -> dict[str, float]:
    stats: dict[str, float] = {}
    for ch in ("r", "g", "b"):
        k = f"grad_{ch}"
        if k not in poly:
            continue
        arr = np.asarray(poly[k], dtype=np.float64)  # (bins, bins, 6)
        n = np.linalg.norm(arr, axis=-1).reshape(-1)
        stats[f"{ch}_p50"] = _pct(n, 50)
        stats[f"{ch}_p95"] = _pct(n, 95)
        stats[f"{ch}_p99"] = _pct(n, 99)
        stats[f"{ch}_max"] = float(n.max())
    return stats


def _build_feature_grid(
    width: int,
    height: int,
    x_center: float,
    y_center: float,
    x_scale: float,
    y_scale: float,
) -> np.ndarray:
    # 9-point probe grid: center + 8 around it.
    xs = np.array([0, width * 0.25, width * 0.5, width * 0.75, width - 1], dtype=np.float64)
    ys = np.array([0, height * 0.25, height * 0.5, height * 0.75, height - 1], dtype=np.float64)
    probes = np.array(
        [
            [xs[2], ys[2]],
            [xs[0], ys[0]],
            [xs[0], ys[4]],
            [xs[4], ys[0]],
            [xs[4], ys[4]],
            [xs[2], ys[0]],
            [xs[2], ys[4]],
            [xs[0], ys[2]],
            [xs[4], ys[2]],
        ],
        dtype=np.float64,
    )
    xf = (probes[:, 0] - x_center) / max(x_scale, 1e-8)
    yf = (probes[:, 1] - y_center) / max(y_scale, 1e-8)
    return np.stack([xf * xf, yf * yf, xf * yf, xf, yf, np.ones_like(xf)], axis=1)


def _estimate_poly_response_envelope(
    poly: dict[str, Any],
    width: int,
    height: int,
) -> dict[str, float]:
    x_center = float(poly.get("x_center", (width - 1) / 2.0))
    y_center = float(poly.get("y_center", (height - 1) / 2.0))
    x_scale = float(poly.get("x_scale", max((width - 1) / 2.0, 1.0)))
    y_scale = float(poly.get("y_scale", max((height - 1) / 2.0, 1.0)))
    A = _build_feature_grid(width, height, x_center, y_center, x_scale, y_scale)  # (9, 6)

    out: dict[str, float] = {}
    for ch in ("r", "g", "b"):
        k = f"grad_{ch}"
        if k not in poly:
            continue
        coeff = np.asarray(poly[k], dtype=np.float64).reshape(-1, 6)  # (bins*bins, 6)
        pred = coeff @ A.T  # (bins*bins, 9)
        abs_pred = np.abs(pred)
        out[f"{ch}_abs_p95"] = _pct(abs_pred.reshape(-1), 95)
        out[f"{ch}_abs_p99"] = _pct(abs_pred.reshape(-1), 99)
        out[f"{ch}_abs_max"] = float(abs_pred.max())
    return out


def _diagnose_datapack(data: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"exists": True}
    f0 = np.asarray(data["f0"])
    h, w = int(f0.shape[0]), int(f0.shape[1])
    out["resolution"] = [w, h]

    if "imgs" in data:
        imgs = np.asarray(data["imgs"])
        out["num_imgs"] = int(imgs.shape[0])
        d = imgs.astype(np.float64) - f0.astype(np.float64)[None, ...]
        sat_low = (imgs <= 1).mean(axis=(0, 1, 2))
        sat_high = (imgs >= 254).mean(axis=(0, 1, 2))
        out["dataset_sat_low_rgb"] = [float(x) for x in sat_low]
        out["dataset_sat_high_rgb"] = [float(x) for x in sat_high]
        out["delta_mean_rgb"] = [float(x) for x in d.mean(axis=(0, 1, 2))]
        out["delta_std_rgb"] = [float(x) for x in d.std(axis=(0, 1, 2))]

    if "touch_center" in data:
        c = np.asarray(data["touch_center"], dtype=np.float64)
        cx, cy = c[:, 0], c[:, 1]
        out["touch_center_min"] = [float(cx.min()), float(cy.min())]
        out["touch_center_max"] = [float(cx.max()), float(cy.max())]
        out["touch_center_mean"] = [float(cx.mean()), float(cy.mean())]
        bbox_w = max(float(cx.max() - cx.min()), 1e-8)
        bbox_h = max(float(cy.max() - cy.min()), 1e-8)
        out["touch_center_bbox_ratio"] = float((bbox_w * bbox_h) / max(w * h, 1e-8))
        out["touch_center_border_margin_px"] = float(
            min(cx.min(), cy.min(), (w - 1) - cx.max(), (h - 1) - cy.max())
        )

    if "touch_radius" in data:
        r = np.asarray(data["touch_radius"], dtype=np.float64)
        out["touch_radius_min_max_mean"] = [float(r.min()), float(r.max()), float(r.mean())]
        out["touch_radius_p95"] = _pct(r, 95)
    return out


def _diagnose_params(params_path: Path) -> dict[str, Any]:
    if not params_path.is_file():
        return {"exists": False}
    with params_path.open("r", encoding="utf-8") as f:
        p = json.load(f)
    sensor = p.get("sensor", {})
    return {
        "exists": True,
        "sensor_w_h": [sensor.get("w"), sensor.get("h")],
        "pixmm": sensor.get("pixmm"),
        "num_bins": sensor.get("num_bins"),
    }


def _derive_risk_flags(
    datapack_diag: dict[str, Any],
    poly_norm: dict[str, float],
    poly_env: dict[str, float],
) -> RiskFlags:
    coeff_ref = max(poly_norm.get("r_p99", 0.0), poly_norm.get("g_p99", 0.0), poly_norm.get("b_p99", 0.0))
    coeff_risk = _level_by_threshold(coeff_ref, low=120.0, high=220.0)

    bbox_ratio = float(datapack_diag.get("touch_center_bbox_ratio", 0.0))
    coverage_risk = "high" if bbox_ratio < 0.08 else ("medium" if bbox_ratio < 0.16 else "low")

    margin = float(datapack_diag.get("touch_center_border_margin_px", 0.0))
    border_risk = "high" if margin < 8 else ("medium" if margin < 20 else "low")

    sat_high = np.array(datapack_diag.get("dataset_sat_high_rgb", [0.0, 0.0, 0.0]), dtype=np.float64)
    sat_low = np.array(datapack_diag.get("dataset_sat_low_rgb", [0.0, 0.0, 0.0]), dtype=np.float64)
    dataset_sat = float(np.max(sat_high + sat_low))

    env_ref = max(poly_env.get("r_abs_p99", 0.0), poly_env.get("g_abs_p99", 0.0), poly_env.get("b_abs_p99", 0.0))
    sat_risk = "high" if (dataset_sat > 0.30 or env_ref > 120.0) else ("medium" if (dataset_sat > 0.15 or env_ref > 80.0) else "low")

    levels = [coeff_risk, coverage_risk, border_risk, sat_risk]
    if "high" in levels:
        overall = "high"
    elif "medium" in levels:
        overall = "medium"
    else:
        overall = "low"
    return RiskFlags(
        coeff_magnitude_risk=coeff_risk,
        center_coverage_risk=coverage_risk,
        border_extrapolation_risk=border_risk,
        dataset_saturation_risk=sat_risk,
        overall=overall,
    )


def _print_human_summary(report: dict[str, Any]) -> None:
    print("==== Xense/FOTS Calibration Diagnostics ====")
    print(f"calib_dir: {report['calib_dir']}")
    print(f"files: dataPack={report['has_dataPack']}, polycalib={report['has_polycalib']}, params={report['has_params']}")

    if report["has_dataPack"]:
        d = report["datapack"]
        print("\n[dataPack]")
        print(f"- resolution (w,h): {tuple(d.get('resolution', ['?', '?']))}")
        print(f"- num_imgs: {d.get('num_imgs', 'n/a')}")
        if "touch_center_min" in d:
            print(f"- touch_center min/max: {d['touch_center_min']} -> {d['touch_center_max']}")
            print(f"- touch_center bbox ratio: {d['touch_center_bbox_ratio']:.4f}")
            print(f"- touch_center border margin px: {d['touch_center_border_margin_px']:.2f}")
        if "touch_radius_min_max_mean" in d:
            print(f"- touch_radius min/max/mean: {d['touch_radius_min_max_mean']}")
            print(f"- touch_radius p95: {d['touch_radius_p95']:.3f}")
        if "dataset_sat_low_rgb" in d and "dataset_sat_high_rgb" in d:
            print(
                "- dataset saturation low/high rgb: "
                f"{d['dataset_sat_low_rgb']} / {d['dataset_sat_high_rgb']}"
            )

    if report["has_polycalib"]:
        print("\n[polycalib]")
        pn = report["poly_coeff_norm_stats"]
        pe = report["poly_response_envelope"]
        print(f"- coeff norm p99 (r/g/b): {pn.get('r_p99', 0.0):.3f} / {pn.get('g_p99', 0.0):.3f} / {pn.get('b_p99', 0.0):.3f}")
        print(f"- coeff norm max (r/g/b): {pn.get('r_max', 0.0):.3f} / {pn.get('g_max', 0.0):.3f} / {pn.get('b_max', 0.0):.3f}")
        print(
            "- poly abs response p99@probe (r/g/b): "
            f"{pe.get('r_abs_p99', 0.0):.3f} / {pe.get('g_abs_p99', 0.0):.3f} / {pe.get('b_abs_p99', 0.0):.3f}"
        )

    print("\n[risk]")
    rf = report["risk_flags"]
    print(
        "- coeff/coverage/border/dataset_sat/overall: "
        f"{rf['coeff_magnitude_risk']} / {rf['center_coverage_risk']} / "
        f"{rf['border_extrapolation_risk']} / {rf['dataset_saturation_risk']} / {rf['overall']}"
    )
    print("\n[suggestions]")
    print("- If overall is medium/high: use min-distance quantile (e.g. 0.01~0.02) instead of strict amin.")
    print("- Keep camera offset and gelpad_to_camera_min_distance single-variable tuning (do not tune together).")
    print("- If border risk is high: expand touch-center coverage in calibration dataset.")
    print("- If coeff/saturation risk is high: verify mm_to_pixel, ball radius, and touch-radius consistency.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose Xense/FOTS calibration artifacts without simulation.")
    parser.add_argument(
        "--calib_dir",
        type=Path,
        help="Calibration directory containing dataPack.npz, polycalib.npz and params.json. Defaults to the configured left sensor.",
    )
    parser.add_argument(
        "--save_json",
        type=str,
        default="",
        help="Optional path to save full diagnostic report as JSON.",
    )
    args = parser.parse_args()

    if args.calib_dir is None:
        root = Path(__file__).resolve().parents[3]
        config = root / "source/tac_manip/tac_manip/assets/sensors/xense/xense_calibration.py"
        calib_dir = run_path(str(config))["LEFT_XENSE_CALIBRATION"].calib_folder_path
    else:
        calib_dir = args.calib_dir.expanduser().resolve()
    data_path = calib_dir / "dataPack.npz"
    poly_path = calib_dir / "polycalib.npz"
    params_path = calib_dir / "params.json"

    report: dict[str, Any] = {
        "calib_dir": str(calib_dir),
        "has_dataPack": data_path.is_file(),
        "has_polycalib": poly_path.is_file(),
        "has_params": params_path.is_file(),
    }

    if data_path.is_file():
        data = np.load(str(data_path), allow_pickle=True)
        report["datapack"] = _diagnose_datapack(data)
    else:
        report["datapack"] = {"exists": False}

    if poly_path.is_file():
        poly = np.load(str(poly_path), allow_pickle=True)
        report["poly_coeff_norm_stats"] = _get_poly_coeff_norm_stats(poly)
        # Use dataPack resolution if available, else params.json, else poly-default.
        if report["datapack"].get("exists", False):
            w, h = report["datapack"]["resolution"]
        else:
            params_info = _diagnose_params(params_path)
            w_h = params_info.get("sensor_w_h", [320, 240])
            w = int(w_h[0]) if w_h[0] is not None else 320
            h = int(w_h[1]) if w_h[1] is not None else 240
        report["poly_response_envelope"] = _estimate_poly_response_envelope(poly, width=w, height=h)
    else:
        report["poly_coeff_norm_stats"] = {}
        report["poly_response_envelope"] = {}

    report["params"] = _diagnose_params(params_path)

    risk_flags = _derive_risk_flags(
        datapack_diag=report["datapack"],
        poly_norm=report["poly_coeff_norm_stats"],
        poly_env=report["poly_response_envelope"],
    )
    report["risk_flags"] = asdict(risk_flags)

    _print_human_summary(report)

    if args.save_json:
        out = Path(args.save_json).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved JSON report: {out}")


if __name__ == "__main__":
    main()
