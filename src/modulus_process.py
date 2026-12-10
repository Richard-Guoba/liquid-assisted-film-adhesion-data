"""Tensile stiffness calibration (71 records), sliding-window sensitivity, and neo-Hookean comparison."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Linear least squares with a free intercept; return slope, intercept and R squared."""
    if x.size < 2 or np.ptp(x) == 0:
        raise ValueError("Linear fitting requires at least two distinct abscissas")
    dx = x - x.mean()
    k = float(dx @ (y - y.mean()) / (dx @ dx))
    b = float(y.mean() - k * x.mean())
    ss = float(np.sum((y - y.mean()) ** 2))
    sse = float(np.sum((y - (k * x + b)) ** 2))
    return k, b, (1.0 - sse / ss) if ss > 0 else 1.0


def fit_neo_hookean(x: np.ndarray, y: np.ndarray, lo: float = 0.02, hi: float = 0.20) -> tuple[float, float, float]:
    """Fit true stress to E0 * (stretch² − 1/stretch) / 3 plus an intercept."""
    in_window = (x >= lo) & (x <= hi)
    if in_window.sum() < 5 or np.ptp(x[in_window]) <= 0:
        raise ValueError(f"Insufficient true-strain data in the interval {lo} to {hi}")
    stretch = np.exp(x[in_window])
    strain_term = (stretch ** 2 - 1.0 / stretch) / 3.0
    return ols(strain_term, y[in_window])


def load_tensile_curves(root: Path) -> tuple[dict[str, dict], pd.DataFrame]:
    """Load all 71 tensile calibration curves from data/tensile/*.csv and config/tensile_config.csv."""
    cfg = pd.read_csv(root / "config/tensile_config.csv")
    curves: dict[str, dict] = {}
    for row in cfg.itertuples():
        raw = pd.read_csv(root / "data/tensile" / f"{row.test_id}.csv")
        disp = raw["displacement_mm"].to_numpy(dtype=float)
        force = raw["force_N"].to_numpy(dtype=float)
        se = (disp - disp[0]) / float(row.gauge_length_mm)
        st = force / (float(row.width_mm) * float(row.thickness_um) / 1000.0)
        valid = (1.0 + se) > 0
        x = np.log1p(se[valid])
        y = st[valid] * (1.0 + se[valid])
        curves[row.test_id] = dict(x=x, y=y, h=int(row.thickness_um))
    assert len(curves) == 71
    return curves, cfg


def calculate_modulus(root: Path, out: Path, settings: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out.mkdir(parents=True, exist_ok=True)
    a0 = float(settings["calibration_true_strain_start"])
    b0 = float(settings["calibration_true_strain_end"])
    windows = [(0.08, 0.18), (0.09, 0.19), (0.10, 0.20), (0.11, 0.21), (0.12, 0.22)]

    curves, cfg = load_tensile_curves(root)
    records = []
    sens_rows = []

    for row in cfg.itertuples():
        c = curves[row.test_id]
        x, y, h = c["x"], c["y"], int(row.thickness_um)
        m = (x >= a0) & (x <= b0)
        e_eff, intercept, r2 = ols(x[m], y[m])
        e0_nh, intercept_nh, r2_nh = fit_neo_hookean(x, y, 0.02, 0.20)
        records.append(dict(
            test_id=row.test_id,
            thickness_um=h,
            fit_point_count=int(m.sum()),
            E_fit_MPa=e_eff,
            S_fit_N_per_m=e_eff * h,
            fit_intercept_MPa=intercept,
            fit_R2=r2,
            E0_neo_hookean_MPa=e0_nh,
            neo_hookean_intercept_MPa=intercept_nh,
            R2_neo_hookean=r2_nh,
        ))
        s_base = e_eff * h
        sensitivity = {"test_id": row.test_id, "thickness_um": h}
        for lo, hi in windows:
            if x.min() > lo or x.max() < hi:
                raise ValueError(f"{row.test_id} does not span the interval {lo} to {hi}")
            in_window = (x >= lo) & (x <= hi)
            modulus, _, _ = ols(x[in_window], y[in_window])
            sensitivity[f"delta_pct_{lo:.2f}-{hi:.2f}"] = (modulus * h / s_base - 1.0) * 100.0
        sens_rows.append(sensitivity)

    df_rec = pd.DataFrame(records)
    assert len(df_rec) == 71

    summary = (
        df_rec.groupby("thickness_um")
        .agg(
            n=("test_id", "size"),
            E_mean_MPa=("E_fit_MPa", "mean"),
            E_SD_MPa=("E_fit_MPa", lambda s: float(np.std(s, ddof=1))),
            S_N_per_m=("S_fit_N_per_m", "mean"),
            S_SD_N_per_m=("S_fit_N_per_m", lambda s: float(np.std(s, ddof=1))),
            E0_nh_mean_MPa=("E0_neo_hookean_MPa", "mean"),
            E0_nh_SD_MPa=("E0_neo_hookean_MPa", lambda s: float(np.std(s, ddof=1))),
            E0_nh_median_R2=("R2_neo_hookean", "median"),
        )
        .reset_index()
    )
    df_sens = pd.DataFrame(sens_rows)

    df_rec.to_csv(out / "modulus_records.csv", index=False, float_format="%.17g", lineterminator="\n", encoding="utf-8")
    summary.to_csv(out / "modulus_summary.csv", index=False, float_format="%.17g", lineterminator="\n", encoding="utf-8")
    df_sens.to_csv(out / "modulus_window_sensitivity.csv", index=False, float_format="%.17g", lineterminator="\n", encoding="utf-8")
    return df_rec, summary, df_sens
