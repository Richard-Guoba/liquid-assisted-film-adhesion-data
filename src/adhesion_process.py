"""Recalculate all 398 adhesion tests (212 blister + 186 peeling) from raw curves and configuration."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


def pop_cv_pct(values: list[float] | np.ndarray) -> float:
    """Population CV across the four thickness means, expressed as a percentage."""
    arr = np.asarray(values, dtype=float)
    return float(np.std(arr, ddof=0) / np.mean(arr) * 100.0)


def calculate_adhesion(root: Path, out: Path, modulus_summary: pd.DataFrame, settings: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out.mkdir(parents=True, exist_ok=True)
    nu = float(settings["poisson_ratio"])
    a0 = 1.0 + (1.0 - 3.0 * nu) / (3.0 * (5.0 - 3.0 * nu))
    coeff = 3.0 * (a0 ** 3) / (4.0 * math.pi ** 2)

    s_map = {int(r.thickness_um): float(r.S_N_per_m) for r in modulus_summary.itertuples()}
    e_map = {int(r.thickness_um): float(r.E_mean_MPa) for r in modulus_summary.itertuples()}
    s_nh_map = {int(r.thickness_um): float(r.E0_nh_mean_MPa) * int(r.thickness_um) for r in modulus_summary.itertuples()}

    b_cfg = pd.read_csv(root / "config/blister_config.csv")
    p_cfg = pd.read_csv(root / "config/peeling_config.csv")

    records = []
    for row in b_cfg.itertuples():
        g = pd.read_csv(root / "data/blister" / f"{row.test_id}.csv", float_precision="round_trip")
        assert 0 < row.analysis_rows <= len(g)
        g = g.iloc[:row.analysis_rows]
        x = g["displacement_mm"].to_numpy(dtype=float)
        y = g["force_N"].to_numpy(dtype=float)
        m = (x >= float(row.fit_start_mm) - 1e-9) & (x <= float(row.fit_end_mm) + 1e-9)
        xf, yf = x[m], y[m]
        assert len(xf) == row.expected_fit_points, row.test_id
        assert xf.size >= 2 and np.ptp(xf) > 0, f"Invalid fit interval for {row.test_id}"
        k, b_int = np.polyfit(xf, yf, 1)
        yp = k * xf + b_int
        ss = float(np.sum((yf - yf.mean()) ** 2))
        sse = float(np.sum((yf - yp) ** 2))
        r2 = 1.0 - sse / ss if ss > 0 else 1.0

        h = int(row.thickness_um)
        s_val = s_map[h]
        k_si = float(k) * 1000.0
        gamma_b = coeff * (k_si ** 2) / s_val
        records.append(dict(
            id=row.test_id,
            analysis_rows=row.analysis_rows,
            method="blister",
            liquid=row.medium_code,
            liquid_name=row.medium,
            time_h=int(row.conditioning_time_h),
            thickness_um=h,
            width_mm=np.nan,
            fit_start_mm=float(row.fit_start_mm),
            fit_end_mm=float(row.fit_end_mm),
            n_fit_points=int(xf.size),
            k_N_per_mm=float(k),
            intercept_N=float(b_int),
            mean_force_N=np.nan,
            r2=float(r2),
            E_MPa=e_map[h],
            S_N_per_m=s_val,
            gamma_J_m2=float(gamma_b),
            norm_k=float(k) / math.sqrt(s_val),
            norm_k_nh=float(k) / math.sqrt(s_nh_map[h]),
        ))

    for row in p_cfg.itertuples():
        g = pd.read_csv(root / "data/peeling" / f"{row.test_id}.csv", float_precision="round_trip")
        x = g["displacement_mm"].to_numpy(dtype=float)
        y = g["force_N"].to_numpy(dtype=float)
        m = (x >= float(row.plateau_start_mm) - 1e-9) & (x <= float(row.plateau_end_mm) + 1e-9)
        xf, yf = x[m], y[m]
        assert len(xf) == row.expected_fit_points, row.test_id
        assert xf.size >= 1, f"Empty plateau interval for {row.test_id}"
        mean_f = float(np.mean(yf))
        w_mm = float(row.strip_width_mm)
        gamma_p = mean_f / (w_mm / 1000.0)
        records.append(dict(
            id=row.test_id,
            analysis_rows=len(g),
            method="peeling",
            liquid=row.medium_code,
            liquid_name=row.medium,
            time_h=int(row.conditioning_time_h),
            thickness_um=int(row.thickness_um),
            width_mm=w_mm,
            fit_start_mm=float(row.plateau_start_mm),
            fit_end_mm=float(row.plateau_end_mm),
            n_fit_points=int(xf.size),
            k_N_per_mm=np.nan,
            intercept_N=np.nan,
            mean_force_N=mean_f,
            r2=np.nan,
            E_MPa=np.nan,
            S_N_per_m=np.nan,
            gamma_J_m2=float(gamma_p),
            norm_k=np.nan,
            norm_k_nh=np.nan,
        ))

    df = pd.DataFrame(records)
    assert len(df) == 398
    assert (df["method"] == "blister").sum() == 212
    assert (df["method"] == "peeling").sum() == 186

    summary_30 = (
        df.groupby(["method", "liquid", "liquid_name", "time_h"], sort=False)
        .agg(
            n=("id", "size"),
            mean_gamma_J_m2=("gamma_J_m2", "mean"),
            sd_gamma_J_m2=("gamma_J_m2", lambda s: float(np.std(s, ddof=1))),
        )
        .reset_index()
    )

    cells_120 = (
        df.groupby(["method", "liquid", "liquid_name", "time_h", "thickness_um"], sort=False)
        .agg(
            n=("id", "size"),
            mean_gamma_J_m2=("gamma_J_m2", "mean"),
            sd_gamma_J_m2=("gamma_J_m2", lambda s: float(np.std(s, ddof=1))),
            record_ids=("id", lambda s: ";".join(s)),
        )
        .reset_index()
    )
    assert len(summary_30) == 30
    assert len(cells_120) == 120 and int(cells_120["n"].min()) >= 3

    ind = df[df["method"] == "blister"].copy()
    cv_rows = []
    for liq in ["ETH", "IPA", "WA", "GLY", "AIR"]:
        for t in [3, 6, 9]:
            sub = ind[(ind["liquid"] == liq) & (ind["time_h"] == t)]
            raw_m, norm_m, norm_nh_m = [], [], []
            for h in [25, 50, 100, 150]:
                sh = sub[sub["thickness_um"] == h]
                raw_m.append(float(sh["k_N_per_mm"].mean()))
                norm_m.append(float(sh["norm_k"].mean()))
                norm_nh_m.append(float(sh["norm_k_nh"].mean()))
            cv_rows.append(dict(
                liquid=liq,
                time_h=t,
                n=len(sub),
                raw_cv_pct=pop_cv_pct(raw_m),
                norm_cv_pct=pop_cv_pct(norm_m),
                norm_cv_nh_pct=pop_cv_pct(norm_nh_m),
            ))
    df_cv = pd.DataFrame(cv_rows)

    df.to_csv(out / "adhesion_records_398.csv", index=False, float_format="%.17g", lineterminator="\n", encoding="utf-8")
    summary_30.to_csv(out / "adhesion_summary_30.csv", index=False, float_format="%.17g", lineterminator="\n", encoding="utf-8")
    cells_120.to_csv(out / "adhesion_cells_120.csv", index=False, float_format="%.17g", lineterminator="\n", encoding="utf-8")
    df_cv.to_csv(out / "blister_slope_cv_15.csv", index=False, float_format="%.17g", lineterminator="\n", encoding="utf-8")
    return df, summary_30, cells_120, df_cv
