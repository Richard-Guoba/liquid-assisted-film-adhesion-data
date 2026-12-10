"""Plot SI Figure S1: 71-record tensile calibration, neo-Hookean reference, and sliding-window sensitivity."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from package_paths import ROOT, FIGURES, PROCESSED
from modulus_process import load_tensile_curves
from unified_style import THICKNESS_COLORS, INK_DARK, apply_unified_rc, style_open_axes


def main(root: Path = ROOT, proc: Path = PROCESSED, fig_dir: Path = FIGURES) -> None:
    apply_unified_rc()
    fig_dir.mkdir(parents=True, exist_ok=True)
    curves, _ = load_tensile_curves(root)
    records = pd.read_csv(proc / "modulus_records.csv", float_precision="round_trip").set_index("test_id")
    sens = pd.read_csv(proc / "modulus_window_sensitivity.csv", float_precision="round_trip")
    settings = json.loads((root / "config/analysis.json").read_text(encoding="utf-8"))
    lower = settings["calibration_true_strain_start"]
    upper = settings["calibration_true_strain_end"]
    window_label = f"{lower:.2f}–{upper:.2f}"
    cols = [name for name in sens.columns if name.startswith("delta_pct_")]
    windows = [name.removeprefix("delta_pct_").split("-") for name in cols]

    selected = []
    for thickness, group in records.groupby("thickness_um", sort=True):
        modulus = group["E_fit_MPa"]
        test_id = (modulus - modulus.median()).abs().idxmin()
        selected.append((thickness, test_id, group.loc[test_id]))

    markers = {25: "o", 50: "s", 100: "^", 150: "D"}
    fig = plt.figure(figsize=(7.2, 7.15), facecolor="white")
    gs = fig.add_gridspec(3, 2, left=0.105, right=0.97, bottom=0.075, top=0.945, hspace=0.46, wspace=0.28, height_ratios=[1, 1, 1.12])

    for j, (h, rid, fit) in enumerate(selected):
        ax = fig.add_subplot(gs[j // 2, j % 2])
        style_open_axes(ax, ygrid=True)
        c = curves[rid]
        disp = (c["x"] >= 0) & (c["x"] <= 0.32)
        ax.axvspan(lower, upper, color="#E8EDF2", alpha=0.85, zorder=0)
        ax.plot(c["x"][disp], c["y"][disp], color=THICKNESS_COLORS[h], lw=1.25, label="Measured")
        xx = np.array([lower, upper])
        ax.plot(xx, fit["E_fit_MPa"] * xx + fit["fit_intercept_MPa"], color=INK_DARK, ls=(0, (2.0, 1.0)), lw=1.7, label=f"Linear fit ({window_label})")
        e0_nh, c0_nh = fit["E0_neo_hookean_MPa"], fit["neo_hookean_intercept_MPa"]
        if np.isfinite(e0_nh):
            x_nh = np.linspace(0.02, 0.30, 100)
            lam_nh = np.exp(x_nh)
            ax.plot(x_nh, e0_nh * (lam_nh ** 2 - 1.0 / lam_nh) / 3.0 + c0_nh, color="#64748B", ls=":", lw=1.15, label="neo-Hookean (0.02–0.20)")
        ymax = max(float(c["y"][disp].max()), float((fit["E_fit_MPa"] * xx + fit["fit_intercept_MPa"]).max()))
        ymin = min(0.0, float(c["y"][disp].min()))
        ax.set(xlim=(0, 0.32), ylim=(ymin - 0.03 * ymax, ymax * 1.14), xlabel=r"True strain, $\varepsilon_t$", ylabel=r"True stress, $\sigma_t$ (MPa)", xticks=[0, 0.1, 0.2, 0.3])
        ax.text(-0.02, 1.05, f"({chr(97 + j)})", transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, fontweight="bold")
        ax.text(0.11, 1.05, rf"{h} $\mu$m (representative)", transform=ax.transAxes, ha="left", va="bottom", fontsize=9.8)
        ax.text(0.04, 0.94, rf"$E_{{\mathrm{{eff}}}} = {fit['E_fit_MPa']:.2f}$ MPa", transform=ax.transAxes, ha="left", va="top", fontsize=8.8)
        if j == 0:
            ax.legend(loc="lower right", frameon=False, fontsize=7.2, handlelength=1.9, handletextpad=0.45)

    ax = fig.add_subplot(gs[2, :])
    style_open_axes(ax, ygrid=True)
    ax.axhline(0, color="#94A3B8", lw=0.85, ls=(0, (3, 3)), zorder=0)
    offsets = {25: -0.09, 50: -0.03, 100: 0.03, 150: 0.09}
    for h in [25, 50, 100, 150]:
        sub = sens[sens["thickness_um"] == h]
        mat = sub[cols].to_numpy(dtype=float)
        for row in mat:
            ax.plot(np.arange(len(windows)) + offsets[h], row, color=THICKNESS_COLORS[h], lw=0.45, alpha=0.16, zorder=1)
        ax.errorbar(
            np.arange(len(windows)) + offsets[h], mat.mean(axis=0), yerr=mat.std(axis=0, ddof=1),
            color=THICKNESS_COLORS[h], lw=1.2, marker=markers[h], markersize=4.6,
            capsize=2.5, capthick=0.85, markerfacecolor="white", markeredgewidth=1.0,
            label=rf"{h} $\mu$m ($n={len(sub)}$)", zorder=3,
        )
    ax.text(-0.01, 1.07, "(e)", transform=ax.transAxes, fontsize=11.5, fontweight="bold", ha="left", va="bottom")
    ax.text(0.055, 1.07, rf"Paired fitting-window sensitivity (all {len(sens)} records spanning 0.08–0.22)", transform=ax.transAxes, fontsize=9.8, ha="left", va="bottom")
    ax.set(xlim=(-0.32, 4.32), xticks=np.arange(len(windows)), xticklabels=[f"{a}–{b}" for a, b in windows],
           xlabel="True-strain fitting interval", ylabel=rf"$\Delta S / S_{{{lower:.2f}\mathrm{{–}}{upper:.2f}}}$ (%)")
    ax.legend(loc="upper left", frameon=False, ncol=4, fontsize=8.5, columnspacing=1.2, handletextpad=0.35, handlelength=1.6)

    fig.savefig(fig_dir / "FigS1_tensile_calibration.pdf", dpi=300, metadata={"CreationDate": None})
    fig.savefig(fig_dir / "FigS1_tensile_calibration.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
