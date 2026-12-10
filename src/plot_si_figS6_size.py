"""Plot SI Figure S6: Lateral-size effect on water mass loss (50 and 100 um)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from package_paths import FIGURES, PROCESSED
from unified_style import apply_unified_rc, style_open_axes, INK_DARK


def main(proc: Path = PROCESSED, fig_dir: Path = FIGURES) -> None:
    apply_unified_rc()
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(proc / "mass_size_effect.csv")
    SIZE_STYLE = [
        ("4x4 cm2", "#D1495B", "o", r"$4 \times 4\ \mathrm{cm}^2$"),
        ("2x2 cm2", "#2B6CB0", "s", r"$2 \times 2\ \mathrm{cm}^2$"),
        ("1x1 cm2", "#2A9D8F", "^", r"$1 \times 1\ \mathrm{cm}^2$"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.15), facecolor="white")
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.105, top=0.915, wspace=0.25, hspace=0.35)

    for col_idx, h_target in enumerate([50, 100]):
        ax_m, ax_f = axes[0, col_idx], axes[1, col_idx]
        style_open_axes(ax_m, ygrid=True)
        style_open_axes(ax_f, ygrid=True)

        for area_key, colr, mk, en_lbl in SIZE_STYLE:
            sub = df[(df["thickness_um"] == h_target) & (df["specimen_area"] == area_key)]
            fin = sub[np.isfinite(sub["elapsed_time_h"])]
            ts = fin["elapsed_time_h"].to_numpy(dtype=float)
            rem_g = fin["remaining_water_g"].to_numpy(dtype=float)
            rem_pct = fin["remaining_fraction_pct"].to_numpy(dtype=float)
            dm_tot = float(sub["total_removable_water_g"].iloc[0])

            ax_m.plot(ts, rem_g, "-", marker=mk, ms=4.8, mfc="white", mew=1.2, lw=1.55,
                      color=colr, label=rf"{en_lbl} ($\Delta m_{{\mathrm{{tot}}}} = {dm_tot:.3f}$ g)")
            ax_m.plot([ts[-1], 5.0], [rem_g[-1], 0.0], ":", marker=mk, ms=4.8, mfc="white", mew=1.2, lw=1.1, color=colr)
            ax_f.plot(ts, rem_pct, "-", marker=mk, ms=4.8, mfc="white", mew=1.2, lw=1.55,
                      color=colr, label=rf"{en_lbl} (~2 h: {rem_pct[2]:.1f}%, ~4 h: {rem_pct[3]:.1f}%)")
            ax_f.plot([ts[-1], 5.0], [rem_pct[-1], 0.0], ":", marker=mk, ms=4.8, mfc="white", mew=1.2, lw=1.1, color=colr)

        l_top, l_bot = ("a", "c") if col_idx == 0 else ("b", "d")
        ax_m.set(xlim=(-0.22, 5.35), ylim=(-0.03, 0.84), xticks=[0, 1, 2, 3, 4, 5], xticklabels=["0", "1", "2", "3", "4", r"$\infty$"],
                 xlabel="Elapsed conditioning time (h)", ylabel=r"Remaining water, $m(t) - m_\infty$ (g)")
        ax_m.text(-0.02, 1.05, f"({l_top})", transform=ax_m.transAxes, fontsize=11.0, fontweight="bold", va="bottom", color=INK_DARK)
        ax_m.text(0.08, 1.05, rf"Water · {h_target} $\mu$m (remaining mass)", transform=ax_m.transAxes, fontsize=9.4, va="bottom", color=INK_DARK)
        ax_m.legend(frameon=False, fontsize=7.6, loc="upper right", handlelength=1.9)

        ax_f.set(xlim=(-0.22, 5.35), ylim=(-4.0, 108.0), xticks=[0, 1, 2, 3, 4, 5], xticklabels=["0", "1", "2", "3", "4", r"$\infty$"],
                 xlabel="Elapsed conditioning time (h)", ylabel="Remaining water fraction (%)")
        ax_f.text(-0.02, 1.05, f"({l_bot})", transform=ax_f.transAxes, fontsize=11.0, fontweight="bold", va="bottom", color=INK_DARK)
        ax_f.text(0.08, 1.05, rf"Water · {h_target} $\mu$m (normalized)", transform=ax_f.transAxes, fontsize=9.4, va="bottom", color=INK_DARK)
        ax_f.legend(frameon=False, fontsize=7.3, loc="upper right", handlelength=1.9)

    fig.savefig(fig_dir / "FigS6_weight_size_effect.pdf", dpi=300, metadata={"CreationDate": None})
    fig.savefig(fig_dir / "FigS6_weight_size_effect.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
