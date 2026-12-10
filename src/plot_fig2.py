"""Plot Figure 2: Representative 90-degree peeling responses."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from package_paths import ROOT, FIGURES, PROCESSED
from unified_style import THICKNESS_COLORS, MEDIUM_COLORS, TIME_COLORS, INK_DARK, apply_unified_rc


def smooth_bins(x: np.ndarray, y: np.ndarray, bin_w: float = 0.10):
    bi = np.floor(x / bin_w).astype(int)
    ux = np.unique(bi)
    bx = np.array([x[bi == u].mean() for u in ux])
    by = np.array([y[bi == u].mean() for u in ux])
    b20 = np.array([np.percentile(y[bi == u], 20) for u in ux])
    b80 = np.array([np.percentile(y[bi == u], 80) for u in ux])
    return bx, by, b20, b80


def main(root: Path = ROOT, proc: Path = PROCESSED, fig_dir: Path = FIGURES) -> None:
    apply_unified_rc()
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir = fig_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    sel = json.loads((root / "config/figure_selection.json").read_text(encoding="utf-8"))["figure2"]
    rec_df = pd.read_csv(proc / "adhesion_records_398.csv").set_index("id")

    set_a = [(x["record_id"], x["label"], TIME_COLORS[int(x["label"].split()[0])]) for x in sel["time_series"]]
    set_b = [(x["record_id"], x["label"], MEDIUM_COLORS[x["label"]]) for x in sel["medium_series_150um_9h"]]
    set_c = [
        (x["record_id"], rf"{x['label'].split()[0]} $\mu$m", THICKNESS_COLORS[int(x["label"].split()[0])])
        for x in sel["thickness_series_ipa_6h"]
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.45), facecolor="white")
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.155, top=0.865, wspace=0.17)

    panels = [
        (axes[0], "a", r"Time (IPA, 25 $\mu$m)", set_a, [148.0, 74.0, 0.0], 6.2),
        (axes[1], "b", r"Medium (150 $\mu$m, 9 h)", set_b, [172.0, 128.0, 84.0, 40.0, 0.0], 5.8),
        (axes[2], "c", r"Thickness (IPA, 6 h)", set_c, [158.0, 105.0, 52.0, 0.0], 6.2),
    ]

    exported = []
    for ax, letter, title, items, offsets, xmax_cap in panels:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.85)
        ax.set_yticks([])
        ax.tick_params(axis="x", direction="in", length=3.5, width=0.8)

        for (rid, lbl, col), y_off in zip(items, offsets):
            g = pd.read_csv(root / "data/peeling" / f"{rid}.csv")
            r = rec_df.loc[rid]
            x = g["displacement_mm"].to_numpy(dtype=float)
            y = g["force_N"].to_numpy(dtype=float) * 1000.0
            s0, s1 = float(r["fit_start_mm"]), min(float(r["fit_end_mm"]), xmax_cap)
            mu = float(r["mean_force_N"]) * 1000.0

            m = (x >= 0) & (x <= s1)
            bx, by, b20, b80 = smooth_bins(x[m], y[m], bin_w=0.10)
            ax.axhline(y_off, color="#DCE3EA", lw=0.75, ls="--", zorder=0)
            ax.fill_between(bx, b20 + y_off, b80 + y_off, color=col, alpha=0.14, lw=0, zorder=2)
            ax.plot(bx, by + y_off, color=col, lw=1.4, zorder=3)
            ax.plot([s0, s1], [mu + y_off, mu + y_off], color=INK_DARK, lw=1.25, zorder=5)
            ax.text(-0.22, y_off + max(7.0, mu * 0.45), lbl, color=col, fontsize=8.4, fontweight="bold", va="center", ha="right")
            ax.text(xmax_cap + 0.16, y_off + mu, f"{mu:.1f} mN", color=INK_DARK, fontsize=8.1, va="center", ha="left")
            exported.append(dict(panel=letter, record_id=rid, label=lbl, plateau_start_mm=s0, plateau_end_mm=float(r["fit_end_mm"]),
                                 display_end_mm=s1, mean_force_mN=mu))

        if letter == "a":
            sb_x, sb_y = xmax_cap + 0.48, 182.0
            ax.plot([sb_x, sb_x], [sb_y, sb_y + 20.0], color=INK_DARK, lw=1.4)
            ax.plot([sb_x - 0.14, sb_x + 0.14], [sb_y, sb_y], color=INK_DARK, lw=1.1)
            ax.plot([sb_x - 0.14, sb_x + 0.14], [sb_y + 20.0, sb_y + 20.0], color=INK_DARK, lw=1.1)
            ax.text(sb_x + 0.24, sb_y + 10.0, "20 mN", ha="left", va="center", fontsize=8.0, color=INK_DARK)

        ax.set_xlim(-2.25, xmax_cap + 2.25)
        ax.set_ylim(-10.0, 212.0)
        ax.set_xticks([0, 2, 4, 6] if xmax_cap >= 6 else [0, 2, 4])
        ax.set_xlabel(r"Displacement, $\delta$ (mm)")
        ax.text(-0.04, 1.05, f"({letter})", transform=ax.transAxes, fontsize=11.5, fontweight="bold", va="bottom")
        ax.text(0.11, 1.05, title, transform=ax.transAxes, fontsize=9.8, va="bottom", color=INK_DARK)

    pd.DataFrame(exported).to_csv(data_dir / "Fig2_peeling_summary.csv", index=False, lineterminator="\n", encoding="utf-8")
    fig.savefig(fig_dir / "Fig2_peeling_responses.pdf", dpi=300, metadata={"CreationDate": None})
    fig.savefig(fig_dir / "Fig2_peeling_responses.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
