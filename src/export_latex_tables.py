"""Export publication tables and numerical LaTeX commands from experimental results."""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pandas as pd


def fmt_val_sd(mu: float, sd: float, n: int | None = None, tight_pm: bool = False) -> str:
    pm = r"\pm" if tight_pm else r" \pm "
    if mu < 0.25 and sd < 0.10:
        core = f"{mu:.3f}{pm}{sd:.3f}"
    else:
        core = f"{mu:.2f}{pm}{sd:.2f}"
    return rf"${core}\;({n})$" if n is not None else rf"${core}$"


def export_tables(root: Path, proc: Path, out_tables: Path) -> None:
    out_tables.mkdir(parents=True, exist_ok=True)
    rec398 = pd.read_csv(proc / "adhesion_records_398.csv").set_index("id")
    sum30 = pd.read_csv(proc / "adhesion_summary_30.csv")
    cells120 = pd.read_csv(proc / "adhesion_cells_120.csv")
    mod_sum = pd.read_csv(proc / "modulus_summary.csv")
    cv15 = pd.read_csv(proc / "blister_slope_cv_15.csv")
    mass_seq = pd.read_csv(proc / "mass_sequences.csv")
    settings = json.loads((root / "config/analysis.json").read_text(encoding="utf-8"))
    nu = Fraction(str(settings["poisson_ratio"]))
    a_zero = 1 + (1 - 3 * nu) / (3 * (5 - 3 * nu))
    method_counts = rec398["method"].value_counts()
    if not rec398.index.is_unique or not mass_seq["seq_id"].is_unique:
        raise ValueError("Expected one result row per test or mass sequence")
    if sum30["n"].sum() != len(rec398) or cells120["n"].sum() != len(rec398):
        raise ValueError("Adhesion sample counts do not agree across tables")
    fig2_sel = json.loads((root / "config/figure_selection.json").read_text(encoding="utf-8"))["figure2"]

    r30 = {(r.method, r.liquid, int(r.time_h)): (int(r.n), float(r.mean_gamma_J_m2), float(r.sd_gamma_J_m2)) for r in sum30.itertuples()}
    r120 = {(r.method, r.liquid, int(r.time_h), int(r.thickness_um)): (int(r.n), float(r.mean_gamma_J_m2), float(r.sd_gamma_J_m2)) for r in cells120.itertuples()}

    t1_media = [
        ("ETH", "Ethanol"),
        ("IPA", "IPA"),
        ("WA", "Water"),
        ("GLY", "Glycerol"),
        ("AIR", "AIR (dry baseline)"),
    ]
    t1_lines = [
        r"\begin{table}[!htbp]",
        r"\centering\small",
        r"\caption{Summary of apparent adhesion (J/m$^2$) from \FPrimaryN{} blister tests and \PPrimaryN{} peeling tests (" + str(len(rec398)) + r" tests in total). Values are reported as mean $\pm$ sample SD ($n$), pooled across nominal film thicknesses (25--150~$\mu$m) with equal weight per test. Thickness-resolved statistics for all " + str(len(cells120)) + r" conditions are listed in Supporting Information, Section~S3.}",
        r"\label{tab:adhesion-summary}",
        r"\begin{tabular}{@{}llccc@{}}",
        r"\toprule",
        r"Method & Transfer medium & 3 h & 6 h & 9 h \\",
        r"\midrule",
    ]
    for m_code, m_label in [("blister", "Blister ($\\Gamma_B$)"), ("peeling", "Peeling ($\\Gamma_P$)")]:
        for l_code, l_label in t1_media:
            lbl = r"Blister ($\Gamma_{B,\mathrm{eff}}$)$^a$" if (m_code == "blister" and l_code == "GLY") else m_label
            cells = [fmt_val_sd(r30[(m_code, l_code, t)][1], r30[(m_code, l_code, t)][2], r30[(m_code, l_code, t)][0], tight_pm=False) for t in [3, 6, 9]]
            t1_lines.append(f"{lbl} & {l_label} & " + " & ".join(cells) + r" \\")
        if m_code == "blister":
            t1_lines.append(r"\midrule")
    t1_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip\footnotesize $^a$Glycerol blister values represent model-dependent effective separation resistances under radial sliding and wrinkling.",
        r"\end{table}",
    ]
    (out_tables / "adhesion_table.tex").write_text("\n".join(t1_lines) + "\n", encoding="utf-8")

    st_lines = [
        r"\begin{table}[!htbp]\centering",
        r"\caption{Effective tensile calibration over the true-strain interval " + f"{settings['calibration_true_strain_start']:.2f}--{settings['calibration_true_strain_end']:.2f}" + r". Values are means $\pm$ sample SD across $n$ fitted tensile records. The 25-$\mu$m group uses the five quasistatic records; the 50-, 100-, and 150-$\mu$m groups combine quasistatic and constant-rate (10~mm/min) measurements.}",
        r"\label{tab:stiffness}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}cccc@{}}\toprule",
        r"$h$ ($\mu$m) & $n$ & $E_{\mathrm{eff}}$ (MPa) & $S$ (N/m) \\\midrule",
    ]
    for r in mod_sum.itertuples():
        s_str = rf"{r.S_N_per_m:.1f}\pm{r.S_SD_N_per_m:.1f}" if int(r.thickness_um) == 25 else rf"{r.S_N_per_m:.0f}\pm{r.S_SD_N_per_m:.0f}"
        st_lines.append(rf"{int(r.thickness_um)} & {int(r.n)} & ${r.E_mean_MPa:.2f}\pm{r.E_SD_MPa:.2f}$ & ${s_str}$ \\")
    st_lines.append(r"\bottomrule\end{tabular*}\end{table}")
    (out_tables / "stiffness_table.tex").write_text("\n".join(st_lines) + "\n", encoding="utf-8")

    c120_lines = []
    for m_code, tab_label, cap_title in [
        ("blister", "tab:cond-blister", r"Thickness-resolved blister apparent adhesion $\Gamma_B$ (J/m$^2$) across all " + str((cells120["method"] == "blister").sum()) + r" conditions ($n=" + str(method_counts["blister"]) + r"$ tests). Entries show mean $\pm$ sample SD ($n$). Glycerol entries represent model-dependent effective separation resistances $\Gamma_{B,\mathrm{eff}}$."),
        ("peeling", "tab:cond-peeling", r"Thickness-resolved $90^\circ$ peeling apparent adhesion $\Gamma_P$ (J/m$^2$) across all " + str((cells120["method"] == "peeling").sum()) + r" conditions ($n=" + str(method_counts["peeling"]) + r"$ tests). Entries show mean $\pm$ sample SD ($n$)."),
    ]:
        c120_lines += [
            r"\begin{table}[!htbp]\centering\scriptsize",
            rf"\caption{{{cap_title}}}",
            rf"\label{{{tab_label}}}",
            r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.12}",
            r"\begin{tabular}{@{}lc*{4}{c}@{}}",
            r"\toprule",
            r"Medium & Time (h) & $h=25~\mu\mathrm{m}$ & $h=50~\mu\mathrm{m}$ & $h=100~\mu\mathrm{m}$ & $h=150~\mu\mathrm{m}$ \\",
            r"\midrule",
        ]
        for mi, (l_code, l_name) in enumerate(t1_media):
            for ti, t in enumerate([3, 6, 9]):
                m_lbl = l_name if ti == 0 else ""
                cells = [fmt_val_sd(r120[(m_code, l_code, t, h)][1], r120[(m_code, l_code, t, h)][2], r120[(m_code, l_code, t, h)][0], tight_pm=True) for h in [25, 50, 100, 150]]
                c120_lines.append(f"{m_lbl} & {t} & " + " & ".join(cells) + r" \\")
            if mi < len(t1_media) - 1:
                c120_lines.append(r"\midrule")
        c120_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (out_tables / "condition_stats_120.tex").write_text("\n".join(c120_lines), encoding="utf-8")

    alc_ipa = cv15[cv15["liquid"].isin(["ETH", "IPA"])]
    counts_str = ", ".join(str(int(n)) for n in mod_sum["n"])
    moduli_str = ", ".join(f"{e:.2f}" for e in mod_sum["E_mean_MPa"])
    stiff_str = ", ".join(f"{s:.1f}" if int(h) == 25 else f"{s:.0f}" for h, s in zip(mod_sum["thickness_um"], mod_sum["S_N_per_m"]))

    rep_time_str = ", ".join(f"{float(rec398.loc[x['record_id'], 'mean_force_N']) * 1000.0:.1f}" for x in fig2_sel["time_series"])
    rep_thick_str = ", ".join(f"{float(rec398.loc[x['record_id'], 'mean_force_N']) * 1000.0:.1f}" for x in fig2_sel["thickness_series_ipa_6h"])
    gly_rid = next(x["record_id"] for x in fig2_sel["medium_series_150um_9h"] if x["label"] == "Glycerol")
    rep_gly_str = f"{float(rec398.loc[gly_rid, 'mean_force_N']) * 1000.0:.1f}"


    def command(name: str, value: object) -> str:
        return rf"\newcommand{{\{name}}}{{{value}}}"

    macros = {
        "FPrimaryN": method_counts["blister"],
        "PPrimaryN": method_counts["peeling"],
        "ModulusIncludedN": mod_sum["n"].sum(),
        "ModulusGroupCounts": counts_str,
        "ModuliList": moduli_str,
        "StiffnessList": stiff_str,
        "RawCVPercentRange": f"{alc_ipa['raw_cv_pct'].min():.1f}--{alc_ipa['raw_cv_pct'].max():.1f}",
        "NormCVPercentRange": f"{alc_ipa['norm_cv_pct'].min():.1f}--{alc_ipa['norm_cv_pct'].max():.1f}",
        "CVForceRecordN": alc_ipa["n"].sum(),
        "AssumedNu": settings["poisson_ratio"],
        "BlisterAZero": a_zero,
        "MassTotalN": mass_seq["n_readings"].sum(),
        "MassTotalSequences": len(mass_seq),
        "RepPeelTimeForces": rep_time_str,
        "RepPeelThicknessForces": rep_thick_str,
        "RepGlycerolForce": rep_gly_str,
    }
    for medium, prefix in [("Ethanol", "Eth"), ("IPA", "Ipa"), ("Water", "Water"), ("Glycerol", "Gly")]:
        subset = mass_seq.loc[mass_seq["medium"] == medium]
        changes = subset["terminal_pair_recorded_change"]
        macros[f"{prefix}MassN"] = subset["n_readings"].sum()
        macros[f"{prefix}SequenceN"] = len(subset)
        macros[f"{prefix}MassUnchangedN"] = changes.eq("unchanged_recorded_value").sum()
        macros[f"{prefix}MassDecreasedN"] = changes.eq("decreased").sum()
    gv_lines = [command(name, value) for name, value in macros.items()]
    (out_tables / "generated_values.tex").write_text("\n".join(gv_lines) + "\n", encoding="utf-8")
