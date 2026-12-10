"""Check specimen records, summary statistics and manuscript outputs."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12, equal_nan=True, err_msg=label)


def check_curves(root, kind, count, prefix, digits):
    config = read_csv(root / "config" / f"{kind}_config.csv").set_index("test_id", verify_integrity=True)
    folder = root / "data" / kind
    ids = {f"{prefix}{i:0{digits}d}" for i in range(1, count + 1)}
    require(set(config.index) == ids == {p.stem for p in folder.glob("*.csv")}, f"{kind} specimen IDs")
    for test_id, row in config.iterrows():
        curve = read_csv(folder / f"{test_id}.csv")
        require(list(curve) == ["displacement_mm", "force_N"] and len(curve) > 1, f"{test_id}: curve schema")
        require(np.isfinite(curve.to_numpy(dtype=float)).all(), f"{test_id}: nonfinite curve data")
        if kind == "tensile":
            continue
        if kind == "blister":
            require(0 < row.analysis_rows <= len(curve), f"{test_id}: analysis length")
            displacement = curve.displacement_mm.iloc[:int(row.analysis_rows)]
            lo, hi = row.fit_start_mm, row.fit_end_mm
        else:
            displacement = curve.displacement_mm
            lo, hi = row.plateau_start_mm, row.plateau_end_mm
        require(displacement.between(lo - 1e-9, hi + 1e-9).sum() == row.expected_fit_points,
                f"{test_id}: fit-point count")
    return config


def check_mechanics(processed, blister, peeling, tensile):
    adhesion = read_csv(processed / "adhesion_records_398.csv").set_index("id", verify_integrity=True)
    for method, config in [("blister", blister), ("peeling", peeling)]:
        records = adhesion[adhesion.method == method]
        require(set(records.index) == set(config.index), f"{method}: result IDs")
        records = records.loc[config.index]
        close(records.n_fit_points, config.expected_fit_points, f"{method}: selected points")
        require((records.liquid == config.medium_code).all(), f"{method}: media")
        close(records.thickness_um, config.thickness_um, f"{method}: thickness")
        close(records.time_h, config.conditioning_time_h, f"{method}: conditioning time")
    require(len(adhesion) == len(blister) + len(peeling), "Adhesion record count")
    require(np.isfinite(adhesion.gamma_J_m2).all(), "Adhesion values")

    for filename, keys, count in [
        ("adhesion_summary_30.csv", ["method", "liquid", "time_h"], 30),
        ("adhesion_cells_120.csv", ["method", "liquid", "time_h", "thickness_um"], 120),
    ]:
        stats = read_csv(processed / filename).set_index(keys, verify_integrity=True).sort_index()
        expected = adhesion.groupby(keys).gamma_J_m2.agg(["size", "mean", "std"]).sort_index()
        require(stats.index.equals(expected.index) and len(stats) == count, f"{filename}: group keys")
        close(stats[["n", "mean_gamma_J_m2", "sd_gamma_J_m2"]], expected, filename)

    cvs = read_csv(processed / "blister_slope_cv_15.csv").set_index(["liquid", "time_h"], verify_integrity=True)
    groups = adhesion.loc[blister.index].groupby(["liquid", "time_h"])
    require(set(cvs.index) == set(groups.groups) and len(cvs) == 15, "Blister CV groups")
    for key, trials in groups:
        slopes = trials.groupby("thickness_um")[["k_N_per_mm", "norm_k", "norm_k_nh"]].mean()
        require(len(slopes) == 4 and len(trials) == cvs.loc[key, "n"], f"Blister slope series {key}")
        close(cvs.loc[key, ["raw_cv_pct", "norm_cv_pct", "norm_cv_nh_pct"]],
              100 * slopes.std(ddof=0) / slopes.mean(), f"Slope CV {key}")

    mod = read_csv(processed / "modulus_records.csv").set_index("test_id", verify_integrity=True)
    windows = read_csv(processed / "modulus_window_sensitivity.csv").set_index("test_id", verify_integrity=True)
    require(set(mod.index) == set(tensile.index) == set(windows.index), "Tensile output IDs")
    close(mod.loc[tensile.index, "thickness_um"], tensile.thickness_um, "Tensile thickness")
    close(mod.S_fit_N_per_m, mod.E_fit_MPa * mod.thickness_um, "Extensional stiffness")
    cols = [c for c in windows if c.startswith("delta_pct_")]
    require(len(cols) == 5 and np.isfinite(windows[cols]).all().all(), "Five strain windows per specimen")
    summary = read_csv(processed / "modulus_summary.csv").set_index("thickness_um", verify_integrity=True)
    grouped = mod.groupby("thickness_um")
    require(set(summary.index) == set(grouped.groups) and len(summary) == 4, "Tensile thickness groups")
    for h, trials in grouped:
        close(summary.loc[h, ["n", "E_mean_MPa", "E_SD_MPa", "S_N_per_m", "S_SD_N_per_m"]],
              [len(trials), trials.E_fit_MPa.mean(), trials.E_fit_MPa.std(), trials.S_fit_N_per_m.mean(),
               trials.S_fit_N_per_m.std()], f"Stiffness summary {h} um")
    return adhesion


def check_mass(root, processed):
    cfg = read_csv(root / "config/mass_config.csv").set_index("seq_id", verify_integrity=True)
    data = root / "data/mass"
    readings = read_csv(data / "conditioning_mass.csv").sort_values(["seq_id", "time_h"])
    summary = read_csv(processed / "mass_sequences.csv").set_index("seq_id", verify_integrity=True)
    size = read_csv(data / "lateral_size_mass.csv").set_index(["seq_id", "time_h"], verify_integrity=True)
    frac = read_csv(processed / "mass_size_effect.csv").set_index(["seq_id", "elapsed_time_h"], verify_integrity=True)
    groups = readings.groupby("seq_id")
    require(len(readings) == 337 and not readings.duplicated(["seq_id", "time_h"]).any(), "Conditioning readings")
    require(len(summary) == 67 and set(summary.index) == set(groups.groups), "Conditioning sequences")
    for key, group in groups:
        masses = group.adjusted_liquid_mass_g
        close(summary.loc[key, ["n_readings", "last_adjusted_liquid_mass_g", "terminal_pair_delta_mass_g"]].to_numpy(float),
              [len(group), masses.iloc[-1], masses.iloc[-1] - masses.iloc[-2]], f"Conditioning sequence {key}")
    series_ids = set(size.index.get_level_values(0))
    require(len(series_ids) == 6 and len(frac) == 30 and set(size.index) == set(frac.index), "Size experiment points")
    require(set(cfg.index) == set(summary.index) | series_ids and not set(summary.index) & series_ids, "Mass metadata IDs")
    for key in series_ids:
        source = size.loc[key, "remaining_water_g"].sort_index()
        result = frac.xs(key).sort_index()
        close(result.remaining_water_g, source, f"{key}: remaining water")
        close(result.remaining_fraction_pct, 100 * source / source.loc[0], f"{key}: water fraction")
    return len(readings), len(summary), len(frac)


def check_radii(root, figures, selected, blister):
    folder = root / "data/radius"
    manifest = json.loads((folder / "video_manifest.json").read_text(encoding="utf-8"))["videos"]
    alignment = read_csv(root / "config/radius_config.csv")
    filenames = {row["name"] for row in manifest}
    require(len(filenames) == len(manifest) == 53 and filenames == set(alignment.video_file), "Video manifest IDs")
    require({p.name for p in folder.glob("*.mp4")} <= filenames, "Unlisted video file")
    require({p.name for p in folder.glob("*.csv")} == {v["radius_csv"] for v in manifest if v["radius_csv"]},
            "Radius measurement file list")
    selected_id = selected["representative_blister_id"]
    frame_count = empty = zero = missing = local = fit_count = 0
    for item in manifest:
        name = item["name"]
        video = folder / name
        if video.exists():
            require(video.stat().st_size == item["size_bytes"], f"{name}: file size")
            sha = hashlib.sha256()
            with video.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    sha.update(block)
            require(sha.hexdigest() == item["sha256"], f"{name}: SHA-256")
            local += 1
        rows = alignment[alignment.video_file == name].set_index("time_s", verify_integrity=True)
        if item["radius_csv"] is None:
            require(len(rows) == 1 and rows.index.isna().all() and rows.machine_displacement_mm.isna().all(),
                    f"{name}: empty selection")
            missing += 1
            continue
        data = read_csv(folder / item["radius_csv"]).set_index("time_s", verify_integrity=True).sort_index()
        rows = rows.sort_index()
        require(len(rows) == 10 and rows.index.equals(data.index) and np.isfinite(rows.index).all(),
                f"{name}: frame times")
        require(np.isfinite(rows.machine_displacement_mm).all(), f"{name}: machine positions")
        observed = data.radius_mm.dropna()
        require(np.isfinite(observed).all() and observed.ge(0).all(), f"{name}: radii")
        frame_count += len(data)
        empty += int(data.radius_mm.isna().sum())
        zero += int(observed.eq(0).sum())
        if item.get("blister_id") == selected_id:
            require(item["radius_csv"] == selected["representative_radius_sample"] + ".csv", "Representative video ID")
            plot = read_csv(figures / "data/Fig3_representative_radius.csv").set_index("time_s", verify_integrity=True).sort_index()
            require(plot.index.equals(rows.index), "Figure 3 frame times")
            close(plot.machine_displacement_mm, rows.machine_displacement_mm, "Figure 3 displacement")
            close(plot.radius_mm, data.radius_mm, "Figure 3 manual radius")
            bounds = blister.loc[selected_id]
            used = data.radius_mm.gt(0) & rows.machine_displacement_mm.between(bounds.fit_start_mm, bounds.fit_end_mm)
            require(plot.used_in_fit.equals(used), "Figure 3 fitted point selection")
            fit_count = int(used.sum())
    require((frame_count, missing, fit_count) == (510, 2, 8), "Frame and fitted-point counts")
    require((empty, zero) == (30, 20), "Missing and zero radius observations")
    return {"listed_videos": len(manifest), "verified_video_files": local, "selected_frames": frame_count,
            "videos_without_frames": missing, "missing_radii": empty, "zero_radii": zero, "figure3_fit_points": fit_count}


def verify(root: Path, out: Path) -> dict:
    processed, figures, tables = out / "processed", out / "figures", out / "tables"
    blister = check_curves(root, "blister", 212, "B", 3)
    peeling = check_curves(root, "peeling", 186, "P", 3)
    tensile = check_curves(root, "tensile", 71, "T", 2)
    adhesion = check_mechanics(processed, blister, peeling, tensile)
    mass_points, mass_sequences, size_points = check_mass(root, processed)
    selected = json.loads((root / "config/figure_selection.json").read_text(encoding="utf-8"))
    radii = check_radii(root, figures, selected["figure3"], blister)
    fig2 = read_csv(figures / "data/Fig2_peeling_summary.csv")
    ids = [s["record_id"] for group in selected["figure2"].values() for s in group]
    require(sorted(ids) == sorted(fig2.record_id), "Figure 2 selected peeling traces")
    selected_peels = adhesion.loc[fig2.record_id]
    close(fig2.mean_force_mN, 1000 * selected_peels.mean_force_N, "Figure 2 plateau forces")
    close(fig2.plateau_start_mm, selected_peels.fit_start_mm, "Figure 2 plateau starts")
    close(fig2.plateau_end_mm, selected_peels.fit_end_mm, "Figure 2 plateau ends")
    fig4 = read_csv(figures / "data/Fig4_plot_points.csv").set_index("id", verify_integrity=True)
    require(set(fig4.index) == set(adhesion.index), "Figure 4 record IDs")
    close(fig4.gamma_J_m2, adhesion.loc[fig4.index, "gamma_J_m2"], "Figure 4 apparent adhesion")
    stems = ("Fig2_peeling_responses", "Fig3_blister_scaling", "Fig4_all_adhesion", "FigS1_tensile_calibration",
             "FigS2_weight_water", "FigS3_weight_ethanol", "FigS4_weight_ipa", "FigS5_weight_glycerol",
             "FigS6_weight_size_effect", "TOC_graphic")
    for stem in stems:
        for suffix, magic in [(".pdf", b"%PDF-"), (".png", b"\x89PNG\r\n\x1a\n")]:
            path = figures / (stem + suffix)
            with path.open("rb") as stream:
                require(stream.read(len(magic)) == magic, f"{path.name}: invalid figure")
    for name, labels in [("adhesion_table", ["tab:adhesion-summary"]), ("stiffness_table", ["tab:stiffness"]),
                         ("condition_stats_120", ["tab:cond-blister", "tab:cond-peeling"])]:
        content = (tables / f"{name}.tex").read_text(encoding="utf-8")
        require(all(r"\label{" + key + "}" in content for key in labels), f"{name}: LaTeX table labels")
    macros = (tables / "generated_values.tex").read_text(encoding="utf-8")
    for key, value in [("FPrimaryN", len(blister)), ("PPrimaryN", len(peeling)), ("ModulusIncludedN", len(tensile)),
                       ("MassTotalN", mass_points), ("MassTotalSequences", mass_sequences)]:
        require(rf"\newcommand{{\{key}}}{{{value}}}" in macros, f"Manuscript count {key}")
    return {"blister_tests": len(blister), "peeling_tests": len(peeling), "tensile_tests": len(tensile),
            "conditioning_readings": mass_points, "conditioning_sequences": mass_sequences,
            "size_effect_readings": size_points, "figure4_points": len(fig4), "figure_pairs": len(stems), **radii}
