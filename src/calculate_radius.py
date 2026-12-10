"""Pair manual radius measurements with machine displacement for Figure 3(b)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def calculate_radius(root: Path, fig_data_dir: Path) -> pd.DataFrame:
    config = root / "config"
    radius = root / "data/radius"
    selection = json.loads((config / "figure_selection.json").read_text(encoding="utf-8"))["figure3"]
    manifest = json.loads((radius / "video_manifest.json").read_text(encoding="utf-8"))
    test_id = selection["representative_blister_id"]
    sample = selection["representative_radius_sample"]
    matches = [v for v in manifest["videos"]
               if v.get("blister_id") == test_id and v.get("radius_csv") == f"{sample}.csv"]
    if len(matches) != 1:
        raise ValueError(f"Expected one radius measurement file for {test_id} and {sample}")
    video = matches[0]

    alignment = pd.read_csv(config / "radius_config.csv", float_precision="round_trip")
    positions = alignment.loc[alignment["video_file"] == video["name"], ["time_s", "machine_displacement_mm"]]
    measured = pd.read_csv(radius / video["radius_csv"], float_precision="round_trip")
    points = positions.merge(measured, on="time_s", how="outer", validate="one_to_one", indicator=True)
    if not points["_merge"].eq("both").all() or not np.isfinite(points["machine_displacement_mm"]).all():
        raise ValueError(f"Selected frame times and machine displacements must be paired for {test_id}")
    points = points.drop(columns="_merge").sort_values("time_s").reset_index(drop=True)
    fits = pd.read_csv(config / "blister_config.csv").set_index("test_id", verify_integrity=True)
    window = fits.loc[test_id]
    within_window = points["machine_displacement_mm"].between(window["fit_start_mm"], window["fit_end_mm"])
    points["used_in_fit"] = points["radius_mm"].gt(0) & within_window
    if points.loc[points["used_in_fit"], "machine_displacement_mm"].nunique() < 2:
        raise ValueError(f"Insufficient positive radius measurements in the force-fit window for {test_id}")
    fig_data_dir.mkdir(parents=True, exist_ok=True)
    points.to_csv(fig_data_dir / "Fig3_representative_radius.csv", index=False, float_format="%.17g",
                  lineterminator="\n")
    return points
