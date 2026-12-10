"""Summarize conditioning mass and water remaining in square films."""

from pathlib import Path

import numpy as np
import pandas as pd


def calculate_mass(root: Path, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    config = pd.read_csv(root / "config/mass_config.csv").set_index("seq_id", verify_integrity=True)
    mass_dir = root / "data/mass"
    readings = pd.read_csv(mass_dir / "conditioning_mass.csv", float_precision="round_trip")
    sizes = pd.read_csv(mass_dir / "lateral_size_mass.csv", float_precision="round_trip")

    for points, series in [(readings, "conditioning_trajectory"), (sizes, "lateral_size_drying")]:
        expected = config.index[config["series_type"] == series]
        if set(expected) != set(points["seq_id"]):
            raise ValueError(f"Mass series IDs do not match the configuration for {series}")
        if points.isna().any().any() or points.duplicated(["seq_id", "time_h"]).any():
            raise ValueError(f"Missing or duplicate mass readings in {series}")

    sequences = []
    for seq_id, group in readings.groupby("seq_id", sort=False):
        ordered = group.sort_values("time_h")
        if len(ordered) < 2:
            raise ValueError(f"Two readings are needed to compare the final pair for {seq_id}")
        meta = config.loc[seq_id]
        masses = ordered["adjusted_liquid_mass_g"]
        delta = masses.iloc[-1] - masses.iloc[-2]
        change = "unchanged_recorded_value"
        if delta < 0:
            change = "decreased"
        elif delta > 0:
            change = "increased"
        sequences.append({
            "seq_id": seq_id,
            "preparation_workflow": meta["preparation_workflow"],
            "medium": meta["medium"],
            "thickness_um": meta["thickness_um"],
            "n_readings": len(ordered),
            "first_time_h": ordered["time_h"].iloc[0],
            "last_time_h": ordered["time_h"].iloc[-1],
            "last_adjusted_liquid_mass_g": masses.iloc[-1],
            "terminal_pair_delta_mass_g": delta,
            "terminal_pair_recorded_change": change,
        })

    trajectories = []
    for seq_id, group in sizes.groupby("seq_id", sort=False):
        ordered = group.sort_values("time_h")
        first, last = ordered.iloc[0], ordered.iloc[-1]
        initial_water = first["remaining_water_g"]
        if first["time_h"] != 0 or initial_water <= 0:
            raise ValueError(f"Expected a positive initial water mass at time zero for {seq_id}")
        if not np.isposinf(last["time_h"]) or last["remaining_water_g"] != 0:
            raise ValueError(f"Missing fully dried reference for {seq_id}")
        meta = config.loc[seq_id]
        trajectories.append(pd.DataFrame({
            "seq_id": seq_id,
            "thickness_um": meta["thickness_um"],
            "specimen_area": meta["specimen_geometry"],
            "elapsed_time_h": ordered["time_h"],
            "remaining_water_g": ordered["remaining_water_g"],
            "total_removable_water_g": initial_water,
            "remaining_fraction_pct": 100 * (ordered["remaining_water_g"] / initial_water),
        }))

    sequences = pd.DataFrame(sequences)
    size_effect = pd.concat(trajectories, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    sequences.to_csv(out / "mass_sequences.csv", index=False, float_format="%.12g", lineterminator="\n")
    size_effect.to_csv(out / "mass_size_effect.csv", index=False, float_format="%.12g", lineterminator="\n")
    return sequences, size_effect
