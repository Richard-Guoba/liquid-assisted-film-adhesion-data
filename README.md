# Liquid-assisted film adhesion

## Overview

This repository contains the experimental data and analysis code for *Apparent Adhesion of Thin Films on Substrates after Liquid-Assisted Transfer*. It includes force–displacement curves from 212 blister tests, 186 peeling tests and 71 tensile tests, together with mass measurements, bottom-view videos and manually measured debond radii.

## Repository structure

```text
data/               Measurement files, video manifest and photographs
config/             Test conditions, specimen dimensions, fitting windows and figure selections
src/                Analysis, plotting and verification code
results/
  processed/        Per-test results and group statistics (CSV)
  figures/          Figures (PDF and PNG) and figure data (CSV)
  tables/           Tables and numerical values for the manuscript (LaTeX)
run_analysis.py     Reproduce the results
fetch_videos.py     Download videos and verify their SHA-256 checksums
requirements.txt    Python dependencies
```

## Reproduce the results

From the repository directory, run these commands with Python 3.11 or later.

```sh
python -m pip install -r requirements.txt
python run_analysis.py
```

The analysis writes its outputs to `results/` and uses the included radius measurements. Downloading the MP4 videos is optional. To fetch them from the GitHub release, run `python fetch_videos.py`.

## Reading the data

- **Mechanical tests.** Each curve contains `displacement_mm` and `force_N`. The crosshead speed was set to 10 mm/min for both blister and peeling tests. Peeling force is referenced to the first unloaded reading.
- **Mass.** In `conditioning_mass.csv`, each sequence starts at the nominal mass of 500 µL of its liquid and preserves the measured mass changes. In `lateral_size_mass.csv`, `remaining_water_g` is the water mass above the fully dry reference. The time value `inf` marks the dry endpoint.
- **Radius.** For 51 of the 53 videos, a matching CSV lists ten selected frame times in seconds and debond radii in millimetres. A blank radius means the frame has no reliable measurement. A numeric zero is a measured value. Match the video filename and frame time to `config/radius_config.csv` for the corresponding machine displacement.
