"""Package-relative paths used when a figure module runs on its own."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "results" / "processed"
FIGURES = ROOT / "results" / "figures"
