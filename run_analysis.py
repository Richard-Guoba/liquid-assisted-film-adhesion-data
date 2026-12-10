"""Calculate experimental results, export manuscript tables and draw figures."""

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "calculate", "tables", "plots", "verify"), default="all")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output == ROOT or any(output.is_relative_to(ROOT / name) for name in ("data", "config", "src")):
        parser.error("Choose a results directory outside the input and code directories.")
    processed = output / "processed"
    figures = output / "figures"

    if args.stage in ("all", "calculate"):
        from adhesion_process import calculate_adhesion
        from calculate_radius import calculate_radius
        from mass_process import calculate_mass
        from modulus_process import calculate_modulus

        settings = json.loads((ROOT / "config/analysis.json").read_text(encoding="utf-8"))
        _, stiffness, _ = calculate_modulus(ROOT, processed, settings)
        calculate_adhesion(ROOT, processed, stiffness, settings)
        calculate_mass(ROOT, processed)
        calculate_radius(ROOT, figures / "data")

    if args.stage in ("all", "tables"):
        from export_latex_tables import export_tables

        export_tables(ROOT, processed, output / "tables")

    if args.stage in ("all", "plots"):
        import plot_fig2
        import plot_fig3
        import plot_fig4
        import plot_si_figS1
        import plot_si_figS6_size
        import plot_si_mass_S2_S5
        import plot_toc_graphic

        plot_fig2.main(ROOT, processed, figures)
        plot_fig3.main(ROOT, processed, figures)
        plot_fig4.main(ROOT, processed, figures)
        plot_si_figS1.main(ROOT, processed, figures)
        plot_si_mass_S2_S5.main(ROOT, processed, figures)
        plot_si_figS6_size.main(processed, figures)
        plot_toc_graphic.main(figures)

    if args.stage in ("all", "verify"):
        from verify_data import verify

        print(json.dumps(verify(ROOT, output), indent=2))
    print(f"Completed {args.stage}: {output}")


if __name__ == "__main__":
    main()
