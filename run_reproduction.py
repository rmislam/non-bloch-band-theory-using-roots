#!/usr/bin/env python3
"""Reproduce the repository's canonical spectra, GBZ, benchmark, and FSS results."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
MODELS_2D = ("short_range", "long_range")


def run_step(label: str, *command: str) -> None:
    print(f"\n=== {label} ===", flush=True)
    subprocess.run([PYTHON, *command], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-gbz", action="store_true",
                        help="Skip the 2D root-count GBZ calculation and plots")
    parser.add_argument("--skip-speed-benchmark", action="store_true",
                        help="Skip the full ten-model CPU/GPU speed benchmark")
    parser.add_argument("--skip-finite-size-scaling", action="store_true",
                        help="Skip the two finite-size exact-diagonalization runs")
    args = parser.parse_args()

    for model in MODELS_2D:
        for method, script in (
            ("rootgap", "implementations/rootgap/d2/gpu/run.py"),
            ("ronkin", "implementations/ronkin/d2/gpu/run.py"),
        ):
            run_step(f"2D {model} {method} GPU spectrum",
                     script, model)
        for method in ("rootgap", "ronkin"):
            run_step(f"2D {model} {method} GPU spectrum plot",
                     "visualization/render_obc_spectrum.py",
                     "--model", model, "--method", method, "--backend", "gpu")

    if not args.skip_gbz:
        for model in MODELS_2D:
            run_step(f"2D {model} root-count GBZ",
                     "implementations/gbz/gbz_rootcount.py", model)
            run_step(f"2D {model} root-count GBZ interpolated plots",
                     "visualization/plot_gbz.py",
                     "--model", model)

    run_step("Exactly solvable 3D RootGap spectrum",
             "example_models/exactly_solvable_3D/run_rootgap3d.py")
    run_step("Exactly solvable 3D analytical bulk energies",
             "example_models/exactly_solvable_3D/calculate_analytical_bulk.py")
    run_step("Exactly solvable 3D spectrum comparison plot",
             "example_models/exactly_solvable_3D/plot_spectrum_comparison.py")

    if not args.skip_speed_benchmark:
        run_step("Ten-model CPU/GPU speed benchmark",
                 "speed_benchmark/run_full_benchmark.py")

    if not args.skip_finite_size_scaling:
        for model in MODELS_2D:
            run_step(f"{model} finite-size scaling",
                     "finite_size_scaling/finite_size_scaling.py", model)

    print("\nReproduction complete. Outputs are under results/.", flush=True)


if __name__ == "__main__":
    main()
