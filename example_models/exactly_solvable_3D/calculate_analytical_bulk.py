"""Calculate the exact finite-size analytical bulk energies for the 3D model."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from reproduction_paths import exact_3d_dir  # noqa: E402
from model import analytical_energies  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, nargs="?", default=exact_3d_dir())
    parser.add_argument("--size", type=int, default=26,
                        help="Equal finite length N in each of the three directions")
    args = parser.parse_args()
    if args.size != 26 and args.run_directory == exact_3d_dir():
        parser.error("non-default analytical sizes require an explicit run directory")
    args.run_directory.mkdir(parents=True, exist_ok=True)
    energies = analytical_energies(args.size)
    data_path = args.run_directory / f"analytical_bulk_N{args.size}.npz"
    np.savez_compressed(data_path, energy=energies)
    summary = {
        "system_size_per_direction": args.size,
        "energy_count": int(energies.size),
        "expected_energy_count": int(2 * (args.size - 1) ** 3),
        "formula": "E_{m,+/-}=+/-sqrt(sum_j[a_j c_j+1+2 sqrt(a_j)sqrt(c_j) cos(m_j*pi/N)])",
        "k_indices": f"m_j=1,...,{args.size - 1}",
        "degeneracies_retained": True,
        "output_file": data_path.name,
    }
    (args.run_directory / f"analytical_bulk_N{args.size}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
