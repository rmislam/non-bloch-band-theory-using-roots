"""Run the fixed-grid RootGap3D solver on the exact cubic model."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ["JAX_PLATFORMS"] = "cuda"

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(HERE))
from reproduction_paths import exact_3d_dir  # noqa: E402

from model import CONSTANT, MINUS, PLUS  # noqa: E402
from implementations.rootgap.d3.gpu.solver import GAP_THRESHOLD, RootGap3D  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None,
                        help="Override the canonical 3D RootGap results directory")
    parser.add_argument("--radius-count", type=int, default=127,
                        help="Number of log-radius points per axis for this example")
    parser.add_argument("--pilot", action="store_true", help="Use a 9 by 7 grid for throughput measurement")
    args = parser.parse_args()
    if args.radius_count < 2:
        parser.error("--radius-count must be at least 2")
    if args.pilot and args.output is None:
        parser.error("pilot scans require --output so they do not replace canonical full-scan data")
    args.output = (args.output.resolve() if args.output else exact_3d_dir())

    args.output.mkdir(parents=True, exist_ok=True)
    nr, ni = (9, 7) if args.pilot else (201, 161)
    real = np.linspace(-2.4, 2.4, nr)
    imag = np.linspace(-0.9, 0.9, ni)
    energies = np.asarray([x + 1j * y for y in imag for x in real], dtype=np.complex128)
    solver_energies = energies**2 - CONSTANT
    terms = {}
    for axis in range(3):
        plus = [0, 0, 0]
        minus = [0, 0, 0]
        plus[axis] = 1
        minus[axis] = -1
        terms[tuple(plus)] = PLUS[axis]
        terms[tuple(minus)] = MINUS[axis]

    solver = RootGap3D(terms, radius_count=args.radius_count, phase_count=96)
    batch_size = min(solver.energy_batch_size, energies.size)
    warmup_started = time.perf_counter()
    solver.score_batch(solver_energies[:batch_size])
    warmup_seconds = time.perf_counter() - warmup_started

    scores = np.empty(energies.size, dtype=np.float64)
    valid = np.empty(energies.size, dtype=np.bool_)
    status = np.empty(energies.size, dtype="U10")
    started = time.perf_counter()
    for first in range(0, energies.size, batch_size):
        stop = min(first + batch_size, energies.size)
        batch_scores, batch_valid = solver.score_batch(solver_energies[first:stop])
        scores[first:stop] = batch_scores
        valid[first:stop] = batch_valid
        status[first:stop] = np.where(
            ~batch_valid, "unresolved",
            np.where(batch_scores > GAP_THRESHOLD, "outside", "inside"),
        )
        done = stop
        if done % 100 == 0 or done == energies.size:
            elapsed = time.perf_counter() - started
            print(json.dumps({"event": "progress", "done": done, "total": energies.size,
                              "elapsed_seconds": elapsed,
                              "energies_per_second": done / elapsed}), flush=True)
    scan_seconds = time.perf_counter() - started

    np.savez_compressed(args.output / "exactly_solvable_3D_rootgap_spectrum.npz",
                        energy=energies, real=real, imag=imag,
                        solver_energy=solver_energies, score=scores, valid=valid, status=status)
    counts = {label: int(np.count_nonzero(status == label)) for label in np.unique(status)}
    summary_record = {
        "model": "3D exactly solvable cubic model; dispersive factor only",
        "solver": "RootGap3D fixed-grid GPU solver",
        "rootgap_root_method": solver.method_name,
        "device": str(solver.device),
        "grid_shape": [ni, nr],
        "energy_count": int(energies.size),
        "energy_grid": {"real": [float(real[0]), float(real[-1]), float(real[1] - real[0])],
                        "imag": [float(imag[0]), float(imag[-1]), float(imag[1] - imag[0])]},
        "solver_energy_transform": "E^2 - C",
        "radius_count_per_axis": solver.radius_count,
        "phase_count_per_transverse_axis": solver.phase_count,
        "log_radius_window": list(solver.radius_window),
        "phase_shift": 0.5,
        "root_tolerance": 1e-10,
        "root_method": "JAX closed-form quadratic roots; Cardano/Ferrari with audited fallback for higher degrees",
        "gap_threshold": GAP_THRESHOLD,
        "energy_batch_size": batch_size,
        "warmup_seconds": warmup_seconds,
        "scan_seconds": scan_seconds,
        "total_seconds": warmup_seconds + scan_seconds,
        "status_counts": counts,
        "pilot": bool(args.pilot),
    }
    (args.output / "exactly_solvable_3D_rootgap_summary.json").write_text(
        json.dumps(summary_record, indent=2) + "\n")
    print(json.dumps(summary_record, indent=2), flush=True)


if __name__ == "__main__":
    main()
