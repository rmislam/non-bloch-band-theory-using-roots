#!/usr/bin/env python3
"""Run a fixed-grid, batched CUDA RootGap scan for either OBC model."""
from __future__ import annotations

import argparse
import collections
import json
import os
import time
from pathlib import Path
import sys

import numpy as np

os.environ["JAX_PLATFORMS"] = "cuda"
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
from example_models import MODEL_IDS_2D,load_2d_model,load_2d_terms
from reproduction_paths import spectrum_dir
from solver import (BatchedFixedGridRootGap, RADIUS_COUNT, PHASE_COUNT, WINDOW,
                    PHASE_SHIFTS, ROOT_TOLERANCE, GAP_THRESHOLD)
REAL_GRID = (-2.8, 6.8, .05)
IMAG_GRID = (-.85, .85, .005)
STATUS = {"outside_witness": 0, "inside_no_witness": 1, "unresolved": 2}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODEL_IDS_2D)
    parser.add_argument("--output-dir", default=None, type=Path,
                        help="Override the canonical per-model GPU results directory")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--energy-limit", type=int, default=None, help="pilot only; omit for full grid")
    args = parser.parse_args()
    requested_batch_size = (load_2d_model(args.model).DEFAULT_ROOTGAP_GPU_BATCH_SIZE
                            if args.batch_size is None else args.batch_size)
    radius_window = (-WINDOW, WINDOW)
    if requested_batch_size < 1:
        parser.error("batch size must be positive")
    if args.output_dir is None and (args.energy_limit is not None or args.batch_size is not None):
        parser.error("pilot scans or custom batches require --output-dir to preserve canonical results")

    output = args.output_dir.resolve() if args.output_dir else spectrum_dir(args.model, "rootgap", "gpu")
    output.mkdir(parents=True, exist_ok=True)

    real = np.round(np.arange(REAL_GRID[0], REAL_GRID[1] + REAL_GRID[2] * .01, REAL_GRID[2]), 10)
    imag = np.round(np.arange(IMAG_GRID[0], IMAG_GRID[1] + IMAG_GRID[2] * .01, IMAG_GRID[2]), 10)
    energies = (real[None, :] + 1j * imag[:, None]).ravel()
    if args.energy_limit is not None:
        if args.energy_limit < 1:
            parser.error("energy-limit must be positive")
        energies = energies[:args.energy_limit]
    batch_size = min(requested_batch_size, len(energies))

    scorer = BatchedFixedGridRootGap(
        load_2d_terms(args.model), RADIUS_COUNT, PHASE_COUNT,
        WINDOW, PHASE_SHIFTS, tolerance=ROOT_TOLERANCE, threshold=GAP_THRESHOLD,
        batch_size=batch_size, radius_window=radius_window,
    )

    warm_started = time.perf_counter()
    scorer(np.full(batch_size, .37 + .61j, dtype=np.complex128))
    warmup = time.perf_counter() - warm_started

    n = len(energies)
    scores = np.full(n, np.nan)
    valid_fraction = np.zeros(n)
    codes = np.empty(n, dtype=np.uint8)
    scan_started = time.perf_counter()
    for first in range(0, n, batch_size):
        last = min(first + batch_size, n)
        values, all_valid = scorer(energies[first:last])
        scores[first:last] = values
        valid_fraction[first:last] = all_valid.astype(np.float64)
        batch_codes = np.full(last - first, STATUS["unresolved"], dtype=np.uint8)
        finite = np.isfinite(values)
        batch_codes[finite & (values > GAP_THRESHOLD)] = STATUS["outside_witness"]
        batch_codes[finite & all_valid & (values <= GAP_THRESHOLD)] = STATUS["inside_no_witness"]
        codes[first:last] = batch_codes
        if last % 256 == 0 or last == n:
            print(json.dumps({"event": "progress", "done": last, "total": n,
                              "elapsed_seconds": time.perf_counter() - scan_started}), flush=True)

    elapsed = time.perf_counter() - scan_started
    counts = collections.Counter(name for code in codes for name, value in STATUS.items() if value == int(code))
    stem = f"{args.model}_rootgap"
    terms=load_2d_terms(args.model)
    np.savez_compressed(output / f"{stem}_spectrum.npz", real=real, imag=imag,
                        energy=energies, inside=(codes==STATUS["inside_no_witness"]),
                        score=scores, status=codes, valid_fraction=valid_fraction)
    summary = {
        "model": args.model,
        "terms": {str(k): [complex(v).real, complex(v).imag] for k,v in terms.items()},
        "method": "batched fixed-grid JAX RootGap with closed-form roots, Newton polishing, and residual validation",
        "device": str(scorer.device),
        "backend": "JAX GPU",
        "grid_count": n,
        "full_scan": args.energy_limit is None,
        "energy_grid": {
            "real": [float(real[0]), float(real[-1]), float(real[1] - real[0])],
            "imag": [float(imag[0]), float(imag[-1]), float(imag[1] - imag[0])],
        },
        "radius_count_per_axis": RADIUS_COUNT,
        "log_radius_window": list(radius_window),
        "phase_count": PHASE_COUNT,
        "phase_shifts": list(map(float, PHASE_SHIFTS)),
        "energy_batch_size": batch_size,
        "gap_threshold": GAP_THRESHOLD,
        "warmup_seconds": warmup,
        "scan_seconds_excluding_warmup": elapsed,
        "total_seconds_including_warmup": warmup + elapsed,
        "status_counts": dict(counts),
        "fraction_fully_valid_grid": float(np.mean(valid_fraction)),
        "mean_energy_seconds": float(elapsed / n),
    }
    (output / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
