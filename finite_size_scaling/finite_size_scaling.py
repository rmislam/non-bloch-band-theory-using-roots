#!/usr/bin/env python3
"""Finite-square OBC spectra and distances to a sampled RootGap spectrum."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigvals
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from example_models import load_2d_model
from reproduction_paths import finite_size_dir, spectrum_data_path

DEFAULT_SIZES = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)


def build_obc_hamiltonian(model, L: int) -> np.ndarray:
    """Build H_{r,r+delta}=t_delta on an L by L open square."""
    if L < 2:
        raise ValueError("L must be at least 2")
    dim = L * L
    H = np.zeros((dim, dim), dtype=np.complex128)
    for (dx, dy), amplitude in model.TERMS.items():
        x0, x1 = max(0, -dx), min(L, L - dx)
        y0, y1 = max(0, -dy), min(L, L - dy)
        if x0 >= x1 or y0 >= y1:
            continue
        x, y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1), indexing="ij")
        source = (x * L + y).ravel()
        target = ((x + dx) * L + y + dy).ravel()
        H[source, target] += amplitude
    return H


def load_reference(path: Path) -> tuple[np.ndarray, dict]:
    path = path.resolve()
    with np.load(path) as data:
        if "energy" in data:
            energies = np.asarray(data["energy"], dtype=np.complex128).ravel()
        elif "real" in data and "imag" in data:
            energies = np.asarray(data["real"]).ravel() + 1j * np.asarray(data["imag"]).ravel()
        else:
            raise ValueError(f"{path} must contain energy or real/imag arrays")
        if "inside" in data:
            mask = np.asarray(data["inside"], dtype=bool).ravel()
        elif "status" in data:
            mask = np.asarray(data["status"]).ravel() == 1
        else:
            raise ValueError(f"{path} must contain inside or RootGap status array")
    if energies.size != mask.size:
        raise ValueError("reference energy and mask arrays have different lengths")
    reference = energies[mask & np.isfinite(energies)]
    # Remove duplicate grid points while preserving a numerically stable cloud.
    reference = np.unique(np.column_stack((reference.real, reference.imag)), axis=0)
    reference = reference[:, 0] + 1j * reference[:, 1]
    if reference.size == 0:
        raise ValueError(f"No finite inside energies found in {path}")
    info = {"path": str(path), "inside_points": int(reference.size)}
    summary_path = path.with_name(path.name.replace("_spectrum.npz", "_summary.json"))
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        for key in ("model", "method", "radius_count_per_axis", "phase_count",
                    "log_radius_window", "gap_threshold", "energy_grid", "full_scan"):
            if key in summary:
                info[key] = summary[key]
    return reference, info


def nearest_distances(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    target_xy = np.column_stack((target.real, target.imag))
    source_xy = np.column_stack((source.real, source.imag))
    return cKDTree(target_xy).query(source_xy, k=1)[0]


def fit_power_law(sizes: np.ndarray, values: np.ndarray, fit_from: int) -> dict:
    valid = (sizes >= fit_from) & np.isfinite(values) & (values > 0)
    if np.count_nonzero(valid) < 2:
        return {"alpha": None, "prefactor": None, "fit_from_L": int(fit_from), "points": int(np.count_nonzero(valid))}
    slope, intercept = np.polyfit(np.log(sizes[valid]), np.log(values[valid]), 1)
    return {"alpha": float(-slope), "prefactor": float(np.exp(intercept)),
            "fit_from_L": int(fit_from), "points": int(np.count_nonzero(valid))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("short_range", "long_range"))
    parser.add_argument("--reference", type=Path, default=None,
                        help="Override the canonical GPU RootGap spectrum reference")
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--fit-from", type=int, default=30, help="smallest L included in log-log fit")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.output_dir is None and (args.reference is not None
                                    or tuple(args.sizes) != DEFAULT_SIZES
                                    or args.fit_from != 30):
        parser.error("custom reference or fit settings require --output-dir to preserve canonical results")
    sizes = np.asarray(sorted(set(args.sizes)), dtype=int)
    if np.any(sizes < 2):
        parser.error("all sizes must be at least 2")
    reference_path = args.reference or spectrum_data_path(args.model, "rootgap", "gpu")
    output = args.output_dir or finite_size_dir(args.model)
    output.mkdir(parents=True, exist_ok=True)

    model = load_2d_model(args.model)
    reference, reference_info = load_reference(reference_path)
    records = []
    for L in sizes:
        t0 = time.perf_counter()
        values = eigvals(build_obc_hamiltonian(model, int(L)), check_finite=False, overwrite_a=True)
        elapsed = time.perf_counter() - t0
        # Sigma_L -> Sigma_infty directed error (mean and maximum).
        to_limit = nearest_distances(values, reference)
        # Sampled Sigma_infty -> Sigma_L directed coverage error.
        from_limit = nearest_distances(reference, values)
        records.append({"L": int(L), "N_L": int(values.size),
                        "delta_mean": float(np.mean(to_limit)),
                        "delta_max": float(np.max(to_limit)),
                        "delta_cov": float(np.max(from_limit)),
                        "hausdorff_sampled": float(max(np.max(to_limit), np.max(from_limit))),
                        "diagonalization_seconds": float(elapsed)})
        np.savez_compressed(output / f"{args.model}_L{L}_spectrum.npz",
                            energy=values, L=np.int64(L), model=args.model)
        print(f"{args.model} L={L:>3} N={values.size:>5} "
              f"mean={np.mean(to_limit):.6g} max={np.max(to_limit):.6g} "
              f"cov={np.max(from_limit):.6g} time={elapsed:.2f}s", flush=True)

    metrics = ("delta_mean", "delta_max", "delta_cov")
    fits = {key: fit_power_law(sizes, np.asarray([r[key] for r in records]), args.fit_from)
            for key in metrics}
    summary = {"model": args.model, "boundary_conditions": "open square, L by L sites",
               "hamiltonian": "H[r,r+(dx,dy)] += TERMS[(dx,dy)] when both sites are inside",
               "reference": reference_info,
               "model_terms": {str(k): [float(complex(v).real), float(complex(v).imag)]
                               for k, v in model.TERMS.items()},
               "reference_sampling_note": "RootGap grid inside points approximate Sigma_infty; reported coverage and Hausdorff values are relative to this sampled set. The maximum finite-to-reference distance can be limited by energy-grid spacing; a nondecaying fit indicates the reference resolution floor has been reached, not a physical exponent.",
               "sizes": records, "power_law_fits": fits}
    (output / "finite_size_scaling.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output / "finite_size_scaling.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.7), constrained_layout=True)
    labels = {"delta_mean": r"$\Delta_{\rm mean}$", "delta_max": r"$\Delta_{\rm max}$",
              "delta_cov": r"$\Delta_{\rm cov}$"}
    colors = {"delta_mean": "#2878b5", "delta_max": "#d9534f", "delta_cov": "#32945a"}
    for ax, key in zip(axes, metrics):
        y = np.asarray([r[key] for r in records])
        ax.loglog(sizes, y, "o", color=colors[key], ms=5, label="exact diagonalization")
        fit = fits[key]
        if fit["alpha"] is not None:
            xx = sizes[sizes >= args.fit_from]
            ax.loglog(xx, fit["prefactor"] * xx ** (-fit["alpha"]), "--", color="black",
                      label=rf"fit: $L^{{-{fit['alpha']:.2f}}}$")
        ax.set_xlabel(r"linear size $L$")
        ax.set_ylabel(labels[key])
        ax.grid(True, which="both", alpha=0.22)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"{args.model.replace('_', ' ')} OBC spectral convergence")
    fig.savefig(output / "finite_size_scaling.png", dpi=220)
    fig.savefig(output / "finite_size_scaling.pdf")
    plt.close(fig)
    print(f"Wrote results to {output}")


if __name__ == "__main__":
    main()
