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

DEFAULT_SIZES = (10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90, 100)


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


def plot_scaling(model_name: str, output: Path, sizes: np.ndarray,
                 records: list[dict], fits: dict, fit_from: int) -> None:
    """Write the directed spectral coverage error against inverse size."""
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    fig.subplots_adjust(left=0.15, right=0.92, top=0.89, bottom=0.14)
    inverse_sizes = 1.0 / sizes
    y = np.asarray([record["delta_coverage"] for record in records])
    ax.plot(inverse_sizes, y, "o", color="#d62728", ms=5)
    fit = fits["delta_coverage"]
    x_limits = (0.0, 0.11)
    if fit["alpha"] is not None:
        x_fit = np.linspace(*x_limits, 300)
        ax.plot(x_fit, fit["prefactor"] * x_fit ** fit["alpha"], "--",
                color="black")
    ax.set_xlabel(r"$1/L$", fontsize=16)
    ax.set_ylabel(r"$\Delta_{\rm coverage}$", fontsize=16)
    ax.set_xlim(*x_limits)
    ax.set_xticks([0.0, 0.025, 0.05, 0.075, 0.1])
    ax.set_xticklabels(["0", "0.025", "0.050", "0.075", "0.100"])
    ax.set_ylim(0.0, 0.5)
    ax.set_yticks([0.0, 0.125, 0.25, 0.375, 0.5])
    ax.set_yticklabels(["0.000", "0.125", "0.250", "0.375", "0.500"])
    ax.tick_params(axis="both", which="major", labelsize=13)
    ax.grid(False)
    titles = {"short_range": "2D NN model",
              "long_range": "2D NNN model"}
    fig.suptitle(titles.get(model_name, model_name.replace("_", " ")),
                 x=0.535, y=0.97, fontsize=19)
    fig.savefig(output / "finite_size_scaling.png", dpi=220)
    fig.savefig(output / "finite_size_scaling.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("short_range", "long_range"))
    parser.add_argument("--reference", type=Path, default=None,
                        help="Override the canonical GPU RootGap spectrum reference")
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--fit-from", type=int, default=30, help="smallest L included in log-log fit")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--plot-only", action="store_true",
                        help="regenerate plots from the existing canonical JSON without rerunning diagonalizations")
    parser.add_argument("--reuse-existing", action="store_true",
                        help="reuse saved eigenvalues when their model and size match; recompute coverage errors")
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

    if args.plot_only:
        summary_path = output / "finite_size_scaling.json"
        if not summary_path.exists():
            parser.error(f"cannot plot without existing results at {summary_path}")
        summary = json.loads(summary_path.read_text())
        if summary.get("model") != args.model:
            parser.error(f"existing results at {summary_path} are for {summary.get('model')}")
        records = summary["sizes"]
        sizes = np.asarray([record["L"] for record in records], dtype=int)
        # Migrate older summaries, keeping only the requested coverage metric.
        for record in records:
            if "delta_coverage" not in record:
                record["delta_coverage"] = record["delta_cov"]
            for key in ("delta_cov", "delta_mean", "delta_max", "hausdorff_sampled"):
                record.pop(key, None)
        fits = {"delta_coverage": fit_power_law(
            sizes, np.asarray([record["delta_coverage"] for record in records]), args.fit_from)}
        summary["sizes"] = records
        summary["power_law_fits"] = fits
        summary["metric_note"] = (
            "delta_coverage is the directed sampled distance from the RootGap reference cloud "
            "to the finite-size eigenvalue set; it is not the symmetric Hausdorff distance.")
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        with (output / "finite_size_scaling.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        plot_scaling(args.model, output, sizes, records, fits, args.fit_from)
        print(f"Regenerated plots from saved data in {output}")
        return

    model = load_2d_model(args.model)
    reference, reference_info = load_reference(reference_path)
    model_terms = {str(k): [float(complex(v).real), float(complex(v).imag)]
                   for k, v in model.TERMS.items()}
    prior_summary_path = output / "finite_size_scaling.json"
    prior_summary = (json.loads(prior_summary_path.read_text())
                     if args.reuse_existing and prior_summary_path.exists() else {})
    can_reuse_model = prior_summary.get("model_terms") == model_terms
    prior_times = {int(record["L"]): record.get("diagonalization_seconds")
                   for record in prior_summary.get("sizes", [])}
    records = []
    for L in sizes:
        spectrum_path = output / f"{args.model}_L{L}_spectrum.npz"
        values = None
        if args.reuse_existing and can_reuse_model and spectrum_path.exists():
            try:
                with np.load(spectrum_path) as saved:
                    matches = (int(saved["L"]) == int(L)
                               and str(saved["model"].item()) == args.model
                               and saved["energy"].size == int(L) ** 2)
                    if matches:
                        values = np.asarray(saved["energy"], dtype=np.complex128)
            except (KeyError, ValueError, OSError):
                values = None
        reused = values is not None
        if reused:
            elapsed = prior_times.get(int(L))
            elapsed = float(elapsed) if elapsed is not None else None
        else:
            t0 = time.perf_counter()
            values = eigvals(build_obc_hamiltonian(model, int(L)), check_finite=False, overwrite_a=True)
            elapsed = time.perf_counter() - t0
            np.savez_compressed(spectrum_path, energy=values, L=np.int64(L), model=args.model)
        # Sampled Sigma_infty -> Sigma_L directed coverage error.
        from_limit = nearest_distances(reference, values)
        records.append({"L": int(L), "N_L": int(values.size),
                        "delta_coverage": float(np.max(from_limit)),
                        "diagonalization_seconds": elapsed,
                        "spectrum_reused": reused})
        elapsed_label = "reused" if reused else f"{elapsed:.2f}s"
        print(f"{args.model} L={L:>3} N={values.size:>5} "
              f"coverage={np.max(from_limit):.6g} diagonalization={elapsed_label}", flush=True)

    fits = {"delta_coverage": fit_power_law(
        sizes, np.asarray([r["delta_coverage"] for r in records]), args.fit_from)}
    summary = {"model": args.model, "boundary_conditions": "open square, L by L sites",
               "hamiltonian": "H[r,r+(dx,dy)] += TERMS[(dx,dy)] when both sites are inside",
               "reference": reference_info,
               "model_terms": model_terms,
               "reference_sampling_note": "RootGap grid inside points approximate Sigma_infty; delta_coverage is the directed distance from this sampled reference cloud to the finite-size eigenvalue set, not the symmetric Hausdorff distance.",
               "metric_note": "delta_coverage is the largest nearest-eigenvalue distance over sampled RootGap inside energies.",
               "sizes": records, "power_law_fits": fits}
    (output / "finite_size_scaling.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output / "finite_size_scaling.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    plot_scaling(args.model, output, sizes, records, fits, args.fit_from)
    print(f"Wrote results to {output}")


if __name__ == "__main__":
    main()
