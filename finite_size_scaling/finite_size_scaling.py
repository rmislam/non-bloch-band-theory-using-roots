#!/usr/bin/env python3
"""Finite square and disk OBC spectra and distances to a sampled RootGap spectrum."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
from functools import partial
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


GEOMETRIES = {
    "clean_square": ("Clean square", "0.45"),
    "disordered_square": ("Square with boundary disorder", "#d62728"),
    "clean_disk": ("Clean disk", "#1f77b4"),
}
REALIZATIONS = 10


def site_mask(L: int, geometry: str) -> np.ndarray:
    if geometry == "clean_disk":
        x, y = np.indices((L, L))
        return (2*x - L + 1)**2 + (2*y - L + 1)**2 <= L**2
    return np.ones((L, L), dtype=bool)


def build_obc_hamiltonian(model, L: int, geometry: str = "clean_square") -> np.ndarray:
    """Build H_{r,r+delta}=t_delta on the selected open sample."""
    if L < 2:
        raise ValueError("L must be at least 2")
    sites = site_mask(L, geometry)
    dim = int(sites.sum())
    index = np.full((L, L), -1)
    index[sites] = np.arange(dim)
    H = np.zeros((dim, dim), dtype=np.complex128)
    for (dx, dy), amplitude in model.TERMS.items():
        x0, x1 = max(0, -dx), min(L, L - dx)
        y0, y1 = max(0, -dy), min(L, L - dy)
        if x0 >= x1 or y0 >= y1:
            continue
        x, y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1), indexing="ij")
        source = index[x, y]
        target = index[x + dx, y + dy]
        keep = (source >= 0) & (target >= 0)
        H[source[keep], target[keep]] += amplitude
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


def write_results(model: str, output: Path, summary: dict, fit_from: int) -> None:
    records = summary["sizes"]
    fits = {}
    groups = {"square": ("disordered_square",), "disk": ("clean_disk",)}
    if all(row.get("geometry", "clean_square") == "clean_square" for row in records):
        groups["square"] = ("clean_square",)
    for geometry in GEOMETRIES:
        rows = [r for r in records if r.get("geometry", "clean_square") == geometry]
        if rows:
            fits[geometry] = fit_power_law(
                np.asarray([r["L"] for r in rows]),
                np.asarray([r["delta_coverage"] for r in rows]), fit_from)
    for shape, geometries in groups.items():
        fig, ax = plt.subplots(figsize=(6.2, 4.4), layout="constrained")
        curves = []
        for geometry in geometries:
            _, color = GEOMETRIES[geometry]
            rows = [r for r in records if r.get("geometry", "clean_square") == geometry]
            if not rows:
                continue
            sizes = np.asarray([r["L"] for r in rows])
            coverage = np.asarray([r["delta_coverage"] for r in rows])
            ax.plot(1 / sizes, coverage, "o", color=color, zorder=3)
            fit = fits[geometry]
            if fit["alpha"] is not None:
                curves.append(fit)
        ax.set_xlabel(r"$1/L$", fontsize=16)
        ax.set_ylabel(r"$\Delta_{\rm coverage}$", fontsize=16)
        if {row["L"] for row in records} == set(DEFAULT_SIZES):
            ax.set_xlim(0, 0.11)
            ax.set_ylim(0, 0.45)
        else:
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
        model_title = {"short_range": "2D NN model", "long_range": "2D NNN model"}[model]
        geometry_title = {
            "clean_square": "clean square",
            "disordered_square": "disordered square",
            "clean_disk": "clean disk",
        }[geometries[0]]
        ax.set_title(f"{model_title} ({geometry_title})")
        if not ax.has_data():
            plt.close(fig)
            continue
        left, right = ax.get_xlim()
        ax.set_xlim(left, right)
        for fit in curves:
            x = np.linspace(left, right, 300)
            if left == 0 and fit["alpha"] < 0:
                x = x[1:]
            ax.plot(x, fit["prefactor"] * x ** fit["alpha"], "--", color="black")
        fig.savefig(output / f"finite_size_scaling_{shape}.png", dpi=220)
        fig.savefig(output / f"finite_size_scaling_{shape}.pdf")
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.2, 4.4), layout="constrained")
    combined_styles = {
        "disordered_square": ("Disordered square", "#d62728"),
        "clean_disk": ("Clean disk", "#1f77b4"),
    }
    for geometry, (label, color) in combined_styles.items():
        rows = [r for r in records if r.get("geometry") == geometry]
        if not rows:
            continue
        sizes = np.asarray([r["L"] for r in rows])
        coverage = np.asarray([r["delta_coverage"] for r in rows])
        ax.plot(1 / sizes, coverage, "o", color=color, zorder=3, label=label)
        fit = fits[geometry]
        if fit["alpha"] is not None:
            x = np.linspace(0, 0.11, 300)
            ax.plot(x, fit["prefactor"] * x ** fit["alpha"], "--",
                    color=color, zorder=2)
    ax.set_xlabel(r"$1/L$", fontsize=16)
    ax.set_ylabel(r"$\Delta_{\rm coverage}$", fontsize=16)
    ax.set_xlim(0, 0.11)
    ax.set_ylim(0, 0.45)
    model_title = {"short_range": "2D NN model", "long_range": "2D NNN model"}[model]
    ax.set_title(model_title, fontsize=19)
    fig.savefig(output / "finite_size_scaling_combined.png", dpi=220)
    fig.savefig(output / "finite_size_scaling_combined.pdf")
    plt.close(fig)
    summary["power_law_fits"] = fits
    (output / "finite_size_scaling.json").write_text(json.dumps(summary, indent=2) + "\n")
    columns = list(dict.fromkeys(key for row in records for key in row
                                 if key != "realization_coverage"))
    with (output / "finite_size_scaling.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def read_spectrum(path: Path, metadata: str, shape: tuple[int, int]) -> np.ndarray | None:
    if not path.exists():
        return None
    try:
        with np.load(path) as saved:
            if saved["metadata"].item() == metadata:
                energy = saved["energy"]
                if energy.shape == shape and np.all(np.isfinite(energy)):
                    return energy
    except (ValueError, KeyError, OSError):
        pass
    return None


def diagonalize(potential: np.ndarray, *, model_name: str, L: int,
                geometry: str, boundary: np.ndarray) -> np.ndarray:
    H = build_obc_hamiltonian(load_2d_model(model_name), L, geometry)
    H[boundary, boundary] += potential
    return eigvals(H, check_finite=False, overwrite_a=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("short_range", "long_range"))
    parser.add_argument("--reference", type=Path, default=None,
                        help="Override the canonical GPU RootGap spectrum reference")
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    parser.add_argument("--fit-from", type=int, default=30, help="smallest L included in log-log fit")
    parser.add_argument("--disorder-seed", type=int, default=0)
    parser.add_argument("--disorder-half-width", type=float, default=0.5)
    parser.add_argument("--jobs", type=int, default=1, help="parallel disorder diagonalizations")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--plot-only", action="store_true",
                        help="regenerate plots from the existing canonical JSON without rerunning diagonalizations")
    parser.add_argument("--reuse-existing", action="store_true",
                        help="reuse saved eigenvalues when their Hamiltonian settings match; recompute coverage errors")
    args = parser.parse_args()
    if args.output_dir is None and (args.reference is not None
                                    or tuple(args.sizes) != DEFAULT_SIZES
                                    or args.fit_from != 30):
        parser.error("custom reference or fit settings require --output-dir to preserve canonical results")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.disorder_seed < 0:
        parser.error("--disorder-seed must be nonnegative")
    if not np.isfinite(args.disorder_half_width) or args.disorder_half_width <= 0:
        parser.error("--disorder-half-width must be finite and positive")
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
        for row in summary["sizes"]:
            if "delta_coverage" not in row:
                row["delta_coverage"] = row["delta_cov"]
        write_results(args.model, output, summary, args.fit_from)
        print(f"Regenerated plots from saved data in {output}")
        return

    model = load_2d_model(args.model)
    reference, reference_info = load_reference(reference_path)
    model_terms = {str(k): [float(complex(v).real), float(complex(v).imag)]
                   for k, v in model.TERMS.items()}
    disorder = {"seed": args.disorder_seed, "half_width": args.disorder_half_width,
                "realizations": REALIZATIONS, "distribution": "Independent real uniform shifts",
                "rng": "PCG64 with SeedSequence([seed, L, realization_index])"}
    rules = {
        "clean_square": "Axis-aligned L by L sites",
        "disordered_square": "Axis-aligned L by L sites with shifts on the outermost perimeter",
        "clean_disk": "Sites within radius L/2 of ((L-1)/2, (L-1)/2)",
    }
    records = []
    workers = ProcessPoolExecutor(max_workers=args.jobs) if args.jobs > 1 else nullcontext()
    with workers as executor:
        for L in map(int, sizes):
            for geometry in GEOMETRIES:
                boundary = np.empty(0, dtype=int)
                shifts = np.empty((1, 0))
                if geometry == "disordered_square":
                    x, y = np.indices((L, L))
                    boundary = np.flatnonzero((x == 0) | (y == 0) | (x == L-1) | (y == L-1))
                    width = args.disorder_half_width
                    shifts = np.asarray([
                        np.random.default_rng(np.random.SeedSequence([args.disorder_seed, L, i]))
                        .uniform(-width, width, boundary.size)
                        for i in range(REALIZATIONS)
                    ])

                count = int(site_mask(L, geometry).sum())
                metadata = json.dumps({
                    "model": args.model, "model_terms": model_terms, "geometry": geometry,
                    "site_rule": rules[geometry], "L": L,
                    "disorder": disorder if geometry == "disordered_square" else None,
                }, sort_keys=True)
                path = output / f"{args.model}_{geometry}_L{L}_spectrum.npz"
                energy = None
                if args.reuse_existing:
                    energy = read_spectrum(path, metadata, (len(shifts), count))
                reused = energy is not None
                elapsed = None
                if not reused:
                    start = time.perf_counter()
                    solve = partial(diagonalize, model_name=args.model, L=L,
                                    geometry=geometry, boundary=boundary)
                    if executor is not None and len(shifts) > 1:
                        energy = np.asarray(list(executor.map(solve, shifts)))
                    else:
                        energy = np.asarray([solve(shift) for shift in shifts])
                    elapsed = time.perf_counter() - start
                    temporary = path.with_suffix(".tmp.npz")
                    np.savez_compressed(temporary, energy=energy, metadata=metadata, L=L,
                                        model=args.model, geometry=geometry,
                                        boundary_indices=boundary, boundary_potentials=shifts)
                    temporary.replace(path)
                coverage = [float(nearest_distances(reference, values).max()) for values in energy]
                mean = float(np.mean(coverage))
                records.append({"geometry": geometry, "L": L, "N_L": count,
                                "realizations": len(coverage), "delta_coverage": mean,
                                "delta_coverage_std": float(np.std(coverage, ddof=1)) if len(coverage) > 1 else 0.0,
                                "realization_coverage": coverage, "diagonalization_seconds": elapsed,
                                "spectrum_reused": reused, "spectrum_file": path.name})
                print(f"{args.model} {geometry} L={L} N={count} coverage={mean:.6g}", flush=True)

    summary = {"model": args.model, "boundary_conditions": "Open in both spatial directions",
               "geometries": rules, "disorder": disorder, "reference": reference_info,
               "model_terms": model_terms, "sizes": records,
               "metric_note": "Largest nearest-eigenvalue distance over sampled RootGap inside energies, "
                              "computed separately per realization. The saved spread is the sample standard deviation."}
    write_results(args.model, output, summary, args.fit_from)
    print(f"Wrote results to {output}")


if __name__ == "__main__":
    main()
