#!/usr/bin/env python3
"""Run all four CPU/GPU RootGap/Ronkin variants on the ten clean 10x10 grids.

Example from the repository root:
    python speed_benchmark/run_full_benchmark.py

The per-runner files are temporary. The output directory receives exactly two
JSON result files: timings.json and disagreements.json. No JSONL is written.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from reproduction_paths import speed_benchmark_dir

OUT_DEFAULT = speed_benchmark_dir()


def read_record(path: Path, expected_energies: int) -> dict:
    record = json.loads(path.read_text())
    if len(record.get("energy_results", [])) != expected_energies:
        raise RuntimeError(f"Expected {expected_energies} results in {path}")
    return record


def label(record: dict, method: str, row: dict) -> str:
    status = row.get("status")
    if status == "unresolved" or row.get("unresolved") is True:
        return "unresolved"
    if method == "rootgap":
        if status in ("inside", "outside"):
            return status
        if not row.get("valid", True):
            return "unresolved"
        raise RuntimeError(f"Unrecognized RootGap status in {record['model_id']}: {row}")
    if status in ("inside", "outside"):
        return status
    if row.get("inside") is True:
        return "inside"
    if row.get("inside") is False:
        return "outside"
    raise RuntimeError(f"Unrecognized Ronkin status in {record['model_id']}: {row}")


def energy_value(row: dict) -> dict:
    value = row["energy"]
    return {"real": float(value["real"]), "imag": float(value["imag"])}


def compare(labels: dict[str, list[str]], rows: list[dict], left: str, right: str) -> dict:
    points = []
    unresolved_pairs = 0
    for index, (a, b) in enumerate(zip(labels[left], labels[right])):
        if a == "unresolved" or b == "unresolved":
            unresolved_pairs += 1
        if a != b:
            points.append({"index": index, "energy": energy_value(rows[index]),
                           left: a, right: b})
    resolved_disagreements = sum(
        labels[left][i] != labels[right][i]
        and labels[left][i] != "unresolved"
        and labels[right][i] != "unresolved"
        for i in range(len(rows))
    )
    return {"label_difference_count": len(points),
            "resolved_disagreement_count": int(resolved_disagreements),
            "points": points,
            "points_involving_unresolved": unresolved_pairs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-file", type=Path, default=None,
                        help="Optional custom JSON grid; otherwise use the clean grid source settings.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.grid_file is not None and args.output_dir is None:
        parser.error("custom benchmark grids require --output-dir to preserve canonical results")
    if args.grid_file is None:
        from literature_models.grid_settings import build_grid_record
        grid = build_grid_record()
        grid_source = "speed_benchmark/literature_models/grid_settings.py"
        grid_path = None
    else:
        grid_path = args.grid_file.resolve()
        grid = json.loads(grid_path.read_text())
        try:
            grid_source = str(grid_path.relative_to(ROOT))
        except ValueError:
            grid_source = str(grid_path)
    models = grid["models"]
    if len(models) != 10 or any(m["energy_count"] != 100 for m in models.values()):
        raise SystemExit("Expected exactly ten models with 100 energies each")
    for model_id, spec in models.items():
        if len(spec["energies_re_major_im_minor"]) != 100:
            raise SystemExit(f"Grid {model_id} does not contain exactly 100 energies")

    output_dir = args.output_dir.resolve() if args.output_dir else OUT_DEFAULT
    output_dir.mkdir(parents=True, exist_ok=True)
    started_all = time.perf_counter()
    runner_records: dict[tuple[str, str, str], dict] = {}
    invocation_summary = []

    with tempfile.TemporaryDirectory(prefix="literature_benchmark_") as temporary:
        temp_root = Path(temporary)
        if grid_path is None:
            grid_path = temp_root / "generated_grid.json"
            grid_path.write_text(json.dumps(grid, indent=2) + "\n")
        for dimension in ("2d", "3d"):
            runner = HERE / "runners" / f"run_{dimension}_benchmark.py"
            model_ids = [model_id for model_id in models if model_id.startswith("D2-" if dimension == "2d" else "D3-")]
            for backend in ("cpu", "gpu"):
                result_root = temp_root / f"{dimension}_{backend}"
                for model_id in model_ids:
                    # Give each model a fresh process. This releases compiled
                    # JAX executables and GPU allocations between models while
                    # preserving the exact same shared solver, grid, settings,
                    # and canonical aggregate output path.
                    command = [sys.executable, str(runner), "--backend", backend,
                               "--models", model_id, "--grid-file", str(grid_path),
                               "--output-dir", str(result_root)]
                    print(json.dumps({"event": "run_start", "dimension": dimension,
                                      "backend": backend, "model": model_id}), flush=True)
                    start = time.perf_counter()
                    subprocess.run(command, cwd=ROOT, check=True)
                    wall = time.perf_counter() - start
                    invocation_summary.append({"dimension": dimension, "backend": backend,
                                               "model": model_id, "wall_seconds": wall})
                    for method in ("rootgap", "ronkin"):
                        suffix = "cpu" if backend == "cpu" else "gpu"
                        file = result_root / method / f"{model_id}_{method}_{suffix}.json"
                        runner_records[(model_id, method, backend)] = read_record(file, 100)
                    print(json.dumps({"event": "run_done", "dimension": dimension,
                                      "backend": backend, "model": model_id,
                                      "runner_wall_seconds": wall}), flush=True)

    expected_records = 10 * 2 * 2
    if len(runner_records) != expected_records:
        raise RuntimeError(f"Collected {len(runner_records)} of {expected_records} solver records")

    timing_models = []
    disagreement_models = []
    aggregate_times: dict[str, dict[str, float]] = {}
    comparison_totals: dict[str, int] = {}
    total_unresolved = {key: 0 for key in ("cpu_rootgap", "gpu_rootgap", "cpu_ronkin", "gpu_ronkin")}

    for model_id, spec in models.items():
        dimension = "2d" if model_id.startswith("D2-") else "3d"
        model_timing = {
            "model_id": model_id,
            "dimension": dimension,
            "energy_count": 100,
            "grid": {"center": spec["center"], "spacing": {
                "real": spec["re_spacing"], "imag": spec["im_spacing"]},
                "real_bounds": [spec["re_axis"][0], spec["re_axis"][-1]],
                "imag_bounds": [spec["im_axis"][0], spec["im_axis"][-1]]},
            "solvers": {},
        }
        model_labels: dict[str, list[str]] = {}
        point_rows: list[dict] | None = None
        inside_counts = {}
        for backend in ("cpu", "gpu"):
            for method in ("rootgap", "ronkin"):
                record = runner_records[(model_id, method, backend)]
                rows = record["energy_results"]
                if point_rows is None:
                    point_rows = rows
                elif [energy_value(r) for r in point_rows] != [energy_value(r) for r in rows]:
                    raise RuntimeError(f"Inconsistent energy ordering for {model_id}")
                key = f"{backend}_{method}"
                labels = [label(record, method, row) for row in rows]
                model_labels[key] = labels
                unresolved_indices = [i for i, value in enumerate(labels) if value == "unresolved"]
                total_unresolved[key] += len(unresolved_indices)
                inside_counts[key] = sum(value == "inside" for value in labels)
                model_timing["solvers"][key] = {
                    "device": record.get("device"),
                    "warmup_seconds": record["warmup_seconds"],
                    "scan_seconds": record["elapsed_seconds"],
                    "total_seconds": record["total_seconds"],
                    "settings": record.get("settings", {}),
                    "inside_count": inside_counts[key],
                    "outside_count": sum(value == "outside" for value in labels),
                    "unresolved_count": len(unresolved_indices),
                    "unresolved_indices": unresolved_indices,
                }
                aggregate_key = f"{dimension}_{key}"
                total = aggregate_times.setdefault(aggregate_key, {
                    "warmup_seconds": 0.0, "scan_seconds": 0.0, "total_seconds": 0.0})
                total["warmup_seconds"] += record["warmup_seconds"]
                total["scan_seconds"] += record["elapsed_seconds"]
                total["total_seconds"] += record["total_seconds"]
        model_timing["inside_counts"] = inside_counts
        timing_models.append(model_timing)

        assert point_rows is not None
        pairs = {
            "cpu_rootgap_vs_ronkin": ("cpu_rootgap", "cpu_ronkin"),
            "gpu_rootgap_vs_ronkin": ("gpu_rootgap", "gpu_ronkin"),
            "rootgap_cpu_vs_gpu": ("cpu_rootgap", "gpu_rootgap"),
            "ronkin_cpu_vs_gpu": ("cpu_ronkin", "gpu_ronkin"),
        }
        pair_results = {}
        for name, (left, right) in pairs.items():
            result = compare(model_labels, point_rows, left, right)
            pair_results[name] = result
            comparison_totals[name] = comparison_totals.get(name, 0) + result["label_difference_count"]

        unresolved_points = []
        for key, labels in model_labels.items():
            for index, value in enumerate(labels):
                if value == "unresolved":
                    unresolved_points.append({"index": index, "energy": energy_value(point_rows[index]),
                                              "solver": key})
        any_disagreement = []
        for index in range(len(point_rows)):
            values = {key: labels[index] for key, labels in model_labels.items()}
            if len(set(values.values())) > 1:
                any_disagreement.append({"index": index, "energy": energy_value(point_rows[index]),
                                         "classifications": values})
        disagreement_models.append({
            "model_id": model_id,
            "dimension": dimension,
            "energy_count": 100,
            "inside_counts": inside_counts,
            "pairwise_comparisons": pair_results,
            "unresolved_count": len(unresolved_points),
            "unresolved_points": unresolved_points,
            "points_with_any_label_difference": any_disagreement,
        })

    wall_total = time.perf_counter() - started_all
    timings = {
        "schema_version": 1,
        "benchmark": "ten-model literature speed benchmark",
        "grid_name": grid["grid_name"],
        "grid_file": grid_source,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_count": 10,
        "energies_per_model": 100,
        "unique_energy_count": 1000,
        "solver_energy_evaluations": 4000,
        "3d_rootgap_resolution": {"radius_count_per_axis": 64,
                                   "phase_count_per_transverse_axis": 64,
                                   "log_radius_window": [-4.0, 1.0]},
        "3d_ronkin_resolution": {"phase_sides_global_opt_cert": [64, 128, 2048],
                                  "mu_grid_side": 12,
                                  "mu_window": [-4.0, 1.0],
                                  "flatness_tolerance": 1e-10},
        "timing_convention": "warmup/setup, scan, and their sum are reported per model; each scan evaluates the same 100 energies.",
        "invocation_wall_seconds": invocation_summary,
        "aggregate_solver_timings": aggregate_times,
        "models": timing_models,
        "end_to_end_wall_seconds": wall_total,
    }
    disagreements = {
        "schema_version": 1,
        "benchmark": "ten-model literature speed benchmark",
        "grid_name": grid["grid_name"],
        "grid_file": grid_source,
        "generated_at_utc": timings["generated_at_utc"],
        "unique_energy_count": 1000,
        "classification_labels": ["inside", "outside", "unresolved"],
        "comparison_totals": comparison_totals,
        "unresolved_totals_by_solver": total_unresolved,
        "models": disagreement_models,
    }
    for filename, payload in (("timings.json", timings), ("disagreements.json", disagreements)):
        target = output_dir / filename
        temporary_file = target.with_suffix(".json.tmp")
        temporary_file.write_text(json.dumps(payload, indent=2) + "\n")
        temporary_file.replace(target)
    print(json.dumps({"event": "complete", "output_dir": str(output_dir),
                      "timings": str(output_dir / "timings.json"),
                      "disagreements": str(output_dir / "disagreements.json"),
                      "end_to_end_wall_seconds": wall_total,
                      "comparison_totals": comparison_totals,
                      "unresolved_totals_by_solver": total_unresolved}, indent=2), flush=True)


if __name__ == "__main__":
    main()
