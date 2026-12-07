"""Plot RootGap3D classifications alongside the exact finite analytical energies."""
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
from model import reference_membership  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, nargs="?", default=exact_3d_dir())
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    data = np.load(args.run_directory / "results.npz")
    real, imag = data["real"], data["imag"]
    status = data["status"].reshape(len(imag), len(real))
    values = np.where(status == "outside", 0, np.where(status == "inside", 1, 2))
    analytical_path = args.run_directory / "analytical_bulk_N26.npz"
    exact = np.load(analytical_path)["energy"]
    reference_inside = reference_membership(real[None, :] + 1j * imag[:, None]).ravel()
    predicted_inside = status.ravel() == "inside"
    unresolved = status.ravel() == "unresolved"
    comparison = {
        "continuum_reference": "exact E^2 rectangle from example_models/exactly_solvable_3D/model.py",
        "rootgap_grid_shape": [len(imag), len(real)],
        "rootgap_energy_count": int(status.size),
        "rootgap_status_counts": {name: int(np.count_nonzero(status == name))
                                  for name in np.unique(status)},
        "reference_inside_count": int(reference_inside.sum()),
        "agreement_count": int(np.count_nonzero((predicted_inside == reference_inside) & ~unresolved)),
        "disagreement_count": int(np.count_nonzero((predicted_inside != reference_inside) & ~unresolved)),
        "false_inside_count": int(np.count_nonzero(predicted_inside & ~reference_inside)),
        "false_outside_count": int(np.count_nonzero(~predicted_inside & reference_inside & ~unresolved)),
        "unresolved_count": int(unresolved.sum()),
        "finite_analytical_energy_count": int(exact.size),
        "finite_analytical_size_per_direction": 26,
    }

    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.pcolormesh(real, imag, values, shading="nearest", rasterized=True,
                  cmap=ListedColormap(["white", "#b9d8fa", "#e6ad39"]),
                  norm=BoundaryNorm([-.5, .5, 1.5, 2.5], 3), zorder=0)
    inside = np.ma.masked_where(values == 2, (values == 1).astype(float))
    if np.any(values == 1) and np.any(values == 0):
        ax.contour(real, imag, inside, levels=[.5], colors=["#1468b3"], linewidths=1, zorder=2)
    ax.scatter(exact.real, exact.imag, s=1.4, c="#666666", alpha=.55,
               edgecolors="none", rasterized=True, zorder=3)
    ax.axhline(0, color="#cccccc", lw=.6, zorder=1)
    ax.axvline(0, color="#cccccc", lw=.6, zorder=1)
    ax.set(xlim=(-2.4, 2.4), ylim=(-.9, .9), xlabel=r"$\mathrm{Re}\,E$",
           ylabel=r"$\mathrm{Im}\,E$", title="3D cubic model: dispersive OBC bulk spectrum")
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-.8, -.4, 0, .4, .8])
    ax.tick_params(direction="in", top=True, right=True)
    handles = [Patch(facecolor="#b9d8fa", edgecolor="#1468b3", label="RootGap3D support (GPU)"),
               Line2D([], [], marker="o", linestyle="none", color="#666666", markersize=3,
                      label=r"Analytical bulk energies ($N=26$)")]
    if np.any(values == 2):
        handles.append(Patch(facecolor="#e6ad39", label="Unresolved"))
    ax.legend(handles=handles, loc="upper center", fontsize=9, framealpha=.96)
    fig.tight_layout()
    output = args.output or args.run_directory / "spectrum_comparison.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=300)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)
    (args.run_directory / "comparison_summary.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps({"output": str(output.with_suffix('.png')),
                      "pdf_output": str(output.with_suffix('.pdf')),
                      "analytical_point_count": int(exact.size),
                      "grid_shape": [len(imag), len(real)],
                      "inside": int(np.count_nonzero(status == "inside")),
                      "outside": int(np.count_nonzero(status == "outside")),
                      "unresolved": int(np.count_nonzero(status == "unresolved")),
                      "reference_comparison": comparison}, indent=2))


if __name__ == "__main__":
    main()
