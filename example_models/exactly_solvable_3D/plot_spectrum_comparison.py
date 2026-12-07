"""Plot RootGap3D classifications alongside the exact finite analytical energies."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from reproduction_paths import exact_3d_dir  # noqa: E402
from model import reference_membership  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, nargs="?", default=exact_3d_dir())
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    data = np.load(args.run_directory / "exactly_solvable_3D_rootgap_spectrum.npz")
    real, imag = data["real"], data["imag"]
    status = data["status"].reshape(len(imag), len(real))
    values = np.where(status == "outside", 0, np.where(status == "inside", 1, 2))
    inside = values == 1
    # The saved RootGap classification is a 201 x 161 grid. Render its support
    # from an interpolated signed-distance field so the boundary is not drawn
    # as visibly stair-stepped grid cells. This only smooths the display; the
    # saved classifications and the analytical energies remain unchanged.
    signed_distance = distance_transform_edt(inside) - distance_transform_edt(~inside)
    display_field = zoom(gaussian_filter(signed_distance.astype(float), 0.8),
                         6, order=3)
    display_real = np.linspace(real[0], real[-1], display_field.shape[1])
    display_imag = np.linspace(imag[0], imag[-1], display_field.shape[0])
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

    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.contourf(display_real, display_imag, display_field,
                levels=[0, float(np.nanmax(display_field)) + 1e-9],
                colors=["#6F9FCB"], antialiased=True, zorder=0)
    unresolved = values == 2
    if np.any(unresolved):
        unresolved_grid = np.ma.masked_where(~unresolved, np.ones_like(values, dtype=float))
        ax.pcolormesh(real, imag, unresolved_grid, shading="nearest", rasterized=True,
                      cmap=ListedColormap(["#e6ad39"]), vmin=0, vmax=1, zorder=1)
    # Keep the analytical points vector-based in PDF and render the PNG at
    # high DPI. Rasterizing this dense cloud at the default artist resolution
    # made the orange points look blocky even when the blue support was smooth.
    ax.scatter(exact.real, exact.imag, s=2.2, c="#C65D00", alpha=.9,
               edgecolors="none", zorder=3)
    ax.set(xlim=(-2.4, 2.4), ylim=(-.9, .9), xlabel=r"$\mathrm{Re}\,E$",
           ylabel=r"$\mathrm{Im}\,E$")
    ax.xaxis.label.set_size(16)
    ax.yaxis.label.set_size(16)
    ax.set_box_aspect(1)
    ax.set_xticks([-2, -1, 0, 1, 2])
    ax.set_yticks([-.8, -.4, 0, .4, .8])
    ax.tick_params(direction="in", top=True, right=True, labelsize=13)
    fig.subplots_adjust(left=.17, right=.97, bottom=.15, top=.89)
    fig.suptitle("3D exactly solvable model", x=.57, y=.97, fontsize=19)
    output = args.output or args.run_directory / "spectrum_comparison.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=1200)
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
