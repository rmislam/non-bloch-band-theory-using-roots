"""Render a filled OBC spectrum from single-pass fixed-grid classifications."""
from pathlib import Path
import argparse
import sys
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, zoom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduction_paths import spectrum_data_path, spectrum_dir  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("data", nargs="?", type=Path,
                    help="Spectrum NPZ; omit with --model to use canonical results")
parser.add_argument("output_stem", nargs="?", type=Path,
                    help="Output filename stem; omit with --model for spectrum.png")
parser.add_argument("--model", choices=("short_range", "long_range"))
parser.add_argument("--method", choices=("rootgap", "ronkin"), default="rootgap")
parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
args = parser.parse_args()
if args.data is None:
    if args.model is None or args.output_stem is not None:
        parser.error("use --model [--method] [--backend] or provide both positional paths")
    data_path = spectrum_data_path(args.model, args.method, args.backend)
    output_stem = spectrum_dir(args.model, args.method, args.backend) / "spectrum"
else:
    if args.output_stem is None:
        parser.error("both positional data and output_stem paths are required")
    data_path, output_stem = args.data, args.output_stem
data = np.load(data_path)
if "real" in data.files and "imag" in data.files:
    real, imag = data["real"], data["imag"]
elif "energy" in data.files:
    energy = np.asarray(data["energy"])
    real, imag = np.unique(energy.real), np.unique(energy.imag)
    expected = (real[None, :] + 1j * imag[:, None]).ravel()
    if not np.array_equal(energy, expected):
        raise ValueError("Energy array is not a row-major rectangular Re/Im grid")
else:
    raise KeyError("NPZ needs 'real'/'imag' axes or a rectangular 'energy' array")
if "inside" in data.files:
    inside = np.asarray(data["inside"], dtype=bool)
elif "status" in data.files:
    status = np.asarray(data["status"])
    if np.any(status == 2):
        raise ValueError("Root-gap data contains unresolved energies; refusing to plot them as inside/outside")
    inside = status == 1
else:
    raise KeyError("NPZ needs either an 'inside' mask or a fixed-grid 'status' array")
inside = inside.reshape(len(imag), len(real))
signed = distance_transform_edt(inside) - distance_transform_edt(~inside)
field = zoom(gaussian_filter(signed.astype(float), .9), 3, order=3)
x = np.linspace(real[0], real[-1], field.shape[1])
y = np.linspace(imag[0], imag[-1], field.shape[0])
fig, ax = plt.subplots(figsize=(5.2, 5.2))
ax.contourf(x, y, field, levels=[0, np.inf], colors=["#6F9FCB"], antialiased=True)
ax.set_xlim(-3, 7)
ax.set_ylim(-.5, .5)
ax.set_box_aspect(1)
ax.set_xlabel(r"$\mathrm{Re}\,E$", fontsize=16)
ax.set_ylabel(r"$\mathrm{Im}\,E$", fontsize=16)
ax.set_xticks([-2, 0, 2, 4, 6])
ax.set_yticks([-.4, -.2, 0, .2, .4])
ax.xaxis.set_minor_locator(MultipleLocator(1))
ax.yaxis.set_minor_locator(MultipleLocator(.1))
ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=13)
fig.subplots_adjust(left=.17, right=.97, bottom=.15, top=.89)
if args.model is not None:
    titles = {"short_range": "2D short-range model",
              "long_range": "2D long-range model"}
    fig.suptitle(titles[args.model], x=.57, y=.97, fontsize=19)
output_stem.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output_stem.with_suffix(".png"), dpi=600)
fig.savefig(output_stem.with_suffix(".pdf"))
plt.close(fig)
