"""Default uniform 10x10 Cartesian literature benchmark energy grids."""
from decimal import Decimal

GRID_NAME = "uniform_10model_d205_interior_d305_balanced"
# D2-05 uses a compact common-inside patch. D3-05 uses a balanced grid.
GRID_SETTINGS = {
    "D2-01": {"center_re": 2.0, "center_im": 0.0, "re_spacing": 0.373, "im_spacing": 0.0747},
    "D2-02": {"center_re": 0.0, "center_im": 0.0, "re_spacing": 0.42, "im_spacing": 0.0754},
    "D2-03": {"center_re": 1.49, "center_im": 0.0, "re_spacing": 0.735, "im_spacing": 0.235},
    "D2-04": {"center_re": 0.0, "center_im": 0.0, "re_spacing": 0.4, "im_spacing": 0.354},
    "D2-05": {"center_re": 0.682, "center_im": 0.012, "re_spacing": 0.0015, "im_spacing": 0.00012},
    "D3-01": {"center_re": 0.0, "center_im": 0.0072, "re_spacing": 2.5, "im_spacing": 0.0002},
    "D3-02": {"center_re": 0.75, "center_im": 0.475, "re_spacing": 1.5, "im_spacing": 0.0002},
    "D3-03": {"center_re": 0.0, "center_im": 0.0, "re_spacing": 1.1, "im_spacing": 0.27},
    "D3-04": {"center_re": 0.127, "center_im": 0.0168, "re_spacing": 1.41, "im_spacing": 0.187},
    "D3-05": {"center_re": 0.0, "center_im": 0.0, "re_spacing": 0.8, "im_spacing": 0.05},
}


def build_grid_record():
    models = {}
    offsets = [Decimal(i) - Decimal("4.5") for i in range(10)]
    for model_id, setting in GRID_SETTINGS.items():
        cr, ci = Decimal(str(setting["center_re"])), Decimal(str(setting["center_im"]))
        dr, di = Decimal(str(setting["re_spacing"])), Decimal(str(setting["im_spacing"]))
        re_axis = [float(cr + x * dr) for x in offsets]
        im_axis = [float(ci + y * di) for y in offsets]
        energies = [{"real": x, "imag": y} for x in re_axis for y in im_axis]
        models[model_id] = {
            "center": {"re": float(cr), "im": float(ci)},
            "halfwidth": {"re": float(dr * Decimal("4.5")),
                          "im": float(di * Decimal("4.5"))},
            "re_axis": re_axis,
            "im_axis": im_axis,
            "re_spacing": float(dr),
            "im_spacing": float(di),
            "energy_count": len(energies),
            "energies_re_major_im_minor": energies,
            "grid_type": "uniform Cartesian 10x10",
            "pbc_bound_definition": "Uniform centered Cartesian energy grid; 10 points per axis.",
        }
    return {
        "grid_name": GRID_NAME,
        "construction": "Uniform centered 10x10 Cartesian grid per model.",
        "models": models,
    }
