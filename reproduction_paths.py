"""Canonical, stable locations for generated reproduction artifacts."""
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = REPOSITORY_ROOT / "results"
EXACTLY_SOLVABLE_3D = "exactly_solvable_3D"


def spectrum_dir(model: str, method: str, backend: str = "gpu") -> Path:
    if method not in {"rootgap", "ronkin"}:
        raise ValueError(f"Unknown spectrum method: {method}")
    if backend not in {"cpu", "gpu"}:
        raise ValueError(f"Unknown backend: {backend}")
    return RESULTS_ROOT / "spectra" / model / method / backend


def spectrum_data_path(model: str, method: str, backend: str = "gpu") -> Path:
    return spectrum_dir(model, method, backend) / f"{model}_{method}_spectrum.npz"


def spectrum_summary_path(model: str, method: str, backend: str = "gpu") -> Path:
    return spectrum_dir(model, method, backend) / f"{model}_{method}_summary.json"


def spectrum_plot_path(model: str, method: str, backend: str = "gpu") -> Path:
    return spectrum_dir(model, method, backend) / "spectrum.png"


def gbz_dir(model: str) -> Path:
    return RESULTS_ROOT / "gbz" / model / "root_count"


def exact_3d_dir() -> Path:
    return spectrum_dir(EXACTLY_SOLVABLE_3D, "rootgap", "gpu")


def speed_benchmark_dir(dimension: str | None = None,
                        backend: str | None = None) -> Path:
    path = RESULTS_ROOT / "speed_benchmark"
    if dimension is not None:
        if dimension not in {"2d", "3d"}:
            raise ValueError(f"Unknown benchmark dimension: {dimension}")
        path /= dimension
    if backend is not None:
        if backend not in {"cpu", "gpu"}:
            raise ValueError(f"Unknown backend: {backend}")
        path /= backend
    return path


def finite_size_dir(model: str) -> Path:
    return RESULTS_ROOT / "finite_size_scaling" / model
