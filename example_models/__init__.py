"""Reference Hamiltonians used by the OBC and GBZ implementations."""

from importlib import import_module

MODEL_IDS_2D = ("short_range", "long_range")


def load_2d_model(name):
    """Load a canonical 2D example model module by its short identifier."""
    if name not in MODEL_IDS_2D:
        raise ValueError(f"unknown 2D example model {name!r}; choose from {MODEL_IDS_2D}")
    return import_module(f"example_models.{name}.model")


def load_2d_terms(name):
    """Return a fresh coefficient dictionary for a canonical 2D model."""
    return dict(load_2d_model(name).TERMS)
