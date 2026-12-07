"""GPU entry point for the shared fixed-grid 3D Ronkin implementation."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from implementations.ronkin.d3.common import Ronkin as _Ronkin  # noqa: E402


class Ronkin(_Ronkin):
    """3D Ronkin configured for the JAX GPU backend."""

    def __init__(self, terms, **kwargs):
        super().__init__(terms, 3, backend="gpu", **kwargs)


__all__ = ["Ronkin"]
