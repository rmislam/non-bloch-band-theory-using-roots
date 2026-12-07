"""CPU entry point for the shared fixed-grid 3D RootGap implementation."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))

from implementations.rootgap.d3.common import (  # noqa: E402
    GAP_THRESHOLD,
    RootGap3D as _RootGap3D,
)


class RootGap3D(_RootGap3D):
    """3D RootGap configured for the JAX CPU backend."""

    def __init__(self, terms, **kwargs):
        super().__init__(terms, backend="cpu", **kwargs)


__all__ = ["GAP_THRESHOLD", "RootGap3D"]
