"""Batched fixed-grid RootGap using the shared JAX GPU kernel."""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "core"))
from fixed_grid import FixedGridRootGap

RADIUS_COUNT=513
PHASE_COUNT=64
WINDOW=.75
PHASE_SHIFTS=(.5,)
ROOT_TOLERANCE=1e-10
GAP_THRESHOLD=.0016


class BatchedFixedGridRootGap:
    """JAX CUDA scorer; energy batches are streamed through a fixed-grid map."""
    def __init__(self, terms, radius_count=RADIUS_COUNT, phase_count=PHASE_COUNT, window=WINDOW,
                 shifts=PHASE_SHIFTS, tolerance=ROOT_TOLERANCE, batch_size=1024,
                 threshold=GAP_THRESHOLD, radius_window=None):
        self.batch_size=int(batch_size)
        if self.batch_size<1:
            raise ValueError("batch_size must be positive")
        if radius_count<3 or phase_count<8 or window<=0:
            raise ValueError("invalid fixed-grid settings")
        radius_window = tuple(map(float, radius_window)) if radius_window is not None else (-window,window)
        if len(radius_window)!=2 or radius_window[0]>=radius_window[1]:
            raise ValueError("radius_window must be an increasing (low, high) pair")
        self.core=FixedGridRootGap(terms,2,"gpu",radius_count,phase_count,
                                   radius_window,shifts,threshold,tolerance)
        self.device=self.core.device
        self.jax=self.core.jax
        self.radius_count=int(radius_count);self.phase_count=int(phase_count)
        self.window=float(window);self.shifts=tuple(shifts);self.tolerance=float(tolerance)
        self.radius_window=radius_window

    def __call__(self, energies):
        host=np.ascontiguousarray(np.asarray(energies,dtype=np.complex128).reshape(-1))
        if len(host)<1 or len(host)>self.batch_size:
            raise ValueError("energy batch is outside configured capacity")
        return self.core.score_batch(host)

    def warmup(self, energy=.37+.61j):
        return self(np.full(self.batch_size,energy,np.complex128))
