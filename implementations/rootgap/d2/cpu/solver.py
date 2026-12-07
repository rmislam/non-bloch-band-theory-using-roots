"""One-energy-at-a-time CPU RootGap using the shared JAX fixed-grid kernel."""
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
REAL_GRID=(-2.8,6.8,.05)
IMAG_GRID=(-.85,.85,.005)


class CPUFixedGridRootGap:
    """Fixed-grid classifier using JAX's CPU backend, one energy per call."""
    def __init__(self, terms, radius_count=RADIUS_COUNT, phase_count=PHASE_COUNT,
                 window=WINDOW, shifts=PHASE_SHIFTS, tolerance=ROOT_TOLERANCE,
                 threshold=GAP_THRESHOLD):
        self.core=FixedGridRootGap(terms,2,"cpu",radius_count,phase_count,
                                   (-window,window),shifts,threshold,tolerance)
        self.device=self.core.device

    def __call__(self, energy):
        return self.core.score_one(energy)

    def warmup(self, energy=.37+.61j):
        return self(energy)


def make_energy_grid():
    real=np.round(np.arange(REAL_GRID[0],REAL_GRID[1]+REAL_GRID[2]*.01,REAL_GRID[2]),10)
    imag=np.round(np.arange(IMAG_GRID[0],IMAG_GRID[1]+IMAG_GRID[2]*.01,IMAG_GRID[2]),10)
    return real,imag,(real[None,:]+1j*imag[:,None]).ravel()
