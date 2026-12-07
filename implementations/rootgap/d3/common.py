"""Fixed-grid 3D RootGap using the shared JAX CPU/GPU polynomial kernels."""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from fixed_grid import FixedGridRootGap

RADIUS_COUNT=64
PHASE_COUNT=64
RADIUS_WINDOW=(-4.0,1.0)
PHASE_SHIFT=.5
ROOT_TOLERANCE=1e-10
GAP_THRESHOLD=.0016
GPU_ENERGY_BATCH_SIZE=100


class RootGap3D:
    """Fixed-grid RootGap3D classifier on JAX CPU or GPU."""
    def __init__(self,terms,backend="cpu",*,radius_count=RADIUS_COUNT,
                 phase_count=PHASE_COUNT,radius_window=RADIUS_WINDOW,
                 energy_batch_size=None):
        self.terms=terms
        self.backend=backend
        default_batch_size=GPU_ENERGY_BATCH_SIZE if backend=="gpu" else 1
        self.energy_batch_size=int(default_batch_size if energy_batch_size is None
                                   else energy_batch_size)
        if self.energy_batch_size<1:
            raise ValueError("energy_batch_size must be positive")
        self.radius_count=int(radius_count)
        self.phase_count=int(phase_count)
        self.radius_window=tuple(map(float,radius_window))
        self.core=FixedGridRootGap(terms,3,backend,self.radius_count,self.phase_count,
                                   self.radius_window,(PHASE_SHIFT,),GAP_THRESHOLD,
                                   ROOT_TOLERANCE)
        self.device=self.core.device
        self.method_name="jax_cpu_polynomial_roots" if backend=="cpu" else "jax_gpu_polynomial_roots"

    def __call__(self,energy):
        return self.core.score_one(energy)

    def score_batch(self,energies):
        """Score a batch while preserving the scalar solver's fixed settings."""
        host=np.asarray(energies,dtype=np.complex128).reshape(-1)
        if host.size==0:
            return np.empty((0,)),np.empty((0,),dtype=bool)
        batch_size=min(self.energy_batch_size,host.size)
        return self.core.score_batch(host,batch_size=batch_size)

    def warmup(self,energy=.37+.61j):
        return self(energy)

    def classify(self,energy):
        score,valid=self(energy)
        if not valid:
            return "unresolved",score
        return ("outside" if score>GAP_THRESHOLD else "inside"),score
