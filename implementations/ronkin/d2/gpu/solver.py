"""Backend-specific 2D Ronkin solver API; scan CLI is in run.py."""
from pathlib import Path
import os
import sys
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ["JAX_PLATFORMS"] = "cuda"
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from example_models import MODEL_IDS_2D, load_2d_model, load_2d_terms
from common import (BATCH_SIZE, REAL_GRID, IMAG_GRID, GLOBAL_PHASE_SIDE, PHASE_SIDE,
                    CERT_PHASE_SIDE, PHASE_SHIFTS, MU_LIMIT, MU_GLOBAL_SIDE,
                    GLOBAL_CANDIDATES, GRADIENT_STEPS, FINITE_DIFFERENCE_STEP,
                    FLATNESS_STEPS, FLATNESS_TOL, quartic_roots_formula, build_core)

def build(terms, global_phase_side=GLOBAL_PHASE_SIDE, phase_side=PHASE_SIDE,
          cert_phase_side=CERT_PHASE_SIDE, mu_global_side=MU_GLOBAL_SIDE):
    return build_core(terms, "gpu", global_phase_side, phase_side,
                      cert_phase_side, mu_global_side)
