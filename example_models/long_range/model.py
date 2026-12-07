"""Canonical long-range two-dimensional Laurent Hamiltonian.

The Hamiltonian is H(beta_x,beta_y) = sum_(m,n) TERMS[(m,n)] beta_x**m beta_y**n.
All OBC and GBZ implementations load these coefficients from this file.
"""

MODEL_ID = "long_range"
DIMENSION = 2
TERMS = {
    (1, 0): 1.2,
    (-1, 0): 0.8,
    (0, 1): 1.2,
    (0, -1): 0.8,
    (1, 1): 0.5,
    (1, -1): 0.5,
    (-1, 1): 0.5,
    (-1, -1): 0.5,
    (2, 0): 0.18,
    (-2, 0): 0.09,
    (2, 1): 0.045j,
    (-2, -1): 0.025,
}
DEFAULT_ROOTGAP_GPU_BATCH_SIZE = 1024
DEFAULT_RONKIN_GPU_BATCH_SIZE = 100


def evaluate(beta_x, beta_y):
    return sum(c * beta_x**m * beta_y**n for (m, n), c in TERMS.items())
