"""The five literature Hamiltonians, retaining physical band and energy data.

For traceless two-band H, det(E I-H)=E**2-S(beta). The copied solvers
can therefore evaluate S(beta)-E**2 without losing the multiband problem.
No energy derivatives or density of states are computed here.
"""
from dataclasses import dataclass
import numpy as np


def add(*polynomials):
    result = {}
    for poly in polynomials:
        for p, c in poly.items():
            result[p] = result.get(p, 0j) + c
    return {p: complex(c) for p, c in sorted(result.items()) if abs(c) > 1e-14}


def scale(poly, factor):
    return {p: c*factor for p, c in poly.items()}


def multiply(a, b):
    result = {}
    for p, c in a.items():
        for q, d in b.items():
            r = tuple(x+y for x, y in zip(p, q))
            result[r] = result.get(r, 0j) + c*d
    return add(result)


def evaluate(poly, beta):
    beta = np.asarray(beta, complex)
    return sum(c*np.prod(beta**np.array(p), axis=-1) for p, c in poly.items())


@dataclass
class Model:
    id: str
    name: str
    bands: int
    matrix: tuple
    polynomial: dict
    source: str
    parameters: dict

    def hamiltonian(self, beta):
        beta = np.asarray(beta, complex)
        out = np.empty(beta.shape[:-1]+(self.bands, self.bands), complex)
        for i in range(self.bands):
            for j in range(self.bands):
                out[..., i, j] = evaluate(self.matrix[i][j], beta)
        return out

    def solver_energy(self, energy):
        return complex(energy)**self.bands

    def characteristic(self, energy):
        # det(E I-H) for both supported band counts.
        return add({(0, 0): self.solver_energy(energy)}, scale(self.polynomial, -1))

    def grid(self, side=5):
        theta = 2*np.pi*np.arange(128)/128
        x, y = np.meshgrid(theta, theta, indexing='ij')
        beta = np.exp(1j*np.stack((x.ravel(), y.ravel()), axis=-1))
        spectrum = np.linalg.eigvals(self.hamiltonian(beta)).ravel()
        axes = []
        for values in (spectrum.real, spectrum.imag):
            lo, hi = float(values.min()), float(values.max())
            pad = max(.1*(hi-lo), .02)
            axes.append(np.linspace(lo-pad, hi+pad, side))
        energies = np.array([a+1j*b for a in axes[0] for b in axes[1]])
        return energies, {'real': axes[0].tolist(), 'imag': axes[1].tolist(),
                          'definition': '5x5 Cartesian grid; PBC band bounding rectangle plus 10% padding (minimum 0.02)'}


def models():
    out = []
    def scalar(id, name, poly, source, params):
        poly = add(poly)
        out.append(Model(id, name, 1, ((poly,),), poly, source, params))

    scalar('D2-01', 'Coupled square lattice (amoeba 2024)',
           {(1,0):1.2,(-1,0):.8,(0,1):1.2,(0,-1):.8,
            (1,1):.5,(1,-1):.5,(-1,1):.5,(-1,-1):.5},
           'https://arxiv.org/html/2212.11743v3#S2.E12',
           dict(t=1, t_prime=.5, gamma=.2, provenance='published'))

    dx = {(1,0):-.5j,(-1,0):.5j,(0,0):.4j}
    dy = {(0,1):-.5j,(0,-1):.5j,(0,0):.4j}
    dz = {(0,0):1.2,(1,0):-.5,(-1,0):-.5,(0,1):-.5,(0,-1):-.5}
    upper, lower = add(dx, scale(dy,-1j)), add(dx,scale(dy,1j))
    polynomial = add(multiply(dx,dx),multiply(dy,dy),multiply(dz,dz))
    out.append(Model('D2-02','Non-Hermitian Chern model (amoeba 2024)',2,
                     ((dz,upper),(lower,scale(dz,-1))),polynomial,
                     'https://arxiv.org/html/2212.11743v3',
                     dict(t=1,v=1,gamma=.4,m=1.2,provenance='published')))

    scalar('D2-03','Nonreciprocal triangular hopping',
           {(1,0):2,(-1,0):1,(0,1):1.5,(0,-1):1,(1,1):.5,(-1,-1):1},
           'https://arxiv.org/html/2406.06682v2',dict(provenance='published coefficients, Eq. 76'))
    scalar('D2-04','Three-hopping dimensional transmutation',
           {(2,1):1,(-1,1):1,(-1,-1):1},
           'https://doi.org/10.1103/PhysRevLett.131.076401',
           dict(alpha=2,beta_range=1,a=1,b=1,t1=1,t2=1,t3=1,provenance='proposed instance of published family'))

    f = {(0,0):1,(0,1):1,(-1,1):1}
    fbar = {(0,0):1,(0,-1):1,(1,-1):1}
    p = {(1,0):1,(0,-1):1,(-1,1):1}
    q = {(-1,0):1,(0,1):1,(1,-1):1}
    g = scale(add(scale(p,.1),scale(q,-.3)),1j/(3*np.sqrt(3)))
    polynomial = add(multiply(g,g),multiply(f,fbar))
    out.append(Model('D2-05','Non-Hermitian Haldane model',2,
                     ((g,f),(fbar,scale(g,-1))),polynomial,
                     'https://arxiv.org/html/1904.03823',
                     dict(t=1,lambda_left=.3,lambda_right=.1,U=0,
                          provenance='published; periodic Bravais gauge')))
    return out
