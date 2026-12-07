"""Five 3D literature benchmark models and their 5x5 energy grids."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from models_2d import add, multiply, scale, evaluate


@dataclass
class Model3D:
    id: str
    name: str
    bands: int
    matrix: tuple
    polynomial: dict
    source: str
    parameters: dict

    def hamiltonian(self, beta):
        beta=np.asarray(beta,complex)
        out=np.empty(beta.shape[:-1]+(self.bands,self.bands),complex)
        for i in range(self.bands):
            for j in range(self.bands):out[...,i,j]=evaluate(self.matrix[i][j],beta)
        return out

    def solver_energy(self,energy):
        power=int(self.parameters.get('solver_energy_power',self.bands))
        offset=complex(self.parameters.get('solver_energy_offset',0.0))
        return complex(energy)**power-offset

    def grid(self,side=5):
        theta=2*np.pi*np.arange(32)/32
        beta=np.exp(1j*np.stack(np.meshgrid(theta,theta,theta,indexing='ij'),axis=-1).reshape(-1,3))
        eig=np.linalg.eigvals(self.hamiltonian(beta)).ravel()
        axes=[]
        for values in (eig.real,eig.imag):
            lo,hi=float(values.min()),float(values.max());pad=max(.1*(hi-lo),.02)
            axes.append(np.linspace(lo-pad,hi+pad,side))
        energies=np.array([x+1j*y for x in axes[0] for y in axes[1]])
        return energies,{'real':axes[0].tolist(),'imag':axes[1].tolist(),
                         'definition':'Cartesian energy grid; 32^3 sampled PBC bounds plus 10% padding (minimum .02)'}


def models():
    out=[]
    def scalar(id,name,poly,source,params):
        poly=add(poly);out.append(Model3D(id,name,1,((poly,),),poly,source,params))
    for axis in range(3):
        p=[0,0,0];p[axis]=1
        q=[0,0,0];q[axis]=-1
        scalar_poly={(tuple(p)):.8,tuple(q):1.2}
        if axis==0:poly=scalar_poly
        else:poly.update(scalar_poly)
    scalar('D3-01','Clean cubic Hatano-Nelson limit',poly,
           'https://arxiv.org/abs/2102.02230',dict(t=1,gamma=.2,s=0,provenance='published family; proposed gamma=.2; clean s=0 limit'))
    coupled=dict(poly)
    for sx in (-1,1):
        for sy in (-1,1):
            for sz in (-1,1):coupled[(sx,sy,sz)]=.5
    scalar('D3-02','Nonreciprocal cubic with eight body diagonals',coupled,
           'https://arxiv.org/abs/2102.02230',dict(t=1,gamma=.2,s=.5,provenance='published family; proposed gamma=.2; s=.5'))
    def add_cubic(tx,ty,tz,txyz):
        terms={(-1,0,0):tx,(1,0,0):tx,(0,-1,0):ty,(0,1,0):ty,
               (0,0,-1):tz,(0,0,1):tz,(-1,-1,-1):txyz,(1,1,1):txyz}
        return terms
    scalar('D3-03','Reciprocal NH cubic with one body-diagonal pair',
           add_cubic(.5,.5,1,.5j),'https://arxiv.org/html/2406.06682v2',
           dict(tx=.5,ty=.5,tz=1,txyz=[0,.5],provenance='published Eq.48 instance'))
    scalar('D3-04','Anisotropic complex-coupling cubic instance',
           add_cubic(.6,1,.8,.25+.35j),'https://arxiv.org/html/2406.06682v2',
           dict(tx=.6,ty=1,tz=.8,txyz=[.25,.35],provenance='proposed instance of published Eq.48 family'))
    # Replace the expensive two-band Weyl model with the exact 3D cubic model
    # used in example_models/exactly_solvable_3D.  Its dispersive determinant
    # factor is E^2-C-sum_j(a_j beta_j+b_j/beta_j), so the root-gap solver sees
    # only six Laurent terms and a quadratic conditional polynomial.
    t=np.array([1.8,1.8,1.5],dtype=np.float64)
    gamma=np.full(3,np.sqrt(3.0),dtype=np.float64)
    plus,minus=t+gamma,t-gamma
    constant=float(np.sum(plus*minus+1.0))
    zero={}
    matrix=[[zero for _ in range(4)] for _ in range(4)]
    effective={}
    for axis in range(3):
        unit=[0,0,0];unit[axis]=1
        neg=[0,0,0];neg[axis]=-1
        matrix[0][axis+1]={(0,0,0):complex(plus[axis]),tuple(neg):1.0}
        matrix[axis+1][0]={(0,0,0):complex(minus[axis]),tuple(unit):1.0}
        effective[tuple(unit)]=complex(plus[axis])
        effective[tuple(neg)]=complex(minus[axis])
    out.append(Model3D('D3-05','Exactly solvable 3D cubic model (Yang–Bergholtz)',4,
                       tuple(tuple(row) for row in matrix),effective,
                       'https://doi.org/10.1103/PhysRevResearch.7.023233',
                       dict(t=t.tolist(),gamma=gamma.tolist(),constant=constant,
                            solver_energy_power=2,solver_energy_offset=constant,
                            provenance='published Fig. 10(d); Eqs. 2.4 and 2.27')))
    return out
