"""Fixed-grid Ronkin solver in two or three Laurent dimensions.

The first angle is integrated exactly using Jensen's formula and the
polynomial roots. The remaining (d-1)-torus uses fixed, shifted trapezoid
grids. A fixed global mu mesh, fixed finite-difference descent, and fixed
two-scale flatness test reproduce the short_range/long_range 2D solver structure. CPU and CUDA
use the same JAX implementation; `JAX_PLATFORMS` must be selected before JAX
is imported.
"""
from __future__ import annotations

import itertools
import numpy as np


def _cubic_roots(monic, xp):
    a, b, c = monic[..., 1], monic[..., 2], monic[..., 3]
    p = b-a*a/3.0
    q = 2.0*a*a*a/27.0-a*b/3.0+c
    delta=(q/2.0)**2+(p/3.0)**3
    sd=xp.sqrt(delta)
    plus,minus=-q/2.0+sd,-q/2.0-sd
    chosen=xp.where(xp.abs(plus)>=xp.abs(minus),plus,minus)
    u=xp.abs(chosen)**(1.0/3.0)*xp.exp(1j*xp.angle(chosen)/3.0)
    safe=xp.where(xp.abs(u)>1e-30,u,1.0+0.0j)
    v=-p/(3.0*safe)
    omega=-0.5+0.8660254037844386j
    return xp.stack((u+v,omega*u+xp.conj(omega)*v,
                     xp.conj(omega)*u+omega*v),axis=-1)-a[...,None]/3.0


def _quartic_roots(monic, xp):
    A,B,C,D=(monic[...,i] for i in (1,2,3,4))
    p=B-3.0*A*A/8.0
    q=C-A*B/2.0+A**3/8.0
    r=D-A*C/4.0+A*A*B/16.0-3.0*A**4/256.0
    ca,cb,cc=2.0*p,p*p-4.0*r,-q*q
    cp=cb-ca*ca/3.0
    cq=2.0*ca**3/27.0-ca*cb/3.0+cc
    sd=xp.sqrt((cq/2.0)**2+(cp/3.0)**3)
    plus,minus=-cq/2.0+sd,-cq/2.0-sd
    chosen=xp.where(xp.abs(plus)>=xp.abs(minus),plus,minus)
    u=xp.abs(chosen)**(1.0/3.0)*xp.exp(1j*xp.angle(chosen)/3.0)
    safe=xp.where(xp.abs(u)>1e-30,u,1.0+0.0j)
    v=-cp/(3.0*safe)
    omega=-0.5+0.8660254037844386j
    z=xp.stack((-ca/3.0+u+v,-ca/3.0+omega*u+xp.conj(omega)*v,
                -ca/3.0+xp.conj(omega)*u+omega*v),axis=-1)
    z=xp.take_along_axis(z,xp.argmax(xp.abs(z),axis=-1)[...,None],axis=-1)[...,0]
    sz=xp.sqrt(z)
    safe_sz=xp.where(xp.abs(sz)>1e-30,sz,1.0+0.0j)
    s1=xp.sqrt(-2.0*p-z-2.0*q/safe_sz)
    s2=xp.sqrt(-2.0*p-z+2.0*q/safe_sz)
    return xp.stack(((sz+s1)/2.0,(sz-s1)/2.0,(-sz+s2)/2.0,(-sz-s2)/2.0),axis=-1)-A[...,None]/4.0


class Ronkin:
    """One-energy fixed-grid Ronkin classifier for dimension 2 or 3."""

    def __init__(self, terms, dimension, backend="cpu", *, phase_sides=None,
                 mu_grid_side=None, global_candidates=4, batch_size=None,
                 flat_tolerance=1e-10, flat_steps=None,
                 mu_window=None):
        import os
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        if backend not in ("cpu", "gpu"):
            raise ValueError("backend must be cpu or gpu")
        devices=jax.devices("cpu" if backend=="cpu" else "gpu")
        if not devices:
            raise RuntimeError(f"requested JAX {backend} backend unavailable")
        self.jax,self.xp,self.device=jax,jnp,devices[0]
        self.backend,self.dimension=backend,int(dimension)
        if self.dimension not in (2,3):
            raise ValueError("dimension must be 2 or 3")
        if mu_window is None:
            mu_window=(-0.75,0.75) if self.dimension==2 else (-4.0,1.0)
        self.terms=terms
        self.powers_np=np.asarray(list(terms),np.int32)
        self.coefficients_np=np.asarray(list(terms.values()),np.complex128)
        if self.powers_np.ndim!=2 or self.powers_np.shape[1]!=self.dimension:
            raise ValueError("Laurent support dimension does not match")
        self.lo=int(self.powers_np[:,0].min()); self.hi=int(self.powers_np[:,0].max())
        self.degree=self.hi-self.lo
        if self.degree<1 or self.degree>4:
            raise ValueError("integrated polynomial degree must be in [1,4]")
        if self.dimension==2:
            # Same frozen 2D grids as the dedicated CPU/GPU example runners.
            phase_sides=phase_sides or (64,128,4096)
            mu_grid_side=mu_grid_side or 33
        else:
            # Frozen 3D OBC benchmark setting, used on both transverse phase
            # coordinates at each stage (thus side**2 points per shift).
            phase_sides=phase_sides or (64,128,2048)
            mu_grid_side=mu_grid_side or 12
        if len(phase_sides)!=3 or min(phase_sides)<2 or mu_grid_side<2:
            raise ValueError("invalid fixed phase or mu grid")
        self.phase_sides=tuple(map(int,phase_sides))
        self.mu_grid_side=int(mu_grid_side)
        self.global_candidates=int(global_candidates)
        default_batch_size=2 if backend=="gpu" and self.dimension==3 else 1
        self.batch_size=int(default_batch_size if batch_size is None else batch_size)
        if self.batch_size<1 or self.global_candidates<1:
            raise ValueError("batch size and candidate count must be positive")
        xp=self.xp
        self.p=xp.asarray(self.powers_np)
        self.c=xp.asarray(self.coefficients_np)
        if len(mu_window)!=2 or not np.isfinite(mu_window).all() or mu_window[1]<=mu_window[0]:
            raise ValueError("mu_window must be a finite increasing (min, max) pair")
        self.mu_limit=tuple(map(float,mu_window))
        self.gradient_steps=np.asarray([.15]*16+[.075]*16+[.0375]*16,np.float64)
        self.fd_step=.01
        self.flat_steps=tuple(flat_steps or (
            .000732421875,  # == 3/4096
            .00146484375,   # == 3/2048
        ))
        if len(self.flat_steps)!=2 or min(self.flat_steps)<=0:
            raise ValueError("flat_steps must contain two positive stencil widths")
        self.flat_tol=float(flat_tolerance)
        if not np.isfinite(self.flat_tol) or self.flat_tol<=0:
            raise ValueError("flat_tolerance must be finite and positive")
        # The same two fixed shifts as the 2D short_range/long_range solver are applied to
        # each transverse phase coordinate in the product quadrature.
        self.shifts=(.3,.7)
        self.phase_bases={}
        for side in set(self.phase_sides):
            for shift in self.shifts:
                axes=[]
                for axis in range(1,self.dimension):
                    axes.append(2*np.pi*(np.arange(side,dtype=np.float64)+shift)/side)
                theta=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,self.dimension-1)
                basis=np.exp(1j*(theta@self.powers_np[:,1:].T))
                self.phase_bases[(side,shift)]=xp.asarray(basis,dtype=xp.complex128)

        # Fixed global mu mesh.
        mu_axis=np.linspace(*self.mu_limit,self.mu_grid_side,dtype=np.float64)
        grids=np.meshgrid(*([mu_axis]*self.dimension),indexing="ij")
        global_points=np.stack(grids,axis=-1).reshape(-1,self.dimension)
        self.global_points=xp.asarray(global_points)
        dirs=[]
        for j in range(self.dimension):
            v=np.zeros(self.dimension);v[j]=1.0;dirs.extend((v,-v))
        self.fd_dirs=xp.asarray(np.asarray(dirs))
        flat_dirs=[np.zeros(self.dimension)]
        for j in range(self.dimension):
            for sign in (1.0,-1.0):
                v=np.zeros(self.dimension);v[j]=sign;flat_dirs.append(v)
        self.flat_dirs=xp.asarray(np.asarray(flat_dirs))
        self.steps=xp.asarray(self.gradient_steps)
        self._solve_one=jax.jit(self._build_solve())
        self._solve_batch_by_size={}

    def _integrate(self, energy, points, side):
        xp=self.xp
        transverse=xp.exp(points[:,1:]@self.p[:,1:].T)*self.c[None,:]
        all_shifts=[]
        for shift in self.shifts:
            basis=self.phase_bases[(side,shift)]
            coeffs=[]
            for power in range(self.hi,self.lo-1,-1):
                selected=np.flatnonzero(self.powers_np[:,0]==power)
                idx=xp.asarray(selected)
                coeff=-(transverse[:,idx]@basis[:,idx].T)
                if power==0:
                    coeff=coeff+energy
                coeffs.append(coeff)
            a=xp.stack(coeffs,axis=-1)
            lead=a[...,0]
            safe_lead=xp.where(xp.abs(lead)>1e-300,lead,1.0+0.0j)
            monic=a/safe_lead[...,None]
            if self.degree==1:
                roots=-monic[...,1:2]
            elif self.degree==2:
                b,c=monic[...,1],monic[...,2]
                sd=xp.sqrt(b*b-4.0*c)
                roots=xp.stack(((-b+sd)/2.0,(-b-sd)/2.0),axis=-1)
            elif self.degree==3:
                roots=_cubic_roots(monic,xp)
            else:
                roots=_quartic_roots(monic,xp)
            logroots=xp.log(xp.maximum(xp.abs(roots),1e-300))
            mu_linear=points[:,0,None]
            mu_roots=points[:,0,None,None]
            value=(self.lo*mu_linear+xp.log(xp.maximum(xp.abs(lead),1e-300))
                   +xp.sum(xp.maximum(mu_roots,logroots),axis=-1))
            all_shifts.append(xp.mean(value,axis=-1))
        return xp.stack(all_shifts,axis=-1)

    def _build_solve(self):
        xp=self.xp
        global_side,opt_side,cert_side=self.phase_sides
        fd=self.fd_dirs
        flat_dirs=self.flat_dirs
        steps=self.steps
        global_points=self.global_points
        max_points=self.global_candidates
        lo,hi=self.mu_limit
        hfd=self.fd_step

        def solve_one(energy):
            gv=xp.mean(self._integrate(energy,global_points,global_side),axis=-1)
            ids=xp.argsort(gv)[:max_points]
            candidates=global_points[ids]

            def update(i,current):
                probes=current[None,:]+hfd*fd
                values=xp.mean(self._integrate(energy,probes,opt_side),axis=-1)
                grad=[]
                for j in range(self.dimension):
                    grad.append((values[2*j]-values[2*j+1])/(2*hfd))
                grad=xp.stack(grad)
                delta=xp.clip(grad*steps[i],-.1,.1)
                return xp.clip(current-delta,lo,hi)

            mu=self.jax.lax.fori_loop(0,steps.shape[0],update,candidates[0])
            centers=xp.concatenate((candidates,mu[None,:],xp.zeros((1,self.dimension))),axis=0)
            scale_scores=[]
            for h in self.flat_steps:
                points=(centers[:,None,:]+h*flat_dirs[None,:,:]).reshape(-1,self.dimension)
                points=xp.clip(points,lo,hi)
                # Stream fixed stencil points through the phase quadrature.
                # Materializing (candidate × stencil × phase² × shifts) at
                # once can exceed GPU memory at useful 3D certification grids.
                values=self.jax.lax.map(
                    lambda point:self._integrate(energy,point[None,:],cert_side)[0],
                    points).reshape((max_points+2,len(flat_dirs),len(self.shifts)))
                centered=values-values[:,0:1,:]
                variation=xp.max(xp.abs(centered[:,1:,:]),axis=(1,2))
                shift_error=xp.max(xp.abs(centered[:,:,0]-centered[:,:,1]),axis=1)
                scale_scores.append(xp.maximum(variation,shift_error))
            scores=xp.stack(scale_scores,axis=-1)
            certified=xp.all(scores<self.flat_tol,axis=-1)
            flat=xp.any(certified)
            quality=xp.max(scores,axis=-1)
            selected=xp.argmin(xp.where(certified,quality,xp.inf))
            chosen=xp.where(flat,centers[selected],mu)
            final=xp.mean(self._integrate(energy,chosen[None,:],cert_side),axis=-1)[0]
            flatness=xp.min(xp.where(certified,quality,xp.inf))
            return flat,chosen,final,flatness,xp.min(quality)
        return solve_one

    def warmup(self, energy=0.37+0.61j):
        result=self._solve_one(self.xp.asarray(energy,dtype=self.xp.complex128))
        self.jax.block_until_ready(result)
        return tuple(np.asarray(x) for x in result)

    def __call__(self, energy):
        result=self._solve_one(self.xp.asarray(energy,dtype=self.xp.complex128))
        self.jax.block_until_ready(result)
        return self._result_to_dict(result)

    def solve_batch(self, energies):
        """Solve a fixed batch of energies with the configured batch size."""
        host=np.asarray(energies,dtype=np.complex128).reshape(-1)
        if host.size==0:
            return []
        batch_size=min(self.batch_size,host.size)
        batch_solver=self._solve_batch_by_size.get(batch_size)
        if batch_solver is None:
            batch_solver=self.jax.jit(lambda values:self.jax.lax.map(
                self._solve_one,values,batch_size=batch_size))
            self._solve_batch_by_size[batch_size]=batch_solver
        result=batch_solver(self.xp.asarray(host,dtype=self.xp.complex128))
        self.jax.block_until_ready(result)
        arrays=tuple(np.asarray(value) for value in result)
        return [self._result_to_dict(tuple(value[i] for value in arrays))
                for i in range(len(host))]

    def _result_to_dict(self, result):
        flat,mu,rmin,flatness,min_flatness_score=(np.asarray(x) for x in result)
        if not np.isfinite(float(rmin)) or not np.isfinite(mu).all():
            return {"status":"unresolved","inside":None,"flat":None,
                    "mu":mu.tolist(),"ronkin_min":float(rmin),"flatness":float(flatness),
                    "minimum_flatness_score":float(min_flatness_score)}
        is_flat=bool(flat)
        return {"status":"outside" if is_flat else "inside",
                "inside":not is_flat,"flat":is_flat,"mu":mu.tolist(),
                "ronkin_min":float(rmin),
                "flatness":float(flatness) if np.isfinite(float(flatness)) else None,
                "minimum_flatness_score":float(min_flatness_score)}
