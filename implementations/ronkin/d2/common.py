"""Shared 2D Ronkin grids and solver core for CPU and GPU backends."""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

REAL_GRID=(-2.8,6.8,.05); IMAG_GRID=(-.85,.85,.005)
GLOBAL_PHASE_SIDE=64; PHASE_SIDE=128; CERT_PHASE_SIDE=4096
PHASE_SHIFTS=(.3,.7)
MU_LIMIT=(-.75,.75); MU_GLOBAL_SIDE=33; GLOBAL_CANDIDATES=4
GRADIENT_STEPS=(.15,)*16+(.075,)*16+(.0375,)*16
FINITE_DIFFERENCE_STEP=.01
FLATNESS_STEPS=(.000732421875,  # == 3/4096
                .00146484375)  # == 3/2048
FLATNESS_TOL=1e-10
BATCH_SIZE=1

def quartic_roots_formula(monic):
    """Vectorized Ferrari roots for monic quartics (low-degree long_range slices)."""
    A,B,C,D=(monic[...,i] for i in (1,2,3,4))
    p=B-3.0*A*A/8.0
    q=C-A*B/2.0+A**3/8.0
    r=D-A*C/4.0+A*A*B/16.0-3.0*A**4/256.0
    ca,cb,cc=2.0*p,p*p-4.0*r,-q*q
    cp=cb-ca*ca/3.0
    cq=2.0*ca**3/27.0-ca*cb/3.0+cc
    sd=jnp.sqrt((cq/2.0)**2+(cp/3.0)**3)
    plus,minus=-cq/2.0+sd,-cq/2.0-sd
    chosen=jnp.where(jnp.abs(plus)>=jnp.abs(minus),plus,minus)
    u=jnp.abs(chosen)**(1.0/3.0)*jnp.exp(1j*jnp.angle(chosen)/3.0)
    safe_u=jnp.where(jnp.abs(u)>1e-30,u,1.0+0.0j)
    v=-cp/(3.0*safe_u)
    omega=-0.5+0.8660254037844386j
    zres=jnp.stack((-ca/3.0+u+v,-ca/3.0+omega*u+jnp.conj(omega)*v,
                    -ca/3.0+jnp.conj(omega)*u+omega*v),axis=-1)
    zres=jnp.take_along_axis(zres,jnp.argmax(jnp.abs(zres),axis=-1)[...,None],axis=-1)[...,0]
    sqrtz=jnp.sqrt(zres)
    safe_sqrtz=jnp.where(jnp.abs(sqrtz)>1e-30,sqrtz,1.0+0.0j)
    s1=jnp.sqrt(-2.0*p-zres-2.0*q/safe_sqrtz)
    s2=jnp.sqrt(-2.0*p-zres+2.0*q/safe_sqrtz)
    roots=jnp.stack(((sqrtz+s1)/2.0,(sqrtz-s1)/2.0,
                     (-sqrtz+s2)/2.0,(-sqrtz-s2)/2.0),axis=-1)-A[...,None]/4.0
    return roots


def build_core(terms, backend, global_phase_side=GLOBAL_PHASE_SIDE, phase_side=PHASE_SIDE,
                cert_phase_side=CERT_PHASE_SIDE, mu_global_side=MU_GLOBAL_SIDE):
    devices=jax.devices(backend)
    if not devices: raise RuntimeError(f"JAX {backend} backend unavailable")
    terms=dict(terms)
    powers=np.asarray(list(terms),np.int32)
    coeff=np.asarray(list(terms.values()),np.complex128)
    min_x=int(powers[:,0].min()); max_x=int(powers[:,0].max())
    degree=max_x-min_x; M=-min_x
    powers_j=jnp.asarray(powers); coeff_j=jnp.asarray(coeff)
    # Phase bases are only for the unintegrated k_y angle.
    def phase_basis(side,shift):
        theta=2*np.pi*(np.arange(side,dtype=np.float64)+shift)/side
        return jnp.asarray(np.exp(1j*theta[:,None]*powers[None,:,1]),jnp.complex128)
    global_bases=[phase_basis(global_phase_side,s) for s in PHASE_SHIFTS]
    search_bases=[phase_basis(phase_side,s) for s in PHASE_SHIFTS]
    cert_bases=[phase_basis(cert_phase_side,s) for s in PHASE_SHIFTS]
    # Companion-matrix subdiagonal, shared by every energy, mu, and phase.
    subdiag=jnp.asarray(np.eye(degree-1,dtype=np.float64),jnp.complex128)

    def integrate(energy,points,bases):
        """Return Ronkin estimates (batch, points, phase-shift)."""
        all_values=[]
        for basis in bases:
            # Laurent coefficients of beta_x^M(E-H), descending in beta_x.
            poly=[]
            for px in range(max_x,min_x-1,-1):
                c=jnp.zeros(points.shape[:2]+(basis.shape[0],),jnp.complex128)
                if px==0: c=c+energy[:,None,None]
                for t in range(len(terms)):
                    if powers[t,0]==px:
                        amp=-coeff_j[t]*jnp.exp(powers_j[t,1]*points[:,:,1])
                        c=c+amp[...,None]*basis[None,None,:,t]
                poly.append(c)
            a=jnp.stack(poly,axis=-1)
            leading=a[...,0]
            # The leading coefficient is nonzero throughout the tested models.
            tail=a[...,1:]/leading[...,None]
            if degree==2:
                disc=jnp.sqrt(a[...,1]**2-4*a[...,0]*a[...,2])
                roots=jnp.stack(((-a[...,1]+disc)/(2*a[...,0]),
                                 (-a[...,1]-disc)/(2*a[...,0])),axis=-1)
            else:
                monic=jnp.concatenate((jnp.ones(tail.shape[:-1]+(1,),jnp.complex128),tail),axis=-1)
                roots=quartic_roots_formula(monic)
            logroots=jnp.log(jnp.maximum(jnp.abs(roots),1e-300))
            ronkin_x=(jnp.log(jnp.maximum(jnp.abs(leading),1e-300))
                      -M*points[:,:,0,None]
                      +jnp.sum(jnp.maximum(points[:,:,0,None,None],logroots),axis=-1))
            all_values.append(jnp.mean(ronkin_x,axis=-1))
        return jnp.stack(all_values,axis=-1)

    axis=jnp.linspace(*MU_LIMIT,mu_global_side,dtype=jnp.float64)
    gx,gy=jnp.meshgrid(axis,axis,indexing="ij")
    global_points=jnp.stack((gx.ravel(),gy.ravel()),axis=-1)
    steps=jnp.asarray(GRADIENT_STEPS,jnp.float64)
    flat_dirs=jnp.asarray([[0.,0.],[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]],jnp.float64)
    fd_dirs=jnp.asarray([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]],jnp.float64)
    @jax.jit
    def integrate_global(e,points):
        return integrate(e,points,global_bases)
    @jax.jit
    def integrate_search(e,points):
        return integrate(e,points,search_bases)
    @jax.jit
    def integrate_cert(e,points):
        return integrate(e,points,cert_bases)
    @jax.jit
    def optimize(e,mu):
        def update(i,current):
            probes=current[:,None,:]+FINITE_DIFFERENCE_STEP*fd_dirs[None,:,:]
            r=jnp.mean(integrate_search(e,probes),axis=-1)
            grad=jnp.stack(((r[:,0]-r[:,1])/(2*FINITE_DIFFERENCE_STEP),
                            (r[:,2]-r[:,3])/(2*FINITE_DIFFERENCE_STEP)),axis=-1)
            delta=jnp.clip(grad*steps[i],-.1,.1)
            return jnp.clip(current-delta,*MU_LIMIT)
        return jax.lax.fori_loop(0,steps.shape[0],update,mu)
    @jax.jit
    def certify(e,fp):
        return integrate_cert(e,fp)
    def solve(energies):
        e=jnp.asarray(energies,jnp.complex128); b=e.shape[0]
        gp=jnp.broadcast_to(global_points[None,:,:],(b,global_points.shape[0],2))
        gv=jnp.mean(integrate_global(e,gp),axis=-1)
        ids=jnp.argsort(gv,axis=1)[:,:GLOBAL_CANDIDATES]
        candidates=global_points[ids]
        mu=optimize(e,candidates[:,0,:])
        # Candidate flatness test at two scales, with all shifts and one fixed stencil.
        centers=jnp.concatenate((candidates,mu[:,None,:],jnp.zeros((b,1,2),jnp.float64)),axis=1)
        fp=[]
        for h in FLATNESS_STEPS:
            fp.append(centers[:,:,None,:]+h*flat_dirs[None,None,:,:])
        fp=jnp.concatenate(fp,axis=2).reshape((b,GLOBAL_CANDIDATES+2,2*len(flat_dirs),2))
        fp=jnp.clip(fp,*MU_LIMIT)
        fv=certify(e,fp.reshape((b,(GLOBAL_CANDIDATES+2)*2*len(flat_dirs),2)))
        fv=fv.reshape((b,GLOBAL_CANDIDATES+2,2,len(flat_dirs),len(PHASE_SHIFTS)))
        centered=fv-fv[:,:,:,0:1,:]
        variation=jnp.max(jnp.abs(centered[:,:,:,1:,:]),axis=(3,4))
        shift_error=jnp.max(jnp.abs(centered[...,0]-centered[...,1]),axis=3)
        score=jnp.maximum(variation,shift_error)
        certified=jnp.all(score<FLATNESS_TOL,axis=2)
        flat=jnp.any(certified,axis=1)
        quality=jnp.max(score,axis=2)
        ix=jnp.argmin(jnp.where(certified,quality,jnp.inf),axis=1)
        chosen_candidate=centers[jnp.arange(b),ix]
        chosen=jnp.where(flat[:,None],chosen_candidate,mu)
        chosen_ix=jnp.where(flat,ix,GLOBAL_CANDIDATES)
        final_score=quality[jnp.arange(b),chosen_ix]
        rmin=jnp.mean(integrate_cert(e,chosen[:,None,:])[:,0,:],axis=-1)
        by_scale=score[jnp.arange(b),chosen_ix]
        return chosen,rmin,final_score,flat,by_scale
    return solve,devices[0]
