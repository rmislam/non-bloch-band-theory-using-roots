"""Potential-free conditional-root GBZ radii with analytic count derivatives.

No log|F| integrals, Ronkin values, spectral potentials, or value minimizers
are evaluated or imported. Logarithms occur only in root-modulus counts and
the explicitly checked coefficient-reciprocity shortcut.
"""
import time
import numpy as np
from scipy.optimize import root

TAU=2*np.pi


class Polynomial:
    def __init__(self,coefficients):
        if not coefficients:raise ValueError('Identically zero characteristic polynomial')
        self.coefficients=coefficients
        self.p=np.array(list(coefficients),int);self.c=np.array(list(coefficients.values()),complex)
        self.lo=np.minimum(0,self.p.min(axis=0));self.hi=np.maximum(0,self.p.max(axis=0))
        self.scale=float(sum(abs(self.c)))
        self.q=-self.lo
        self.degrees=self.hi-self.lo

    def terms(self,mu,k):
        return self.c*np.exp(self.p@mu+1j*(np.asarray(k)@self.p.T))

    def value(self,mu,k):return np.sum(self.terms(mu,k),axis=-1)

    def derivatives(self,mu,k):return self.terms(mu,k)@self.p

    def conditional_roots(self,mu,axis,theta):
        theta=np.asarray(theta);q=int(self.q[axis]);degree=int(self.degrees[axis]);other=1-axis
        a=np.zeros(theta.shape+(degree+1,),complex)
        for p,c in zip(self.p,self.c):a[...,p[axis]+q]+=c*np.exp(p[other]*(mu[other]+1j*theta))
        if degree==2 and np.all(abs(a[...,2])>1e-13*np.max(abs(a),axis=-1)):
            A,B,C=a[...,2],a[...,1],a[...,0];disc=np.sqrt(B*B-4*A*C)
            n1,n2=-B+disc,-B-disc;num=np.where(abs(n1)>=abs(n2),n1,n2)
            z1=num/(2*A);z2=np.divide(C/A,z1,out=np.zeros_like(z1),where=abs(z1)>1e-300)
            return np.stack((z1,z2),axis=-1)
        flat=a.reshape(-1,degree+1);out=np.full((len(flat),degree),np.inf+0j)
        if degree:
            regular=abs(flat[:,-1])>1e-12*np.maximum(np.max(abs(flat),axis=1),1e-300)
            aa=flat[regular]
            if len(aa):
                comp=np.zeros((len(aa),degree,degree),complex);comp[:,0,:]=-aa[:,-2::-1]/aa[:,-1,None]
                if degree>1:comp[:,np.arange(1,degree),np.arange(degree-1)]=1
                out[regular]=np.linalg.eigvals(comp)
            for i in np.flatnonzero(~regular):
                nz=np.flatnonzero(abs(flat[i])>1e-12*max(np.max(abs(flat[i])),1e-300))
                if not len(nz):raise ValueError('Identically zero conditional fiber')
                actual=int(nz[-1]);z=np.roots(flat[i,:actual+1][::-1]) if actual else []
                out[i,:len(z)]=z
        return out.reshape(a.shape[:-1]+(degree,))


def deduplicate(points,tol=1e-7):
    out=[]
    for p in np.asarray(points).reshape(-1,2):
        if not any(np.linalg.norm((p-q+np.pi)%TAU-np.pi)<tol for q in out):out.append(p)
    return np.array(out).reshape(-1,2)


def phase_newton(poly,mu,seeds,max_steps=60):
    k=np.asarray(seeds,float).reshape(-1,2).copy();finished=[]
    amp=poly.c*np.exp(poly.p@mu);scale=max(float(sum(abs(amp))),1e-300);amp=amp/scale
    for iteration in range(max_steps):
        if not len(k):break
        terms=amp*np.exp(1j*(k@poly.p.T));f=np.sum(terms,axis=1);D=terms@poly.p
        done=abs(f)<3e-13
        finished.extend(k[done]);k=k[~done];f=f[~done];D=D[~done]
        if not len(k):break
        # J_theta is [Re(i Dx),Re(i Dy); Im(i Dx),Im(i Dy)].
        J=1j*D;det=J[:,0].real*J[:,1].imag-J[:,0].imag*J[:,1].real
        regular=abs(det)>1e-26
        k=k[regular];f=f[regular];J=J[regular];det=det[regular]
        if not len(k):break
        delta=np.c_[(J[:,1].imag*f.real-J[:,1].real*f.imag)/det,
                    (-J[:,0].imag*f.real+J[:,0].real*f.imag)/det]
        delta/=np.maximum(1.,np.max(abs(delta),axis=1)/.5)[:,None]
        k=(k-delta)%TAU
    return deduplicate(finished)


def discover(poly,mu,side=10):
    k=TAU*(np.arange(side)+.371)/side
    seeds=np.array([(a,b+.127/side) for a in k for b in k])
    return phase_newton(poly,np.asarray(mu),seeds)


def count_equations(poly,mu,points):
    """Exact phase-interval averages once the full simple event set is known."""
    g=[]
    for axis in (0,1):
        cuts=np.sort(np.asarray(points)[:,1-axis])
        if len(cuts):cuts=cuts[np.r_[True,np.diff(cuts)>1e-10]]
        edges=np.r_[0,cuts,TAU];mid=(edges[:-1]+edges[1:])/2
        z=poly.conditional_roots(mu,axis,mid)
        count=np.sum(abs(z)<np.exp(mu[axis]),axis=-1)-poly.q[axis]
        g.append(np.dot(np.diff(edges),count)/TAU)
    return np.array(g)


def count_jacobian(poly,mu,points):
    """Analytic derivative of the averaged count vector, from simple zeros.

    Contribution of each zero is Gram(Dx,Dy)/(2 pi |Im(conj(Dx)Dy)|).
    This follows by implicit differentiation of the phase events. No potential
    value or quadrature of a logarithmic integrand is involved.
    """
    if not len(points):return np.zeros((2,2))
    D=poly.derivatives(mu,points);a,b=D[:,0],D[:,1]
    det=np.imag(a.conj()*b)
    if np.min(abs(det)/np.maximum(np.sum(abs(D)**2,axis=1),1e-300))<1e-12:
        raise ValueError('Singular phase projection; smooth derivative unavailable')
    weights=1/(TAU*abs(det));cross=np.real(a.conj()*b)
    return np.array([[np.sum(weights*abs(a)**2),np.sum(weights*cross)],
                     [np.sum(weights*cross),np.sum(weights*abs(b)**2)]])


def reciprocity_gauge(poly):
    """Detect an exact imaginary-gauge reciprocal-conjugate polynomial.

    The returned center follows from coefficient ratios, not reference data.
    Verification of every transformed coefficient is required.
    """
    rows=[];rhs=[]
    for p,c in poly.coefficients.items():
        other=tuple(-np.array(p))
        if other not in poly.coefficients:return None
        if p!=(0,0):rows.append(p);rhs.append(.5*np.log(abs(poly.coefficients[other]/c)))
    if len(rows)<2:return None
    A=np.array(rows,float)
    if np.linalg.matrix_rank(A)<2:return None
    center=np.linalg.lstsq(A,np.array(rhs),rcond=None)[0]
    if max(abs(center))>1.5:return None
    transformed={p:c*np.exp(np.dot(p,center)) for p,c in poly.coefficients.items()}
    scale=max(abs(c) for c in transformed.values())
    if max(abs(c-np.conj(transformed[tuple(-np.array(p))])) for p,c in transformed.items())>2e-11*scale:return None
    return center


def solve(poly,start=None,phase_start=None,mode='tracked',allow_symmetry=True,tolerance=2e-9,
          initial_side=8,audit_sides=(12,20),fallback_side=14,final_side=24):
    started=time.perf_counter();evaluations=0;discoveries=0;steps=0
    center=reciprocity_gauge(poly) if allow_symmetry else None
    if center is not None:
        return dict(mu=center,points=np.empty((0,2)),success=True,status='coefficient_reciprocity',
                    seconds=time.perf_counter()-started,steps=0,evaluations=0,discoveries=0,
                    uses_potential=False)
    last_mu=None;last_points=None
    def evaluate(mu,force=False,side=None):
        nonlocal last_mu,last_points,evaluations,discoveries
        evaluations+=1
        if mode=='tracked' and last_points is not None and len(last_points) and not force:
            pts=phase_newton(poly,mu,last_points,max_steps=18)
            if len(pts)!=len(last_points):pts=discover(poly,mu,initial_side if side is None else side);discoveries+=1
        else:pts=discover(poly,mu,initial_side if side is None else side);discoveries+=1
        last_mu=np.array(mu);last_points=pts
        return count_equations(poly,mu,pts),pts
    seeds=[np.array(start,float)] if start is not None else []
    seeds += [np.array([-.15,-.15]),np.zeros(2),np.array([-.4,.2])]
    best=None
    for seed_index,seed in enumerate(seeds):
        mu=seed.copy();last_points=None
        if seed_index==0 and phase_start is not None:last_points=np.array(phase_start)
        for iteration in range(28):
            steps+=1
            g,pts=evaluate(mu,force=(iteration==0 or (mode!='tracked') or iteration%4==0))
            error=float(max(abs(g)))
            if best is None or error<best[0]:best=(error,mu.copy(),pts.copy())
            if error<tolerance:
                # Two global densities guard against missed births and false
                # stationary plateaus; no external radius is supplied.
                a=discover(poly,mu,audit_sides[0]);b=discover(poly,mu,audit_sides[1]);discoveries+=2
                union=deduplicate(np.r_[a,b]);gg=count_equations(poly,mu,union)
                if max(abs(gg))<tolerance:
                    return dict(mu=mu,points=union,success=True,status='regular' if len(union) else 'zero_count_no_phase_roots',
                                seconds=time.perf_counter()-started,steps=steps,evaluations=evaluations,
                                discoveries=discoveries,gradient=gg,uses_potential=False)
                g,pts=gg,union;last_points=union
                # The small un-audited value must not remain the best record
                # after a global discovery finds a missed pair of events.
                if best is not None and np.max(abs(best[1]-mu))<1e-12:best=None
                error=float(max(abs(g)))
                if best is None or error<best[0]:best=(error,mu.copy(),pts.copy())
            try:
                H=count_jacobian(poly,mu,pts)
                if mode=='finite_difference':
                    hh=2e-5
                    H=np.column_stack([(evaluate(mu+hh*d,True)[0]-evaluate(mu-hh*d,True)[0])/(2*hh) for d in np.eye(2)])
                delta=np.linalg.solve(H,-g)
            except (ValueError,np.linalg.LinAlgError):
                delta=-.08*g/max(np.linalg.norm(g),1e-12)
            delta/=max(1.,max(abs(delta))/.18)
            old_norm=np.linalg.norm(g);old_slope=float(g@delta);accepted=False
            for alpha in [1.,.5,.25,.125,.0625]:
                trial=np.clip(mu+alpha*delta,-1.5,1.5)
                gt,pp=evaluate(trial)
                # A count-vector norm need not decrease along a convex
                # descent path when a new phase-root pair is born. A
                # nonpositive directional slope also certifies descent
                # along this segment without evaluating any potential.
                directional=float(gt@delta)
                if np.linalg.norm(gt)<old_norm*(1-.02*alpha) or (old_slope<0 and directional<=0) or max(abs(gt))<tolerance:
                    mu=trial;accepted=True;break
            if not accepted:break
    # Near a birth/death of phase roots, globalization using the gradient norm
    # can stall. MINPACK's trust region supplies a count-only fallback, using
    # the same analytic derivative and fresh event discovery at every point.
    _,mu,pts=best
    for seed in [mu,np.array([-.15,-.15]),np.zeros(2)]:
        cache={}
        def pair(m):
            nonlocal evaluations,discoveries
            key=tuple(np.asarray(m,float))
            if cache.get('key')!=key:
                pp=discover(poly,m,fallback_side);gg=count_equations(poly,m,pp)
                cache.update(key=key,g=gg,points=pp)
                evaluations+=1;discoveries+=1
            return cache['g'],cache['points']
        def jac(m):
            gg,pp=pair(m)
            try:return count_jacobian(poly,m,pp)
            except ValueError:return np.eye(2)
        rr=root(lambda m:pair(m)[0],seed,jac=jac,
                options={'xtol':1e-9,'maxfev':120,'factor':.2})
        if not np.isfinite(rr.x).all() or max(abs(rr.x))>1.5:continue
        pp=discover(poly,rr.x,final_side);gg=count_equations(poly,rr.x,pp);discoveries+=1
        if max(abs(gg))<tolerance:
            return dict(mu=rr.x,points=pp,success=True,status='trust_region_fallback',gradient=gg,
                        seconds=time.perf_counter()-started,steps=steps,evaluations=evaluations,
                        discoveries=discoveries,uses_potential=False)
    audited=discover(poly,mu,final_side);g=count_equations(poly,mu,audited)
    return dict(mu=mu,points=audited,success=bool(max(abs(g))<tolerance),status='unresolved',
                gradient=g,seconds=time.perf_counter()-started,steps=steps,evaluations=evaluations,
                discoveries=discoveries+1,uses_potential=False)


# Deterministic generic two-radius GBZ solver for short_range and long_range Laurent bands.
import argparse, hashlib, json, multiprocessing, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from example_models import MODEL_IDS_2D,load_2d_terms
from reproduction_paths import gbz_dir, spectrum_data_path

MODEL_TERMS={name:load_2d_terms(name) for name in MODEL_IDS_2D}

def coefficients(energy,model):
    out=dict(MODEL_TERMS[model]);out[(0,0)]=out.get((0,0),0j)-complex(energy)
    return {p:c for p,c in out.items() if c!=0}

def gpu_seed_solve(energies,model,n=256,sweeps=64,batch=1024):
    """Phase-pooled conditional-root order-statistic updates on CUDA.

    Conditional polynomial roots use a fixed-iteration Durand--Kerner solve,
    avoiding the very expensive batched general eigensolver compilation.
    """
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as xp
    from jax import lax
    devices=jax.devices('gpu')
    if not devices:raise RuntimeError('CUDA required; CPU fallback prohibited')
    terms=MODEL_TERMS[model]; powers_np=np.array([*terms.keys(),(0,0)],dtype=int)
    coeff_np=np.array([*terms.values(),0j],dtype=complex)
    degree_np=np.array([powers_np[:,a].max()-powers_np[:,a].min() for a in (0,1)],dtype=int)
    order_np=np.array([-powers_np[:,a].min() for a in (0,1)],dtype=int)
    powers=xp.asarray(powers_np); theta=2*xp.pi*(xp.arange(n,dtype=xp.float64)+.371)/n
    selectors=[]
    for axis in (0,1):
        lo=int(powers_np[:,axis].min()); degree=int(degree_np[axis])
        selectors.append(xp.asarray(powers_np[:,axis,None]-lo==np.arange(degree+1)[None,:],dtype=xp.float64))
    def polynomial_roots(desc,degree):
        # desc contains the degree lower coefficients of each monic polynomial,
        # in descending order. Use a deterministic Cauchy-radius circle.
        radius=1+xp.max(xp.abs(desc),axis=-1)
        angle=2*xp.pi*(xp.arange(degree,dtype=xp.float64)+.3)/degree
        z=radius[...,None]*xp.exp(1j*angle)
        def dk_step(_,z):
            value=xp.ones_like(z)
            for k in range(degree):value=value*z+desc[...,k,None]
            delta=z[..., :,None]-z[...,None,:]
            delta=delta+xp.eye(degree,dtype=xp.complex128)*1.
            denom=xp.prod(delta,axis=-1)
            denom=xp.where(xp.abs(denom)>1e-280,denom,1e-280+0j)
            return z-value/denom
        return lax.fori_loop(0,96,dk_step,z)
    def update(c,mu,axis):
        other=1-axis;degree=int(degree_np[axis]);order=int(order_np[axis])
        factors=xp.exp(mu[:,other,None,None]*powers[None,None,:,other]+1j*theta[None,:,None]*powers[None,None,:,other])
        a=xp.einsum('bnp,bp,pk->bnk',factors,c,selectors[axis])
        lead=a[...,-1];safe=xp.where(xp.abs(lead)>1e-280,lead,1e-280+0j)
        desc=-a[...,:degree][...,::-1]/safe[...,None]
        roots=polynomial_roots(desc,degree)
        logs=xp.sort(xp.log(xp.maximum(xp.abs(roots),1e-280)).reshape((len(c),n*degree)),axis=-1)
        rank=order*n;center=.5*(logs[:,rank-1]+logs[:,rank])
        return mu.at[:,axis].set(xp.clip(center,-1.5,1.5))
    @jax.jit
    def kernel(c):
        def iteration(_,mu):return update(c,update(c,mu,0),1)
        return lax.fori_loop(0,sweeps,iteration,xp.zeros((batch,2),dtype=xp.float64))
    started=time.perf_counter();out=[]
    for first in range(0,len(energies),batch):
        e=energies[first:first+batch];padded=np.pad(e,(0,batch-len(e)),mode='edge')
        c=np.broadcast_to(coeff_np,(batch,len(coeff_np))).copy();c[:,-1]=-padded
        out.append(np.asarray(kernel(jax.device_put(c,devices[0])))[:len(e)])
        if first%(batch*4)==0:print(f'GPU {model} root-count seeds {min(first+batch,len(energies))}/{len(energies)}; {time.perf_counter()-started:.1f}s',flush=True)
    info=dict(device=str(devices[0]),jax=jax.__version__,phase_samples=n,sweeps=sweeps,energy_batch=batch,seconds_including_jit=time.perf_counter()-started,uses_potential=False,conditional_degrees=degree_np.tolist(),negative_orders=order_np.tolist(),method='batched fixed-iteration Durand-Kerner roots and phase-pooled root-modulus order statistics')
    return np.concatenate(out),info

def worker(item):
    idx,energy,seed,model,grid=item;started=time.perf_counter();poly=Polynomial(coefficients(energy,model))
    try:
        result=solve(poly,start=seed,allow_symmetry=False,
                     initial_side=grid['cpu_initial_side'],
                     audit_sides=(grid['audit_side_low'],grid['audit_side_high']),
                     fallback_side=grid['fallback_side'],final_side=grid['final_side'])
        mu=np.asarray(result['mu']);points=np.asarray(result['points']);gradient=np.array(result.get('gradient',count_equations(poly,mu,points)))
        accepted=False;phase_error=0.;residual=0.;phase_counts=[]
        if result['success'] and len(points):
            p24=discover(poly,mu,grid['validation_side_low']);p36=discover(poly,mu,grid['validation_side_high']);points=deduplicate(np.r_[p24,p36]);gradient=count_equations(poly,mu,points)
            phase_counts=[len(p24),len(p36),len(points)]
            if len(p24)==len(p36)==len(points):
                distance=np.linalg.norm((p24[:,None]-p36[None,:]+np.pi)%(2*np.pi)-np.pi,axis=-1)
                phase_error=float(max(distance.min(axis=0).max(),distance.min(axis=1).max()))
                deriv=poly.derivatives(mu,points);det=np.imag(deriv[:,0].conj()*deriv[:,1]);regular=abs(det)/np.maximum(np.sum(abs(deriv)**2,axis=1),1e-300)>1e-8
                residual=float(max(abs(poly.value(mu,points))))
                accepted=bool(np.max(abs(gradient))<1e-7 and residual<1e-8 and phase_error<1e-6 and regular.all())
        return dict(index=int(idx),model=model,energy=[float(energy.real),float(energy.imag)],mu=mu.tolist(),points=points.tolist(),gradient=gradient.tolist(),native_success=bool(result['success']),accepted=accepted,phase_counts=phase_counts,phase_error=phase_error,characteristic_residual=residual,status=result['status'],seconds=time.perf_counter()-started,uses_potential=False)
    except Exception as error:
        return dict(index=int(idx),model=model,energy=[float(energy.real),float(energy.imag)],accepted=False,error=repr(error),seconds=time.perf_counter()-started)

def main():
    parser=argparse.ArgumentParser(description='Frozen deterministic short_range/long_range GBZ on saved OBC-inside energies')
    parser.add_argument('model',choices=tuple(MODEL_TERMS))
    parser.add_argument('--obc-spectrum',type=Path,default=None,
                        help='saved root-gap NPZ containing real, imag, energy, and inside')
    parser.add_argument('--output-dir',type=Path,default=None)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--gpu-batch',type=int,default=1024,
                        help='padded number of energies in each CUDA root-count seed batch')
    parser.add_argument('--phase-samples',type=int,default=256)
    parser.add_argument('--sweeps',type=int,default=64)
    parser.add_argument('--cpu-initial-side',type=int,default=8)
    parser.add_argument('--audit-side-low',type=int,default=12)
    parser.add_argument('--audit-side-high',type=int,default=20)
    parser.add_argument('--fallback-side',type=int,default=14)
    parser.add_argument('--final-side',type=int,default=24)
    parser.add_argument('--validation-side-low',type=int,default=24)
    parser.add_argument('--validation-side-high',type=int,default=36)
    args=parser.parse_args()
    custom_settings=(args.workers!=8 or args.gpu_batch!=1024 or args.phase_samples!=256
                     or args.sweeps!=64 or args.cpu_initial_side!=8
                     or args.audit_side_low!=12 or args.audit_side_high!=20
                     or args.fallback_side!=14 or args.final_side!=24
                     or args.validation_side_low!=24 or args.validation_side_high!=36)
    if args.output_dir is None and (args.obc_spectrum is not None or custom_settings):
        parser.error('custom GBZ inputs/settings require --output-dir to preserve canonical results')
    obc_path=(args.obc_spectrum.resolve() if args.obc_spectrum else
              spectrum_data_path(args.model,'rootgap','gpu'))
    out=(args.output_dir.resolve() if args.output_dir else gbz_dir(args.model))
    out.mkdir(parents=True,exist_ok=True)
    obc_summary_path=obc_path.with_name(f'{args.model}_rootgap_summary.json')
    if not obc_summary_path.is_file():
        # Accept the legacy generic summary name used by earlier saved runs.
        obc_summary_path=obc_path.with_name(f'{args.model}_summary.json')
    if not obc_path.is_file():raise FileNotFoundError(obc_path)
    if not obc_summary_path.is_file():raise FileNotFoundError(f'matching OBC summary required: {obc_summary_path}')
    obc_summary=json.loads(obc_summary_path.read_text())
    if obc_summary.get('model')!=args.model:
        raise ValueError(f'OBC summary model {obc_summary.get("model")} does not match {args.model}')
    # Canonical spectrum summaries identify the model but do not necessarily
    # duplicate its hopping table.  When terms are recorded, verify them; when
    # they are omitted, use the canonical coefficients selected by the model.
    if 'terms' in obc_summary:
        import ast
        saved_terms={ast.literal_eval(k):complex(*v) for k,v in obc_summary['terms'].items()}
        if saved_terms!=MODEL_TERMS[args.model]:
            raise ValueError('OBC summary hopping terms do not match the selected GBZ model')
    obc_sha256=hashlib.sha256(obc_path.read_bytes()).hexdigest()
    with np.load(obc_path,allow_pickle=False) as source:
        required={'real','imag','energy','inside'}
        if not required.issubset(source.files):
            raise ValueError(f'OBC spectrum is missing required arrays: {sorted(required-set(source.files))}')
        real=np.asarray(source['real'],dtype=float);imag=np.asarray(source['imag'],dtype=float)
        all_energies=np.asarray(source['energy'],dtype=np.complex128).reshape(-1)
        inside=np.asarray(source['inside'],dtype=bool).reshape(-1)
    expected_count=len(real)*len(imag)
    if len(all_energies)!=expected_count or len(inside)!=expected_count:
        raise ValueError('OBC energy and inside arrays do not match the saved rectangular energy grid')
    expected_energies=(real[None,:]+1j*imag[:,None]).reshape(-1)
    if not np.array_equal(all_energies,expected_energies):
        raise ValueError('OBC energy array is not in the declared real/imag grid order')
    obc_grid_indices=np.flatnonzero(inside)
    energies=all_energies[obc_grid_indices]
    if not len(energies):raise ValueError('OBC inside mask selects no energies')
    if not np.isfinite(energies).all():raise ValueError('OBC inside mask includes non-finite energies')
    started=time.perf_counter()
    print(f'{args.model}: selected {len(energies)} inside energies from saved OBC grid of {len(all_energies)}; no outside energies will be evaluated',flush=True)
    grid_settings=dict(cpu_initial_side=args.cpu_initial_side,audit_side_low=args.audit_side_low,
                       audit_side_high=args.audit_side_high,fallback_side=args.fallback_side,
                       final_side=args.final_side,validation_side_low=args.validation_side_low,
                       validation_side_high=args.validation_side_high)
    seeds,gpu_info=gpu_seed_solve(energies,args.model,n=args.phase_samples,
                                  sweeps=args.sweeps,batch=args.gpu_batch)
    np.savez_compressed(out/'gbz_gpu_seeds.npz',energy=energies,mu=seeds)
    print(f'{args.model} GPU seed pass complete:',gpu_info,flush=True)
    items=[(i,e,seed,args.model,grid_settings) for i,(e,seed) in enumerate(zip(energies,seeds))];rows=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool,(out/'gbz_cases.jsonl').open('w') as stream:
        for i,row in enumerate(pool.map(worker,items,chunksize=8)):
            row['obc_grid_flat_index']=int(obc_grid_indices[i])
            rows.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n')
            if (i+1)%256==0 or i+1==len(energies):
                stream.flush();print(f'{args.model} root-count polished {i+1}/{len(energies)}; accepted {sum(r["accepted"] for r in rows)}; elapsed {time.perf_counter()-started:.1f}s',flush=True)
    accepted=[r for r in rows if r['accepted']]
    if not accepted:raise RuntimeError('No energies passed the uniform GBZ acceptance checks')
    terms=MODEL_TERMS[args.model]
    zero_count=sum(r.get('status')=='zero_count_no_phase_roots' for r in rows)
    unresolved=sum(r.get('status')=='unresolved' or 'error' in r for r in rows)
    summary=dict(model=args.model,terms={str(k):[complex(v).real,complex(v).imag] for k,v in terms.items()},energy_source='saved OBC inside-mask energies',obc_spectrum_path=str(obc_path),obc_spectrum_sha256=obc_sha256,obc_summary_path=str(obc_summary_path),obc_grid_shape=[len(imag),len(real)],obc_grid_count=len(all_energies),obc_inside_mask_sha256=hashlib.sha256(inside.tobytes()).hexdigest(),obc_inside_count=len(energies),selected_energy_count=len(energies),outside_energy_count_skipped=int((~inside).sum()),selected_energy_indexing='row-major flat indices from OBC inside mask; recorded per case as obc_grid_flat_index',selected_energy_range={'real':[float(energies.real.min()),float(energies.real.max())],'imag':[float(energies.imag.min()),float(energies.imag.max())]},root_count_grid_settings={'gpu_conditional_phase_samples':args.phase_samples,**grid_settings},uniform_single_pass=False,adaptive_energy_refinement=False,stochastic_energy_selection=False,energy_specific_rules=False,energies=len(energies),accepted_energies=len(accepted),zero_count_no_phase_root_energies=zero_count,unresolved_energies=unresolved,nonaccepted_energies=len(rows)-len(accepted),regular_phase_points=sum(len(r['points']) for r in accepted),gpu=gpu_info,workers=args.workers,total_seconds=time.perf_counter()-started,max_gradient=max(max(abs(np.asarray(r['gradient']))) for r in accepted),max_characteristic_residual=max(r['characteristic_residual'] for r in accepted),mu_range={'min':np.min([r['mu'] for r in accepted],axis=0).tolist(),'max':np.max([r['mu'] for r in accepted],axis=0).tolist()},ronkin_values_evaluated=0,conjugation_reuse=False,xy_exchange_or_equal_radius_constraint=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),fresh_root_gap_calculation=True,reused_gbz_data=False)
    (out/'gbz_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
