"""Shared JAX polynomial-root and fixed-grid RootGap kernels (2D/3D)."""
from __future__ import annotations

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np


def _cuberoot(z):
    return jnp.where(jnp.abs(z)>0,
        jnp.abs(z)**(1.0/3.0)*jnp.exp(1j*jnp.angle(z)/3.0),0.0+0.0j)


def _cardano(monic):
    a,b,c=monic[...,1],monic[...,2],monic[...,3]
    p=b-a*a/3.0
    q=2.0*a*a*a/27.0-a*b/3.0+c
    sd=jnp.sqrt((q/2.0)**2+(p/3.0)**3)
    up,down=-q/2.0+sd,-q/2.0-sd
    use_up=jnp.abs(up)>=jnp.abs(down)
    u=_cuberoot(jnp.where(use_up,up,down))
    v_regular=-p/(3.0*jnp.where(jnp.abs(u)>1e-280,u,1.0+0.0j))
    v_other=_cuberoot(jnp.where(use_up,down,up))
    v=jnp.where(jnp.abs(u)>1e-280,v_regular,v_other)
    omega=-.5+.8660254037844386j
    roots=jnp.stack((u+v,omega*u+jnp.conj(omega)*v,
                     jnp.conj(omega)*u+omega*v),axis=-1)-a[...,None]/3.0
    return roots


def _quadratic_pair(a,b,c):
    disc=jnp.sqrt(b*b-4*a*c)
    plus,minus=b+disc,b-disc
    q=-.5*jnp.where(jnp.abs(plus)>=jnp.abs(minus),plus,minus)
    safe=jnp.where(jnp.abs(q)>1e-280,q,1.0+0.0j)
    r0,r1=q/a,c/safe
    fallback=jnp.stack(((-b+disc)/(2*a),(-b-disc)/(2*a)),axis=-1)
    return jnp.where((jnp.abs(q)>1e-280)[...,None],jnp.stack((r0,r1),axis=-1),fallback)


def _ferrari(monic):
    A,B,C,D=(monic[...,i] for i in (1,2,3,4))
    p=B-3*A*A/8.0
    q=C-A*B/2.0+A**3/8.0
    r=D-A*C/4.0+A*A*B/16.0-3*A**4/256.0
    biquad=jnp.abs(q)<=1e-14*jnp.maximum(1.0,jnp.maximum(jnp.abs(p),jnp.abs(r)))
    disc=jnp.sqrt(p*p-4*r)
    s0=jnp.sqrt((-p+disc)/2.0)
    s1=jnp.sqrt((-p-disc)/2.0)
    roots_bi=jnp.stack((s0,-s0,s1,-s1),axis=-1)-A[...,None]/4.0

    # Resolvent cubic, matching the production Ferrari factorization.
    ca,cb,cc=2*p,p*p-4*r,-q*q
    resolvent=jnp.stack((jnp.ones_like(ca),ca,cb,cc),axis=-1)
    mroots=_cardano(resolvent)
    m=jnp.take_along_axis(mroots,jnp.argmax(jnp.abs(mroots),axis=-1)[...,None],axis=-1)[...,0]
    alpha=jnp.sqrt(m)
    safe_alpha=jnp.where(jnp.abs(alpha)>1e-280,alpha,1.0+0.0j)
    delta=q/safe_alpha
    beta=(p+m-delta)/2.0
    gamma=(p+m+delta)/2.0
    first=_quadratic_pair(jnp.ones_like(alpha),alpha,beta)
    second=_quadratic_pair(jnp.ones_like(alpha),-alpha,gamma)
    roots_f=jnp.concatenate((first,second),axis=-1)-A[...,None]/4.0
    roots_f=jnp.where((jnp.abs(alpha)>1e-280)[...,None],roots_f,roots_bi)
    return jnp.where(biquad[...,None],roots_bi,roots_f)


def _aberth(monic):
    degree=monic.shape[-1]-1
    coeffmag=jnp.abs(monic)
    cmax=jnp.max(coeffmag[...,1:],axis=-1)
    radius=jnp.maximum(1.0,2.0*cmax**(1.0/degree))
    angles=2*jnp.pi*(jnp.arange(degree,dtype=jnp.float64)+.3)/degree
    roots=radius[...,None]*jnp.exp(1j*angles)
    identity=jnp.eye(degree,dtype=bool)

    def iteration(_i,z):
        value=jnp.broadcast_to(monic[...,:1],z.shape)
        deriv=jnp.zeros_like(z)
        for k in range(1,degree+1):
            deriv=deriv*z+value
            value=value*z+monic[...,k:k+1]
        newton=value/jnp.where(jnp.abs(deriv)>1e-300,deriv,1.0+0.0j)
        diff=z[..., :,None]-z[...,None,:]
        reciprocal=jnp.where(identity,0.0+0.0j,
            1.0/jnp.where(jnp.abs(diff)>1e-300,diff,1.0+0.0j))
        repulsion=jnp.sum(reciprocal,axis=-1)
        den=1.0-newton*repulsion
        corr=jnp.where(jnp.abs(den)>1e-300,
                       newton/jnp.where(jnp.abs(den)>1e-300,den,1.0+0.0j),
                       0.0+0.0j)
        return z-jnp.where(jnp.isfinite(corr),corr,0.0+0.0j)
    return jax.lax.fori_loop(0,256,iteration,roots)


def polynomial_roots(coefficients, tolerance=1e-10):
    """Root and residual-audit descending coefficients; degree is static, 1–4."""
    degree = coefficients.shape[-1]-1
    lead = coefficients[..., :1]
    safe_lead = jnp.where(jnp.abs(lead)>1e-300, lead, 1.0+0.0j)
    monic = coefficients/safe_lead
    if degree == 1:
        roots = -monic[..., 1:2]
    elif degree == 2:
        b, c = monic[..., 1], monic[..., 2]
        sd = jnp.sqrt(b*b-4*c)
        q = -0.5*jnp.where(jnp.abs(b+sd)>=jnp.abs(b-sd), b+sd, b-sd)
        qsafe = jnp.where(jnp.abs(q)>1e-280, q, 1.0+0.0j)
        r0, r1 = q, c/qsafe
        repeated = jnp.stack((-b/2+sd/2, -b/2-sd/2), axis=-1)
        roots = jnp.where((jnp.abs(q)>1e-280)[..., None],
                          jnp.stack((r0, r1), axis=-1), repeated)
    elif degree == 3:
        roots = _cardano(monic)
    elif degree == 4:
        roots = _ferrari(monic)
    else:
        raise ValueError("conditional polynomial degree must be in [1,4]")

    # Cardano's cubic roots need no extra step on the tested coefficient
    # families; Ferrari's quartic roots benefit from two guarded steps. The
    # residual/Vieta audit below still sends any unreliable packet to Aberth.
    polish_steps = 0 if degree == 3 else (2 if degree == 4 else 0)
    for _ in range(polish_steps):
        value = jnp.broadcast_to(monic[..., :1], roots.shape)
        deriv = jnp.zeros_like(roots)
        for k in range(1, degree+1):
            deriv = deriv*roots + value
            value = value*roots + monic[..., k:k+1]
        step = value/jnp.where(jnp.abs(deriv)>1e-280, deriv, 1.0+0.0j)
        roots = roots-jnp.where(jnp.abs(deriv)>1e-280, step, 0.0+0.0j)

    def quality(z):
        value=jnp.broadcast_to(monic[...,:1],z.shape)
        scale=jnp.broadcast_to(jnp.abs(monic[...,:1]),z.shape)
        radius=jnp.abs(z)
        for k in range(1,degree+1):
            value=value*z+monic[...,k:k+1]
            scale=scale*radius+jnp.abs(monic[...,k:k+1])
        residual=jnp.abs(value)/jnp.maximum(scale,1e-300)
        reconstructed=jnp.ones(coefficients.shape[:-1]+(1,),dtype=jnp.complex128)
        for root_index in range(degree):
            expanded=jnp.zeros(coefficients.shape[:-1]+(root_index+2,),dtype=jnp.complex128)
            expanded=expanded.at[...,:-1].add(reconstructed)
            expanded=expanded.at[...,1:].add(-z[...,root_index:root_index+1]*reconstructed)
            reconstructed=expanded
        vieta=jnp.max(jnp.abs(reconstructed-monic)/jnp.maximum(1.0,jnp.abs(monic)),axis=-1)
        finite=jnp.all(jnp.isfinite(z),axis=-1)&jnp.all(jnp.isfinite(residual),axis=-1)
        valid=(finite&(jnp.max(residual,axis=-1)<=max(100*tolerance,1e-9))
               &(vieta<=max(100*tolerance,1e-9))&(jnp.abs(lead[...,0])>1e-300))
        return valid

    # Use the efficient formula when audited. If any polynomial in this
    # fixed-grid packet fails, rerun the packet with the robust JAX Aberth
    # method rather than silently accepting an incomplete root set.
    roots=jax.lax.cond(jnp.all(quality(roots)),lambda _:roots,
                       lambda _: _aberth(monic),operand=None)
    valid=quality(roots)
    return roots, valid


def _complex_power(z, power):
    if power < 0:
        return 1.0/(z**(-power))
    return z**power


class FixedGridRootGap:
    """JAX fixed-grid RootGap scorer shared by CPU/GPU, dimensions 2 and 3."""
    def __init__(self, terms, dimension, backend, radius_count, phase_count,
                 radius_window, phase_shifts=(0.5,), gap_threshold=0.0016,
                 tolerance=1e-10):
        if backend not in ("cpu", "gpu"):
            raise ValueError("backend must be cpu or gpu")
        platform = "cpu" if backend == "cpu" else "gpu"
        devices = jax.devices(platform)
        if not devices:
            raise RuntimeError(f"requested JAX {platform} backend unavailable")
        self.device = devices[0]
        self.jax = jax
        self.backend = backend
        self.dimension = int(dimension)
        self.terms = terms
        self.powers = np.asarray(list(terms), dtype=np.int32)
        self.hoppings = np.asarray(list(terms.values()), dtype=np.complex128)
        if self.powers.ndim != 2 or self.powers.shape[1] != dimension:
            raise ValueError("Laurent support dimension mismatch")
        self.ranges = [(int(self.powers[:, i].min()), int(self.powers[:, i].max()))
                       for i in range(dimension)]
        self.degrees = [hi-lo for lo, hi in self.ranges]
        if any(d < 1 or d > 4 for d in self.degrees):
            raise ValueError("per-axis conditional degree must lie in [1,4]")
        self.radius_count = int(radius_count)
        self.phase_count = int(phase_count)
        self.radius_window = tuple(map(float, radius_window))
        self.phase_shifts = tuple(map(float, phase_shifts))
        self.threshold = float(gap_threshold)
        self.tolerance = float(tolerance)
        self.axis = jnp.asarray(np.linspace(*self.radius_window, self.radius_count,
                                           dtype=np.float64))
        self._score_one = jax.jit(self._build_score_one())
        # Keep this as a scalar map. Supplying ``batch_size`` makes lax.map
        # lower each chunk through vmap; under that transformation, the
        # per-energy conditional quartic Aberth fallback becomes a select and
        # both branches are evaluated. That made the long-range GPU scan run
        # the 256-step fallback even when every Ferrari root passed its audit.
        self._score_batch = jax.jit(lambda energies: jax.lax.map(
            self._score_one, energies))
        self._score_batch_by_size = {}

    def _build_conditional(self, energy, coord, radial_indices, angles):
        """Build coefficients for mapped radial tuples and fixed phase tuples."""
        xp = jnp
        lo, hi = self.ranges[coord]
        degree = hi-lo
        if self.dimension == 2:
            other = 1-coord
            z = xp.exp(self.axis[radial_indices][:, None]
                       + 1j*angles[None, :, 0])
            coeff = xp.zeros((radial_indices.shape[0], angles.shape[0], degree+1),
                             dtype=xp.complex128)
            for power, hop in zip(self.powers, self.hoppings):
                k = degree-(int(power[coord])-lo)
                term = hop*_complex_power(z, int(power[other]))
                coeff = coeff.at[..., k].add(term)
        else:
            other = [j for j in range(3) if j != coord]
            # radial_indices contains pairs encoded by flattened r×r index.
            r0, r1 = radial_indices//self.radius_count, radial_indices%self.radius_count
            z0 = xp.exp(self.axis[r0, None]+1j*angles[None, :, 0])
            z1 = xp.exp(self.axis[r1, None]+1j*angles[None, :, 1])
            coeff = xp.zeros((radial_indices.shape[0], angles.shape[0], degree+1),
                             dtype=xp.complex128)
            for power, hop in zip(self.powers, self.hoppings):
                k = degree-(int(power[coord])-lo)
                term = (hop*_complex_power(z0, int(power[other[0]]))
                        *_complex_power(z1, int(power[other[1]])))
                coeff = coeff.at[..., k].add(term)
        # E is subtracted from the zero-power coefficient.
        eindex = degree-(-lo)
        coeff = coeff.at[..., eindex].add(-energy)
        return coeff

    def _axis_bounds(self, energy, coord, phase_angles):
        degree = self.degrees[coord]
        pole = -self.ranges[coord][0]

        def bounds_from_coeff(coeff):
            if degree == 2:
                c0, c1, c2 = coeff[..., 2], coeff[..., 1], coeff[..., 0]
                abs0, abs2 = jnp.abs(c0), jnp.abs(c2)
                product = c2*c0
                q = -c1/(2*jnp.sqrt(product))
                arg = jnp.maximum(1.0, 0.5*(jnp.abs(q+1.0)+jnp.abs(q-1.0)))
                half = jnp.arccosh(arg)
                center = 0.5*(jnp.log(jnp.maximum(abs0,1e-300))
                              -jnp.log(jnp.maximum(abs2,1e-300)))
                low, high = center-half, center+half
                valid = ((abs0>1e-300)&(abs2>1e-300)
                         &jnp.isfinite(low)&jnp.isfinite(high))
                return low,high,valid
            roots, valid = polynomial_roots(coeff, self.tolerance)
            logs = jnp.sort(jnp.log(jnp.maximum(jnp.abs(roots), 1e-300)), axis=-1)
            return logs[...,pole-1],logs[...,pole],valid

        if self.dimension == 2:
            radial = jnp.arange(self.radius_count, dtype=jnp.int32)
            coeff = self._build_conditional(energy, coord, radial, phase_angles)
            low,high,valid=bounds_from_coeff(coeff)
            lower = jnp.max(low, axis=1)
            upper = jnp.min(high, axis=1)
            return lower, upper, jnp.all(valid, axis=1)

        radial_pairs = jnp.arange(self.radius_count*self.radius_count, dtype=jnp.int32)
        def one_pair(pair):
            coeff=self._build_conditional(energy,coord,pair[None],phase_angles)
            low,high,valid=bounds_from_coeff(coeff)
            return (jnp.max(low,axis=1),jnp.min(high,axis=1),jnp.all(valid,axis=1))
        # Fixed batches cap intermediates while vectorizing four radius pairs.
        mapped = jax.lax.map(one_pair, radial_pairs, batch_size=4)
        return mapped[0], mapped[1], mapped[2]

    def _build_score_one(self):
        xp = jnp
        r, p = self.radius_count, self.phase_count
        angles_2d = [2*xp.pi*(xp.arange(p, dtype=xp.float64)+shift)/p
                     for shift in self.phase_shifts]
        if self.dimension == 2:
            phase_arrays = [a[:, None] for a in angles_2d]
        else:
            phase_arrays = [xp.stack(xp.meshgrid(a, a, indexing="ij"), axis=-1).reshape(-1, 2)
                            for a in angles_2d]

        def score(energy):
            shift_scores, shift_valids = [], []
            for phase_angles in phase_arrays:
                bounds = [self._axis_bounds(energy, coord, phase_angles)
                          for coord in range(self.dimension)]
                valid = xp.all(xp.stack([b[2] for b in bounds]))
                if self.dimension == 2:
                    x = self.axis
                    lx, ux, vx = bounds[0]
                    ly, uy, vy = bounds[1]
                    a = xp.minimum(x[:, None]-lx[None, :], ux[None, :]-x[:, None])
                    b = xp.minimum(x[None, :]-ly[:, None], uy[:, None]-x[None, :])
                    gap = xp.minimum(a, b)
                else:
                    x = self.axis
                    lx, ux, _ = bounds[0]
                    ly, uy, _ = bounds[1]
                    lz, uz, _ = bounds[2]
                    a = xp.minimum(x[:, None, None]-lx.reshape(r,r)[None,:,:],
                                   ux.reshape(r,r)[None,:,:]-x[:, None,None])
                    b = xp.minimum(x[None,:,None]-ly.reshape(r,r)[:,None,:],
                                   uy.reshape(r,r)[:,None,:]-x[None,:,None])
                    c = xp.minimum(x[None,None,:]-lz.reshape(r,r)[:,:,None],
                                   uz.reshape(r,r)[:,:,None]-x[None,None,:])
                    gap = xp.minimum(xp.minimum(a,b),c)
                score_value = xp.max(gap)
                shift_scores.append(score_value)
                shift_valids.append(valid & xp.all(xp.isfinite(gap)))
            return xp.max(xp.stack(shift_scores)), xp.all(xp.stack(shift_valids))
        return score

    def score_one(self, energy):
        score, valid = self._score_one(jnp.asarray(energy, jnp.complex128))
        self.jax.block_until_ready((score, valid))
        return float(np.asarray(score)), bool(np.asarray(valid))

    def score_batch(self, energies, batch_size=1):
        host = np.asarray(energies, dtype=np.complex128).reshape(-1)
        batch_size = int(batch_size)
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if batch_size == 1:
            batch_solver = self._score_batch
        else:
            batch_solver = self._score_batch_by_size.get(batch_size)
            if batch_solver is None:
                batch_solver = jax.jit(lambda values: jax.lax.map(
                    self._score_one, values, batch_size=batch_size))
                self._score_batch_by_size[batch_size] = batch_solver
        result = batch_solver(jax.device_put(host, self.device))
        self.jax.block_until_ready(result)
        return np.asarray(result[0]), np.asarray(result[1], dtype=bool)
