#!/usr/bin/env python3
"""Command-line spectrum scan runner for the 2D Ronkin CPU backend."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor, wait
import sys
import numpy as np
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ["JAX_PLATFORMS"] = "cpu"
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
from example_models import MODEL_IDS_2D, load_2d_terms
from reproduction_paths import spectrum_dir
from solver import (BATCH_SIZE, REAL_GRID, IMAG_GRID, GLOBAL_PHASE_SIDE, PHASE_SIDE,
                    CERT_PHASE_SIDE, PHASE_SHIFTS, MU_LIMIT, MU_GLOBAL_SIDE,
                    GLOBAL_CANDIDATES, GRADIENT_STEPS, FINITE_DIFFERENCE_STEP,
                    FLATNESS_STEPS, FLATNESS_TOL, build)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("model",choices=MODEL_IDS_2D);ap.add_argument("--output-dir",default=None)
    ap.add_argument("--batch-size",type=int,default=1);ap.add_argument("--energy-limit",type=int,default=None)
    a=ap.parse_args();batch_size=a.batch_size
    if batch_size!=1:ap.error("CPU reproduction is deliberately one energy at a time; batch-size must be 1")
    if a.energy_limit is not None and a.output_dir is None:
        ap.error("partial scans require --output-dir so they do not replace canonical full-scan data")
    out=Path(a.output_dir).resolve() if a.output_dir else spectrum_dir(a.model,"ronkin","cpu")
    out.mkdir(parents=True,exist_ok=True)
    terms=load_2d_terms(a.model)
    solve,device=build(terms)
    real=np.round(np.arange(REAL_GRID[0],REAL_GRID[1]+REAL_GRID[2]*.01,REAL_GRID[2]),10)
    imag=np.round(np.arange(IMAG_GRID[0],IMAG_GRID[1]+IMAG_GRID[2]*.01,IMAG_GRID[2]),10)
    energy=(real[None,:]+1j*imag[:,None]).ravel();n=len(energy)
    if a.energy_limit is not None:
        if a.energy_limit<1:ap.error("energy-limit must be positive")
        energy=energy[:a.energy_limit];n=len(energy)
    started_utc=datetime.now(timezone.utc).isoformat()
    mu=np.empty((n,2));rmin=np.empty(n);score=np.empty(n);flat=np.empty(n,bool);stencil=np.empty((n,2))
    # Compile the exact full and tail batch shapes before reporting scan time.
    def mem():
        return "CPU backend, serial one-energy solve"
    def monitored(label,call):
        began=time.perf_counter()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(call)
            while True:
                done,_=wait((future,),timeout=30)
                if done:break
                print(f"{a.model} {label} still-running seconds={time.perf_counter()-began:.0f} {mem()}",flush=True)
            return future.result()
    warm_started=time.perf_counter()
    print(f"{a.model} CPU Ronkin extra-fine start n={n} batch={batch_size} grid=global{GLOBAL_PHASE_SIDE}/opt{PHASE_SIDE}/cert{CERT_PHASE_SIDE} {mem()}",flush=True)
    seed=np.asarray([0.37+0.61j,0.41+0.57j,0.43+0.53j,0.47+0.51j])
    warm_energies=np.resize(seed,batch_size)
    warm_values=monitored("warmup",lambda:solve(jax.device_put(warm_energies,device)));jax.block_until_ready(warm_values)
    tail=n%batch_size
    if tail:
        warm_values=monitored("tail-warmup",lambda:solve(jax.device_put(warm_energies[:tail],device)));jax.block_until_ready(warm_values)
    warmup=time.perf_counter()-warm_started
    print(f"{a.model} CPU Ronkin warmup complete seconds={warmup:.1f} {mem()}",flush=True)
    started=time.perf_counter()
    for first in range(0,n,batch_size):
        last=min(first+batch_size,n);batch_started=time.perf_counter()
        values=monitored(f"batch-start={first}-{last}",lambda:solve(jax.device_put(energy[first:last],device)));jax.block_until_ready(values)
        mu[first:last],rmin[first:last],score[first:last],flat[first:last],stencil[first:last]=[np.asarray(x) for x in values]
        elapsed=time.perf_counter()-started
        print(f"{a.model} CPU Ronkin progress {last}/{n} batch_seconds={time.perf_counter()-batch_started:.2f} elapsed={elapsed:.1f}s rate={last/elapsed:.3f}E/s {mem()}",flush=True)
    inside=~flat;elapsed=time.perf_counter()-started
    summary={"model":a.model,"terms":{str(k):[complex(v).real,complex(v).imag] for k,v in terms.items()},
      "device":str(device),"backend":"CPU-only JAX; serial energy loop (batch=1)","method":"direct Ronkin integral; exact integration over kx via Jensen’s formula and polynomial roots, fixed uniform ky trapezoid quadrature, fixed global mu search and minimization",
      "energy_grid":{"real":list(REAL_GRID),"imag":list(IMAG_GRID),"count":n,"uniform":True},
      "ronkin":{"x_phase_integral":"Jensen formula, exact conditional kx integral","global_mu_grid_side":MU_GLOBAL_SIDE,"global_mu_grid_uniform":True,"global_search_phase_side":GLOBAL_PHASE_SIDE,"optimization_phase_side":PHASE_SIDE,"certification_phase_side":CERT_PHASE_SIDE,"phase_shifts":list(PHASE_SHIFTS),"mu_window":list(MU_LIMIT),"fixed_gradient_iterations":len(GRADIENT_STEPS),"gradient_step_schedule":{str(x):GRADIENT_STEPS.count(x) for x in sorted(set(GRADIENT_STEPS),reverse=True)},"finite_difference_step":FINITE_DIFFERENCE_STEP,"flatness_stencil_steps":list(FLATNESS_STEPS),"flatness_tolerance":FLATNESS_TOL,"energy_batch_size":batch_size,"adaptive_refinement":False,"stochastic":False,"energy_specific_rules":False,"uses_root_gap":False},
      "inside_count":int(inside.sum()),"outside_flat_count":int(flat.sum()),"warmup_seconds":warmup,"scan_seconds_excluding_warmup":elapsed,"total_seconds_including_warmup":warmup+elapsed,"started_utc":started_utc,"finished_utc":datetime.now(timezone.utc).isoformat(),
      "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"classification_note":"inside is a point Ronkin minimum; outside is a certified flat two-scale minimum detected among the same fixed candidate set."}
    np.savez_compressed(out/f"{a.model}_ronkin_spectrum.npz",real=real,imag=imag,energy=energy,inside=inside,ronkin_flat=flat,mu=mu,ronkin_min=rmin,flatness_score=score,flatness_by_scale=stencil)
    (out/f"{a.model}_ronkin_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
if __name__=="__main__":main()
