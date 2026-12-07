#!/usr/bin/env python3
"""Run the fixed root-gap classification on CPU, one energy at a time."""
from __future__ import annotations
from datetime import datetime,timezone
from pathlib import Path
import argparse,collections,hashlib,json,time
import os
import numpy as np
os.environ['JAX_PLATFORMS']='cpu'
ROOT=Path(__file__).resolve().parents[4]
import sys
sys.path.insert(0,str(ROOT))
from example_models import MODEL_IDS_2D,load_2d_terms
from reproduction_paths import spectrum_dir
from solver import (CPUFixedGridRootGap,make_energy_grid,
    RADIUS_COUNT,PHASE_COUNT,WINDOW,PHASE_SHIFTS,ROOT_TOLERANCE,
    GAP_THRESHOLD,REAL_GRID,IMAG_GRID)
STATUS={'outside_witness':0,'inside_no_witness':1,'unresolved':2}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('model',choices=MODEL_IDS_2D)
    ap.add_argument('--output-dir',default=None,
                    help='Override the canonical per-model CPU results directory')
    ap.add_argument('--start-index',type=int,default=0,help='pilot slice only')
    ap.add_argument('--energy-limit',type=int,default=None,help='pilot only; omit for full grid')
    ap.add_argument('--progress-every',type=int,default=25)
    a=ap.parse_args()
    if a.start_index<0 or (a.energy_limit is not None and a.energy_limit<1):ap.error('invalid slice')
    if (a.start_index or a.energy_limit is not None) and a.output_dir is None:
        ap.error('partial scans require --output-dir so they do not replace canonical full-scan data')
    out=(Path(a.output_dir).resolve() if a.output_dir else spectrum_dir(a.model,'rootgap','cpu'))
    out.mkdir(parents=True,exist_ok=True)
    real,imag,all_energy=make_energy_grid()
    stop=len(all_energy) if a.energy_limit is None else min(len(all_energy),a.start_index+a.energy_limit)
    if a.start_index>=len(all_energy):ap.error('start-index outside grid')
    energy=all_energy[a.start_index:stop];n=len(energy)
    terms=load_2d_terms(a.model)
    scorer=CPUFixedGridRootGap(terms)
    print(f'{a.model} CPU rootgap start n={n}/{len(all_energy)} indices={a.start_index}:{stop} grid=R{RADIUS_COUNT}xP{PHASE_COUNT} serial-energies=1',flush=True)
    warm_start=time.perf_counter();scorer(0.37+0.61j);warmup=time.perf_counter()-warm_start
    print(f'{a.model} CPU rootgap warmup complete seconds={warmup:.2f}',flush=True)
    score=np.empty(n,np.float64);valid=np.empty(n,np.bool_)
    start=time.perf_counter()
    for i,e in enumerate(energy):
        score[i],valid[i]=scorer(e)
        if ((i+1)%a.progress_every==0) or i+1==n:
            elapsed=time.perf_counter()-start
            print(json.dumps({'event':'progress','done':i+1,'total':n,'elapsed_seconds':elapsed,
                              'rate_E_per_s':(i+1)/max(elapsed,1e-12)}),flush=True)
    scan=time.perf_counter()-start
    codes=np.full(n,STATUS['unresolved'],np.uint8)
    finite=np.isfinite(score)
    codes[finite&(score>GAP_THRESHOLD)]=STATUS['outside_witness']
    codes[finite&valid&(score<=GAP_THRESHOLD)]=STATUS['inside_no_witness']
    counts=collections.Counter(name for c in codes for name,v in STATUS.items() if v==int(c))
    np.savez_compressed(out/f'{a.model}_rootgap_spectrum.npz',real=real,imag=imag,
                        energy=energy,inside=(codes==STATUS['inside_no_witness']),score=score,
                        status=codes,valid_fraction=valid.astype(np.float64))
    full=a.start_index==0 and stop==len(all_energy)
    summary={'model':a.model,'terms':{str(k):[complex(v).real,complex(v).imag] for k,v in terms.items()},
      'backend':'JAX CPU; one energy passed per solve',
      'solver_file':'implementations/rootgap/d2/cpu/solver.py',
      'root_kernel_file':'implementations/rootgap/core/fixed_grid.py',
      'root_method':'JAX closed-form roots with three Newton polishing steps and residual validation',
      'grid_count':n,'full_energy_grid_count':len(all_energy),'full_scan':full,'energy_slice':[a.start_index,stop],
      'energy_grid':{'real':[float(real[0]),float(real[-1]),float(REAL_GRID[2])],
                     'imag':[float(imag[0]),float(imag[-1]),float(IMAG_GRID[2])]},
      'radius_count_per_axis':RADIUS_COUNT,'log_radius_window':[-WINDOW,WINDOW],
      'phase_count':PHASE_COUNT,'phase_shifts':list(PHASE_SHIFTS),
      'root_tolerance':ROOT_TOLERANCE,
      'gap_threshold':GAP_THRESHOLD,'energy_batch_size':1,
      'warmup_seconds':warmup,'scan_seconds_excluding_warmup':scan,
      'total_seconds_including_warmup':warmup+scan,'started_utc':datetime.now(timezone.utc).isoformat(),
      'status_counts':dict(counts),'fraction_fully_valid_grid':float(np.mean(valid)),
      'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/f'{a.model}_rootgap_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
