#!/usr/bin/env python3
"""Run 2D final-grid literature cases through the shared fixed-grid OBC solvers.

This runner supplies literature term dictionaries to the canonical solver
sources. D2-04 swaps Laurent axes for Ronkin so its integrated
conditional polynomial is quadratic, as the frozen solver supports. The Ronkin
classification and phase/search settings are otherwise the short_range/long_range implementation.
"""
from __future__ import annotations
import argparse, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CORE=ROOT/'implementations'
BUNDLE=HERE.parent/'literature_models'
sys.path.insert(0,str(ROOT))
from reproduction_paths import speed_benchmark_dir
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']='false'
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
ap=argparse.ArgumentParser();ap.add_argument('--backend',choices=('cpu','gpu'),required=True);ap.add_argument('--methods',nargs='+',choices=('rootgap','ronkin'),default=('rootgap','ronkin'));ap.add_argument('--models',nargs='*',default=None);ap.add_argument('--grid-file',type=Path,default=None);ap.add_argument('--output-dir',type=Path,default=None);ap.add_argument('--ronkin-batch-size',type=int,default=None);ap.add_argument('--rootgap-radius-count',type=int,default=None,help='Optional RootGap radial-grid override; phase grid and all other solver settings stay fixed.');args=ap.parse_args()
if args.output_dir is None and (args.models is not None or args.grid_file is not None
                                or set(args.methods)!= {'rootgap','ronkin'}
                                or args.ronkin_batch_size is not None
                                or args.rootgap_radius_count is not None):
    ap.error('partial or custom runs require --output-dir to preserve canonical benchmark results')
GRID_FILE=args.grid_file
OUTROOT=args.output_dir or speed_benchmark_dir('2d',args.backend)
os.environ['JAX_PLATFORMS']='cpu' if args.backend=='cpu' else 'cuda'

sys.path.insert(0,str(BUNDLE))
from models_2d import models as models_2d
if GRID_FILE is None:
    from grid_settings import build_grid_record
    GRID_RECORD=build_grid_record()
else:
    GRID_RECORD=json.loads(GRID_FILE.read_text())
catalog={m.id:m for m in models_2d()}

def jsonable(v):
    if isinstance(v,complex):return {'real':float(v.real),'imag':float(v.imag)}
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return jsonable(v.item())
    if isinstance(v,dict):return {str(k):jsonable(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [jsonable(x) for x in v]
    return v

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod

def ronkin_solver(model,backend):
    file=CORE/'ronkin'/'d2'/backend/'solver.py'
    mod=load_module(f'literature_ronkin_{backend}',file)
    terms=model.polynomial
    # D2-04 has cubic degree in x but quadratic degree in y. Swap axes to use
    # the exact frozen quadratic-root path; Ronkin is invariant to coordinate exchange.
    xdeg=max(p[0] for p in terms)-min(p[0] for p in terms)
    ydeg=max(p[1] for p in terms)-min(p[1] for p in terms)
    if xdeg==3 and ydeg==2: terms={(p[1],p[0]):c for p,c in terms.items()}
    solve,device=mod.build(terms)
    return mod,solve,device,terms

def rootgap_solver(model,backend,energy_count,radius_count_override=None):
    terms=model.polynomial
    d=CORE/'rootgap'/'d2'/backend
    sys.path.insert(0,str(d))
    if backend=='cpu':
        mod=load_module('literature_rootgap_cpu',d/'solver.py')
        radius_count=mod.RADIUS_COUNT if radius_count_override is None else radius_count_override
        return mod.CPUFixedGridRootGap(terms,radius_count=radius_count),mod.GAP_THRESHOLD,1,radius_count,mod.PHASE_COUNT
    mod=load_module('literature_rootgap_gpu',d/'solver.py')
    batch=min(1024,energy_count)
    radius_count=mod.RADIUS_COUNT if radius_count_override is None else radius_count_override
    solver=mod.BatchedFixedGridRootGap(terms,radius_count=radius_count,phase_count=mod.PHASE_COUNT,window=mod.WINDOW,shifts=mod.PHASE_SHIFTS,tolerance=mod.ROOT_TOLERANCE,threshold=mod.GAP_THRESHOLD,batch_size=batch)
    return solver,.0016,batch,radius_count,mod.PHASE_COUNT

records=[]
def run(model_id,method):
    model=catalog[model_id];grid=GRID_RECORD['models'][model_id]
    energies=np.asarray([complex(v['real'],v['imag']) for v in grid['energies_re_major_im_minor']],np.complex128)
    solver_e=np.asarray([model.solver_energy(e) for e in energies],np.complex128)
    out=OUTROOT/method;out.mkdir(parents=True,exist_ok=True);dest=out/f'{model_id}_{method}_{args.backend}.json'
    if method=='rootgap':
        solver,threshold,batch,radius_count,phase_count=rootgap_solver(model,args.backend,len(energies),args.rootgap_radius_count)
        if args.backend=='gpu':
            t=time.perf_counter();solver(np.full(batch,.37+.61j,np.complex128));warm=time.perf_counter()-t
        else:
            t=time.perf_counter();solver(.37+.61j);warm=time.perf_counter()-t
        rows=[];start=time.perf_counter()
        for lo in range(0,len(energies),batch):
            hi=min(lo+batch,len(energies))
            if args.backend=='gpu':scores,valid=solver(solver_e[lo:hi])
            else:
                vals=[solver(e) for e in solver_e[lo:hi]];scores=np.array([v[0] for v in vals]);valid=np.array([v[1] for v in vals])
            for k in range(hi-lo):rows.append({'index':lo+k,'energy':jsonable(energies[lo+k]),'solver_energy':jsonable(solver_e[lo+k]),'score':float(scores[k]),'valid':bool(valid[k]),'status':'unresolved' if not valid[k] else ('outside' if scores[k]>threshold else 'inside')})
        elapsed=time.perf_counter()-start
        window=solver.radius_window if args.backend=='gpu' else (-solver.core.radius_window[0],solver.core.radius_window[1])
        settings={'radius_count_per_axis':radius_count,'phase_count':phase_count,'phase_shift':.5,'log_radius_window':list(window),'root_tolerance':1e-10,'root_method':'JAX closed-form roots / companion eigenvalues with residual validation','gap_threshold':threshold,'batch_size':batch}
    else:
        mod,solve,device,terms=ronkin_solver(model,args.backend)
        requested_batch=(1 if args.backend=='cpu' else
                         (100 if args.ronkin_batch_size is None else args.ronkin_batch_size))
        if requested_batch<1:raise ValueError('Ronkin batch size must be positive')
        batch=min(requested_batch,len(energies))
        warminput=np.full(batch,.371+.613j,np.complex128)
        t=time.perf_counter();warmvals=solve(warminput);mod.jax.block_until_ready(warmvals)
        tail=len(energies)%batch
        if tail:
            tailvals=solve(np.full(tail,.371+.613j,np.complex128));mod.jax.block_until_ready(tailvals)
        warm=time.perf_counter()-t
        rows=[];start=time.perf_counter()
        for lo in range(0,len(energies),batch):
            hi=min(lo+batch,len(energies));vals=solve(mod.jax.device_put(solver_e[lo:hi],device));mod.jax.block_until_ready(vals)
            mus,rmins,scores,flats,bys=[np.asarray(x) for x in vals]
            for k in range(hi-lo):rows.append({'index':lo+k,'energy':jsonable(energies[lo+k]),'solver_energy':jsonable(solver_e[lo+k]),'mu':mus[k].tolist(),'ronkin_min':float(rmins[k]),'flatness_score':float(scores[k]),'ronkin_flat':bool(flats[k]),'inside':bool(not flats[k]),'flatness_by_scale':bys[k].tolist()})
        elapsed=time.perf_counter()-start
        settings={'phase_sides_global_opt_cert':[mod.GLOBAL_PHASE_SIDE,mod.PHASE_SIDE,mod.CERT_PHASE_SIDE],'phase_shifts':list(mod.PHASE_SHIFTS),'mu_global_grid_side':mod.MU_GLOBAL_SIDE,'mu_window':list(mod.MU_LIMIT),'global_candidates':mod.GLOBAL_CANDIDATES,'fixed_gradient_iterations':len(mod.GRADIENT_STEPS),'finite_difference_step':mod.FINITE_DIFFERENCE_STEP,'flatness_steps':list(mod.FLATNESS_STEPS),'flatness_tolerance':mod.FLATNESS_TOL,'batch_size':batch,'integrated_axis_swapped':terms!=model.polynomial}
    record={'model_id':model_id,'dimension':2,'method':method,'backend':args.backend,'device':str(device) if method=='ronkin' else str(solver.device),'grid':jsonable(grid),'settings':settings,'warmup_seconds':warm,'elapsed_seconds':elapsed,'total_seconds':warm+elapsed,'energies':jsonable(energies),'energy_results':rows}
    dest.write_text(json.dumps(record,indent=2,default=jsonable)+'\n')
    records.append(record)
    print(json.dumps({'model':model_id,'method':method,'backend':args.backend,'warmup_s':round(warm,3),'scan_s':round(elapsed,3),'inside':sum((r['status']=='inside') if method=='rootgap' else r['inside'] for r in rows),'unresolved':sum(r.get('status')=='unresolved' for r in rows),'file':str(dest)}),flush=True)

for method in args.methods:
    for model_id in catalog:
        if args.models and model_id not in args.models:continue
        run(model_id,method)
selected_models=sorted({r['model_id'] for r in records})
unique_energy_count=sum(len(next(r for r in records if r['model_id']==model_id)['energy_results']) for model_id in selected_models)
summary={'backend':args.backend,'model_count':len(selected_models),'models':selected_models,'unique_energy_count':unique_energy_count,'method_energy_evaluation_count':sum(len(r['energy_results']) for r in records),'records':[{'model':r['model_id'],'method':r['method'],'warmup_seconds':r['warmup_seconds'],'scan_seconds':r['elapsed_seconds'],'total_seconds':r['total_seconds']} for r in records]}
(OUTROOT/'summary.json').write_text(json.dumps(summary,indent=2,default=jsonable)+'\n')
print(json.dumps(summary,indent=2),flush=True)
