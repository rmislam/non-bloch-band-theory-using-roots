#!/usr/bin/env python3
"""Run D3-01..D3-05 with the short_range/long_range-derived fixed-grid 3D solver extensions."""
from __future__ import annotations
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
BUNDLE=HERE.parent/'literature_models'
ROOT=HERE.parents[1]
SOLVERS=ROOT/'implementations'
sys.path.insert(0,str(ROOT))
from reproduction_paths import speed_benchmark_dir
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE']='false';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
ap=argparse.ArgumentParser();ap.add_argument('--backend',choices=('cpu','gpu'),required=True);ap.add_argument('--methods',nargs='+',choices=('rootgap','ronkin'),default=('rootgap','ronkin'));ap.add_argument('--models',nargs='*',default=None);ap.add_argument('--grid-file',type=Path,default=None);ap.add_argument('--output-dir',type=Path,default=None);a=ap.parse_args()
if a.output_dir is None and (a.models is not None or a.grid_file is not None
                             or set(a.methods)!= {'rootgap','ronkin'}):
 ap.error('partial or custom runs require --output-dir to preserve canonical benchmark results')
os.environ['JAX_PLATFORMS']='cpu' if a.backend=='cpu' else 'cuda'
sys.path.insert(0,str(BUNDLE))
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(SOLVERS/'rootgap'))
sys.path.insert(0,str(SOLVERS/'ronkin'))
from models_3d import models as models_3d
if a.grid_file is None:
 from grid_settings import build_grid_record
 grid_record=build_grid_record()
else:
 grid_record=json.loads(a.grid_file.read_text())
if a.backend=='cpu':
 from implementations.rootgap.d3.cpu.solver import RootGap3D,GAP_THRESHOLD
 from implementations.ronkin.d3.cpu.solver import Ronkin
else:
 from implementations.rootgap.d3.gpu.solver import RootGap3D,GAP_THRESHOLD
 from implementations.ronkin.d3.gpu.solver import Ronkin
CAT={m.id:m for m in models_3d()};OUT=a.output_dir or speed_benchmark_dir('3d',a.backend);OUT.mkdir(parents=True,exist_ok=True)

def jsonable(x):
 if isinstance(x,complex):return {'real':float(x.real),'imag':float(x.imag)}
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return jsonable(x.item())
 if isinstance(x,dict):return {str(k):jsonable(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [jsonable(v) for v in x]
 return x

def write(path,record):path.write_text(json.dumps(record,indent=2,default=jsonable)+'\n')

def run(model_id,method):
 m=CAT[model_id];grid=grid_record['models'][model_id]
 energies=np.array([complex(v['real'],v['imag']) for v in grid['energies_re_major_im_minor']],np.complex128)
 solver_e=np.array([m.solver_energy(e) for e in energies],np.complex128)
 p=OUT/method/f'{model_id}_{method}_{a.backend}.json';p.parent.mkdir(parents=True,exist_ok=True)
 if method=='rootgap':
  solver=RootGap3D(m.polynomial)
  batch_size=min(solver.energy_batch_size,len(solver_e))
  rows=[]
  if a.backend=='gpu':
   t=time.perf_counter();solver.score_batch(solver_e[:batch_size]);warm=time.perf_counter()-t
   start=time.perf_counter()
   for first in range(0,len(solver_e),batch_size):
    stop=min(first+batch_size,len(solver_e))
    scores,valids=solver.score_batch(solver_e[first:stop])
    for offset,(score,valid) in enumerate(zip(scores,valids)):
     i=first+offset;e=solver_e[i]
     status='unresolved' if not valid or not np.isfinite(score) else ('outside' if score>GAP_THRESHOLD else 'inside')
     rows.append({'index':i,'energy':jsonable(energies[i]),'solver_energy':jsonable(e),'status':status,'score':float(score),'valid':bool(valid)})
  else:
   t=time.perf_counter();solver.warmup(solver_e[0]);warm=time.perf_counter()-t
   start=time.perf_counter()
   for i,e in enumerate(solver_e):
    score,valid=solver(e);status='unresolved' if not valid or not np.isfinite(score) else ('outside' if score>GAP_THRESHOLD else 'inside')
    rows.append({'index':i,'energy':jsonable(energies[i]),'solver_energy':jsonable(e),'status':status,'score':score,'valid':valid})
  elapsed=time.perf_counter()-start
  settings={'radius_count_per_axis':solver.radius_count,'phase_count_per_transverse_axis':solver.phase_count,'phase_pairs_per_conditional_polynomial':solver.phase_count**2,'phase_shift':.5,'coordinate_phase_offsets':[0.0,0.0,0.0],'log_radius_window':list(solver.radius_window),'root_tolerance':1e-10,'root_method':'JAX direct formulas for degrees one and two; Cardano/Ferrari candidates with degree-specific Newton polishing, residual/Vieta audit, and Aberth fallback for degrees three and four','gap_threshold':GAP_THRESHOLD,'energy_batch_size':batch_size}
  device=solver.device
 else:
  solver=Ronkin(m.polynomial)
  batch_size=min(solver.batch_size,len(solver_e))
  rows=[]
  if a.backend=='gpu':
   t=time.perf_counter();solver.solve_batch(solver_e[:batch_size]);warm=time.perf_counter()-t
   start=time.perf_counter()
   for first in range(0,len(solver_e),batch_size):
    stop=min(first+batch_size,len(solver_e))
    batch_results=solver.solve_batch(solver_e[first:stop])
    for offset,result in enumerate(batch_results):
     i=first+offset;e=solver_e[i]
     rows.append({'index':i,'energy':jsonable(energies[i]),'solver_energy':jsonable(e),**result})
  else:
   t=time.perf_counter();solver.warmup(solver_e[0]);warm=time.perf_counter()-t
   start=time.perf_counter()
   for i,e in enumerate(solver_e):
    result=solver(e);rows.append({'index':i,'energy':jsonable(energies[i]),'solver_energy':jsonable(e),**result})
  elapsed=time.perf_counter()-start
  settings={'exact_ronkin_axis':'x','phase_sides_global_opt_cert':list(solver.phase_sides),'phase_points_per_transverse_torus':[x*x for x in solver.phase_sides],'phase_shifts':list(solver.shifts),'mu_grid_side':solver.mu_grid_side,'mu_window':list(solver.mu_limit),'global_candidates':solver.global_candidates,'fixed_gradient_iterations':48,'finite_difference_step':solver.fd_step,'flatness_steps':list(solver.flat_steps),'flatness_tolerance':solver.flat_tol,'certification_point_batch_size':1,'energy_batch_size':batch_size}
  device=solver.device
 record={'model_id':model_id,'dimension':3,'method':method,'backend':a.backend,'device':str(device),'grid':jsonable(grid),'settings':settings,'warmup_seconds':warm,'elapsed_seconds':elapsed,'total_seconds':warm+elapsed,'energies':jsonable(energies),'energy_results':rows}
 write(p,record)
 inside=sum((r['status']=='inside') if method=='rootgap' else r['inside'] is True for r in rows);unres=sum(r.get('status')=='unresolved' for r in rows)
 print(json.dumps({'model':model_id,'method':method,'backend':a.backend,'warmup_s':round(warm,3),'scan_s':round(elapsed,3),'inside':inside,'unresolved':unres,'file':str(p)}),flush=True)

for method in a.methods:
 for model_id in CAT:
  if a.models and model_id not in a.models:continue
  print(json.dumps({'event':'start','model':model_id,'method':method,'backend':a.backend}),flush=True);run(model_id,method)
files=[json.loads(f.read_text()) for method in a.methods for f in (OUT/method).glob('*.json')]
summary={'backend':a.backend,'unique_energy_count':sum(len(x['energy_results']) for x in files)//len(a.methods),'method_evaluation_count':sum(len(x['energy_results']) for x in files),'records':[{'model':x['model_id'],'method':x['method'],'warmup_seconds':x['warmup_seconds'],'scan_seconds':x['elapsed_seconds'],'total_seconds':x['total_seconds'],'inside':sum((r['status']=='inside') if x['method']=='rootgap' else r.get('inside') is True for r in x['energy_results']),'unresolved':sum(r.get('status')=='unresolved' for r in x['energy_results'])} for x in files]}
write(OUT/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
