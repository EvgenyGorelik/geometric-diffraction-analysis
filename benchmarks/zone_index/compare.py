"""Paired image-level diffraction benchmark; truth used only in the audit."""
import argparse,os,sys,json,time,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
import numpy as np
from benchmarks.zone_index import frozen_benchmark as b
from diffraction import zone_index_variant as z
from diffraction.physical_peak_support import score as support_score

p=Path(__file__).parent
truth=json.loads((p/'frozen_cells.json').read_text())
for c in truth:
 c['reciprocal_basis_first_view']=np.array(c['reciprocal_basis_first_view'])
 c['direct_basis_first_view']=np.array(c['direct_basis_first_view'])
b.draw=lambda i:truth[i]
ARMS=z.METHODS
base_reconstruct=z.reconstruct
base_fit=z.fit_basis
b.zi=z
def trial(i,j,arm):
    z.configure_method(arm)
    z.TRACE_ZONES=True
    rows=[]
    def traced(*a,**kw):
        ans=base_fit(*a,**kw)
        rows.extend(x[2].copy() for x in ans)
        return ans
    z.fit_basis=traced
    grid=3.2/(b.CAL['wavelength']*b.CAL['focal'])
    z.reconstruct=lambda pix,R,cal,holdout,**k:base_reconstruct(pix,R,cal,holdout,grid_tol=grid,**k)
    out=b.work(i,j)
    def near(B):
        bt=truth[i]['reciprocal_basis_first_view']; U=B@np.linalg.inv(bt); Ui=np.rint(U)
        return abs(round(np.linalg.det(Ui)))==1 and np.max(np.abs(U-Ui))<.15
    out.update(arm=arm,layer_count=z.ZONE_COUNTS[0],layer_frames=z.ZONE_COUNTS[1],
       returned_start_seed_count=len(rows),returned_start_seed_near_truth=any(near(B) for B in rows))
    return out
def dump(file,data):
 b.write(file,data)
def summarize():
 data=[json.loads(f.read_text()) for f in (p/'cases').glob('*.json')]
 result=[]
 for arm,j in [(a,j) for a in ARMS for j in range(len(b.LEVELS))]:
    rows=[r for r in data if r['arm']==arm and r['level']==b.LEVELS[j][0]]
    def med(k):
      ls=[r[k] for r in rows if r.get(k) is not None]
      return float(np.median(ls)) if ls else None
    result.append(dict(arm=arm,level=b.LEVELS[j][0],completed=len(rows),recovered=sum(r['recovered'] for r in rows),
      equivalent=sum(r.get('equivalent',False) for r in rows),no_solution=sum(r['status']=='no_solution' for r in rows),
      unambiguous_correct=sum(bool(r['recovered'] and not r['ambiguous']) for r in rows),
      unambiguous_wrong=sum(bool(not r['recovered'] and r.get('ambiguous') is False) for r in rows),
      seed_near_truth=sum(r['returned_start_seed_near_truth'] for r in rows), median_layer_count=med('layer_count'),
      median_tip_angstrom=med('mean_tip_angstrom'),median_holdout_f1=med('holdout_f1'),median_seconds=med('seconds')))
 dump(p/'summary.json',result)
 return result
if __name__=='__main__':
    assert support_score(50,80,60)>support_score(80,80,500)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cells',type=int,choices=range(1,101),default=100,metavar='1..100')
    parser.add_argument('--output',type=Path,required=True,help='Output directory; existing case JSONs are resumed.')
    args=parser.parse_args()
    count=args.cells
    p=args.output.resolve()
    p.mkdir(parents=True,exist_ok=True)
    tasks=[(i,j,arm) for i in range(count) for arm,j in [(a,j) for j in range(len(b.LEVELS)) for a in ARMS]]
    (p/'cases').mkdir(exist_ok=True)
    file=lambda x: p/'cases'/f'{x[2]}-{x[1]}-{x[0]:03d}.json'
    tasks=[t for t in tasks if not file(t).exists()]
    start=time.monotonic(); errors=[]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('BENCH_WORKERS','8'))) as pool:
        fs={pool.submit(trial,*t):t for t in tasks}
        for k,fut in enumerate(as_completed(fs),1):
            t=fs[fut]
            try: dump(file(t),fut.result())
            except Exception:
                err=traceback.format_exc()
                print(t,err,flush=True);errors.append([t,err])
            if k%10==0 or k==len(tasks):
                s=summarize();print(round(time.monotonic()-start),sum(q['completed'] for q in s),[(r['arm'],r['level'],r['completed'],r['recovered']) for r in s],flush=True)
    s=summarize()
    if count==100:
        dump(p/'complete.json',dict(completed=sum(r['completed'] for r in s),expected=1500,errors=errors))
    else:dump(p/'smoke.json',dict(cases=count,results=s,errors=errors))
    if errors or (count==100 and sum(r['completed'] for r in s)!=1500):sys.exit(1)
