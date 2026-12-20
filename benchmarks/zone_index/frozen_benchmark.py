"""Image-space robustness benchmark for a calibrated electron-diffraction tilt series."""
import argparse, os, sys, json, time, csv, hashlib, subprocess
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.spatial.transform import Rotation
from simulation.rotation_experiment import reciprocal_basis, generate_hkl, camera_matrices, project_camera, rasterize_camera, ewald_association
from diffraction import zone_index as zi
from diffraction.images import detect_peaks

OUT=Path(__file__).resolve().parent
SEED=20261220
N=100
AXIS=np.array([0.,1.,0.])
FRAMES=61
HOLDOUT=5
CAL=dict(wavelength=.0251,focal=11000.,center=np.array([256.,256.]),
         resolution=1.6,shell=.016,slope=0.,size=512)
DETECT=dict(principal_point_px=CAL['center'],max_peaks=250,beamstop_radius_px=2.,peak_min_distance=2)
SEARCH=(1.55,2.45)
GATE=3.
LEVELS=[('clean',0.,0.,0.),('light',.75,.10,.10),('moderate',1.50,.20,.25),('heavy',3.,.35,.40),('severe',5.,.50,.60)]
KEYS=('a','b','c','alpha','beta','gamma')
def conv(x):
    return x.tolist() if isinstance(x,np.ndarray) else x.item()
def write(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,default=conv,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def draw(i):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
    cfg=dict(zip(KEYS,[*rng.uniform(7,17,3),*rng.uniform(75,105,3)]))
    R=Rotation.random(random_state=rng)
    step=float(rng.uniform(1.65,2.35))
    B0=reciprocal_basis(cfg)
    R0=Rotation.from_rotvec(-61*np.pi/180*AXIS)*R
    B=B0@R0.as_matrix().T
    return dict(cell_id=i,**cfg,initial_euler_deg=R.as_euler('xyz',degrees=True), step_deg=step,
        start_deg=-61.,n_frames=FRAMES,reciprocal_basis_first_view=B,direct_basis_first_view=np.linalg.inv(B).T)
def simulate(c):
    B=np.asarray(c['reciprocal_basis_first_view'])
    h=generate_hkl(B,CAL['resolution'])
    q0=h@B
    K,E=camera_matrices(CAL['size'],CAL['wavelength'],CAL['focal'],CAL['center'],None)
    Rs=Rotation.from_rotvec(np.deg2rad(np.arange(FRAMES)*c['step_deg'])[:,None]*AXIS)
    clean=[]
    for rot in Rs:
        q=rot.apply(q0)
        mask,*_=ewald_association(q,CAL['wavelength'],CAL['shell'],CAL['slope'])
        xy,_,proj=project_camera(q[mask],K,E)
        hsel=h[mask][proj]
        _,_,valid=rasterize_camera(xy,np.ones(len(xy)),CAL['size'],1)
        clean.append((hsel[valid],xy[valid]))
    return clean
def perturb(clean,i,level):
    _,sigma,drop,fp=level
    pixels=[]; meta=[]
    for f,(_,xy) in enumerate(clean):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,i,f,993]))
        # Paired severities: same deletion uniforms, jitter directions and prefix of decoys.
        keep=rng.random(len(xy))>=drop
        moved=xy+rng.standard_normal(xy.shape)*sigma
        moved=moved[keep]
        fpr=np.hypot(*(xy-CAL['center']).T).max(initial=0)
        R=max(20.,fpr)
        n=int(np.floor(fp*len(xy)+.5))
        u=rng.random((int(np.ceil(.60*len(xy)))+1,2))
        rr=np.sqrt(u[:,0])*R
        theta=2*np.pi*u[:,1]
        decoys=CAL['center']+np.column_stack((rr*np.cos(theta),rr*np.sin(theta)))
        decoys=decoys[:n]
        p=np.vstack((moved,decoys))
        image,_,valid=rasterize_camera(p,np.full(len(p),1000.),CAL['size'],1)
        obs=detect_peaks(image,DETECT)[:,:2].astype(float)
        oi,_=zi._pairs(obs,moved[valid[:len(moved)]],1.8)
        pixels.append(obs)
        meta.append([len(xy),len(moved),n,int(valid[:len(moved)].sum()),len(obs),len(oi)])
    return pixels,np.asarray(meta)
def work(i,j):
    t=time.monotonic(); lev=LEVELS[j]; c=draw(i)
    clean=simulate(c)
    pixels,counts=perturb(clean,i,lev)
    use=np.arange(FRAMES); test=use[(use+1)%HOLDOUT==0]
    row=dict(cell_id=i,level=lev[0],sigma_px=lev[1],drop_probability=lev[2],added_fraction_of_clean=lev[3])
    for key,v in zip(('clean_visible','retained_true','added_decoys','rendered_true','detected','detected_near_retained_true'),counts[test].sum(axis=0)):
        row[key]=int(v)
    try:
        z=zi.reconstruct(pixels,None,CAL,HOLDOUT,gate=GATE,estimated_scan=(AXIS,*SEARCH))
    except (ValueError,np.linalg.LinAlgError) as e:
        row.update(status='no_solution',error=str(e),recovered=False,seconds=time.monotonic()-t)
        return row
    B=np.asarray(z['reciprocal_basis_inv_angstrom']); A=np.asarray(c['direct_basis_first_view']); Bgt=c['reciprocal_basis_first_view']
    Uf=B@np.linalg.inv(Bgt)
    U=np.rint(Uf).astype(int); P=max(abs(Uf-U).ravel())
    eq=abs(round(np.linalg.det(U)))==1 and P<.10
    fit=z['fit']; hold=z['holdout']; init=z['initial_fit']
    row.update(status='solution',ambiguous=bool(z['ambiguous']),estimated_step_deg=z['scan_step_deg'],
        abs_step_error_deg=abs(z['scan_step_deg']-c['step_deg']),maximum_index_deviation=P,equivalent=eq,
        recovered=False,reconstructed_direct_basis=z['direct_basis_angstrom'],integer_alignment=U,
        fit_f1=fit['pair_score'],initial_fit_f1=init['pair_score'],holdout_f1=hold['pair_score'],
        holdout_rmse_px=hold['rmse_px'],holdout_matched=hold['matched'],holdout_predicted=hold['predicted'])
    if eq:
        Ahat=U.T@np.linalg.inv(B).T
        err=np.linalg.norm(Ahat-A,axis=1); rel=100*err/np.linalg.norm(A,axis=1)
        cell0=zi._cell(A); cell1=zi._cell(Ahat)
        row.update(aligned_direct_basis=Ahat,vector_tip_errors_angstrom=err,mean_tip_angstrom=float(err.mean()),
            mean_rel_tip_pct=float(rel.mean()),max_rel_tip_pct=float(rel.max()),
            max_angle_error_deg=max(abs(cell0[k]-cell1[k]) for k in KEYS[3:]),
            recovered=bool(rel.max()<2.))
        # Uncorrupted held-out evaluation: exact Miller identity and 3 px position,
        # independent of deliberately deleted or added observations.
        hkls=generate_hkl(B,CAL['resolution'])
        match=0
        for f in test:
            hp,pp=zi._predictions(B,z['orientations'][f],CAL,hkls)
            hp=hp@U
            m={tuple(h):p for h,p in zip(hp,pp)}
            match+=sum(np.linalg.norm(m[tuple(h)]-p)<=GATE for h,p in zip(*clean[f]) if tuple(h) in m)
        row['clean_holdout_exact_index_hits']=int(match)
    row['seconds']=time.monotonic()-t
    return row
def summary():
    rows=[json.loads(p.read_text()) for p in (OUT/'cases').glob('*.json')]
    result=[]
    def med(rows,key):
        x=[r[key] for r in rows if r.get(key) is not None]
        return float(np.median(x)) if x else None
    for name,*_ in LEVELS:
        group=[r for r in rows if r['level']==name]
        equiv=[r for r in group if r.get('equivalent')]
        clean_count=sum(r['clean_visible'] for r in group)
        hit=sum(r.get('clean_holdout_exact_index_hits',0) for r in group)
        result.append(dict(level=name,completed=len(group),recovered=sum(r['recovered'] for r in group),
             equivalent=len(equiv),no_solution=sum(r['status']=='no_solution' for r in group),
             unambiguous_correct=sum(bool(r['recovered'] and not r['ambiguous']) for r in group),
             unambiguous_wrong=sum(bool(not r['recovered'] and r.get('ambiguous') is False) for r in group),
             clean_hkl_hit=hit,clean_visible=clean_count,
             median_tip_angstrom=med(equiv,'mean_tip_angstrom'),median_max_tip_pct=med(equiv,'max_rel_tip_pct'),
             median_step_error_deg=med(equiv,'abs_step_error_deg'),median_holdout_f1=med(group,'holdout_f1'),
             median_holdout_rmse_px=med(group,'holdout_rmse_px'),median_runtime_s=med(group,'seconds')))
    write(OUT/'summary.json',result)
    return rows,result
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--summary-only', action='store_true')
    args=parser.parse_args()
    OUT=args.output.resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.summary_only:
        _,s=summary();print(json.dumps(s,indent=2));sys.exit()
    start=time.monotonic(); (OUT/'cases').mkdir(exist_ok=True)
    write(OUT/'parameters.json',dict(seed=SEED,cell_count=N,lengths_angstrom=[7,17],angles_deg=[75,105],
         orientation='uniform SO(3)',step_uniform_deg=[1.65,2.35],calibration=CAL,detector=DETECT,
         start_deg=-61,n_frames=FRAMES,axis=AXIS,holdout_every=HOLDOUT,signed_step_search_deg=SEARCH,
         reprojection_gate_px=GATE,spot_radius_px=1,spot_intensity=1000,
         levels=[dict(name=n,jitter_per_axis_sd_px=s,independent_peak_drop_probability=d,decoy_fraction_of_clean_peaks=f) for n,s,d,f in LEVELS],
         decoys='round(fraction * clean spots) uniform in disk around beam through outermost clean spot, same intensity',
         success='integer basis change with determinant ±1 and max fractional deviation <0.1; max of three aligned direct vector tip errors <2% of its true length; no other alignment or scaling',
         source_hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
          ('diffraction/zone_index.py','diffraction/images.py','simulation/rotation_experiment.py')}))
    write(OUT/'cells.json',[draw(i) for i in range(N)])
    # Five levels for each cell in round-robin order for balanced early checkpoints.
    tasks=[(i,j) for i in range(N) for j in range(len(LEVELS)) if not (OUT/'cases'/f'{i:03d}-{j}.json').exists()]
    unexpected=[]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('BENCH_WORKERS','12'))) as pool:
        futures={pool.submit(work,i,j):(i,j) for i,j in tasks}
        for k,fut in enumerate(as_completed(futures),1):
            i,j=futures[fut]
            try:
                row=fut.result()
            except Exception as e:
                unexpected.append([i,j,repr(e)])
                print('ERROR',i,j,repr(e),flush=True)
                continue
            write(OUT/'cases'/f'{i:03d}-{j}.json',row)
            if k%10==0 or k==len(tasks):
                rows,s=summary()
                print(f'{len(rows)}/{N*len(LEVELS)} in {time.monotonic()-start:.0f}s',[(r['level'],r['completed'],r['recovered']) for r in s],flush=True)
    rows,s=summary()
    write(OUT/'complete.json',dict(completed=len(rows),expected=N*len(LEVELS),unexpected_errors=unexpected,wall_seconds=time.monotonic()-start))
    if len(rows)!=N*len(LEVELS):
        raise SystemExit(1)
