"""Image-space robustness benchmark for a calibrated electron-diffraction tilt series."""
import json
import time
import numpy as np
from scipy.spatial.transform import Rotation
from simulation.rotation_experiment import generate_hkl, camera_matrices, project_camera, rasterize_camera, ewald_association
from diffraction import zone_index as zi
from diffraction.images import detect_peaks

SEED=20261220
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
def work(i,j,*,cell,reconstruct):
    t=time.monotonic(); lev=LEVELS[j]; c=cell
    clean=simulate(c)
    pixels,counts=perturb(clean,i,lev)
    use=np.arange(FRAMES); test=use[(use+1)%HOLDOUT==0]
    row=dict(cell_id=i,level=lev[0],sigma_px=lev[1],drop_probability=lev[2],added_fraction_of_clean=lev[3])
    for key,v in zip(('clean_visible','retained_true','added_decoys','rendered_true','detected','detected_near_retained_true'),counts[test].sum(axis=0)):
        row[key]=int(v)
    try:
        z=reconstruct(pixels,None,CAL,HOLDOUT,gate=GATE,estimated_scan=(AXIS,*SEARCH))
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
