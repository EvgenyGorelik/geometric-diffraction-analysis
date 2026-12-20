"""Consensus seeding for a candidate layer in an Ewald diffraction image.

Inputs are 2D tangent coordinates from one calibrated detector layer; output
is only a provisional repeat grid, subject to multi-view forward projection.
"""
import numpy as np
from scipy.spatial import cKDTree
from diffraction.physical_peak_support import footprint_area,potential_sites,score as support_score
from diffraction.spot_autocorrelation import layer_lag_modes

def diffraction_layer_grid(points, anchored, tol, phase_prior=None):
    n=len(points)
    area=footprint_area(points,tol)
    if n<6:return None
    scale=tol/3.2
    seed=int(np.uint32(round(float(np.sum(np.abs(points)))*1e5)))
    rng=np.random.default_rng(seed)
    near=cKDTree(points).query(points,k=min(9,n))[1][:,1:]
    diffs=(points[near]-points[:,None]).reshape(-1,2)
    i=np.argmax(np.abs(diffs),axis=1)
    diffs=diffs*np.where(diffs[np.arange(len(i)),i]<0,-1.,1.)[:,None]
    norm=np.linalg.norm(diffs,axis=1)
    vals=diffs[(norm>max(5*scale,.022))&(norm<.50)]
    if not len(vals):return None
    tree=cKDTree(vals)
    nbr=tree.query_ball_point(vals,3.8*scale)
    rank=sorted(range(len(vals)),key=lambda j:(-len(nbr[j]),np.linalg.norm(vals[j])))
    modes=[]
    for j in rank:
        if len(nbr[j])<2:break
        v=np.median(vals[nbr[j]],axis=0)
        if all(np.linalg.norm(v-u)>3.2*scale for u in modes):modes.append(v)
        if len(modes)==16:break
    modes=np.array(modes).reshape(-1,2)
    ntrial=168
    if len(modes)>1:
        idx=rng.integers(len(modes),size=(ntrial,2))
        pairs=modes[idx]
    else:
        pairs=np.empty((0,2,2))
    supported=layer_lag_modes(points,phase_prior,scale)
    if len(supported)>1 and len(pairs):
        fft_rng=np.random.default_rng(seed ^ 0x5F3103DD)
        v=np.asarray([u for u,_ in supported]); w=np.asarray([w for _,w in supported])
        prob=w/w.sum()
        v1=v[fft_rng.choice(len(v),size=ntrial//2,p=prob)]
        other=np.vstack((modes,v))
        v2=other[fft_rng.integers(len(other),size=ntrial//2)]
        # Replace half the mode-pair draws, keeping the total hypothesis budget.
        pairs[-len(v1):]=np.stack((v1,v2),axis=1)
    if anchored:
        # Beam-centered hypotheses can use direct differences from 000.
        xy=points[rng.integers(n,size=(96,2))]
        bases=np.concatenate((pairs,xy))
        origins=np.zeros((len(bases),2))
    else:
        # Random triangles are explicit free-phase hypotheses in offset layers.
        t=points[rng.integers(n,size=(96,3))]
        bases=np.concatenate((pairs,t[:,1:]-t[:,:1]))
        origins=np.concatenate((points[rng.integers(n,size=len(pairs))],t[:,0]))
    lengths=np.linalg.norm(bases,axis=2)
    d=np.linalg.det(bases)
    keep=(abs(d)>.24*np.prod(lengths,axis=1))&(np.min(lengths,axis=1)>.020)&(np.max(lengths,axis=1)<.53)
    if not np.any(keep):return None
    bases,origins=bases[keep],origins[keep]
    rel=points[None]-origins[:,None]
    z=np.rint(rel@np.linalg.inv(bases))
    dist=np.linalg.norm(z@bases-rel,axis=-1)
    # A wider proposal band accounts for noise on both the spot and the seed.
    broad=1.45*tol
    scores=np.maximum(0,1-(dist/broad)**2).sum(axis=1)
    scores=support_score(scores,n,potential_sites(area,bases))
    best=None; bestscore=-1.
    floor=max(6,int(np.ceil(.34*n)))
    for j in np.argsort(scores)[-9:][::-1]:
        B=bases[j]; o=origins[j]
        for t in (broad,tol,tol):
            coord=np.rint((points-o)@np.linalg.inv(B))
            err=np.linalg.norm(coord@B+o-points,axis=1)
            idx=np.flatnonzero(err<=t)
            if len(idx)<floor:break
            idx=idx[np.argsort(err[idx])]
            _,u=np.unique(coord[idx],axis=0,return_index=True);idx=idx[u]
            X=coord[idx]
            if len(idx)<floor or np.linalg.matrix_rank(X-X[0])<2:break
            D=X if anchored else np.c_[X,np.ones(len(X))]
            m=np.linalg.lstsq(D,points[idx],rcond=None)[0]
            B=m[:2]
            if abs(np.linalg.det(B))<1e-6:break
            if not anchored:o=m[2]
        else:
            err=np.linalg.norm(D@m-points[idx],axis=1)
            rms=float(np.sqrt(np.mean(err**2)))
            score=float(support_score(len(idx),n,potential_sites(area,B)))-.065*rms/tol
            if score>bestscore:
                bestscore=score;best=(idx,B,rms)
    return best
