"""Linear FFT autocorrelation of calibrated diffraction spot maps.

Correlations propose only detector-plane lags; they are not observations or
crystal indices. Lags must be remeasured within a candidate diffraction layer.
"""
import numpy as np
from scipy.fft import rfft2,irfft2,next_fast_len
from scipy.ndimage import gaussian_filter,maximum_filter

def diffraction_lags(qxy, spacing, limit=32):
    qxy=np.asarray(qxy,float)
    if len(qxy)<6:return np.empty((0,3))
    xy=(qxy-qxy.min(axis=0))/spacing
    coord=np.floor(xy).astype(int); xy-=coord
    sz=tuple((coord.max(axis=0)+2)[::-1])
    im=np.zeros(sz,np.float32)
    for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
        weight=(xy[:,0] if dx else 1-xy[:,0])*(xy[:,1] if dy else 1-xy[:,1])
        np.add.at(im,(coord[:,1]+dy,coord[:,0]+dx),weight)
    # Pad beyond image support in both axes; no wrap-around spot pairs.
    shape=tuple(next_fast_len(2*s-1) for s in sz)
    freq=rfft2(im,s=shape)
    ac=np.fft.fftshift(irfft2(freq*freq.conj(),s=shape))
    ac=gaussian_filter(ac,1.05)
    y,x=np.indices(shape); cx,cy=shape[1]//2,shape[0]//2
    dx=x-cx;dy=y-cy;rr=(dx*dx+dy*dy)*spacing**2
    half=(dx>0)|((dx==0)&(dy>=0))
    good=half&(rr>.023**2)&(rr<.49**2)&(ac==maximum_filter(ac,size=5))&(ac>.025)
    iy,ix=np.where(good)
    k=np.argsort(ac[iy,ix])[::-1][:limit]
    iy,ix=iy[k],ix[k]
    return np.c_[(ix-cx)*spacing,(iy-cy)*spacing,ac[iy,ix]]

def layer_lag_modes(points, prior, scale):
    if prior is None or not len(prior):return []
    d=(points[:,None,:]-points[None,:,:]).reshape(-1,2)
    d=d[np.linalg.norm(d,axis=1)>.020]
    if not len(d):return []
    from scipy.spatial import cKDTree
    nb=cKDTree(d).query_ball_point(prior[:,:2],4.5*scale)
    result=[]
    for ids,row in zip(nb,prior):
        if len(ids)<2:continue
        v=np.median(d[ids],axis=0)
        if all(min(np.linalg.norm(v-u),np.linalg.norm(v+u))>3*scale for u,_ in result):
            result.append((v,float(np.sqrt(len(ids)*row[2]))))
        if len(result)==12:break
    return result
