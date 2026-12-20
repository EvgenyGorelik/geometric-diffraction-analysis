"""Early density-aware scoring for a visible electron-diffraction footprint."""
import numpy as np
from scipy.spatial import ConvexHull,QhullError
WEIGHT=.25 # F_0.5, favor the fraction of PREDICTED reflections observed.
def footprint_area(q,margin):
    try:
        H=ConvexHull(q)
        return H.volume+H.area*margin+np.pi*margin**2
    except QhullError:
        return 2*margin*float(np.max(np.ptp(q,axis=0)))+np.pi*margin**2
def potential_sites(area,gram):
    det=np.abs(np.linalg.det(gram))
    return area/np.maximum(det,1e-10)
def score(M,O,P):
    return (1+WEIGHT)*M/np.maximum(np.maximum(M,P)+WEIGHT*O,1e-12)
def predicted_volume(cal):
    # Approximate band volume used only BEFORE explicit Ewald reprojection.
    # Fixed exposure and detector radius are shared across compared methods.
    R=min(1/cal['resolution'],cal['size']/(2*cal['wavelength']*cal['focal']))
    return 2*np.pi*R**2*(cal['shell']+(2/3)*R*cal['slope'])
