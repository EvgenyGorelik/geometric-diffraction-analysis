"""Calibrated, single-crystal rotation-series indexing from diffraction pixels."""
import argparse
from dataclasses import dataclass
from itertools import combinations
import json
from diffraction.ransac_grid import diffraction_layer_grid
from diffraction.ransac_unassisted_grid import diffraction_layer_grid as unassisted_grid
from diffraction.spot_autocorrelation import diffraction_lags
from diffraction.physical_peak_support import footprint_area,potential_sites,predicted_volume,score as support_score
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize_scalar
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from diffraction.images import IMAGE_SUFFIXES, detect_peaks, load_image, natural_key
from simulation.rotation_experiment import generate_hkl
from simulation.utils.simulate_diffraction_experiment import ewald_association


METHODS = ('precision-layer', 'precision-global', 'precision-fft')


def configure_method(method):
    """Select the physical diffraction proposal scoring variant for one run."""
    if method not in METHODS:
        raise ValueError(f'unknown method: {method}')
    global _grid, USE_AUTOCORR, DENSITY_3D, BOOT_GATE
    USE_AUTOCORR = method == 'precision-fft'
    DENSITY_3D = method != 'precision-layer'
    _grid = diffraction_layer_grid if USE_AUTOCORR else unassisted_grid
    BOOT_GATE = 4.5


@dataclass
class Layer:
    normal: np.ndarray
    offset: float
    members: np.ndarray
    basis: np.ndarray
    rms: float


def lift(pixels, focal, center, wavelength):
    """Simulator default: pinhole sits at the Ewald center; +image-y is -lab-y."""
    uv = (np.asarray(pixels, float).reshape(-1, 2) - center) / focal
    rays = np.column_stack((uv[:, 0], -uv[:, 1], -np.ones(len(uv))))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return (rays + [0, 0, 1]) / wavelength


def project(points, focal, center, wavelength):
    return points[:, :2] * [1, -1] * focal / (1 / wavelength - points[:, 2, None]) + center


def _sign(v):
    j = np.argmax(abs(v))
    return v if v[j] >= 0 else -v


def _grid(points, anchored, tol):
    """Fit translational periods to a *single* layer, preserving its phase."""
    if len(points) < 6:
        return None
    d, j = cKDTree(points).query(points, k=min(7, len(points)))
    ds = points[j[:, 1:]] - points[:, None]
    pool = sorted((_sign(v) for v in ds.reshape(-1, 2)
                   if np.linalg.norm(v) > 3 * tol), key=np.linalg.norm)
    periods = []
    for v in pool:
        if all(np.linalg.norm(v - w) > tol for w in periods):
            periods.append(v)
        if len(periods) == 12:
            break
    best, quality = None, None
    origins = [np.zeros(2)] if anchored else points[np.linspace(0, len(points)-1, min(5, len(points))).astype(int)]
    for a, b in combinations(periods, 2):
        A = np.stack((a, b))
        area = abs(np.linalg.det(A))
        if area < .22 * np.linalg.norm(a) * np.linalg.norm(b):
            continue
        coords = (points[None] - np.array(origins)[:, None]) @ np.linalg.inv(A)
        ij = np.rint(coords)
        residual = np.linalg.norm((coords - ij) @ A, axis=-1)
        for o, z, err in zip(origins, ij, residual):
            good = err <= tol
            if good.sum() < max(6, np.ceil(.6 * len(points))):
                continue
            idx = np.flatnonzero(good)
            _, keep = np.unique(z[idx], axis=0, return_index=True)
            idx = idx[np.sort(keep)]
            X = z[idx]
            if len(idx) < max(6, np.ceil(.6 * len(points))) or np.linalg.matrix_rank(X-X[0]) < 2:
                continue
            if not anchored:
                X = np.column_stack((X, np.ones(len(X))))
            coeff = np.linalg.lstsq(X, points[idx], rcond=None)[0]
            B = coeff[:2]
            rms = np.sqrt(np.mean(np.sum((X @ coeff - points[idx])**2, axis=1)))
            score = (len(idx) - 0.6*rms/tol, abs(np.linalg.det(B)))
            if quality is None or score > quality:
                best, quality = (idx, B, rms), score
    return best


def find_layers(q, tol, grid_tol, max_groups=6):
    """Generate near-zone normals; assign disjoint spots only to validated layers."""
    if len(q) < 6:
        return []
    # The beam normal and central-plane hypotheses from well separated radial points.
    lengths = np.linalg.norm(q, axis=1)
    pool = q[np.argsort(lengths)[::max(1, len(q)//35)][:40]]
    normals = [np.array([0., 0., 1.])]
    candidates = []
    for a, b in combinations(pool, 2):
        n = np.cross(a, b)
        norm = np.linalg.norm(n)
        if norm < .2 * np.linalg.norm(a) * np.linalg.norm(b) or norm < 1e-10:
            continue
        n /= norm
        if n[2] < 0:
            n *= -1
        if n[2] >= .5:
            count = np.count_nonzero(abs(q @ n) <= tol)
            if count >= 6:
                candidates.append((count, n))
    for _, n in sorted(candidates, key=lambda x: -x[0]):
        if all(np.linalg.norm(n-m) > .018 for m in normals):
            normals.append(n)
        if len(normals) == 12:
            break
    fft_lags=diffraction_lags(q[:,:2],grid_tol/1.6) if globals().get("USE_AUTOCORR",False) else None
    best, best_score = [], -np.inf
    for n in normals:
        dist = q @ n
        order = np.argsort(dist)
        clusters = np.split(order, np.flatnonzero(np.diff(dist[order]) > tol) + 1)
        center = np.flatnonzero(abs(dist) <= tol)
        central = set(center)
        groups = [(0., center)]
        for cluster in sorted(clusters, key=len, reverse=True):
            if len(groups) >= max_groups:
                break
            idx = np.array([i for i in cluster if i not in central], dtype=int)
            if len(idx) < 6:
                continue
            offset = np.median(dist[idx])
            idx = idx[abs(dist[idx] - offset) <= tol]
            if len(idx) >= 6:
                groups.append((float(offset), idx))
        x = np.cross(n, [0., 1., 0.])
        x /= np.linalg.norm(x)
        tangent = np.stack((x, np.cross(n, x)))
        layers = []
        central_basis = None
        for offset, idx in groups:
            if fft_lags is not None and len(fft_lags):
                # Translate detector x/y lags back into this candidate's tangent plane.
                phase_prior=np.c_[fft_lags[:,:2]@np.linalg.inv(tangent[:,:2]),fft_lags[:,2]]
                result = _grid(q[idx] @ tangent.T, offset == 0., grid_tol, phase_prior=phase_prior)
            else:
                result = _grid(q[idx] @ tangent.T, offset == 0., grid_tol)
            if result is None:
                continue
            ids, B, rms = result
            if offset == 0.:
                central_basis = B
            elif central_basis is not None:
                # A parallel layer may have its own phase or show only a subgrid,
                # but its periods should still be integral in the central layer.
                u = B @ np.linalg.inv(central_basis)
                rounded = np.rint(u)
                if (abs(np.linalg.det(rounded)) < .5 or
                    np.max(np.linalg.norm(B-rounded @ central_basis,axis=1)) > 1.5*grid_tol):
                    continue
                if abs(offset) <= 2*tol:
                    # Overlapping uncertainty bands can split one physical layer
                    # into two apparent bands on the curved nominal Ewald surface.
                    # If their in-plane phase also agrees, abstain on the offset.
                    tz = (q[idx[ids]] @ tangent.T) @ np.linalg.inv(central_basis)
                    same_phase = np.linalg.norm((tz-np.rint(tz)) @ central_basis,axis=1)
                    if np.mean(same_phase <= 1.5*grid_tol) >= .7:
                        continue
            region=q[idx] @ tangent.T
            layer=Layer(n, offset, idx[ids], B @ tangent, rms)
            layer.support_score=float(support_score(len(ids),len(idx),potential_sites(footprint_area(region,grid_tol),B)))
            layers.append(layer)
        score = sum(len(l.members)*l.support_score*(1-.3*l.rms/grid_tol)-2 for l in layers)
        if score > best_score:
            best, best_score = layers, score
    return best


def _candidate_periods(zones, lab_rotations, tolerance):
    clusters = []
    for ii, layers in enumerate(zones):
        for layer in layers:
            a, b = layer.basis @ lab_rotations[ii]
            for v in (a, b, a+b, a-b):
                norm = np.linalg.norm(v)
                if norm < 3*tolerance:
                    continue
                v = _sign(v)
                for c in clusters:
                    if min(np.linalg.norm(v-c[0]), np.linalg.norm(v+c[0])) <= tolerance:
                        if np.dot(v,c[0]) < 0:
                            v = -v
                        c[0] += (v-c[0])/(c[1]+1)
                        c[1] += 1
                        c[2].add(ii)
                        break
                else:
                    clusters.append([v.copy(), 1, {ii}])
    # Give repeatable periods priority, but keep a reserve of short periods.
    short = sorted(clusters, key=lambda c: np.linalg.norm(c[0]))[:12]
    repeat = sorted(clusters, key=lambda c: (-len(c[2]), np.linalg.norm(c[0])))[:20]
    return np.array([c[0] for c in short + [k for k in repeat if not any(k is s for s in short)]])


def _short_basis(B):
    """Select a reproducible short, right-handed representative of this same cell."""
    idx = np.array([(i,j,k) for i in range(-2,3) for j in range(-2,3)
                    for k in range(-2,3) if (i,j,k)!=(0,0)])
    vec = idx @ B
    order = np.lexsort((np.round(vec[:,2],8),np.round(vec[:,1],8),np.round(vec[:,0],8),
                        np.round(np.linalg.norm(vec,axis=1),8)))
    choices = [i for i in order if np.dot(vec[i],_sign(vec[i])) > 0][:28]
    for combo in combinations(choices,3):
        U = idx[list(combo)]
        if abs(round(np.linalg.det(U))) == 1:
            R = U @ B
            if np.linalg.det(R) < 0:
                R[-1] *= -1
            return R
    return B if np.linalg.det(B)>0 else B*np.array([[1],[1],[-1]])


def _pairs(obs, pp, gate):
    """Greedy gated one-to-one pairing; do not score duplicate explanations."""
    if not len(obs) or not len(pp):
        return np.empty(0,int), np.empty(0,int)
    edges = cKDTree(pp).sparse_distance_matrix(cKDTree(obs), gate, output_type='ndarray')
    used_p, used_o, pidx, oidx = set(), set(), [], []
    for e in edges[np.argsort(edges['v'])]:
        p, o = int(e['i']), int(e['j'])
        if p not in used_p and o not in used_o:
            pidx.append(p); oidx.append(o); used_p.add(p); used_o.add(o)
    return np.asarray(oidx,int), np.asarray(pidx,int)


def _predictions(B, rot, cal, hkls=None):
    if hkls is None:
        hkls = generate_hkl(B, cal['resolution'])
    q = (hkls @ B) @ rot.T
    valid, _, _ = ewald_association(q, cal['wavelength'], cal['shell'], cal['slope'])
    h, q = hkls[valid], q[valid]
    good = q[:,2] < 1/cal['wavelength']
    q, h = q[good], h[good]
    pp = project(q, cal['focal'], cal['center'], cal['wavelength'])
    inside = np.all((pp >= 0) & (pp < cal['size']), axis=1)
    return h[inside], pp[inside]


def score_frames(B, rotations, pixels, cal, gate):
    hkls = generate_hkl(B, cal['resolution'])
    reports = []
    for i, (rot, obs) in enumerate(zip(rotations,pixels)):
        h, pp = _predictions(B, rot, cal, hkls)
        oi, pi = _pairs(obs, pp, gate)
        reports.append(dict(frame=i, observed=len(obs), predicted=len(pp), matched=len(oi),
                            hkl=h[pi], measured=obs[oi], projected=pp[pi],
                            unassigned_peak_indices=np.setdiff1d(np.arange(len(obs)),oi)))
    return reports


def quality(reports):
    observed = sum(r['observed'] for r in reports)
    predicted = sum(r['predicted'] for r in reports)
    matched = sum(r['matched'] for r in reports)
    return dict(observed=observed,predicted=predicted,matched=matched,
                recall=matched/max(1,observed),precision=matched/max(1,predicted),
                pair_score=2*matched/max(1,observed+predicted),
                rmse_px=float(np.sqrt(sum(np.sum((r['measured']-r['projected'])**2)
                                          for r in reports)/matched)) if matched else None)


def fit_basis(zones, clouds, rotations, pixels, cal, tolerance, gate, step_model=None):
    """Seed from confidently separated layers, then index and refine all spots."""
    boot_gate = globals().get("BOOT_GATE", gate)
    periods = _candidate_periods(zones, rotations, tolerance * .35)
    if len(periods) < 3:
        raise ValueError('fewer than three candidate periods from coherent layers')
    world = np.concatenate([q @ rot for q, rot in zip(clouds, rotations)])
    if len(world) < 12:
        raise ValueError('not enough spots to recover a 3D basis')
    sample = world[np.linspace(0,len(world)-1,min(len(world),1500)).astype(int)]
    trials = []
    for c in combinations(periods,3):
        B = np.asarray(c)
        vol = abs(np.linalg.det(B))
        if vol < .10*np.prod(np.linalg.norm(B,axis=1)) or vol < tolerance**3:
            continue
        inv = np.linalg.inv(B)
        # Limit the computational domain to finite, physical diffraction candidates.
        if np.prod(2*np.ceil(np.linalg.norm(inv,axis=0)/cal['resolution'])+1) > 300000:
            continue
        coord = sample @ inv
        dist = np.linalg.norm((coord-np.rint(coord)) @ B,axis=1)
        good = dist < tolerance
        if good.sum() < max(8,.20*len(sample)):
            continue
        support=np.mean(np.maximum(0,1-(dist/tolerance)**2))
        if globals().get("DENSITY_3D",False):
            typical_obs=np.mean([len(x) for x in pixels])
            potential=predicted_volume(cal)/vol
            support=float(support_score(typical_obs*support,typical_obs,potential))
        trials.append((support, B))
    if not trials:
        raise ValueError('no plausible full-rank basis; choose a wider tilt range or revisit layer thresholds')
    take = np.linspace(0,len(pixels)-1,min(15,len(pixels))).astype(int)
    shortlist = []
    for _, B in sorted(trials,key=lambda t:-t[0])[:100]:
        canonical = _short_basis(B)
        if any(np.linalg.norm(canonical-b) < .7*tolerance for _,b in shortlist):
            continue
        m = quality(score_frames(B,rotations[take],[pixels[i] for i in take],cal,boot_gate))
        rank=(float(support_score(m['matched'],m['observed'],m['predicted']))
              if globals().get("DENSITY_3D",False) else m['pair_score'])
        shortlist.append((rank,canonical))
        if len(shortlist) >= 16:
            break
    refined = []
    for _, seed in sorted(shortlist,key=lambda t:-t[0])[:4]:
        B = seed.copy()
        old_score = -np.inf
        rs = rotations
        delta = 0.
        if step_model:
            axis, frame_indices, step, low, high = step_model
        best, best_delta = B.copy(), delta
        for iteration in range(8 if boot_gate>gate else 6):
            current_gate = boot_gate if iteration < 2 else ((boot_gate+gate)/2 if iteration < 4 else gate)
            reports = score_frames(B,rs,pixels,cal,current_gate)
            # Select and compare iterates only at the original 3px gate.
            fixed = reports if current_gate == gate else score_frames(B,rs,pixels,cal,gate)
            met = quality(fixed)
            if met['pair_score'] >= old_score-1e-5:
                best, best_delta, old_score = B.copy(), delta, met['pair_score']
            elif current_gate == gate and iteration >= (5 if boot_gate>gate else 1):
                break
            hh = np.concatenate([r['hkl'] for r in reports])
            if not len(hh) or np.linalg.matrix_rank(hh) < 3:
                break
            yy = np.concatenate([r['measured'] for r in reports])
            counts = [r['matched'] for r in reports]
            rr = np.repeat(rotations,counts,axis=0)
            if step_model:
                tim = np.repeat(frame_indices,counts)
            def residual(params):
                q = np.einsum('nij,nj->ni',rr,hh @ params[:9].reshape(3,3))
                if step_model:
                    q = Rotation.from_rotvec(np.deg2rad(tim*params[-1])[:,None]*axis).apply(q)
                xy = project(q,cal['focal'],cal['center'],cal['wavelength'])-yy
                radius = 1/cal['wavelength']
                shell_dist = abs(np.linalg.norm(q-[0,0,radius],axis=1)-radius)
                outside = np.maximum(0,shell_dist-cal['shell']-cal['slope']*np.linalg.norm(q,axis=1))
                return np.r_[xy.ravel(),outside*cal['focal']/radius]
            if step_model:
                params = least_squares(residual,np.r_[B.ravel(),delta],
                    bounds=(np.r_[np.full(9,-np.inf),low-step],np.r_[np.full(9,np.inf),high-step]),
                    loss='soft_l1',f_scale=1.,max_nfev=15).x
                delta = float(params[-1])
                rs = Rotation.from_rotvec(np.deg2rad(frame_indices*(step+delta))[:,None]*axis).as_matrix()
            else:
                params = least_squares(residual,B.ravel(),loss='soft_l1',f_scale=1.,max_nfev=12).x
            B = params[:9].reshape(3,3)
            if abs(np.linalg.det(B)) < .5*abs(np.linalg.det(seed)):
                break
        best_r = rotations
        if step_model:
            best_r = Rotation.from_rotvec(np.deg2rad(frame_indices*(step+best_delta))[:,None]*axis).as_matrix()
        reports = score_frames(best,best_r,pixels,cal,gate)
        hh = np.concatenate([r['hkl'] for r in reports])
        if len(hh) and np.linalg.matrix_rank(hh) == 3:
            refined.append((quality(reports), _short_basis(best), seed, best_delta))
    if not refined:
        raise ValueError('indexed reflections do not support all three lattice directions')
    refined.sort(key=lambda t:(-t[0]['pair_score'], t[0]['rmse_px']))
    return refined


def _images(path):
    if path.is_file() and path.suffix == '.npz':
        with np.load(path,allow_pickle=False) as data:
            arr = data['images']
        if arr.ndim == 4 and arr.shape[1] == 1:
            arr = arr[:,0]
        if arr.ndim != 3 or arr.shape[1] != arr.shape[2] or not np.isfinite(arr).all():
            raise ValueError('NPZ images must be a finite [N,H,W] or [N,1,H,W] square stack')
        return [f'image_{i:05d}' for i in range(len(arr))], list(arr)
    if not path.is_dir():
        raise ValueError('input must be a directory or a detector-image NPZ')
    files = sorted((p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES),key=natural_key)
    # Choose one file per frame, preferring raw arrays over previews of the same frame.
    best = {}
    for p in files:
        if p.stem not in best or p.suffix.lower() in {'.npy','.tif','.tiff'} and best[p.stem].suffix.lower()!='.npy':
            best[p.stem] = p
    if not best:
        raise ValueError('no detector image files found')
    return [p.name for p in best.values()], list(best.values())


def _cell(A):
    a,b,c = A
    def angle(x,y):
        return float(np.degrees(np.arccos(np.clip(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)),-1,1))))
    return dict(zip(('a','b','c','alpha','beta','gamma'),[*np.linalg.norm(A,axis=1),
                                                         angle(b,c),angle(a,c),angle(a,b)]))


def reconstruct(pixels, rotations, cal, holdout=0, layer_tol=None, grid_tol=None, gate=3.0, estimated_scan=None):
    clouds = [lift(px,cal['focal'],cal['center'],cal['wavelength']) for px in pixels]
    dq = 1/(cal['wavelength']*cal['focal'])
    layer_tol = layer_tol or cal['shell'] + 2*dq
    grid_tol = grid_tol or 1.65*dq
    use = [i for i in range(len(pixels)) if not holdout or (i+1)%holdout]
    test = sorted(set(range(len(pixels))) - set(use))
    zones = [find_layers(clouds[i],layer_tol,grid_tol) for i in use]
    if globals().get('TRACE_ZONES', False): globals()['ZONE_COUNTS'] = (sum(map(len,zones)), sum(bool(z) for z in zones))
    args = (zones,[clouds[i] for i in use])
    tails = ([pixels[i] for i in use],cal,1.8*layer_tol,gate)
    scan_step, tested_steps, step_margin = None, [], None
    if estimated_scan is None:
        solutions = [(*s[:3],None,None) for s in fit_basis(*args,rotations[use],*tails)]
    else:
        axis, low, high = estimated_scan
        indices = np.asarray(use)
        solutions = []
        # Pixel agreement alone often prefers a zero/small tilt in a thin Ewald section.
        # Rank a bounded grid of signed tilt hypotheses by shared 3D indexing instead.
        for step in np.linspace(low,high,9):
            R = Rotation.from_rotvec(np.deg2rad(indices*step)[:,None]*axis).as_matrix()
            try:
                local = fit_basis(*args,R,*tails,(axis,indices,step,low,high))
            except ValueError as exc:
                tested_steps.append(dict(initial_step_deg=step,error=str(exc)))
                continue
            tested_steps.append(dict(initial_step_deg=step,best_pair_score=local[0][0]['pair_score'],
                                     refined_step_deg=step+local[0][3]))
            solutions.extend((*z[:3],float(step+z[3]),float(step)) for z in local)
        if not solutions:
            raise ValueError('no lattice indexed consistently in the signed scan-step search range')
        solutions.sort(key=lambda t:(-t[0]['pair_score'],t[0]['rmse_px']))
        scan_step = solutions[0][3]
        rotations = Rotation.from_rotvec(np.deg2rad(np.arange(len(pixels))*scan_step)[:,None]*axis).as_matrix()
        rivals = [z[0]['pair_score'] for z in solutions if abs(z[3]-scan_step) > .05*(high-low)]
        step_margin = solutions[0][0]['pair_score']-max(rivals) if rivals else None
    best, B, initial, _, seed_step = solutions[0]
    initial_R = rotations[use] if estimated_scan is None else Rotation.from_rotvec(
        np.deg2rad(np.asarray(use)*seed_step)[:,None]*estimated_scan[0]).as_matrix()
    A = np.linalg.inv(B).T
    reports = score_frames(B,rotations,pixels,cal,gate)
    train_summary = quality([reports[i] for i in use])
    test_summary = quality([reports[i] for i in test]) if test else None
    alternatives = []
    for m, C, _, alt_step, _ in solutions[1:]:
        U = C @ np.linalg.inv(B)
        Ui = np.rint(U)
        if abs(round(np.linalg.det(Ui)))!=1 or np.linalg.norm(C-Ui @ B) > 3*grid_tol:
            alternatives.append(dict(reciprocal_basis=C,fit=m,scan_step_deg=alt_step))
    ambiguity = train_summary['recall'] < .9 or train_summary['pair_score'] < .85 or any(
        a['fit']['pair_score'] >= best['pair_score']-.03 for a in alternatives)
    if estimated_scan is not None:
        ambiguity |= ((step_margin is not None and step_margin < .03) or
                      min(abs(scan_step-low),abs(scan_step-high)) < .01*(high-low))
    layer_report = {i:[dict(normal=l.normal,offset_inv_angstrom=l.offset,
                            assigned_peak_indices=l.members,basis_inv_angstrom=l.basis,
                            grid_rmse_inv_angstrom=l.rms) for l in zz] for i,zz in zip(use,zones)}
    return dict(reciprocal_basis_inv_angstrom=B,direct_basis_angstrom=A,cell=_cell(A),
                fit=train_summary,initial_fit=quality(score_frames(initial,initial_R,
                     [pixels[i] for i in use],cal,gate)),holdout=test_summary,
                holdout_indices=test,ambiguous=ambiguity,alternatives=alternatives,
                layer_tolerance_inv_angstrom=layer_tol, grid_tolerance_inv_angstrom=grid_tol,
                orientations=rotations,scan_step_deg=scan_step,scan_step_search=tested_steps,
                initial_reciprocal_basis=initial, initial_step_deg=seed_step,
                step_score_margin=step_margin,frames=[dict(r,layers=layer_report.get(i,[]),
                detected_peaks=pixels[i],holdout=i in test) for i,r in enumerate(reports)])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=METHODS, default='precision-fft')
    p.add_argument('--input',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--image-size',required=True,type=int)
    p.add_argument('--wavelength',required=True,type=float)
    p.add_argument('--focal-px',required=True,type=float)
    p.add_argument('--center',nargs=2,type=float)
    p.add_argument('--resolution',required=True,type=float,help='Acquisition minimum d spacing in Å')
    p.add_argument('--shell',type=float,default=.008,help='Ewald excitation tolerance in inverse Å')
    p.add_argument('--slope',type=float,default=0.,help='Excitation tolerance slope with zero reference radius')
    p.add_argument('--axis',type=float,nargs=3,default=[0,1,0])
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--step-deg',type=float)
    mode.add_argument('--estimate-step',nargs=2,type=float,metavar=('LOW','HIGH'))
    mode.add_argument('--angles-json',type=Path,help='Optional external list of calibrated scan angles')
    mode.add_argument('--rotations-json',type=Path,help='Optional fixed crystal-to-lab rotation matrices or pose-infer predictions.json for one image-folder sequence')
    p.add_argument('--holdout-every',type=int,default=0)
    p.add_argument('--max-peaks',type=int,default=250)
    p.add_argument('--beamstop-px',type=float,default=2.)
    p.add_argument('--peak-spacing',type=int,default=2)
    p.add_argument('--layer-tol',type=float)
    p.add_argument('--grid-tol',type=float)
    p.add_argument('--gate-px',type=float,default=3.)
    a = p.parse_args(argv)
    configure_method(a.method)
    if a.grid_tol is None:
        a.grid_tol = 3.2 / (a.wavelength * a.focal_px) if a.wavelength > 0 and a.focal_px > 0 else None
    try:
        values = (a.wavelength,a.focal_px,a.resolution,a.shell,a.gate_px)
        if (min(values) <= 0 or not np.isfinite(values).all() or a.image_size < 8
                or a.holdout_every == 1 or a.holdout_every < 0 or a.slope < 0
                or not np.isfinite(a.slope) or a.beamstop_px < 0 or a.peak_spacing < 1
                or a.max_peaks < 6 or any(v is not None and (not np.isfinite(v) or v <= 0) for v in (a.layer_tol,a.grid_tol))):
            raise ValueError('invalid calibration or inference settings')
        center = np.asarray(a.center if a.center is not None else [a.image_size//2]*2,dtype=float)
        if not np.isfinite(center).all():
            raise ValueError('detector center must be finite')
        cal = dict(wavelength=a.wavelength,focal=a.focal_px,center=center,
                   resolution=a.resolution,shell=a.shell,slope=a.slope,size=a.image_size)
        cfg = dict(image_size=a.image_size,principal_point_px=center,max_peaks=a.max_peaks,
                   beamstop_radius_px=a.beamstop_px,peak_min_distance=a.peak_spacing)
        names, sources = _images(a.input)
        pixels = []
        for source in sources:
            img = load_image(source,cfg) if isinstance(source,Path) else source
            if img.shape != (a.image_size,a.image_size):
                raise ValueError('image dimensions must match calibrated detector')
            pixels.append(detect_peaks(img,cfg)[:,:2].astype(float))
        if len(pixels) < 3:
            raise ValueError('provide at least three patterns from one crystal')
        axis = np.asarray(a.axis, dtype=float)
        if not np.isfinite(axis).all() or np.linalg.norm(axis)==0:
            raise ValueError('scan axis must be finite and nonzero')
        axis /= np.linalg.norm(axis)
        estimated_scan = None
        if a.rotations_json:
            rows = json.loads(a.rotations_json.read_text())
            if isinstance(rows,dict):
                seq = rows.get('sequences',[])
                if len(seq)!=1:
                    raise ValueError('rotation priors must be for one crystal')
                observations = seq[0].get('observations',[])
                if [Path(r.get('image_file') or r.get('filename') or '').name for r in observations] != names:
                    raise ValueError('rotation prior filenames must match the input frame order')
                rows = [r['rotation_matrix'] for r in observations]
            R = np.asarray(rows,float)
            if (R.shape!=(len(pixels),3,3) or not np.isfinite(R).all() or
                    not np.allclose(R @ R.transpose(0,2,1),np.eye(3),atol=1e-4) or
                    not np.allclose(np.linalg.det(R),1,atol=1e-4)):
                raise ValueError('provide one proper 3x3 rotation matrix per frame')
            step, angles = None, None
        elif a.angles_json:
            angles = np.asarray(json.loads(a.angles_json.read_text()),float)
            if angles.shape!=(len(pixels),) or not np.isfinite(angles).all():
                raise ValueError('provide one finite calibrated angle per frame')
            step = None
        else:
            step = a.step_deg
            if step is None:
                low,high = a.estimate_step
                if not np.isfinite([low,high]).all() or high <= low or low*high<=0:
                    raise ValueError('provide a finite signed step range, excluding zero')
                estimated_scan = (axis,low,high)
                angles = None
            else:
                if not np.isfinite(step) or step==0:
                    raise ValueError('scan step must be finite and nonzero')
                angles = np.arange(len(pixels))*step
        if not a.rotations_json:
            R = (Rotation.from_rotvec(np.deg2rad(angles)[:,None]*axis).as_matrix()
                 if angles is not None else None)
        result = reconstruct(pixels,R,cal,a.holdout_every,a.layer_tol,a.grid_tol,a.gate_px,estimated_scan)
        if estimated_scan is not None:
            step = result['scan_step_deg']
            angles = np.arange(len(pixels))*step
        result.update(calibration=cal,scan_axis=axis,scan_step_deg=step,angles_deg=angles,images=names)
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open('x') as out:
            json.dump(result,out,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item(),indent=2,allow_nan=False)
            out.write('\n')
        print(json.dumps({k:result[k] for k in ('cell','fit','holdout','ambiguous','scan_step_deg')},indent=2))
    except (ValueError,OSError,np.linalg.LinAlgError) as e:
        p.exit(2,f'zone-index: {e}\n')


configure_method('precision-fft')


if __name__ == '__main__':
    main()
