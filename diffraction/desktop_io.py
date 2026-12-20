"""Frame-oriented detector input and in-process indexing for the desktop app."""
from operator import index as integer_index
from pathlib import Path
import math
import shutil
import struct
import tempfile
from threading import Lock
from zipfile import ZipFile, BadZipFile

import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy.spatial.transform import Rotation

from diffraction import zone_index
from diffraction.images import IMAGE_SUFFIXES, detect_peaks, natural_key


_METHOD_LOCK = Lock()
_EXTENDED_STACKS = {'.mrc', '.mrcs', '.npz'}
_MRC_DTYPES = {0: 'i1', 1: 'i2', 2: 'f4', 6: 'u2'}
_RAW_PRIORITY = {'.npy': 0, '.tif': 1, '.tiff': 1}


def _array(path, mmap_mode='r'):
    try:
        return np.load(path, allow_pickle=False, mmap_mode=mmap_mode)
    except (OSError, EOFError, ValueError) as exc:
        raise ValueError(f'{path}: cannot read a numeric NumPy array ({exc})') from exc


def _square(height, width, source):
    if height != width or width < 1:
        raise ValueError(f'{source}: expected a nonempty square detector frame, got {width}×{height}')
    return int(width)


def _image_array(array, source):
    if array.ndim == 3 and array.shape[-1] in (3, 4):
        array = array[..., :3] @ np.array([.299, .587, .114])
    if array.ndim != 2 or array.dtype.kind not in 'buif':
        raise ValueError(f'{source}: expected a 2D real numeric detector image (or RGB/RGBA image)')
    _square(*array.shape, source)
    if not np.isfinite(array).all():
        raise ValueError(f'{source}: detector frame contains NaN or infinite pixel values')
    return array


def _file_frames(path):
    if path.suffix.lower() == '.npy':
        a = _array(path)
        if not isinstance(a, np.ndarray):
            a.close()
            raise ValueError(f'{path}: expected an NPY image array, not an archive')
        if a.ndim != 2 and not (a.ndim == 3 and a.shape[-1] in (3, 4)):
            raise ValueError(f'{path}: expected a 2D image or one RGB/RGBA image, not a stack')
        return _square(*a.shape[:2], path), 1
    try:
        with Image.open(path) as a:
            w, h = a.size
            n = getattr(a, 'n_frames', 1)
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f'{path}: cannot open detector image ({exc})') from exc
    return _square(h, w, path), n


def _load_file(path, page):
    if path.suffix.lower() == '.npy':
        return _array(path)
    try:
        with Image.open(path) as image:
            image.seek(page)
            if image.mode in {'1', 'P', 'LA', 'PA', 'CMYK', 'YCbCr', 'HSV', 'RGBX'}:
                image = image.convert('RGB')
            return np.array(image)
    except (OSError, EOFError) as exc:
        raise ValueError(f'{path}: cannot read detector page {page + 1} ({exc})') from exc


class _Scan:
    def __init__(self, names, size, read, flip_y, owner=None):
        self.names = list(names)
        self.size = size
        self._read = read
        self._flip_y = flip_y
        self._owner = owner

    def __len__(self):
        return len(self.names)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return [self[i] for i in range(*item.indices(len(self)))]
        i = integer_index(item)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError('detector frame index out of range')
        if self._read is None:
            raise ValueError('detector scan is closed')
        a = _image_array(self._read(i), self.names[i])
        if a.shape != (self.size, self.size):
            raise ValueError(f'{self.names[i]}: expected {self.size}×{self.size}, got {a.shape}')
        # A caller may retain this frame after closing the scan. Copy just this
        # frame, not the stack, so it remains valid after an archive is cleaned up.
        return np.array(a[::-1] if self._flip_y else a, copy=True, order='C')

    def close(self):
        self._read = None
        if self._owner is not None:
            self._owner.cleanup()
            self._owner = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _open_mrc(path, flip_y):
    with path.open('rb') as f:
        h = f.read(1024)
        if len(h) != 1024 or h[208:212] != b'MAP ':
            raise ValueError(f'{path}: invalid or incomplete MRC header (expected MAP signature)')
        stamp = h[212:214]
        if stamp in (b'DD', b'DA'):
            endian = '<'
        elif stamp == b'\x11\x11':
            endian = '>'
        else:
            raise ValueError(f'{path}: unrecognized MRC machine stamp {stamp.hex()}')
        nx, ny, nz, mode = struct.unpack_from(endian + '4i', h)
        nsymbt = struct.unpack_from(endian + 'i', h, 92)[0]
        if mode not in _MRC_DTYPES:
            raise ValueError(f'{path}: unsupported MRC mode {mode}; use 0, 1, 2, or 6')
        _square(ny, nx, path)
        if nz < 1:
            raise ValueError(f'{path}: MRC contains no detector frames')
        if nsymbt < 0:
            raise ValueError(f'{path}: invalid negative MRC extended-header size')
        dtype = np.dtype(endian + _MRC_DTYPES[mode])
        offset = 1024 + nsymbt
        size = f.seek(0, 2)
        if offset > size:
            raise ValueError(f'{path}: truncated MRC extended header ({nsymbt} bytes declared)')
        if nx * ny * nz * dtype.itemsize > size - offset:
            raise ValueError(f'{path}: truncated MRC image data for {nz} frames of {nx}×{ny}')
        stack = np.memmap(f, mode='r', dtype=dtype, offset=offset, shape=(nz, ny, nx))
    return _Scan((f'image_{i:05d}' for i in range(nz)), nx, stack.__getitem__, flip_y)


def _open_npz(path, flip_y):
    # Zip members cannot be memory-mapped directly. Stream the named array
    # to scratch once, then read one frame at a time even for compressed NPZ.
    tmp = tempfile.TemporaryDirectory(prefix='diffraction-scan-')
    fp = Path(tmp.name) / 'images.npy'
    a = None
    try:
        with ZipFile(path) as z:
            members = [i for i in z.infolist() if i.filename == 'images.npy']
            if len(members) != 1:
                raise ValueError(f'{path}: NPZ must contain exactly one array named images')
            with z.open(members[0]) as src, fp.open('wb') as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
        a = _array(fp)
        if not isinstance(a, np.ndarray):
            a.close()
            raise ValueError('images member must be a NumPy array')
        if a.ndim == 4 and a.shape[1] == 1:
            a = a[:, 0]
        if a.ndim != 3 or a.dtype.kind not in 'buif':
            raise ValueError(f'{path}: NPZ images must be a real numeric [N,H,W] or [N,1,H,W] stack')
        size = _square(*a.shape[1:], path)
        if not len(a):
            raise ValueError(f'{path}: NPZ contains no detector frames')
        return _Scan((f'image_{i:05d}' for i in range(len(a))), size, a.__getitem__, flip_y, owner=tmp)
    except (OSError, BadZipFile, ValueError, RuntimeError) as exc:
        # Release any mmap before removing its backing file on Windows.
        a = None
        tmp.cleanup()
        raise ValueError(f'{path}: cannot open detector NPZ ({exc})') from exc


def open_scan(path, flip_y=False):
    """Open square detector frames in natural filename order.

    Frame pixels are in their on-disk row order unless flip_y=True. Detector
    center and geometry supplied for indexing must describe that chosen order.
    Native MRC/MRCS supports modes 0/1/2/6 and memory-mapped, random frame
    access. Detector calibration is deliberately not inferred from MRC fields.
    The returned sequence also supports `with` and an explicit `close()`.
    """
    path = Path(path).expanduser()
    if not path.exists():
        raise ValueError(f'{path}: detector input does not exist')
    if path.is_file() and path.suffix.lower() in _EXTENDED_STACKS:
        return (_open_npz if path.suffix.lower() == '.npz' else _open_mrc)(path, flip_y)
    if path.is_dir():
        files = sorted((p for p in path.iterdir() if p.is_file() and
                       p.suffix.lower() in IMAGE_SUFFIXES), key=natural_key)
        # Simulations often export an NPY, TIFF and PNG preview for the same
        # frame. Count it once, preferring the highest-fidelity source.
        best = {}
        for file in files:
            prior = best.get(file.stem)
            if prior is None or _RAW_PRIORITY.get(file.suffix.lower(), 2) < _RAW_PRIORITY.get(prior.suffix.lower(), 2):
                best[file.stem] = file
        files = list(best.values())
        if not files:
            raise ValueError(f'{path}: no detector image files found')
    elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
        files = [path]
    else:
        raise ValueError(f'{path}: expected an image directory, detector image, NPZ, or MRC stack')
    entries, names = [], []
    size = None
    for file in files:
        width, npages = _file_frames(file)
        if size is not None and width != size:
            raise ValueError(f'{file}: expected {size}×{size}, got {width}×{width}')
        size = width
        for page in range(npages):
            entries.append((file, page))
            names.append(file.name if npages == 1 else f'{file.name}#{page + 1}')
    if not entries:
        raise ValueError(f'{path}: no detector frames found')
    return _Scan(names, size, lambda i: _load_file(*entries[i]), flip_y)


def _number(request, name, default=None):
    try:
        value = float(request.get(name, default))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a finite number') from exc
    if not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    return value


def _geometry(request, n):
    try:
        axis = np.asarray(request.get('axis', [0, 1, 0]), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError('scan axis must contain three finite components') from exc
    if axis.shape != (3,) or not np.isfinite(axis).all() or not np.any(axis):
        raise ValueError('scan axis must contain three finite components and be nonzero')
    axis = axis / np.max(np.abs(axis))
    axis /= np.linalg.norm(axis)
    modes = [name for name in ('step_deg', 'angles_deg', 'rotations', 'estimate_step')
             if request.get(name) is not None]
    if len(modes) != 1:
        raise ValueError('provide exactly one of step_deg, angles_deg, rotations, or estimate_step')
    mode = modes[0]
    step = angles = rotations = estimated_scan = None
    if mode == 'step_deg':
        step = _number(request, mode)
        if not step:
            raise ValueError('scan step must be nonzero')
        angles = np.arange(n) * step
    else:
        try:
            a = np.asarray(request[mode], dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{mode} must contain finite numeric values') from exc
        if mode == 'angles_deg':
            if a.shape != (n,) or not np.isfinite(a).all():
                raise ValueError(f'provide one finite calibrated angle per frame ({n} values)')
            angles = a
        elif mode == 'rotations':
            if (a.shape != (n, 3, 3) or not np.isfinite(a).all() or
                    not np.allclose(a @ a.transpose(0, 2, 1), np.eye(3), atol=1e-4) or
                    not np.allclose(np.linalg.det(a), 1, atol=1e-4)):
                raise ValueError(f'provide one proper 3×3 rotation matrix per frame ({n} matrices)')
            rotations = a
        elif mode == 'estimate_step':
            if (a.shape != (2,) or not np.isfinite(a).all() or a[1] <= a[0] or
                    not a[0] or not a[1] or np.sign(a[0]) != np.sign(a[1])):
                raise ValueError('provide an increasing finite signed step range, excluding zero')
            estimated_scan = (axis, float(a[0]), float(a[1]))
    if angles is not None:
        if not np.isfinite(angles).all():
            raise ValueError('scan angles must be finite')
        rotations = Rotation.from_rotvec(np.deg2rad(angles)[:, None] * axis).as_matrix()
    return rotations, estimated_scan, axis, step, angles


def run_index(request, progress=None):
    """Run the canonical physical indexer; progress(done, total) tracks extraction."""
    wavelength = _number(request, 'wavelength')
    detector_scale = _number(request, 'detector_scale')
    resolution = _number(request, 'resolution')
    shell = _number(request, 'shell', .008)
    slope = _number(request, 'slope', 0.)
    if min(wavelength, detector_scale, resolution, shell) <= 0 or slope < 0:
        raise ValueError('wavelength, detector scale, resolution, and shell must be positive; slope must be nonnegative')
    product = wavelength * detector_scale
    if not product or not math.isfinite(product) or not math.isfinite(1. / product):
        raise ValueError('wavelength and detector scale do not define a finite positive focal length')
    method = request.get('method', 'precision-fft')
    if method not in zone_index.METHODS:
        raise ValueError(f'unknown indexing method: {method}')
    frequency = _number(request, 'holdout_every', 0)
    if not frequency.is_integer() or frequency < 0 or frequency == 1:
        raise ValueError('holdout_every must be 0 (none) or an integer of at least 2')
    holdout = int(frequency)
    source = request.get('input')
    if not source:
        raise ValueError('select a detector image folder or stack')
    with open_scan(source, flip_y=request.get('flip_y', False)) as scan:
        n = len(scan)
        if scan.size < 8:
            raise ValueError('detector images need a width of at least 8 pixels')
        if n - (n // holdout if holdout else 0) < 3:
            raise ValueError('provide at least three fitting frames from one crystal after holdout')
        try:
            value = request.get('center')
            center = np.asarray([scan.size // 2] * 2 if value is None else value, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError('detector center must contain finite x and y coordinates') from exc
        if center.shape != (2,) or not np.isfinite(center).all():
            raise ValueError('detector center must contain finite x and y coordinates')
        R, estimated_scan, axis, step, angles = _geometry(request, n)
        cal = dict(wavelength=wavelength, focal=1. / product, center=center,
                   resolution=resolution, shell=shell, slope=slope, size=scan.size)
        cfg = dict(image_size=scan.size, principal_point_px=center,
                   max_peaks=250, beamstop_radius_px=2., peak_min_distance=2)
        names, pixels = list(scan.names), []
        if progress is not None:
            progress(0, n)
        for i in range(n):
            pixels.append(detect_peaks(scan[i], cfg)[:, :2].astype(float))
            if progress is not None:
                progress(i + 1, n)
    if not any(len(p) for i, p in enumerate(pixels) if not holdout or (i + 1) % holdout):
        raise ValueError('no diffraction spots detected in the fitting frames')
    # The canonical implementation stores its method switches at module
    # scope. Serialize desktop fits so separate requests cannot interleave.
    with _METHOD_LOCK:
        zone_index.configure_method(method)
        result = zone_index.reconstruct(pixels, R, cal, holdout, grid_tol=3.2 * detector_scale,
                                        estimated_scan=estimated_scan)
    if estimated_scan is not None:
        step = result['scan_step_deg']
        angles = np.arange(n) * step
    result.update(calibration=cal, scan_axis=axis, scan_step_deg=step,
                  angles_deg=angles, images=names, method=method)
    return result
