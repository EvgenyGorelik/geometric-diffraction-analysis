"""Detector images, rendering and measurement-only geometry guidance features."""
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter, label, find_objects

IMAGE_SUFFIXES = {'.png', '.tif', '.tiff', '.jpg', '.jpeg', '.bmp', '.npy'}


def natural_key(path):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r'(\d+)', str(path))]


def load_image(path, config):
    path = Path(path)
    if path.suffix.lower() == '.npy':
        image = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as source:
            if getattr(source, 'n_frames', 1) != 1:
                raise ValueError(f'{path}: split multipage images into individual detector frames')
            image = np.asarray(source)
    if image.ndim == 3 and image.shape[-1] in (3, 4):
        image = image[..., :3] @ np.array([.299, .587, .114])
    image = np.asarray(image, dtype=np.float32)
    expected = (config['image_size'],)*2
    if image.shape != expected or not np.isfinite(image).all():
        raise ValueError(f'{path}: expected finite detector image {expected}, got {image.shape}; image dimensions must match calibrated training geometry')
    return image


def detect_peaks(image, config):
    """Background-subtracted local maxima for guidance, never the learned input."""
    image = np.asarray(image, dtype=np.float64)
    signal = gaussian_filter(image, config.get('peak_smoothing_sigma', .6))
    signal -= gaussian_filter(image, config.get('peak_background_sigma', 8.))
    noise = 1.4826*np.median(np.abs(signal-np.median(signal)))
    threshold = max(config.get('peak_relative_threshold', .08)*max(float(signal.max()), 0),
                    config.get('peak_noise_threshold', 5.)*noise)
    spacing = config.get('peak_min_distance', 3)
    maxima = (signal == maximum_filter(signal, size=2*spacing+1)) & (signal > threshold)
    y, x = np.indices(image.shape)
    cx, cy = config['principal_point_px']
    maxima &= (x-cx)**2 + (y-cy)**2 > config.get('beamstop_radius_px', 2.)**2
    components, count = label(maxima)
    detections = []
    for component, box in enumerate(find_objects(components), 1):
        if box is None:
            continue
        positions = np.argwhere(components[box] == component)
        local_values = signal[box][tuple(positions.T)]
        row, column = positions[np.argmax(local_values)] + [box[0].start, box[1].start]
        lo_y, hi_y = max(0, row-2), min(image.shape[0], row+3)
        lo_x, hi_x = max(0, column-2), min(image.shape[1], column+3)
        patch = signal[lo_y:hi_y, lo_x:hi_x].clip(min=0)
        total = patch.sum()
        py, px = np.indices(patch.shape)
        if total > 0:
            detections.append([(patch*(px+lo_x)).sum()/total,
                               (patch*(py+lo_y)).sum()/total, float(signal[row, column])])
    detections.sort(key=lambda row: -row[2])
    return np.asarray(detections[:config['max_peaks']], dtype=np.float32).reshape(-1, 3)


def render_image(peaks, config, rng):
    """Render full noisy detector pixels with subpixel spots and randomized appearance."""
    size = config['image_size']
    signal = np.zeros((size, size), dtype=np.float64)
    amplitude = rng.uniform(*config.get('image_spot_amplitude_range', [30., 150.]))
    sigma = rng.uniform(*config.get('image_spot_sigma_range', [.65, 1.35]))
    for x, y, intensity in peaks:
        left, top = int(np.floor(x)), int(np.floor(y))
        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
            column, row = left+dx, top+dy
            if 0 <= column < size and 0 <= row < size:
                weight = (1-abs(x-column))*(1-abs(y-row))
                signal[row, column] += intensity*amplitude*weight
    signal = gaussian_filter(signal, sigma)*2*np.pi*sigma**2
    yy, xx = np.indices((size, size), dtype=float)
    background = rng.uniform(0, config.get('image_background_max', 3.))
    slope_x, slope_y = rng.uniform(-.3, .3, 2)*background
    background = np.maximum(background + slope_x*xx/size + slope_y*yy/size, 0)
    image = signal+background
    gain = config.get('image_poisson_gain', 2.)
    if gain > 0:
        image = rng.poisson(np.maximum(image, 0)*gain)/gain
    image += rng.normal(0, config.get('image_read_noise_std', .3), image.shape)
    return image.astype(np.float32)


def canonical_images(images, config):
    """Accept [N,H,W], [N,1,H,W], or explicit batches [B,N,1,H,W]."""
    values = np.asarray(images, dtype=np.float32)
    if values.ndim == 3:
        values = values[None, :, None]
    elif values.ndim == 4:
        if values.shape[1] != 1:
            raise ValueError('use [N,1,H,W] for one crystal or explicit [B,N,1,H,W] for multiple crystals')
        values = values[None]
    if values.ndim != 5 or values.shape[2] != 1 or min(values.shape[:2]) < 1:
        raise ValueError('images must have shape [B,N,1,H,W] or a single sequence [N,H,W]')
    if values.shape[-2:] != (config['image_size'],)*2 or not np.isfinite(values).all():
        raise ValueError('images must be finite and match the configured detector image_size')
    return values


def measurements_from_images(images, config, observation_mask=None):
    images = canonical_images(images, config)
    b, n = images.shape[:2]
    if observation_mask is None:
        observation_mask = np.ones((b, n), dtype=bool)
    observation_mask = np.asarray(observation_mask, dtype=bool)
    if observation_mask.ndim == 1:
        observation_mask = observation_mask[None]
    if observation_mask.shape != (b, n) or not observation_mask.any(-1).all():
        raise ValueError('observation_mask must match [B,N] and contain an active image per sequence')
    peaks = np.zeros((b, n, config['max_peaks'], 3), dtype=np.float32)
    peak_mask = np.zeros(peaks.shape[:-1], dtype=bool)
    for batch, view in np.argwhere(observation_mask):
        detected = detect_peaks(images[batch, view, 0], config)
        peaks[batch, view, :len(detected)] = detected
        peak_mask[batch, view, :len(detected)] = True
    return dict(images=images.copy(), peaks=peaks, peak_mask=peak_mask,
                observation_mask=observation_mask.copy())
