"""Load detector images and estimate diffraction-spot centroids."""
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
