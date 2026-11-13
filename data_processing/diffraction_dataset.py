"""Numerical frame ingestion with explicit provenance and common preprocessing."""
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from data_processing.zenodo import write_json


NORMALIZATION = {'low_percentile': 1.0, 'high_percentile': 99.9, 'log_gain': 100.0}


def normalize_frame(frame, size, settings=None):
    settings = dict(NORMALIZATION if settings is None else settings)
    raw = np.asarray(frame, dtype=np.float32)
    if raw.ndim != 2 or min(raw.shape) < 2 or not np.isfinite(raw).all():
        raise ValueError('Expected a finite 2D numerical detector frame')
    low, high = np.percentile(raw, [settings['low_percentile'], settings['high_percentile']])
    if high <= low:
        high = float(raw.max())  # sparse simulated spots may occupy less than 0.1% of pixels
    if high <= low:
        raise ValueError('Constant frame has no usable diffraction signal')
    signal = np.clip((raw - low) / (high - low), 0, 1)
    gain = settings['log_gain']
    if gain > 0:
        signal = np.log1p(gain * signal) / np.log1p(gain)
    height, width = raw.shape
    side = max(height, width)
    top, left = (side-height)//2, (side-width)//2
    square = np.zeros((side, side), np.float32)
    square[top:top+height, left:left+width] = signal
    resized = np.asarray(Image.fromarray(square).resize((size, size), Image.Resampling.BOX))
    return (2 * resized - 1).astype(np.float32), {
        'original_shape': [height, width], 'pad_top_left': [top, left],
        'padded_size': side, 'output_size': size, 'offset': float(low), 'scale': float(high-low)}


def read_smv(path):
    """Read an uncompressed SMV/ADSC detector frame with explicit type and byte order."""
    path = Path(path)
    with path.open('rb') as stream:
        prefix = stream.read(512)
        match = re.search(rb'HEADER_BYTES\s*=\s*(\d+)\s*;', prefix)
        if not prefix.lstrip().startswith(b'{') or match is None:
            raise ValueError('IMG file is not an SMV detector frame')
        offset = int(match.group(1))
        if not 64 <= offset <= 1024*1024:
            raise ValueError('Invalid SMV header size')
        stream.seek(0)
        header = stream.read(offset).decode('ascii', errors='strict')
    fields = dict(re.findall(r'([A-Z][A-Z0-9_]*)\s*=\s*([^;]+);', header))
    if int(fields.get('DIM', 2)) != 2 or fields.get('COMPRESSION', 'none').strip().lower() != 'none':
        raise ValueError('Only uncompressed 2D SMV frames are supported')
    types = {'unsigned_short': 'u2', 'signed_short': 'i2', 'unsigned_int': 'u4',
             'signed_int': 'i4', 'long_integer': 'i4', 'float': 'f4'}
    try:
        kind = types[fields['TYPE'].strip()]
        endian = {'little_endian': '<', 'big_endian': '>'}[fields['BYTE_ORDER'].strip()]
        width, height = int(fields['SIZE1']), int(fields['SIZE2'])
    except (KeyError, ValueError) as error:
        raise ValueError('Invalid or unsupported SMV dimensions/type/byte order') from error
    dtype = np.dtype(endian+kind)
    if min(width, height) < 1 or path.stat().st_size != offset + width*height*dtype.itemsize:
        raise ValueError('SMV frame size does not match its header (truncated or trailing data)')
    return np.memmap(path, dtype=dtype, mode='r', offset=offset, shape=(height, width))


def iter_frames(path, limit):
    """Yield evenly spaced frames without loading an MRC stack into RAM."""
    path = Path(path)
    if path.suffix.lower() in ('.mrc', '.mrcs', '.map'):
        import mrcfile
        with mrcfile.mmap(path, mode='r', permissive=True) as stack:
            data = stack.data
            if data is None or data.ndim not in (2, 3) or min(data.shape) < 1:
                raise ValueError('MRC has no valid nonempty detector array (check for a zero-filled header)')
            count = 1 if data.ndim == 2 else len(data)
            for index in np.unique(np.linspace(0, count-1, min(count, limit), dtype=int)):
                yield int(index), data if data.ndim == 2 else data[index]
    elif path.suffix.lower() in ('.tif', '.tiff'):
        import tifffile
        with tifffile.TiffFile(path) as stack:
            count = len(stack.pages)
            for index in np.unique(np.linspace(0, count-1, min(count, limit), dtype=int)):
                yield int(index), stack.pages[index].asarray()
    elif path.suffix.lower() == '.img':
        yield 0, read_smv(path)
    elif path.suffix.lower() == '.npy':
        data = np.load(path, mmap_mode='r', allow_pickle=False)
        if data.ndim != 2:
            raise ValueError('Expected a 2D NPY detector frame')
        yield 0, data
    else:
        raise ValueError(f'Unsupported detector format: {path.suffix}')


def prepare_real(raw_root, output, records, validation_records, *, size=128,
                 max_frames_per_record=512, normalization=None, excluded_records=None):
    raw_root, output = Path(raw_root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, skipped, coverage = [], [], {}
    validation_records = {str(record) for record in validation_records}
    excluded_records = excluded_records or {}
    for record_id in map(str, records):
        if record_id in excluded_records:
            skipped.append({'record_id': record_id, 'reason': excluded_records[record_id]})
            print(f'Real {record_id}: explicitly excluded: {excluded_records[record_id]}', flush=True)
            continue
        folder = raw_root / record_id
        # Prefer original stacks to avoid using converted copies of the same acquisition twice.
        files = sorted(p for p in folder.rglob('*') if p.suffix.lower() in ('.mrc', '.mrcs'))
        if not files:
            files = sorted(p for p in folder.rglob('*') if p.suffix.lower() in ('.tif', '.tiff', '.img'))
        if len(files) > max_frames_per_record:
            files = [files[i] for i in np.linspace(0, len(files)-1, max_frames_per_record, dtype=int)]
        split = 'val' if record_id in validation_records else 'train'
        count = 0
        for file_number, source in enumerate(files):
            quota = max(1, (max_frames_per_record-count) // (len(files)-file_number))
            try:
                for frame_index, raw in iter_frames(source, quota):
                    try:
                        image, transform = normalize_frame(raw, size, normalization)
                    except ValueError as error:
                        skipped.append({'source': str(source), 'frame': frame_index, 'reason': str(error)})
                        continue
                    relative = Path('frames') / record_id / f'{count:06d}.npy'
                    target = output / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    np.save(target, image)
                    rows.append({'path': relative.as_posix(), 'split': split, 'record_id': record_id,
                                 'source': str(source.relative_to(raw_root)), 'source_frame': frame_index,
                                 'transform': transform})
                    count += 1
            except Exception as error:
                skipped.append({'source': str(source), 'reason': str(error)})
        coverage[record_id] = count
        print(f'Real {record_id}: {count} frames ({split})', flush=True)
    manifest = {'kind': 'real', 'size': size, 'normalization': normalization or NORMALIZATION,
                'frames': rows, 'coverage': coverage, 'skipped': skipped,
                'split_unit': 'zenodo_record', 'excluded_records': excluded_records}
    write_json(output / 'manifest.json', manifest)
    if any(count == 0 for count in coverage.values()):
        raise ValueError(f'Records with no readable detector frames: {coverage}; see manifest skipped entries')
    if not all(any(row['split'] == split for row in rows) for split in ('train', 'val')):
        raise ValueError('Real dataset requires nonempty train and held-out-record validation sets')
    return manifest


def load_manifest(path, split=None):
    path = Path(path)
    manifest = json.loads(path.read_text())
    rows = [row for row in manifest['frames'] if split is None or row['split'] == split]
    if not rows:
        raise ValueError(f'No {split or "usable"} frames in {path}')
    return manifest, rows
