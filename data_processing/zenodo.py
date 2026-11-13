"""Verified, resumable downloads and guarded extraction of Zenodo records."""
import hashlib
import json
import shutil
import stat
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def digest(path, algorithm='sha256'):
    hasher = hashlib.new(algorithm)
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def safe_name(name):
    name = name.replace('\\', '/')
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or ':' in name or not path.parts:
        raise ValueError(f'Unsafe archive/file name: {name}')
    return path


def download_file(url, target, size, checksum, retries=4):
    target = Path(target)
    algorithm, expected = checksum.split(':', 1)
    if target.exists():
        if target.stat().st_size == size and digest(target, algorithm) == expected:
            return
        raise ValueError(f'Existing file failed checksum; move it aside before retrying: {target}')
    partial = target.with_name(target.name + '.part')
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > size:
                partial.unlink()
                offset = 0
            if offset < size:
                headers = {'User-Agent': 'geometric-diffraction-analysis/1.0'}
                if offset:
                    headers['Range'] = f'bytes={offset}-'
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as response:
                    resumed = response.status == 206
                    if resumed and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                        raise ValueError('Server returned an unexpected Content-Range')
                    with partial.open('ab' if resumed else 'wb') as stream:
                        shutil.copyfileobj(response, stream, length=4 * 1024 * 1024)
            if partial.stat().st_size != size or digest(partial, algorithm) != expected:
                partial.unlink(missing_ok=True)
                raise ValueError(f'Download size/checksum mismatch: {target.name}')
            partial.replace(target)
            return
        except (OSError, ValueError) as error:
            if attempt + 1 == retries:
                raise
            print(f'Retrying {target.name}: {error}', flush=True)
            time.sleep(min(2 ** attempt, 8))


def extract_archive(source, destination):
    """Extract atomically; reject traversal, links and special files."""
    source, destination = Path(source), Path(destination)
    if (destination / '.complete.json').exists():
        return
    staging = destination.with_name(destination.name + '.extracting')
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        if source.suffix.lower() == '.zip':
            with zipfile.ZipFile(source) as archive:
                for member in archive.infolist():
                    safe_name(member.filename)
                    mode = member.external_attr >> 16
                    if stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR):
                        raise ValueError(f'Unsupported archive entry: {member.filename}')
                archive.extractall(staging)
        elif source.suffix.lower() == '.7z':
            import py7zr
            with py7zr.SevenZipFile(source) as archive:
                for member in archive.files:
                    safe_name(member.filename)
                    if member.is_symlink or member.is_junction or member.is_socket:
                        raise ValueError(f'Unsupported archive entry: {member.filename}')
                archive.extractall(staging)
        else:
            raise ValueError(f'Unsupported archive: {source}')
        write_json(staging / '.complete.json', {'archive': source.name})
        if destination.exists():
            raise ValueError(f'Move aside incomplete extraction destination: {destination}')
        staging.replace(destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def download_records(records, root, *, extract=True):
    root = Path(root)
    summary, failures = [], []
    for record_id in records:
        record_id = str(record_id)
        if not record_id.isdigit():
            raise ValueError(f'Expected a numeric Zenodo record ID: {record_id}')
        folder = root / record_id
        folder.mkdir(parents=True, exist_ok=True)
        metadata_path = folder / 'record.json'
        try:
            if metadata_path.exists():
                metadata = json.loads(metadata_path.read_text())
            else:
                request = urllib.request.Request(f'https://zenodo.org/api/records/{record_id}',
                                                 headers={'User-Agent': 'geometric-diffraction-analysis/1.0'})
                with urllib.request.urlopen(request, timeout=60) as response:
                    metadata = json.load(response)
                write_json(metadata_path, metadata)
            if not metadata.get('files'):
                raise ValueError('Record has no accessible files')
            for entry in metadata['files']:
                name = safe_name(entry['key'])
                if len(name.parts) != 1:
                    raise ValueError('Zenodo filenames must be basenames')
                target = folder / name.name
                print(f'Zenodo {record_id}: {name} ({entry["size"] / 1e6:.1f} MB)', flush=True)
                links = entry['links']
                download_file(links.get('content') or links['self'], target,
                              entry['size'], entry['checksum'])
                if extract and target.suffix.lower() in ('.zip', '.7z'):
                    extract_archive(target, folder / 'extracted' / target.stem)
            summary.append({'record_id': record_id, 'status': 'complete',
                            'title': metadata['metadata']['title'],
                            'doi': metadata.get('doi'), 'metadata': str(metadata_path)})
        except Exception as error:
            failures.append(f'{record_id}: {error}')
            summary.append({'record_id': record_id, 'status': 'failed', 'error': str(error)})
            print(f'FAILED Zenodo {record_id}: {error}', flush=True)
        write_json(root / 'downloads.json', summary)
    if failures:
        raise RuntimeError('Some records failed; rerun to resume:\n' + '\n'.join(failures))
    return summary
