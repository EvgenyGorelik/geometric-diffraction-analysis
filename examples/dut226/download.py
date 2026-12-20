#!/usr/bin/env python3
"""Fetch just the original DUT-226 detector stack from the deposited ZIP."""
import argparse
import hashlib
import io
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

URL = "https://zenodo.org/records/21487333/files/DUT-226.zip?download=1"
ZIP_SIZE = 528_919_390
MEMBER = "DUT-226.mrc"
MEMBER_SIZE = 546_169_856
MEMBER_SHA256 = "0ac8687048c2536ae8875ee16aab04f6657a5a08bc78b9e8fa71d431dfac3ee0"
BLOCK = 8 * 1024 * 1024


class RemoteZip(io.RawIOBase):
    """Minimal seekable reader for zipfile; cache one validated HTTP range."""

    def __init__(self):
        self.pos = self.start = self.downloaded = 0
        self.data = b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence not in (0, 1, 2):
            raise ValueError("Invalid seek mode.")
        position = (0, self.pos, ZIP_SIZE)[whence] + offset
        if position < 0:
            raise OSError("Invalid ZIP seek.")
        self.pos = position
        return position

    def load(self, pos):
        start = pos // BLOCK * BLOCK
        end = min(start + BLOCK, ZIP_SIZE) - 1
        req = Request(URL, headers={"Range": f"bytes={start}-{end}",
                                    "Accept-Encoding": "identity",
                                    "User-Agent": "Geometric-Diffraction-DUT226-Demo/1.0"})
        with urlopen(req, timeout=60) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{ZIP_SIZE}":
                raise OSError("Zenodo did not return the requested partial download. Use --archive with the full ZIP.")
            data = response.read(end - start + 2)
        if len(data) != end - start + 1:
            raise OSError("An incomplete byte range was received; retry the download.")
        self.start, self.data = start, data
        self.downloaded += len(data)

    def read(self, size=-1):
        wanted = max(0, ZIP_SIZE - self.pos)
        if size is not None and size >= 0:
            wanted = min(size, wanted)
        out = []
        while wanted:
            if not self.start <= self.pos < self.start + len(self.data):
                self.load(self.pos)
            offset = self.pos - self.start
            count = min(wanted, len(self.data) - offset)
            out.append(self.data[offset:offset+count])
            wanted -= count
            self.pos += count
        return b"".join(out)


def validate_file(path):
    if path.stat().st_size != MEMBER_SIZE:
        return False
    checksum = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest() == MEMBER_SHA256


def extract(source, output):
    with ZipFile(source) as archive:
        item = archive.getinfo(MEMBER)
        if item.file_size != MEMBER_SIZE:
            raise ValueError("The archive does not contain the expected detector stack.")
        fd, scratch = tempfile.mkstemp(prefix=".dut226-", suffix=".mrc", dir=output.parent)
        temp = Path(scratch)
        try:
            checksum = hashlib.sha256()
            with os.fdopen(fd, "wb") as target, archive.open(item) as raw:
                for chunk in iter(lambda: raw.read(1024 * 1024), b""):
                    target.write(chunk)
                    checksum.update(chunk)
            if checksum.hexdigest() != MEMBER_SHA256:
                raise ValueError("DUT-226 MRC checksum mismatch; the file was not installed.")
            # Create an exclusive destination, even if another download just finished.
            os.link(temp, output)
        finally:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/demo-dut226"))
    parser.add_argument("--archive", type=Path, help="Reuse a manually downloaded DUT-226.zip.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / MEMBER
    if target.exists():
        if validate_file(target):
            print(f"Already present and verified: {target}")
            return
        parser.error(f"{target} exists but is not the expected stack. Use a different output directory.")
    try:
        if args.archive:
            extract(args.archive, target)
        else:
            print("Reading the MRC member only (~200 MB over the network).", flush=True)
            with RemoteZip() as remote:
                extract(remote, target)
                print(f"Downloaded {remote.downloaded / 1e6:.1f} MB.")
    except (OSError, EOFError, KeyError, ValueError, BadZipFile) as exc:
        parser.exit(1, f"Could not prepare DUT-226: {exc}\n")
    print(f"Verified detector stack: {target}")


if __name__ == "__main__":
    main()
