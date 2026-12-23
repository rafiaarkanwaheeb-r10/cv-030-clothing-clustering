"""Download the four Fashion-MNIST archives and check their official MD5 sums.

Usage:  python data/download_data.py
Files go to data/raw/ (ignored by git, about 30 MB).
"""
import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parent / "raw"
REPO = "https://github.com/zalandoresearch/fashion-mnist"
MIRRORS = (
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
)
# checksums printed in the README of the official repository
MD5 = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}


def is_valid(path):
    """True when the file exists and its MD5 equals the official one."""
    return path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == MD5[path.name]


def fetch_http(name):
    """Try each mirror in turn; return True as soon as one file verifies."""
    target = RAW_DIR / name
    for mirror in MIRRORS:
        try:
            with urllib.request.urlopen(mirror + name, timeout=60) as reply:
                target.write_bytes(reply.read())
        except OSError as error:
            print(f"  {mirror}: {error}")
            continue
        if is_valid(target):
            return True
        print(f"  {mirror}: wrong checksum")
    target.unlink(missing_ok=True)
    return False


def fetch_git():
    """Fallback for networks that block direct downloads: clone the official repo."""
    with tempfile.TemporaryDirectory() as folder:
        clone = Path(folder) / "fashion-mnist"
        subprocess.run(["git", "clone", "--quiet", "--depth", "1", REPO, str(clone)], check=True)
        for name in MD5:
            shutil.copy(clone / "data" / "fashion" / name, RAW_DIR / name)


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in MD5:
        if is_valid(RAW_DIR / name):
            print(f"{name}: already here")
        elif fetch_http(name):
            print(f"{name}: downloaded")
        else:
            print("Direct download failed, cloning the official repository instead ...")
            fetch_git()
            break
    bad = [name for name in MD5 if not is_valid(RAW_DIR / name)]
    if bad:
        sys.exit(f"Missing or damaged files: {', '.join(bad)}")
    print("All four files match the official MD5 checksums.")


if __name__ == "__main__":
    main()
