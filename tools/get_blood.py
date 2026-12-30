"""Download the pinned Blood compiler into .toolchain, checking its SHA-256. Does nothing when it is already there."""
import hashlib
import os
from pathlib import Path
import platform
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

VERSION = "0.0.26"
ASSETS = {
    ("linux", "x86_64"): ("linux-x86_64.tar.gz", "48d8559540831112ae35d5699db990eec5176566eee8e3ac29505fd34e62c1e6"),
    ("linux", "arm64"): ("linux-arm64.tar.gz", "5dfb7513c951b806aa32caf6c2bfedefd07e509571634624f5f27062ad219870"),
    ("darwin", "arm64"): ("macos-arm64.tar.gz", "d057a989731a975d68da322a5cee546b72dff5a0553ae9a7df0bf3cdbe2bf028"),
    ("win32", "x86_64"): ("windows-x86_64.zip", "99ce754484151e748bb0a02d67c5e2889c25ba56f1b1a805a28bc4d96d3f3cbb"),
}
HOME = Path(__file__).resolve().parents[1] / ".toolchain"


def main():
    stamp = HOME / "version"
    if stamp.exists() and stamp.read_text() == VERSION:
        return
    machine = {"amd64": "x86_64", "aarch64": "arm64"}.get(platform.machine().lower(), platform.machine().lower())
    if (sys.platform, machine) not in ASSETS:
        raise SystemExit(f"Blood {VERSION} has no build for {sys.platform} {machine}")
    asset, sha = ASSETS[sys.platform, machine]
    url = f"https://github.com/anomalyco/blood/releases/download/v{VERSION}/blood-{VERSION}-{asset}"
    print("Downloading", url, flush=True)
    shutil.rmtree(HOME, ignore_errors=True)
    HOME.mkdir()
    # Windows archives hold bin/blood.exe, the others hold blood at the top.
    dest = HOME if os.name == "nt" else HOME / "bin"
    with tempfile.TemporaryFile() as f:
        with urllib.request.urlopen(url) as r:
            shutil.copyfileobj(r, f)
        f.seek(0)
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise SystemExit(f"SHA-256 mismatch for {url}")
        f.seek(0)
        if asset.endswith(".zip"):
            zipfile.ZipFile(f).extractall(dest)
        else:
            with tarfile.open(fileobj=f) as t:
                t.extractall(dest, filter="data")
    stamp.write_text(VERSION)


if __name__ == "__main__":
    main()
