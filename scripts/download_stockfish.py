#!/usr/bin/env python3
"""Download Stockfish chess engine binary for the current platform."""
import os
import sys
import zipfile
import urllib.request
from pathlib import Path


STOCKFISH_URLS = {
    "win32": "https://github.com/official-stockfish/Stockfish/releases/download/sf_18/stockfish-windows-x86-64-avx2-popcnt.zip",
    "win": "https://github.com/official-stockfish/Stockfish/releases/download/sf_18/stockfish-windows-x86-64-sse41-popcnt.zip",
    "linux": "https://github.com/official-stockfish/Stockfish/releases/download/sf_18/stockfish-ubuntu-x86-64-avx2.tar",
    "darwin": "https://github.com/official-stockfish/Stockfish/releases/download/sf_18/stockfish-macos-x86-64.tar",
}


def get_platform_key():
    if sys.platform == "win32":
        return "win32"
    elif sys.platform == "linux":
        return "linux"
    elif sys.platform == "darwin":
        return "darwin"
    return "win32"


def download_stockfish():
    models_dir = Path(__file__).parent.parent / "chess_assistant" / "models"
    target = models_dir / "stockfish"

    if target.exists():
        print(f"Stockfish already exists at {target}")
        return True

    models_dir.mkdir(parents=True, exist_ok=True)
    platform_key = get_platform_key()
    url = STOCKFISH_URLS.get(platform_key, STOCKFISH_URLS["win"])

    print(f"Downloading Stockfish for {platform_key}...")
    print(f"URL: {url}")

    tmp_zip = models_dir / "stockfish.zip"
    try:
        urllib.request.urlretrieve(url, tmp_zip)

        print("Extracting...")
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            for name in zf.namelist():
                if name.lower().endswith(".exe") or (platform_key != "win32" and "stockfish" in name.lower()):
                    with zf.open(name) as src, open(target, "wb") as dst:
                        dst.write(src.read())
                    break

        if sys.platform != "win32":
            os.chmod(target, 0o755)

        print(f"Stockfish installed at {target}")
        return True
    except Exception as e:
        print(f"Download failed: {e}")
        print("Please download Stockfish manually from https://stockfishchess.org/download/")
        return False
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()


if __name__ == "__main__":
    success = download_stockfish()
    sys.exit(0 if success else 1)
