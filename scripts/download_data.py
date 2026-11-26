"""Download ESC-50 (GitHub) and the 8 DEMAND environments (Zenodo, 16 kHz) into data/.

Datasets are NOT stored in this repository. They are public and fetched here:
  ESC-50  : https://github.com/karolpiczak/ESC-50 (pinned commit below)
  DEMAND  : https://zenodo.org/records/1227121

Usage:
    python scripts/download_data.py [--data-dir data]
"""

import argparse
import os
import subprocess
import urllib.request
import zipfile

import _bootstrap  # noqa: F401
from esc_noise.config import default_paths, load_config

ESC50_URL = "https://github.com/karolpiczak/ESC-50.git"
# Commit of ESC-50 master at the time this repository was assembled. The audio
# and metadata have not changed in years; pinning guarantees identical files.
ESC50_COMMIT = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"


def download_esc50(paths):
    target = paths.esc50_dir
    if not os.path.isdir(os.path.join(target, ".git")):
        print("Cloning ESC-50 ...")
        subprocess.run(["git", "clone", ESC50_URL, target], check=True)
    subprocess.run(["git", "-C", target, "checkout", "-q", ESC50_COMMIT], check=True)
    n = len(os.listdir(paths.esc50_audio_dir))
    print(f"ESC-50 ready at {target} ({n} audio files, commit {ESC50_COMMIT[:10]})")
    assert n == 2000, "Expected 2000 ESC-50 clips"


def download_demand(paths, environments, record):
    os.makedirs(paths.demand_dir, exist_ok=True)
    os.makedirs(paths.demand_extracted_dir, exist_ok=True)
    for env in environments:
        zip_path = os.path.join(paths.demand_dir, f"{env}_16k.zip")
        if not os.path.exists(zip_path):
            url = f"https://zenodo.org/records/{record}/files/{env}_16k.zip?download=1"
            print("Downloading", url)
            urllib.request.urlretrieve(url, zip_path)
        if not zipfile.is_zipfile(zip_path):
            raise RuntimeError(f"{zip_path} is not a valid zip; delete it and re-run.")
        if not os.path.isdir(os.path.join(paths.demand_extracted_dir, env)):
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(paths.demand_extracted_dir)
        n = len([f for f in os.listdir(os.path.join(paths.demand_extracted_dir, env)) if f.endswith(".wav")])
        print(f"  {env}: {n} channels")
        assert n == 16, f"Expected 16 channels for {env}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    paths = default_paths(data_dir=args.data_dir)
    os.makedirs(paths.data_dir, exist_ok=True)

    download_esc50(paths)
    envs = cfg["noise"]["familiar_environments"] + cfg["noise"]["unseen_environments"]
    download_demand(paths, envs, cfg["noise"]["zenodo_record"])
    print("All datasets ready.")


if __name__ == "__main__":
    main()
