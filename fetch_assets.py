"""Fetch only the published resources listed in the reviewed digest manifest."""

import hashlib
import json
import os
import shutil
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(os.environ["OFFLINE_NLP_DIR"])
ALLOWED_HOSTS = {"github.com", "raw.githubusercontent.com", "huggingface.co"}


def fetch(item):
    relative, spec = item
    target = ROOT / relative
    url = spec["url"]
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        raise ValueError(f"Unexpected download host for {relative}")
    if not target.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError(f"Bad asset path {relative}")

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=100) as response:
                if not response.url.startswith("https://"):
                    raise ValueError("Insecure download redirect")
                with partial.open("wb") as stream:
                    shutil.copyfileobj(response, stream)
            with partial.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != spec["sha256"]:
                raise ValueError(f"Digest mismatch for {relative}")
            partial.replace(target)
            break
        except (OSError, EOFError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
        finally:
            partial.unlink(missing_ok=True)

    if target.suffix == ".zip":
        with ZipFile(target) as archive:
            for entry in archive.infolist():
                path = (target.parent / entry.filename).resolve()
                if not path.is_relative_to(target.with_suffix("").resolve()):
                    raise ValueError(f"Unexpected directory in {relative}")
            archive.extractall(target.parent)
    print(f"Verified {relative}", flush=True)


def link_distilbert_cache(manifest):
    # Keep both the short Hugging Face identifier and the local directory
    # usable with the network disconnected. They point at the same weights.
    name = "distilbert-base-uncased"
    home = ROOT / "hf_home"
    model = home / "local_models" / name
    weight_url = manifest[f"hf_home/local_models/{name}/model.safetensors"]["url"]
    revision = weight_url.split("/resolve/")[1].split("/")[0]
    for repo in [name, "distilbert--" + name]:
        cache = home / "hub" / ("models--" + repo)
        (cache / "refs").mkdir(parents=True, exist_ok=True)
        (cache / "snapshots").mkdir(exist_ok=True)
        (cache / "refs" / "main").write_text(revision)
        (cache / "snapshots" / revision).symlink_to(
            os.path.relpath(model, cache / "snapshots"), target_is_directory=True
        )


if __name__ == "__main__":
    manifest = json.loads(Path(__file__).with_name("offline-assets.json").read_text())
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, manifest.items()))
    link_distilbert_cache(manifest)
