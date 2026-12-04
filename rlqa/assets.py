"""Download only the pinned public base model, then verify every file's SHA-256."""
from pathlib import Path
import json,hashlib,time

def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def ensure_base(base_dir,manifest_path='models/llm_base_manifest.json'):
    from huggingface_hub import hf_hub_download
    manifest=json.loads(Path(manifest_path).read_text())
    base=Path(base_dir);base.mkdir(parents=True,exist_ok=True)
    for name,expected in manifest['files'].items():
        file=base/name
        if file.exists() and sha256_file(file)==expected:continue
        if file.exists():file.rename(file.with_suffix(file.suffix+f'.invalid-{int(time.time())}'))
        hf_hub_download(manifest['repo'],name,revision=manifest['revision'],local_dir=base)
        if sha256_file(file)!=expected:raise ValueError(f'SHA-256 mismatch for {name}; refusing to load')
    return str(base)
