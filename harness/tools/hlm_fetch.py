"""Fetch pinned public HLM-12 tasks and verify the source LFS digests. No simulator calls."""

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openhlm import DIGESTS, STORE, REV, source

ROOT = "https://huggingface.co"
REPO = "OpenHLM/OpenHLM-data"
DATA = f"{ROOT}/datasets/{REPO}/resolve/{REV}/g1_HLM-12_full_teleop"
API = f"{ROOT}/api/datasets/{REPO}"
CHUNK = "g1_HLM-12_full_teleop/data/chunk-000"


def install(file, url, expected=None):
    dst = STORE / file
    if not dst.exists():
        with tempfile.NamedTemporaryFile(dir=STORE, delete=False) as tmp:
            tmpfile = Path(tmp.name)
            try:
                h = hashlib.sha256()
                with urlopen(url, timeout=90) as resp:
                    for b in iter(lambda: resp.read(1 << 20), b""):
                        tmp.write(b)
                        h.update(b)
                tmp.flush()
                if expected and h.hexdigest() != expected:
                    raise ValueError("unexpected source " + url)
                if not expected:
                    json.loads(tmpfile.read_text())
                os.link(tmpfile, dst)
            finally:
                tmpfile.unlink(missing_ok=True)
    if expected:
        with dst.open("rb") as f:
            h = hashlib.sha256()
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
            if h.hexdigest() != expected:
                raise ValueError("cache mismatch " + file)
    return dst


def fetch():
    STORE.mkdir(parents=True, exist_ok=True)
    install("info.json", API + "/revision/" + REV)
    entries = json.loads(install("chunk.json", API + "/tree/" + REV + "/" + CHUNK).read_text())
    remote = {e["path"]: e["lfs"]["oid"] for e in entries}
    for filename, expected in (
        ("info.json", "6d7001aef11c5ae7b77757bb12ff2e179993bcbdbe6b439ed0579ed6c928f247"),
        ("tasks.jsonl", "609acb01d409abadf64401e6e9f8180648f278378bf3c4cb9d6822d273196a4d"),
        ("episodes.jsonl", "12c34b34ab858f339cbc69a8f01ba20eb3f149a58add985fb07b7bd7099535d1"),
    ):
        install("full_" + filename, DATA + "/meta/" + filename, expected)
    for ep, sha in DIGESTS.items():
        name = f"episode_{ep:06}.parquet"
        if remote[CHUNK + "/" + name] != sha:
            raise ValueError("LFS mismatch " + name)
        install(name, DATA + "/data/chunk-000/" + name, sha)
        row, pose, _ = source(ep)
        print(ep, sha, len(pose), row["closure"], row["release"])


if __name__ == "__main__":
    fetch()
