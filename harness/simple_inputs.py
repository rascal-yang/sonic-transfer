"""Pinned SIMPLE-Teleop episode lookup. Download only the requested numeric streams."""

from pathlib import Path
import hashlib, json, os, tempfile, urllib.request, time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "multi/inputs/teleop"
REV = "db1e1835a08e32b52168085ce36ac1d0c022e788"
HUB = "https://huggingface.co/datasets/USC-PSI-Lab/SIMPLE-decoupled-wbc-Teleop/resolve/" + REV + "/"
INDEX = HERE / "manifests/simple_chunk0.json"
EPISODES = SRC / "episodes.jsonl"
PINS = {
    INDEX: "b503662789bf9cda40d9fff9e876417f49f6a6d462c7f8595182ec07b7c0fb20",
    EPISODES: "db105f9d50690b408b942306cc28118c1d68ee30231d8eaa998b407960001c16",
    SRC / "info.json": "0f5fe6d37aca5263817aa9ff04e7cba8da2bd1fcbc2b2d4283f15ed411631d92",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def inventory():
    data = {k: k.read_bytes() for k in PINS}
    if (
        any(sha(data[k]) != h for k, h in PINS.items())
        or (SRC / "sha.txt").read_text().strip() != REV
    ):
        raise ValueError("SIMPLE metadata drift")
    return data[EPISODES].splitlines(), json.loads(data[INDEX])


def resolve(ep):
    lines, registry = inventory()
    if not 0 <= ep < min(len(lines), 1000):
        raise ValueError("outside pinned chunk")
    row = json.loads(lines[ep])
    if row["episode_index"] != ep or row["robot_type"] != "g1":
        raise ValueError("SIMPLE episode")
    name = f"episode_{ep:06}.parquet"
    rel = "data/chunk-000/" + name
    return row, lines[ep], SRC / name, registry[rel], HUB + rel


def put(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(data)
        f.flush()
        try:
            os.link(f.name, path)
        except FileExistsError:
            pass
    if path.read_bytes() != data:
        raise ValueError("existing input differs " + str(path))


def check(ep):
    r, line, p, h, _ = resolve(ep)
    if sha(p.read_bytes()) != h or (SRC / f"{ep}.json").read_bytes().strip() != line:
        raise ValueError(f"episode {ep} drift")
    return r


def fetch(ep):
    r, line, p, h, url = resolve(ep)
    if not p.exists():
        for i in range(4):
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    data = response.read(16 << 20)
                if sha(data) != h:
                    raise IOError("unexpected LFS hash")
                put(p, data)
                break
            except OSError:
                if i == 3:
                    raise
                time.sleep(2**i)
    meta = SRC / f"{ep}.json"
    if not meta.exists():
        put(meta, line)
    check(ep)
    print(ep, r["length"], h, flush=True)


def faucet_ids():
    rows, _ = inventory()
    return [
        i
        for i, line in enumerate(rows[:1000])
        if json.loads(line)["instruction"]["task_index"] == 6
    ]


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, faucet_ids()))
