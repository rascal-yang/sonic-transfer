"""Fetch named LocoManiLab episodes and catalogue task/operator coverage."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import urllib.request, json, time, hashlib

ROOT = Path(__file__).resolve().parents[1] / "assets/loco_more"
REV = "c046046d93583255fdd4643cb094f76434e4ae2f"
BASE = "https://huggingface.co/datasets/GammaRobotics/LocoManiLab/resolve/" + REV + "/"
TASK = "IThorBathroomCloseThenOpenToiletLid_scene401"


def fetch(name):
    f = ROOT / name
    f.parent.mkdir(exist_ok=True, parents=True)
    for i in range(4):
        try:
            if not f.is_file():
                with urllib.request.urlopen(BASE + name, timeout=50) as response:
                    b = response.read(32 << 20)
                if len(b) >= 32 << 20 or len(b) < 10 or b.startswith(b"<"):
                    raise ValueError("content")
                if f.suffix == ".parquet" and b[:4] != b"PAR1":
                    raise ValueError("not parquet")
                tmp = f.with_suffix(".part")
                tmp.write_bytes(b)
                tmp.replace(f)
            return dict(
                name=name, sha256=hashlib.sha256(f.read_bytes()).hexdigest(), url=BASE + name
            )
        except Exception as e:
            if i == 3:
                return dict(name=name, error=str(e))
            time.sleep(1 + i)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    p = ROOT / "index.json"
    if not p.exists():
        with urllib.request.urlopen(
            "https://huggingface.co/api/datasets/GammaRobotics/LocoManiLab/revision/" + REV,
            timeout=60,
        ) as r:
            p.write_bytes(r.read())
    doc = json.loads(p.read_text())
    assert doc["sha"] == REV
    names = sorted(v["rfilename"] for v in doc["siblings"])
    inventory = Counter(
        x.split("/data/chunk")[0] for x in names if x.endswith(".parquet") and "/data/chunk-" in x
    )
    (ROOT / "inventory.json").write_text(json.dumps(inventory, indent=1))
    jobs = [
        x
        for x in names
        if x.startswith(
            tuple("dataset/multi_controller/" + k + "/" for k in ("heft", "sonic", "almi"))
        )
        and "/" + TASK + "/" in x
        and (x.endswith(".parquet") or x.endswith(("meta/info.json", "meta/episodes.jsonl")))
    ]
    with ThreadPoolExecutor(4) as pool:
        records = list(pool.map(fetch, jobs))
    (ROOT / "lineage.json").write_text(json.dumps(records, indent=1))
    print(len(inventory), len(jobs), sum("error" in v for v in records))
