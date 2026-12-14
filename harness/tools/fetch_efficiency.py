"""Collect public numerical inputs at the existing adapter revisions, without physics."""

import json, hashlib, time, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from grail_samples import one, names

HERE = Path(__file__).resolve().parents[1]
MP = HERE / "assets/mp98"
REV = "1f337278c9e8753c98c3c09cdb2bf16ad9d699a6"
URL = f"https://huggingface.co/datasets/USC-PSI-Lab/SIMPLE-decoupled-wbc-MP/resolve/{REV}/"


def get(rel):
    f = MP / Path(rel).name
    if not f.exists():
        for k in range(4):
            try:
                with urllib.request.urlopen(URL + rel, timeout=60) as r:
                    data = r.read(25 << 20)
                if len(data) >= 25 << 20 or len(data) < 100 or data.lstrip().startswith(b"<"):
                    raise IOError("invalid download")
                if f.suffix == ".parquet" and data[:4] != b"PAR1":
                    raise IOError("parquet")
                tmp = f.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(f)
                break
            except OSError:
                if k == 3:
                    raise
                time.sleep(1 + k)
    return dict(url=URL + rel, sha256=hashlib.sha256(f.read_bytes()).hexdigest())


def fetch(job):
    try:
        if isinstance(job, dict):
            i = job["episode_index"]
            data = get(f"data/chunk-000/episode_{i:06d}.parquet")
            (MP / f"{i}.json").write_text(json.dumps(job))
            (MP / f"{i}.origin").write_text(json.dumps(data))
        else:
            f = HERE / "assets/grail" / job / "lineage.json"
            if not f.exists():
                data = {p: one((job, p)) for p in ("robot", "objects", "meta", "object_usd")}
                f.write_text(json.dumps(data, indent=1))
        print("ok", job if isinstance(job, str) else i, flush=True)
    except Exception as exc:
        print("error", job if isinstance(job, str) else i, repr(exc), flush=True)


if __name__ == "__main__":
    MP.mkdir(exist_ok=True)
    (MP / "manifest.json").write_text(
        json.dumps([get("meta/" + s) for s in ("info.json", "episodes.jsonl")])
    )
    rows = [json.loads(x) for x in (MP / "episodes.jsonl").read_text().splitlines()]
    items = [
        x
        for x in rows
        if json.loads(x["environment_config"])["uid"] == "g1_wholebody_tabletop_grasp_mp"
    ]
    bottles = sorted(
        x.split("__", 1)[1][:-4]
        for x in names
        if x.startswith("data/pickup_table/object_usd/pickup_table__")
        and x.endswith(".usd")
        and x.split("__")[-2].startswith(
            ("beer_", "alcohol_", "bottled_water_", "water_bottle_", "wine_", "bottled_drink_")
        )
        and not (HERE / "assets/grail" / x.split("__", 1)[1][:-4] / "lineage.json").exists()
    )
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, items + bottles))
