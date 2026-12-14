import os
import shutil
import urllib.request as u
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

src = Path(os.environ["E"]) / "adapters"


def get(kind, name):
    d = Path("inputs") / kind.lower()
    repo = "USC-PSI-Lab/SIMPLE-decoupled-wbc-" + kind
    rev = (src / kind / "sha.txt").read_text().strip()
    p = d / Path(name).name
    if p.exists():
        return
    if (src / kind / p.name).exists():
        shutil.copyfile(src / kind / p.name, p)
        return
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{name}"
    try:
        data = u.urlopen(url, timeout=55).read(150_000_000)
        if p.suffix == ".parquet":
            assert data[:4] == data[-4:] == b"PAR1"
        p.write_bytes(data)
        print(kind, name, len(data), flush=True)
    except Exception as e:
        print(kind, e, flush=True)


with ThreadPoolExecutor(5) as pool:
    for kind in ["Teleop", "MP"]:
        for name in ["meta/info.json", "meta/episodes.jsonl", "sha.txt", "meta/tasks.jsonl"]:
            pool.submit(get, kind, name)
        for i in [0] if kind == "Teleop" else [217, 218, 75, 313]:
            pool.submit(get, kind, f"data/chunk-000/episode_{i:06d}.parquet")
with ThreadPoolExecutor(4) as pool:
    for i in [241, 242, 539, 540, 638, 639, 737, 738, 930, 931]:
        pool.submit(get, "Teleop", f"data/chunk-000/episode_{i:06d}.parquet")
        d = Path("inputs/teleop")
        (d / f"{i}.json").write_text((d / "episodes.jsonl").read_text().splitlines()[i])
