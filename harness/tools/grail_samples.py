"""Fetch only the requested pickup_table data at a pinned revision. No unpickling."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys, urllib.request as u, hashlib, json, time

base = Path(__file__).resolve().parents[1]
catalog = json.loads(
    (base.parent / "intake/PhysicalAI-Robotics-Locomanipulation-GRAIL.json").read_text()
)
names = {i["rfilename"] for i in catalog["siblings"]}


def one(arg):
    case, part = arg
    if not case.replace("_", "").isalnum():
        raise ValueError(case)
    folder = base / "assets/grail" / case
    folder.mkdir(exist_ok=True, parents=True)
    out = folder / (part + (".usd" if part == "object_usd" else ".pkl"))
    rel = f"data/pickup_table/{part}/pickup_table__{case}{out.suffix}"
    if rel not in names:
        raise FileNotFoundError(rel)
    link = f"https://huggingface.co/datasets/{catalog['id']}/resolve/{catalog['sha']}/{rel}"
    if not out.exists():
        for k in range(3):
            try:
                with u.urlopen(link, timeout=35) as r:
                    b = r.read(40 * 1024**2)
                    if len(b) < 100 or len(b) >= 40 * 1024**2 or b.lstrip().startswith(b"<"):
                        raise IOError("unexpected content")
                out.write_bytes(b)
                break
            except OSError:
                if k == 2:
                    raise
                time.sleep(1)
    return dict(
        link=link, sha256=hashlib.sha256(out.read_bytes()).hexdigest(), bytes=out.stat().st_size
    )


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        for k in sys.argv[1:]:
            parts = ["robot", "objects", "meta", "object_usd"]
            entries = dict(zip(parts, pool.map(one, [(k, p) for p in parts])))
            (base / "assets/grail" / k / "lineage.json").write_text(json.dumps(entries, indent=2))
            print(k, sum(t["bytes"] for t in entries.values()), flush=True)
