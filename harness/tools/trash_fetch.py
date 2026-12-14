"""Fetch a small pinned set of source records without video or model weights."""

from pathlib import Path
import sys, time, json, hashlib, urllib.request as u, concurrent.futures as cf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch_public import intake, url, read

key = "G1_Dex3_Trash_LocoManipulation"
repo = read(intake / (key + ".json"))


def fetch(ep):
    name = f"episode_{ep:06}.parquet"
    path = "data/chunk-000/" + name
    assert path in {r["rfilename"] for r in repo["siblings"]}
    link = url(key, path)
    dest = intake / "trash" / name
    record = dest.with_suffix(".json")
    if dest.exists():
        assert (
            read(record)["url"] == link
            and read(record)["sha256"] == hashlib.sha256(dest.read_bytes()).hexdigest()
        )
        return
    for i in range(3):
        try:
            with u.urlopen(link, timeout=35) as r:
                data = r.read(12000000)
            assert len(data) < 12000000 and data.startswith(b"PAR1") and data.endswith(b"PAR1")
            break
        except Exception as e:
            if i == 2:
                print(ep, str(e)[:150], flush=True)
                return
            time.sleep(2 + i)
    digest = hashlib.sha256(data).hexdigest()
    record.write_text(
        json.dumps(dict(url=link, revision=repo["sha"], bytes=len(data), sha256=digest), indent=2)
    )
    dest.write_bytes(data)
    print(ep, len(data), flush=True)


if __name__ == "__main__":
    with cf.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, map(int, sys.argv[1:])))
