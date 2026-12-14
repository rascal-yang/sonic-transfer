from grail_samples import base, names, catalog, hashlib, json, Path, u, sys, ThreadPoolExecutor, one

sys.path.insert(0, str(base))
from fetch_public import block


def fetch(k):
    f = base / "assets/grail" / k / "objects.pkl"
    f.parent.mkdir(exist_ok=True, parents=True)
    if f.exists():
        return
    key = f"data/pickup_table/objects/pickup_table__{k}.pkl"
    if key not in names:
        raise ValueError(k)
    link = f"https://huggingface.co/datasets/{catalog['id']}/resolve/{catalog['sha']}/{key}"
    with u.urlopen(u.Request(link, headers={"Range": "bytes=0-63"}), timeout=30) as r:
        size = int(r.headers["Content-Range"].split("/")[-1])
    print(k, size, flush=True)
    if size > 50000000:
        raise ValueError(size)
    step = 512 * 1024
    with ThreadPoolExecutor(4) as pool:
        b = b"".join(
            pool.map(lambda i: block(link, i, min(size, i + step) - 1), range(0, size, step))
        )
    if len(b) != size:
        raise ValueError(len(b))
    if not f.exists():
        f.write_bytes(b)
    print(k, "ok", flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        try:
            fetch(k)
        except Exception as e:
            print(k, e, flush=True)
