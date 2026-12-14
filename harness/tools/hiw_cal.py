from real_evidence import *

s = [x["rfilename"] for x in read(intake / "HIW-500.json")["siblings"]]
roots = [
    str(Path(x).parents[2])
    for x in s
    if x.startswith("Picking-Trash") and x.endswith("head_camera_params.yaml")
]


def get(rel):
    p = out / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        if rel not in s:
            raise ValueError(rel)
        b = u.urlopen(url("HIW-500", rel), timeout=25).read()
        if not b or b.startswith(b"<"):
            raise IOError(rel)
        p.write_bytes(b)
    return p


def info(root):
    try:
        f = get(root + "/info.json")
        j = read(f)
        print(j.get("duration_sec"), root, j.get("scene"), flush=True)
    except Exception as e:
        print(e, flush=True)


def download(root):
    name = Path(root).name
    rel = root + "/" + name + ".mcap"
    if rel not in s:
        raise ValueError(rel)
    path = out / rel
    get(root + "/info.json")
    get(root + "/calibration/params/head_camera_params.yaml")
    if not path.exists():
        link = url("HIW-500", rel)
        with u.urlopen(u.Request(link, headers={"Range": "bytes=0-63"}), timeout=40) as r:
            size = int(r.headers["Content-Range"].split("/")[-1])
        print(rel, size, flush=True)
        if size > 600000000:
            raise ValueError(size)
        folder = path.parent / "blocks"
        folder.mkdir(exist_ok=True)
        step = 4 * 2**20

        def fetch(i):
            dst = folder / str(i)
            n = min(size - i, step)
            if dst.exists() and dst.stat().st_size == n:
                return dst
            dst.write_bytes(block(link, i, i + n - 1))
            return dst

        with cf.ThreadPoolExecutor(6) as pool, path.with_suffix(".tmp").open("wb") as f:
            for k, b in enumerate(pool.map(fetch, range(0, size, step))):
                f.write(b.read_bytes())
                if not k % 10:
                    print(k, flush=True)
        if path.with_suffix(".tmp").stat().st_size != size:
            raise ValueError(size)
        path.with_suffix(".tmp").rename(path)
        for i in range(0, size, step):
            (folder / str(i)).unlink()
        folder.rmdir()
    print(path)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        download(sys.argv[1])
    else:
        print(
            get(roots[0] + "/calibration/params/head_camera_params.yaml").read_text()[:1200],
            flush=True,
        )
        with cf.ThreadPoolExecutor(5) as pool:
            list(pool.map(info, roots[::40]))
