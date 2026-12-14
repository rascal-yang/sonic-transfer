from fetch_public import *


def fetch():
    files = [
        x["rfilename"]
        for x in read(intake / "HIW-500.json")["siblings"]
        if x["rfilename"].endswith(".mcap")
        and x["rfilename"].startswith("Picking-Trash-To-Rubbish-Bin/")
    ]

    def info(file):
        try:
            d = json.loads(
                u.urlopen(url("HIW-500", str(Path(file).parent / "info.json")), timeout=25).read()
            )
            return d["duration_sec"], file, d
        except Exception as e:
            print(e, flush=True)

    with cf.ThreadPoolExecutor(4) as pool:
        ts = sorted(x for x in pool.map(info, files[:8]) if x)
    print([(x[0], x[1]) for x in ts], flush=True)
    dur, f, meta = ts[len(ts) // 2]
    link = url("HIW-500", f)
    with u.urlopen(u.Request(link, headers={"Range": "bytes=0-99"}), timeout=30) as r:
        size = int(r.headers["Content-Range"].split("/")[-1])
    print(f, size, flush=True)
    p = assets / "hiw.mcap"
    if not p.exists():
        with (assets / "hiw.part").open("wb") as out, cf.ThreadPoolExecutor(5) as pool:
            step = 8 * 1024**2
            for data in pool.map(
                lambda i: block(link, i, min(size, i + step) - 1), range(0, size, step)
            ):
                out.write(data)
        (assets / "hiw.part").rename(p)
        (assets / "hiw.json").write_text(json.dumps(dict(file=f, meta=meta, size=size)))


if __name__ == "__main__":
    fetch()
