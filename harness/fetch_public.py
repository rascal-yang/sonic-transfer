"""Pinned Dojo robot-independent scene assets and HIW MCAP byte-range access."""

from pathlib import Path
import json, hashlib, urllib.request as u, concurrent.futures as cf, time, sys, os

here = Path(__file__).resolve().parent
assets = here / "assets"
intake = here.parent / "intake"


def read(p):
    return json.loads(p.read_text())


def url(key, path):
    j = read(intake / (key + ".json"))
    return "https://huggingface.co/datasets/" + j["id"] + "/resolve/" + j["sha"] + "/" + path


def block(link, start, end):
    for i in range(5):
        try:
            with u.urlopen(
                u.Request(link, headers={"Range": f"bytes={start}-{end}"}), timeout=60
            ) as r:
                if r.status != 206 or not r.headers["Content-Range"].startswith(
                    f"bytes {start}-{end}/"
                ):
                    raise IOError(r.headers)
                data = r.read()
                if len(data) != end - start + 1:
                    raise IOError("short range")
                return data
        except Exception as e:
            if i == 4:
                raise
            time.sleep(1 + i)


def release():
    key = "HumanoidLab_HumanoidDojo-Scenes"
    j = read(intake / key / "scene-bundles.json")
    item = next(x for x in j["resources"] if x["id"] == "full40-render-control")
    return j, item, url(key, item["path"])


def scene_bundle():
    j, x, link = release()
    size = x["bytes"]
    p = assets / "full40.tar.gz"
    if not p.exists():
        part = p.with_suffix(".partial")
        with part.open("ab") as f, cf.ThreadPoolExecutor(6) as pool:
            step = 8 * 1024 * 1024

            def get(k):
                return block(link, k, min(k + step, size) - 1)

            for k in pool.map(get, range(f.tell(), size, step)):
                f.write(k)
                print(f.tell(), flush=True)
        with part.open("rb") as f:
            h = hashlib.sha256()
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
            if h.hexdigest() != x["sha256"]:
                raise ValueError("sha mismatch")
        part.rename(p)


def code():
    j, x, _ = release()
    for name, link in [
        (
            "inventory.json",
            "https://raw.githubusercontent.com/HumanoidDojo/HumanoidDojo-Benchmark/"
            + j["code_revision"]
            + "/"
            + x["code_inventory"],
        ),
        (
            "benchmark.tar.gz",
            "https://codeload.github.com/HumanoidDojo/HumanoidDojo-Benchmark/tar.gz/"
            + j["code_revision"],
        ),
    ]:
        try:
            with u.urlopen(link, timeout=90) as r:
                data = r.read(250 * 1024**2)
                (assets / name).write_bytes(data)
                print(name, len(data), flush=True)
        except Exception as e:
            print(e)


if __name__ == "__main__":
    with cf.ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(x) for x in [code, scene_bundle]]
        for j in jobs:
            j.result()
