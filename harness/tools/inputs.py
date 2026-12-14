"""Fetch pinned Dojo samples and unpack only needed benchmark code. Python 3.12."""

from pathlib import Path
import argparse, json, sys, hashlib, tarfile
from concurrent.futures import ThreadPoolExecutor

here = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(here))
sys.path.insert(0, str(here.parent / "intake"))
from fetch_public import assets, release, block, intake
from sample import fetch
import subprocess, urllib.parse


def extra(code, numbers):
    key = "HumanoidLab_HumanoidDojo"
    info = json.loads((intake / (key + ".json")).read_text())
    files = [
        s["rfilename"]
        for s in info["siblings"]
        if s["rfilename"].startswith("Humanoid-Main ")
        and "/" + code + "/50hz/data/" in s["rfilename"]
    ]

    def one(i):
        f = f"episode_{i:06d}.parquet"
        (path,) = [x for x in files if x.endswith("/" + f)]
        fetch(key, path, "dojo/" + code)
        p = intake / "dojo" / code / f
        if not p.exists():
            link = (
                "https://huggingface.co/datasets/"
                + info["id"]
                + "/resolve/"
                + info["sha"]
                + "/"
                + urllib.parse.quote(path)
            )
            payload = subprocess.check_output(
                [
                    "curl",
                    "--http1.1",
                    "--retry",
                    "5",
                    "--retry-all-errors",
                    "--retry-delay",
                    "2",
                    "--connect-timeout",
                    "10",
                    "--max-time",
                    "60",
                    "-fsSL",
                    link,
                ]
            )
            if payload[:4] != b"PAR1" or payload[-4:] != b"PAR1":
                raise ValueError("not parquet " + path)
            with p.open("xb") as out:
                out.write(payload)
        data = p.read_bytes()
        if not data.startswith(b"PAR1") or not data.endswith(b"PAR1"):
            raise ValueError(path)
        print(code, i, hashlib.sha256(data).hexdigest())

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, numbers))


def install_code():
    meta, _, _ = release()
    base = "HumanoidDojo-Benchmark-" + meta["code_revision"]
    rel = "runtime/scene-bundles/full40-render-control"
    files = [
        "task-numbering.json",
        "runtime_assets/tools/g1_policy_api.py",
        "runtime_assets/humanoidbench/任务列表与评分规则_20261121.txt",
    ]
    paths = [rel + "/" + tail for tail in files]
    code = {r["path"]: r for r in json.loads((assets / "inventory.json").read_text())["code_files"]}
    for name in (
        "g1_humanoidbench_door.py",
        "g1_humanoidbench_tasks.py",
        "configs/humanoidbench_task_overrides.json",
        "g1_scoring_observer.py",
    ):
        paths.append(code["bundle/runtime_assets/tools/" + name]["source"])
    with tarfile.open(assets / "benchmark.tar.gz", "r:gz") as t:
        for path in paths:
            item = t.getmember(base + "/" + path)
            if not item.isfile():
                raise ValueError(item.name)
            dest = assets / item.name
            if dest.is_file():
                if dest.read_bytes() != t.extractfile(item).read():
                    raise ValueError("code drift")
            else:
                t.extract(item, assets, filter="data")
    alias = assets / "dojo_src"
    if not alias.exists():
        alias.symlink_to(base, target_is_directory=True)
    if alias.resolve() != (assets / base).resolve():
        raise ValueError("unexpected code revision")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--install-code", action="store_true")
    p.add_argument("--code", choices=["H04", "O03", "H01", "I04", "R02"])
    p.add_argument("numbers", type=int, nargs="*")
    args = p.parse_args()
    if args.install_code:
        install_code()
    if args.code:
        extra(args.code, args.numbers)
