"""Archive original verified per-episode roots. Deduplicate byte-identical shared assets inside tar."""

import hashlib
import io
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import admission
from sonic_transfer.common import require, read, sha, save, now

RELOCATE = '''"""Build a file-backed local training index after extracting a HUMANO v2.2 campaign."""
from pathlib import Path
import hashlib,json
base=Path(__file__).resolve().parent
index_name = "physical.json" if (base/"new_physical.json").exists() else "strict.json"
idx=json.loads((base/("new_"+index_name)).read_text())
if hashlib.sha256((base/"catalog.json").read_bytes()).hexdigest()!=idx["catalog_sha256"]:
    raise ValueError("catalog drift")
for row in idx["train"]:
    root=base/"packages"/Path(row["root"]).name
    if (root/"review_only.json").exists() or not row["dataset"].startswith("train/"):
        raise ValueError("review split")
    proof=json.loads((root/"verification.json").read_text())
    for name,h in proof["files"].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=h:
            raise ValueError(name)
    row["root"]=str(root)
(base/index_name).write_text(json.dumps(idx,ensure_ascii=False,indent=1))
print(len(idx["train"]),idx["frames"],base/index_name)
'''


def pack(folder):
    start = now()
    t = time.monotonic()
    physical = admission.policy(read(folder / "campaign.json")) == admission.PHYSICAL
    index_name = "physical.json" if physical else "strict.json"
    idx = read(folder / ("new_" + index_name))
    require((idx.get("admission") == admission.PHYSICAL) == physical, "index policy drift")
    require(
        idx["episodes"] and read(folder / "summary.json")["end_to_end_checks"],
        "final admission required",
    )
    name = "HUMANO_v2.2_" + folder.name[:13]
    dest = folder / (name + ".tar.gz")
    require(not dest.exists(), "bundle exists")
    tmp = dest.with_suffix(".partial")
    inventory = {}
    pooled = {}
    with tarfile.open(tmp, "w:gz", compresslevel=2) as stream:

        def add(rel, data):
            h = hashlib.sha256(data).hexdigest()
            info = tarfile.TarInfo(name + "/" + rel)
            require(info.name not in inventory, "duplicate file")
            inventory[info.name] = h
            if "/assets/" in rel and h in pooled:
                info.type = tarfile.LNKTYPE
                info.linkname = pooled[h]
                stream.addfile(info)
            else:
                if "/assets/" in rel:
                    pooled[h] = info.name
                info.size = len(data)
                stream.addfile(info, io.BytesIO(data))

        for f in (
            "new_" + index_name,
            "catalog.json",
            "summary.json",
            "trajectories.csv",
            "campaign.json",
        ):
            add(f, (folder / f).read_bytes())
        add("prepare_index.py", RELOCATE.encode())
        instructions = f"""# {folder.name} · HUMANO v2.2
本包仅含本批新增的 {idx["episodes"]} 条{"物理验收并复验通过的" if physical else "严格合格"}轨迹，共 {idx["frames"]} 帧。每个 packages 子目录保留原训练分区、原精度指令、视频、场景、校验和独立复验记录。相同资产在归档内使用硬链接。请用 tar -xzf 解压整个目录。

运行 python3 prepare_index.py 校验文件并产生当前路径的 {index_name}。使用 sonic-transfer/harness/tools/dataset.py 的 TrainingFrames 读取。new_{index_name} 和实验溯源路径保留原工作区位置。catalog.json 用于核对历史基线，选择训练样本以 {index_name} 为准。仿真回放需要原 HUMANO SONIC 运行环境。
"""
        add("README.md", instructions.encode())
        for row in idx["train"]:
            root = Path(row["root"])
            require(
                not (root / "review_only.json").exists() and row["dataset"].startswith("train/"),
                "proxy",
            )
            proof = read(root / "verification.json")
            items = read(root / "index.json")
            require(
                len(items) == 1
                and items[0]["sha"] == row["source_sha256"]
                and items[0]["split"] == "train",
                "foreign episode",
            )
            for rel, h in {
                **proof["files"],
                "verification.json": sha(root / "verification.json"),
            }.items():
                f = root / rel
                require(f.resolve().is_relative_to(root.resolve()) and sha(f) == h, rel)
                add("packages/" + root.name + "/" + rel, f.read_bytes())
    seen = {}
    with tarfile.open(tmp, "r:gz") as stream:
        for item in stream:
            if item.islnk():
                seen[item.name] = seen[item.linkname]
            else:
                seen[item.name] = hashlib.sha256(stream.extractfile(item).read()).hexdigest()
    require(seen == inventory, "archive integrity")
    tmp.rename(dest)
    h = sha(dest)
    (folder / "SHA256SUMS").write_text(h + "  " + dest.name + "\n")
    save(
        folder / "bundle.json",
        dict(
            file=str(dest),
            sha256=h,
            start=start,
            end=now(),
            seconds=time.monotonic() - t,
            bytes=dest.stat().st_size,
            verified_files=len(seen),
            episodes=idx["episodes"],
            frames=idx["frames"],
        ),
    )
    print(dest, h)


if __name__ == "__main__":
    pack(Path(sys.argv[1]).resolve())
