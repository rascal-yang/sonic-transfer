"""Prepare a private staging tree. A separate frozen validator promotes it."""

from pathlib import Path
import os, shutil, sys
import numpy as np
import export_v22
from vision import video
from placement_review import released_on_cue
from check_v22 import native
from sonic_transfer.common import save, read, sha, require

LABELS = {
    "can": ("TableChipsCanPick", "抓罐"),
    "faucet": ("OpenFaucet", "转水龙头"),
    "redcan": ("TransferCanToPadAndReturn", "红罐移垫并返回"),
    "warehouse": ("OpenDoorEnterWarehouse", "开门进仓库"),
    "soap": ("UprightSoapDispenser", "扶正洗手液瓶"),
    "basket": ("LiftShoppingBasket", "提购物篮"),
    "marker": ("PickMarker", "抓马克笔"),
    "washer": ("OpenWasherDoor", "开洗衣机门"),
    "carton": ("LiftCarton", "双手抬箱"),
    "cycle": ("CloseThenOpenToiletLid", "关盖再开"),
    "bottle": ("LiftBottle", "抓瓶"),
    "bin": ("CarryTrashToBin", "搬运垃圾入桶"),
}


def render(path):
    case = path.parent
    root = case.parents[1]
    row = read(case / "profile.json")
    if row.get("proxy"):
        require(row.get("lane") in ("hiw_stereo", "trash", "openhlm"), "unsupported proxy")
    a = read(path / "result.json")
    cert = read(path / "replay.json")
    require(
        cert["certified"]
        and cert["exact"]
        and a["accepted"]
        and a["physical"]
        and not a["flags"]
        and a["quality"]
        and cert["deformation"] == a["deformation"],
        "unqualified",
    )
    if (path / "video.json").exists():
        info = read(path / "video.json")
    else:
        with np.load(path / "frames.npz") as z:
            info = video(case, z["qpos"][:-1], path / "ego.mp4")
        dest = root / (root.name[:13] + "_" + LABELS[row["task"]][1] + case.name + "第一视角.mp4")
        require(not dest.exists(), "collision")
        shutil.copyfile(path / "ego.mp4", dest)
        info.update(shallow=str(dest), experiment=root.name)
        save(path / "video.json", info)
    require(
        sha(info["shallow"]) == info["sha256"] == sha(path / "ego.mp4")
        and info["min_std"] > 2
        and info["peak_change"] > 0.1,
        "video",
    )


def package(root, dest):
    require(read(root / "execution_audit.json")["passed"], "missing audit")
    for name, h in read(root / "contract.sha256").items():
        require(sha(root / name) == h, name)
    selected = []
    for row in read(root / "experiment.json")["cases"]:
        case = root / "cases" / row["name"]
        choice = read(case / "done.json")["selected"]
        if choice:
            p = case / choice
            require(read(p / "replay.json")["certified"], "certificate")
            require(
                all(
                    released_on_cue(row, read(p / file)) for file in ["result.json", "replay.json"]
                ),
                "bag not held over bin until release; withhold publication",
            )
            selected.append(p)
    require(selected, "No certificates")
    export_v22.NAMES.update({k: v[0] for k, v in LABELS.items()})
    export_v22.render_case = render
    export_v22.export(dest, [root])
    index = read(dest / "index.json")
    splits = {
        ("review" if read(p.parent / "profile.json").get("proxy") else "train") for p in selected
    }
    require(
        len(splits) == 1
        and len(index) == len(selected)
        and all(r["split"] in splits and r["proxy"] == (r["split"] == "review") for r in index),
        "index",
    )
    if splits == {"review"}:
        require(not (dest / "train").exists(), "proxy in train")
        save(
            dest / "review_only.json",
            dict(
                training_allowed=False,
                reason="Approximate reconstructed scene and hand mapping. Retargeting diagnostics only.",
                experiment=root.name,
            ),
        )
    save(
        dest / "evidence.json",
        [
            dict(
                path=str(p),
                video=read(p / "video.json"),
                profile=read(p.parent / "profile.json"),
                deformation=read(p / "result.json")["deformation"],
                matched=read(p / "replay.json")["matched"],
            )
            for p in selected
        ],
    )
    save(root / "video_sources.json", [read(p / "video.json") for p in selected])
    native(dest)


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    package(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
