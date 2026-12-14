"""Audit every raw GRAIL pickup of the three added bottle types. Never patch a reset."""

from pathlib import Path
from normalize_pickup import process
import json, hashlib
from datetime import datetime, timezone, timedelta

HERE = Path(__file__).resolve().parents[1]


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    index = json.loads(
        (HERE.parent / "intake/PhysicalAI-Robotics-Locomanipulation-GRAIL.json").read_text()
    )
    origin = f"https://huggingface.co/datasets/{index['id']}/resolve/{index['sha']}/"
    assert index["sha"] == "e3151603e8c1be4e7e5ccc950f2603bcb4f7aa63"
    out = dict(
        start=stamp(),
        revision=index["sha"],
        normalizer=sha(HERE / "tools/normalize_pickup.py"),
        cases={},
    )
    for key in sorted(
        x["rfilename"].split("pickup_table__")[-1][:-4]
        for x in index["siblings"]
        if x["rfilename"].startswith("data/pickup_table/object_usd/pickup_table__")
        and x["rfilename"].endswith(".usd")
        and x["rfilename"].split("__")[-2] in ("beer_9", "alcohol_11", "bottled_water_2")
    ):
        p = HERE / "assets/grail" / key
        links = json.loads((p / "lineage.json").read_text())
        for part in ("robot", "objects", "meta", "object_usd"):
            ext = ".usd" if part == "object_usd" else ".pkl"
            v = links[part]
            if not (
                v["link"] == origin + f"data/pickup_table/{part}/pickup_table__{key}{ext}"
                and sha(p / (part + ext)) == v["sha256"]
            ):
                raise ValueError("input drift")
        out["cases"][key] = dict(
            raw_sha=links["robot"]["sha256"],
            lineage_sha=sha(p / "lineage.json"),
            **process(p, verify=True),
        )
    out["end"] = stamp()
    report = HERE / "manifests/grail_geometry20.json"
    if report.exists():
        if json.loads(report.read_text())["cases"] != out["cases"]:
            raise ValueError("changed source")
    else:
        with report.open("x") as f:
            json.dump(out, f, indent=1)
    print("checked", len(out["cases"]))


if __name__ == "__main__":
    main()
