"""Append verified physical campaign exports without rewriting the strict collection."""

import shutil
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import admission
from autoqueue import atomic
from tools.dataset import TrainingFrames
from tools.strict_index import proof

from sonic_transfer.common import now, read, require, sha


def entry(result):
    root = Path(result["root"])
    case = Path(result["selected"])
    package = Path(result["package"])
    check = Path(result["verification"])
    row = read(case.parent / "profile.json")
    a = read(case / "result.json")
    cert = read(case / "replay.json")
    require(
        admission.frozen_policy(root) == admission.PHYSICAL
        and admission.certified(a, cert, admission.PHYSICAL)
        and not row.get("proxy")
        and not (package / "review_only.json").exists()
        and case.parents[2] == root
        and row["raw_sha"] == result["raw_sha"] == sha(row["raw"])
        and row["source"] == result["source"]
        and datetime.fromisoformat(result["end"]) <= datetime.fromisoformat(result["deadline"]),
        "physical certificate or deadline mismatch",
    )
    receipt = read(package / "verification.json")
    files = receipt["files"]
    require(
        receipt["experiment"] == str(check)
        and receipt["results"] == read(check / "execution_audit.json")["results"]
        and {"index.json", "native_reader.json", "evidence.json"} <= files.keys()
        and all(
            (package / f).resolve().is_relative_to(package.resolve()) and sha(package / f) == h
            for f, h in files.items()
        ),
        "published files changed",
    )
    (verified,) = receipt["results"]
    (item,) = read(package / "index.json")
    require(
        verified["physical"]
        and verified["admission"] == admission.PHYSICAL
        and item["split"] == "train"
        and not item["proxy"]
        and item["dataset"].startswith("train/external/")
        and item["episode"] == 0
        and item["path"] == str(case)
        and item["source"] == row["source"]
        and item["sha"] == row["raw_sha"]
        and item["task"] == row["task"]
        and item["experiment_id"] == root.name
        and item["frames"] == a["frames"]
        and item["source_id"] == row["name"]
        and result["integration"] == a["integration_sha"],
        "physical export identity mismatch",
    )
    dataset = item["dataset"]
    (native,) = read(package / "native_reader.json")
    require(all(native[k] == item[k] for k in ("dataset", "episode", "frames")), "reader proof")
    path = case.parent / "reference.npz"
    import numpy as np

    with np.load(path) as ref:
        frames = len(ref["pose"])
        require(ref["measured"].shape == (frames, 14) and frames > 0, "source hand evidence")
    out = dict(
        item,
        root=str(package),
        verification=str(check),
        integration=a["integration_sha"],
        source_sha256=row["raw_sha"],
        source_frames=frames,
        source_file=row["raw"],
        parquet_sha256=files[dataset + "/data/chunk-000/episode_000000.parquet"],
        video_sha256=files[
            dataset + "/videos/chunk-000/observation.images.ego_view/episode_000000.mp4"
        ],
        verification_sha256=sha(package / "verification.json"),
        admission=admission.PHYSICAL,
        measured_hand=True,
        quality=a["quality"],
        flags=a["flags"],
        strict_precheck=a["strict_precheck"],
    )
    out["verification_audit_sha256"] = proof(out)
    return out


def append(baseline, additions):
    rows = list(baseline["train"])
    offset = baseline["frames"]
    for item in additions:
        rows.append(dict(item, start=offset, stop=offset + item["frames"]))
        offset += item["frames"]
    return dict(
        fps=50,
        admission=admission.PHYSICAL,
        train=rows,
        episodes=len(rows),
        frames=offset,
        checks=baseline["checks"],
        catalog_sha256=baseline["catalog_sha256"],
        by_task=dict(Counter(r["task"] for r in rows)),
        by_source=dict(Counter(r["source"] for r in rows)),
    )


def publish(folder):
    from efficiency_queue import HERE, plans
    from tools.efficiency_report import audit_job, runtime_summary

    meta = read(folder / "campaign.json")
    current = HERE / "physical.json"
    previous = current if current.exists() else HERE / "strict.json"
    require(
        admission.policy(meta) == admission.PHYSICAL
        and sha(folder / "campaign.json") == (folder / "campaign.sha256").read_text()
        and sha(previous) == sha(folder / "baseline.json") == meta["initial_index"]
        and all(sha(k) == v for k, v in meta["hashes"].items()),
        "input drift",
    )
    records = [audit_job(p.parent, i, job, {}, meta, True) for p, i, job in plans(folder)]
    runtime_summary(records)
    additions = [entry(r) for r in records if r.get("verified")]
    index = append(read(folder / "baseline.json"), additions)
    shutil.copyfile(HERE / "catalog.json", folder / "catalog.json")
    atomic(folder / "physical.json", index)
    db = TrainingFrames(folder / "physical.json")
    require(len(db) == index["frames"], "training index")
    elapsed = time.monotonic() - meta["monotonic"]
    require(time.monotonic() < meta["deadline"], "index deadline")
    atomic(current, index)
    atomic(
        folder / "finished.json",
        dict(
            end=now(),
            elapsed=elapsed,
            physical_sha=sha(current),
            admitted=len(additions),
        ),
    )
