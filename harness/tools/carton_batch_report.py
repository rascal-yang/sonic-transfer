"""Audit the 0503 H01 transfers and matched interventions without simulation."""

import sys, json
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.carton_recovery import HERE, assess, contact
from sonic_transfer.common import ROOT, require, read, sha, save


def collect():
    day = ROOT / "experiments/2026-12/14"
    batches = []
    source = {}
    for time in ("0503", "0507", "0509", "0510", "0512"):
        root = day / f"20261214_{time}_humano_replay"
        check = read(root / "experiment.json")
        if source:
            require(
                check["purpose"]["baseline_paths"] == [str(day / "20261214_0503_humano_replay")],
                "not paired",
            )
        runtime = check["runtime"]["model_hashes"]
        batch = dict(
            name=root.name,
            path=str(root),
            contract=sha(root / "contract.sha256"),
            timing=read(root / "timing.json"),
            cases=[],
        )
        for row in check["cases"]:
            p = root / "cases" / row["name"]
            a = assess(p, routing=False)
            if time == "0503":
                source[row["episode"]] = row
            parent = source[row["episode"]]
            require(
                all(
                    parent[k] == row[k]
                    for k in ("raw_sha", "ticks", "hand_sha", "initial_sha", "prefix", "tail")
                )
                and row["source_token_mix"] == row["source_token_copy"] == 0,
                "source or timing",
            )
            a["trials"] = []
            for f in sorted(p.glob("try*/result.json")):
                r = read(f)
                keys = ["policy/release/model_decoder.onnx"]
                if f.parent.name == "try00":
                    keys.append("policy/release/model_encoder.onnx")
                require(
                    all(r["loaded"][k] == [runtime[k], ["CPUExecutionProvider"]] for k in keys),
                    "providers",
                )
                peak = r["peak_impacts"].get("external")
                cert = f.parent.name == a["selected"]
                if cert:
                    require(read(f.parent / "replay.json")["certified"], "certificate")
                sup = r.get("carton_support")
                a["trials"].append(
                    dict(
                        name=f.parent.name,
                        xy=read(f.parent / "plan.json")["offset"],
                        peak=peak,
                        pressure=contact(r),
                        physical=r["physical"],
                        quality=r["quality"],
                        tilt=r["carton_review"]["peak_deg"],
                        min_tail=r["min_tail"],
                        other_ticks=sup["other_ticks"] if sup else None,
                        flags=r["flags"],
                        selected=cert,
                    )
                )
            batch["cases"].append(a)
        batch["totals"] = {
            k: sum(a[k] for a in batch["cases"])
            for k in ("attempts", "physical", "quality", "joint", "steps")
        }
        batch["totals"]["certified"] = sum(a["selected"] is not None for a in batch["cases"])
        batches.append(batch)
    require(len(source) == len(set(r["raw_sha"] for r in source.values())) == 8, "unique sources")
    totals = dict(sum((Counter(b["totals"]) for b in batches), Counter()))
    totals["certified"] = sum(b["totals"]["certified"] for b in batches)
    admitted = read(HERE / "training.json")["train"]
    included = [
        a["source_id"]
        for a in admitted
        if a["source_sha256"] in {r["raw_sha"] for r in source.values()}
    ]
    return dict(
        batches=batches,
        totals=totals,
        sources=len(source),
        manifest_sha=sha(HERE / "training.json"),
        included=included,
    )


if __name__ == "__main__":
    result = collect()
    for b in result["batches"]:
        print(b["name"], b["totals"])
    print(result["totals"], result["included"])
    save(HERE / "carton_batch_evidence.json", result)
