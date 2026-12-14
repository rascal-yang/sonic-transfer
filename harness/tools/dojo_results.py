"""Audit one ranked manifest. Preserve stage counts per source, including untested rows."""

import sys, csv, hashlib
from pathlib import Path
from collections import Counter
from report import collect, read, here, root


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(condition, path):
    if not condition:
        raise ValueError(path)


def summarize(path):
    cohorts = read(path)["cohorts"]
    rows = {}
    for code, c in cohorts.items():
        eligible = sorted(
            (r for r in c["rows"] if r["status"] == "eligible"),
            key=lambda v: (v["distance"], v["episode"]),
        )
        for src in c["rows"]:
            key = src["raw_sha"]
            check(key not in rows, key)
            rows[key] = dict(
                code=code,
                episode=src["episode"],
                sha256=key,
                rank=eligible.index(src) + 1 if src in eligible else None,
                screen=src["status"],
                reason=src.get("reason", ""),
                status="untested" if src in eligible else "not_launched",
                selector=src["selector"],
            )
    audited = {(r["experiment"], r["case"]): r for r in collect()}
    train = {
        (a["experiment_id"], a["source_sha256"]): a for a in read(here / "training.json")["train"]
    }
    for manifest in sorted(
        (root / "experiments").glob("????-??/??/*_humano_replay*/selection.json")
    ):
        if sha(manifest) != sha(path):
            continue
        batch = manifest.parent
        if not (batch / "experiment.json").is_file():
            print(batch.name, "incomplete freeze")
            continue
        meta = read(batch / "experiment.json")
        spec = meta["source_selection"]
        check(
            spec["sha256"] == sha(path) == read(batch / "hashes.json")[str(manifest)]
            and len(meta["cases"]) == spec["count"],
            batch,
        )
        for rank, q in enumerate(meta["cases"], spec["first"]):
            row = rows[q["raw_sha"]]
            case = batch / "cases" / q["name"]
            check(
                row["rank"] == rank
                and row["code"] == spec["code"]
                and row["selector"].replace(":", "_") == case.name,
                case,
            )
            a = audited.get((batch.name, case.name))
            if not a:
                row.setdefault("unaudited_experiments", []).append(batch.name)
                if row["status"] == "untested":
                    row["status"] = (
                        "technical" if (batch / "technical_error.json").exists() else "pending"
                    )
                continue
            check("experiment" not in row, "duplicate completed demo " + str(case))
            attempts = [read(f) for f in sorted(case.glob("try*/result.json"))]
            full = [v for v in attempts if v["status"] == "complete"]
            for v in full:
                check(
                    v["token_sha"] == attempts[0]["token_sha"]
                    and v["hand_sha"] == q["hand_sha"]
                    and v["copied"] == v["mixed"] == 0
                    and (
                        v.get("same_float32_bytes") == 0
                        if q["source"] == "HumanoidDojo"
                        else q["source"] in ("SIMPLE-Teleop", "NVIDIA-GRAIL")
                        and "same_float32_bytes" not in v
                    ),
                    case,
                )
                check(v["accepted"] == (v["physical"] and v["quality"]), case)
            row.update(status="audited", experiment=batch.name, **read(batch / "timing.json"))
            row.update(
                {
                    k: a[k]
                    for k in (
                        "trials",
                        "invalid_resets",
                        "complete",
                        "steps",
                        "task_pass",
                        "quality_pass",
                        "certified",
                        "in_training",
                        "motion_flags",
                        "selected",
                        "evidence",
                    )
                }
            )
            row.update(
                joint_pass=sum(v["accepted"] for v in full),
                stop=read(case / "done.json")["reason"],
                physical_warnings="|".join(
                    sorted(
                        {
                            f
                            for v in full
                            for k in (
                                "warehouse",
                                "handle_phase",
                                "carton_review",
                                "carton_support",
                            )
                            for f in v.get(k, {}).get("warnings", [])
                        }
                    )
                ),
            )
            if row["in_training"]:
                entry = train[(batch.name, q["raw_sha"])]
                proof = Path(entry["verification"])
                check(
                    read(proof / "execution_audit.json")["passed"]
                    and Path(entry["path"]) == case / a["selected"],
                    proof,
                )
                row.update(export_check=proof.name, training_frames=entry["frames"])
            if q["task"] in ("faucet", "bottle"):
                row.update(
                    source_token_equality="unavailable",
                    max_abs_end=max((abs(v["end"]) for v in full), default=None),
                    physical_force_reject=sum(
                        v["physical"] and "grip_peak" in v.get("flags", []) for v in full
                    ),
                    physical_shape_reject=sum(
                        v["physical"]
                        and bool(
                            set(v.get("flags", []))
                            & {
                                "path_m",
                                "wrist_local_m",
                                "wrist_local_peak_m",
                                "hand_rad",
                                "joints_rad",
                                "root_rad",
                            }
                        )
                        for v in full
                    ),
                )
                if a["certified"]:
                    cert = read(case / a["selected"] / "replay.json")
                    row.update(
                        grip_N=cert["metrics"]["grip_peak"],
                        end_value=cert["end"],
                        **{k + "_p95": s["p95"] for k, s in cert["deformation"].items()},
                    )
                    if q["task"] == "faucet":
                        check(cert["matched"]["lever"] and cert["lever"]["passed"], case)
                        row["handle_ticks"] = cert["lever"]["lever_ticks"]
                    if not row["in_training"]:
                        matches = [
                            v
                            for v in read(here / "training.json")["excluded"]
                            if Path(v["path"]) == case / a["selected"]
                        ]
                        row["training_reason"] = (
                            matches[0]["reason"] if matches else "awaiting export and admission"
                        )
            if q["task"] == "warehouse":
                # Cumulative counts within one attempt. Never combine independent partial successes.
                tests = [
                    ("door_open", ("no_early_handle_contact", "no_sustained_opening")),
                    ("door_cross", ("no_controlled_crossing",)),
                    ("door_inside", ("not_fully_through",)),
                    ("door_settled", ("not_settled",)),
                ]
                remaining = full
                for key, bad in tests:
                    remaining = [
                        v for v in remaining if set(bad).isdisjoint(v["warehouse"]["warnings"])
                    ]
                    row[key] = len(remaining)
                check(len(remaining) == a["task_pass"], case)
                row["door_aligned"] = sum(not v["handle_phase"]["warnings"] for v in remaining)
                row["max_tail_clearance_m"] = max(
                    (v["warehouse"]["tail_plane_min_m"] for v in full), default=None
                )
            if full and q["task"] in ("marker", "carton"):
                contact = "opposition" if q["task"] == "marker" else "bilateral"
                row.update(
                    peak_clearance_m=max(v["max_clearance"] for v in full),
                    best_contact_ticks=max(v["lift_review"][contact]["ticks"] for v in full),
                )
    for code in cohorts:
        group = [r for r in rows.values() if r["code"] == code]
        finished = [r for r in group if r["status"] == "audited"]
        print(
            code,
            dict(Counter(v["status"] for v in group)),
            sum(r["trials"] for r in finished),
            "trials",
            {
                k: sum(bool(r[k]) for r in finished)
                for k in ("task_pass", "quality_pass", "joint_pass", "certified", "in_training")
            },
        )
    return list(rows.values())


if __name__ == "__main__":
    path = Path(sys.argv[1])
    entries = summarize(path)
    with path.with_suffix(".results.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in entries for k in row)))
        w.writeheader()
        w.writerows(entries)
