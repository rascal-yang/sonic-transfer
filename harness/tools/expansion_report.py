"""Per-attempt and per-source counts for a specified group of ranked expansion runs."""

from collections import Counter
from pathlib import Path
import sys, json
from proxy_variants import ROOT, check, read, frozen
from hashlib import sha256


def audit(path, strict, base):
    meta = read(path / "experiment.json")
    spec = meta["source_selection"]
    data = read(path / "selection.json")
    check(sha256((path / "selection.json").read_bytes()).hexdigest() == spec["sha256"], path)
    ranked = sorted(
        (r for r in data["cohorts"][spec["code"]]["rows"] if r["status"] == "eligible"),
        key=lambda x: (x["distance"], x["episode"]),
    )
    evidence = frozen(path)["cases"]
    report = dict(
        experiment=path.name,
        timing=read(path / "timing.json"),
        selection=spec,
        first_exposure=meta.get("first_exposure"),
        cases=[],
    )
    for i, c in enumerate(meta["cases"], spec["first"]):
        name = c["name"]
        d = path / "cases" / name
        src = ranked[i - 1]
        check(c["raw_sha"] == src["raw_sha"] and name == src["selector"].replace(":", "_", 1), name)
        done = read(d / "done.json")
        results = {f.parent.name: read(f) for f in sorted(d.glob("try*/result.json"))}
        check(results and len(results) == done["attempts"] and evidence[name] == done, d)
        check(len({(a["token_sha"], a["hand_sha"]) for a in results.values()}) == 1, d)
        check(
            all(
                a["mixed"] == a["copied"] == 0
                and a["status"] == "complete"
                and a["frames"] == a["expected"]
                for a in results.values()
            ),
            d,
        )
        issues = Counter(flag for a in results.values() for flag in a["flags"])
        row = dict(
            rank=i,
            name=name,
            raw_sha=c["raw_sha"],
            attempts=len(results),
            invalid=len(list(d.glob("try*/invalid.json"))),
            physical=sum(x["physical"] for x in results.values()),
            quality=sum(x["quality"] for x in results.values()),
            joint=sum(x["accepted"] for x in results.values()),
            issues=issues,
            selected=done["selected"],
            stop=done["reason"],
            base=False,
            strict=False,
        )
        if c["task"] == "basket":
            row["trials"] = [
                dict(
                    trial=t,
                    physical=a["physical"],
                    quality=a["quality"],
                    flags=a["flags"],
                    tilt=a["basket_review"],
                    external_N=a["metrics"]["external_peak"],
                    grip_N=a["metrics"]["grip_peak"],
                    clearance_m=a["basket"]["tail_clearance"],
                    errors=a["basket"]["errors"],
                )
                for t, a in sorted(results.items())
            ]
            row["tilt_rejected_physical"] = sum(
                t["physical"] and bool(t["tilt"]["warnings"]) for t in row["trials"]
            )
        if c["task"] == "marker":
            row.update(
                peak_clearance=max(x["max_clearance"] for x in results.values()),
                max_held=max(x["held_frames"] for x in results.values()),
                max_end=max(x["end"] for x in results.values()),
            )
        if c["task"] == "faucet":
            row.update(
                max_turn=max(abs(x["end"]) for x in results.values()),
                max_lever_ticks=max(x["lever"]["lever_ticks"] for x in results.values()),
            )
        if done["selected"]:
            p = d / done["selected"]
            a = results[p.name]
            r = read(p / "replay.json")
            key = a["integration_sha"]
            check(
                a["accepted"]
                and r["certified"]
                and r["exact"]
                and r["integration_sha"] == key
                and all(r["matched"].values()),
                p,
            )
            row.update(integration=key, base=key in base, strict=key in strict)
            if key in base:
                v = base[key]
                check(v["path"] == str(p) and v["source_sha256"] == c["raw_sha"], p)
                proof = Path(v["verification"])
                check(
                    any(
                        x["integration"] == key and x["accepted"] and x["match"]
                        for x in frozen(proof)["results"]
                    ),
                    proof,
                )
                row.update(
                    frames=v["frames"],
                    verification=proof.name,
                    verification_timing=read(proof / "timing.json"),
                    contact=v[c["task"]],
                    timing=strict[key].get("faucet_timing") if key in strict else None,
                )
        report["cases"].append(row)
    rows = report["cases"]
    check(len(rows) == spec["count"] == len(evidence), path)
    report["totals"] = {
        k: sum(x[k] for x in rows)
        for k in ("attempts", "invalid", "physical", "quality", "joint", "base", "strict")
    }
    return report


def main(paths):
    info = read(ROOT / "strict.json")
    for k, h in info["signatures"].items():
        check(sha256((ROOT / k).read_bytes()).hexdigest() == h, k)
    base = {x["integration"]: x for x in read(ROOT / "training.json")["train"]}
    strict = {x["integration"]: x for x in info["train"]}
    reports = [audit(p, strict, base) for p in paths]
    sources = [x["raw_sha"] for r in reports for x in r["cases"]]
    check(len(sources) == len(set(sources)), "overlapping cohorts")
    return reports


if __name__ == "__main__":
    check(len(sys.argv) > 1, "provide experiment directories")
    print(json.dumps(main([Path(s).resolve() for s in sys.argv[1:]]), ensure_ascii=False, indent=1))
