"""One evidence-backed summary of training, excluded and proxy replay coverage."""

import json, sys, os, tempfile
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.strict_index import assemble, proof, HERE, OUT, sha, require, read

TARGET = HERE / "coverage.json"


def signatures():
    return {
        k: sha(HERE / k)
        for k in (
            "strict.json",
            "training.json",
            "motion_audit.json",
            "contact_quality.json",
            "review_catalog.json",
            "tools/flywheel_coverage.py",
        )
    }


def reconcile(r, c, accepted):
    proxy = bool(r.get("proxy"))
    require(
        all(r[k] == c[k] for k in ("source_id", "integration", "task"))
        and c["proxy"] == proxy
        and c["experiment"] == r["experiment_id"],
        "contact identity",
    )
    issues = list(c["motion_flags"]) + list(c["flags"])
    if proxy:
        require(
            r["split"] == "review"
            and r["review"]["training_allowed"] is False
            and "review_only" in issues
            and not c["keep"]
            and not accepted,
            "proxy leakage",
        )
        for k in ("redcan", "carry"):
            issues += r["review"].get(k, {}).get("warnings", [])
    else:
        require(accepted == c["keep"] == (not issues), "selection mismatch")
    return sorted(set(issues))


def summary():
    frozen = signatures()
    strict = assemble()
    require(read(OUT) == strict, "stale strict index")
    admitted = {r["integration"] for r in strict["train"]}
    base = read(HERE / "training.json")["train"]
    review = read(HERE / "review_catalog.json")
    rows = base + review["new"] + review["duplicates"]
    contacts = read(HERE / "contact_quality.json")["rows"]
    require(
        len(rows) == len({r["integration"] for r in rows}) and len(admitted) == strict["episodes"],
        "duplicate integration",
    )
    seen = set()
    by_source = defaultdict(list)
    for r, c in zip(rows, contacts, strict=True):
        accepted = r["integration"] in admitted
        issues = reconcile(r, c, accepted)
        proxy = c["proxy"]
        src = r["sha"] if proxy else r["source_sha256"]
        if not proxy:
            require(src not in seen, "duplicate source")
            seen.add(src)
        audit = proof(r)
        if proxy:
            path = Path(r["path"])
            cert = read(path / "replay.json")
            raw = read(path.parent / "profile.json")["raw"]
            file = (
                Path(r["root"]) / r["dataset"] / f"data/chunk-000/episode_{r['episode']:06}.parquet"
            )
            require(
                sha(raw) == src
                and cert["certified"]
                and cert["exact"]
                and all(cert["matched"].values())
                and cert["integration_sha"] == r["integration"]
                and sha(file)
                == read(Path(r["root"]) / "verification.json")["files"][
                    str(file.relative_to(r["root"]))
                ],
                "proxy proof",
            )
        by_source[r["source"]].append(
            dict(
                source_sha256=src,
                variant=r["source_id"],
                experiment=r["experiment_id"],
                task=r["task"],
                frames=r["frames"],
                strict=accepted,
                proxy=proxy,
                issues=issues,
                verification=r["verification"],
                audit_sha256=audit,
                integration=r["integration"],
            )
        )
    require(
        admitted == {r["integration"] for r in rows if r["integration"] in admitted}
        and signatures() == frozen,
        "coverage drift",
    )
    counts = {}
    for src, items in by_source.items():
        counts[src] = dict(
            sources=len({i["source_sha256"] for i in items}),
            verified_variants=len(items),
            proxy_variants=sum(i["proxy"] for i in items),
            strict=sum(i["strict"] for i in items),
            strict_frames=sum(i["frames"] for i in items if i["strict"]),
            issues_by_variant=dict(Counter(k for i in items for k in i["issues"])),
        )
    require(sum(v["strict_frames"] for v in counts.values()) == strict["frames"], "frame count")
    return dict(
        inputs=frozen,
        scope="Deduplicated base training candidates and all isolated proxy variants. No failed rollouts or displaced non-proxy variants.",
        sources=counts,
        records=dict(by_source),
    )


if __name__ == "__main__":
    require(len(sys.argv) == 1 or sys.argv[1:] == ["--check"], "expected --check or no arguments")
    data = summary()
    if len(sys.argv) > 1:
        require(data == read(TARGET), "stale coverage")
    else:
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            f = Path(tmp) / TARGET.name
            f.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False, indent=2) + "\n")
            require(read(f) == data and signatures() == data["inputs"], "data changed")
            os.replace(f, TARGET)
    for name, v in data["sources"].items():
        print(name, v["sources"], v["proxy_variants"], v["strict"], v["strict_frames"])
