"""Incremental provisional checks without mutating the shared training index."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.training import audit
from tools.choose_variants import screen
from tools.strict_index import proof
from sonic_transfer.common import now, read, sha, require
from autoqueue import atomic
import admission


def inspect(folder):
    config = read(folder / "campaign.json")
    physical = admission.policy(config) == admission.PHYSICAL
    baseline = {x["source_sha256"] for x in read(folder / "baseline.json")["train"]}
    checked = folder / "incremental"
    checked.mkdir(exist_ok=True)
    for f in sorted(folder.glob("*/*/result.json")):
        job = read(f)
        if job["status"] != "verified":
            continue
        dest = checked / (job["integration"] + ".json")
        if dest.exists():
            continue
        if physical:
            from tools.efficiency_report import audit_job
            from tools.physical_index import entry

            batch = f.parents[1]
            i = int(f.parent.name)
            spec = read(batch / "plan.json")["jobs"][i]
            row = entry(audit_job(batch, i, spec, {}, config, False))
            require(row["source_sha256"] not in baseline, "duplicate source")
            atomic(dest, dict(at=now(), row=row, flags=[], proof=proof(row), source_result=str(f)))
            continue
        path = Path(job["verification"])
        record = read(path / "execution_audit.json")
        out = Path(record["published"])
        meta = read(out / "verification.json")
        require(all(sha(out / k) == v for k, v in meta["files"].items()), "file drift")
        (item,) = read(out / "index.json")
        row = audit(
            dict(
                **item,
                review=read(out / "evidence.json")[0],
                root=str(out),
                verification=str(path),
                integration=job["integration"],
            )
        )
        require(row["source_sha256"] == job["raw_sha"] and job["raw_sha"] not in baseline, "source")
        flags = row["flags"] + screen(row)
        atomic(dest, dict(at=now(), row=row, flags=flags, proof=proof(row), source_result=str(f)))
        print(row["source_id"], row["frames"], flags, flush=True)
    rows = [read(f) for f in checked.glob("*.json")]
    ready = [v for v in rows if not v["flags"]]
    print("Provisional", len(ready), sum(r["row"]["frames"] for r in ready), "of", len(rows))


if __name__ == "__main__":
    inspect(Path(sys.argv[1]).resolve())
