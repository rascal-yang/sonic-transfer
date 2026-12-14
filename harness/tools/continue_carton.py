"""Continue one audited H01 case. Planning is read-only unless --run is supplied."""

from pathlib import Path
import sys, subprocess, os, json, argparse, fcntl

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from sonic_transfer.common import ROOT, read, sha, require


def audited(p):
    batch = p.parents[1]
    require(
        batch.is_relative_to(ROOT / "experiments") and p.parent.name == "cases", "case location"
    )
    for f, h in read(batch / "contract.sha256").items():
        require(sha(batch / f) == h, "contract drift")
    audit = read(batch / "execution_audit.json")
    require(audit["passed"] and read(p / "done.json") == audit["cases"][p.name], "incomplete case")
    require(
        sha(p / "profile.json") == read(batch / "hashes.json")[str(p / "profile.json")],
        "profile drift",
    )
    return read(p / "profile.json")


def plan(p, mode):
    from carton_support import stencil, slope, bracket, exhausted

    current = audited(p)
    require(current["code"] == "H01" and current.get("carton_transfer"), "requires H01 transfer")
    episode = current["episode"]
    batch = p.parents[1]
    source = current["raw_sha"]
    prefix = f"dojo:H01-{episode}-"
    prior = [
        r["path"] for r in read(HERE / "training.json")["train"] if r["source_sha256"] == source
    ]
    if prior:
        return dict(status="in_training", evidence=prior)
    if read(p / "done.json")["selected"]:
        return dict(status="certified_check_export", evidence=str(p))
    if current.get("fine_search") or current.get("support_search"):
        return dict(status="branch_exhausted")
    exhausted(p)
    parents = dict(read(batch / "experiment.json").get("carton_parents", {}))
    if current.get("arm_phase"):
        require(mode == "auto", "support-only is for the direct transfer")
        stage = "tilt" if "tilt_search" in current else "arm"
        if not parents:
            # Resolve the original pre-lineage contracts through their frozen baselines.
            next_batch = batch
            for name in ["arm", "transfer"] if stage == "tilt" else ["transfer"]:
                (raw,) = read(next_batch / "experiment.json")["purpose"]["baseline_paths"]
                next_batch = Path(raw)
                parents[name] = str(next_batch)
        parents[stage] = str(batch)
        planner = bracket if stage == "tilt" else slope
        info = planner(p)
        selectors = [prefix + ("fine" if stage == "tilt" else "tilt") + current["arm_phase"]]
    else:
        require(p.name == prefix.replace(":", "_") + "transfer", "requires direct transfer")
        parents = {"transfer": str(batch)}
        info = stencil(
            read(p / "placement.json")["offsets"],
            [read(p / f"try{i:02}/result.json") for i in range(14)],
        )
        selectors = [
            prefix + k for k in (("support",) if mode == "support" else ("armearly", "armlate"))
        ]
    for stage, path in parents.items():
        q = (
            Path(path)
            / "cases"
            / (
                prefix.replace(":", "_")
                + stage
                + ("" if stage == "transfer" else current["arm_phase"])
            )
        )
        require(audited(q)["raw_sha"] == source, "different source lineage")
    used = {}
    for key in selectors:
        for path in (ROOT / "experiments").glob(
            "????-??/??/*_humano_replay*/cases/" + key.replace(":", "_")
        ):
            old = path.parents[1]
            if not (old / "execution_audit.json").exists():
                continue
            if (
                str(batch) in read(old / "experiment.json")["purpose"]["baseline_paths"]
                and audited(path)["raw_sha"] == source
            ):
                used[key] = str(path)
    new = [key for key in selectors if key not in used]
    return dict(
        status="ready" if new else "already_audited",
        parents=parents,
        selectors=new,
        reused=used,
        placement=info,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case", type=Path)
    ap.add_argument("--mode", choices=["auto", "support"], default="auto")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    with (HERE / "dojo_batch.py").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = plan(args.case.resolve(), args.mode)
        print(json.dumps(result, indent=1), flush=True)
        if args.run and result["status"] == "ready":
            subprocess.run(
                [str(HERE / "flywheel"), "run", *result["selectors"]],
                env={**os.environ, "H01_PARENTS": json.dumps(result["parents"])},
                check=True,
            )


if __name__ == "__main__":
    main()
