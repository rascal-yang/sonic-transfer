"""Inspect audited H01 runs and submit only eligible branches, grouped by frozen parent lineage."""

from pathlib import Path
from collections import Counter, defaultdict
import argparse, fcntl, json, os, subprocess, sys

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from sonic_transfer.common import read, require, sha, ROOT
from tools.continue_carton import audited, plan


def contact(a):
    """Classify the largest pair at the peak external load. No claim of sole causality."""
    peak = a["peak_impacts"].get("external")
    if "external_peak" not in a["flags"] or not peak:
        return None
    link, obj, _ = max(peak["pairs"], key=lambda p: p[2])
    stage = (
        "approach"
        if a["first_touch"] is not None and 0 <= peak["tick"] < a["first_touch"]
        else "interaction_or_unresolved"
    )
    if obj == "dining_table":
        kind = "hand" if "_hand_" in link or "_wrist_" in link else "body"
    elif obj == "H_carton":
        kind = "arm" if any(t in link for t in ("elbow", "wrist", "shoulder")) else "body"
    else:
        kind = link
    return f"{stage}/{obj}/{kind}"


def next_branch(p, profile, attempts, route):
    """Try at most one stage per source per invocation. Never re-run an audited selector."""
    from carton_approach import detect

    if route["status"] in ("in_training", "certified_check_export", "ready", "branch_exhausted"):
        return route
    if not p.name.endswith("-transfer"):
        return route
    prefix = f"dojo:H01-{profile['episode']}-"
    base = p.parents[1]
    if route["status"] == "no_anchor":
        signal = detect(attempts)
        if not signal:
            return route
        variants = ["avoid14"]
    elif route["status"] == "already_audited":
        # Only use this after the matched elbow timing branches. Try XY first.
        for prior in route["reused"].values():
            if read(Path(prior) / "done.json")["selected"]:
                return dict(status="certified_check_export", evidence=prior)
        lateral = plan(p, "support")
        if lateral["status"] != "already_audited":
            return lateral
        prior = Path(lateral["reused"][prefix + "support"])
        if read(prior / "done.json")["selected"]:
            return dict(status="certified_check_export", evidence=str(prior))
        signal = dict(side=route["placement"]["side"], anchor=route["placement"]["parent_index"])
        variants = ["relief2", "relief4"]
    else:
        return route
    used = {}
    for key in variants:
        name = (prefix + key).replace(":", "_")
        for history in (ROOT / "experiments").glob("????-??/??/*_humano_replay*/cases/" + name):
            root = history.parents[1]
            if not (root / "execution_audit.json").exists():
                continue
            if str(base) not in read(root / "experiment.json")["purpose"]["baseline_paths"]:
                continue
            require(audited(history)["raw_sha"] == profile["raw_sha"], "different recovery source")
            if read(history / "done.json")["selected"]:
                return dict(status="certified_check_export", evidence=str(history))
            used[prefix + key] = str(history)
    pending = [prefix + key for key in variants if prefix + key not in used]
    return dict(
        status="ready" if pending else "already_audited",
        parents=dict(transfer=str(base)),
        selectors=pending,
        reused=used,
        signal=signal,
    )


def assess(p, *, routing=True):
    profile = audited(p)
    require(profile["code"] == "H01" and profile.get("carton_transfer"), "not a transfer")
    done = read(p / "done.json")
    n = done["attempts"]
    require(n == len(list(p.glob("try*/result.json"))) and n > 0, "incomplete trials")
    attempts = [read(p / f"try{i:02}/result.json") for i in range(n)]
    first = attempts[0]
    require(
        first["mode"] == "mode0 measured quaternion"
        and first["initial_sha"] == profile["initial_sha"],
        "unmatched direct",
    )
    if n > 1:
        projection = read(p / "placement.json")
        require(first["trace_sha"] == projection["parent"], "unmatched projection")
    for i, a in enumerate(attempts):
        require(
            a["status"] == "complete"
            and a["token_sha"] == first["token_sha"]
            and a["hand_sha"] == profile["hand_sha"]
            and a["steps"] == 4 * profile["ticks"]
            and (i == 0 or a["mode"] == "exact decoder replay")
            and (n == 1 or read(p / f"try{i:02}/plan.json")["offset"] == projection["offsets"][i]),
            "invalid H01 history",
        )
    outcome = dict(
        case=p.name,
        source=profile["raw_sha"],
        attempts=n,
        steps=sum(a["steps"] for a in attempts),
        physical=sum(a["physical"] for a in attempts),
        quality=sum(a["quality"] for a in attempts),
        joint=sum(a["accepted"] for a in attempts),
        selected=done["selected"],
        external=Counter(filter(None, map(contact, attempts))),
        flags=Counter(k for a in attempts for k in a["flags"]),
        review=Counter(
            k
            for a in attempts
            if a["accepted"]
            for key in ("carton_support", "carton_review")
            for k in a[key]["warnings"]
        ),
        evidence={str(f.relative_to(p)): sha(f) for f in sorted(p.glob("try*/result.json"))},
    )
    if not routing:
        return outcome
    if profile.get("approach_table") or profile.get("wrist_relief"):
        return dict(
            **outcome,
            route=dict(status="certified_check_export" if done["selected"] else "branch_exhausted"),
        )
    try:
        route = plan(p, "auto")
    except ValueError as e:
        if str(e) not in {
            "no unique affected elbow",
            "no bilateral tilt anchor",
            "too few adjacent anchors",
            "no fresh sites",
            "insufficient tilt sites",
        }:
            raise
        route = dict(status="no_anchor", reason=str(e))
    return dict(**outcome, route=next_branch(p, profile, attempts, route))


def schedule(batch, run=False):
    rows = [assess(batch / "cases" / r["name"]) for r in read(batch / "experiment.json")["cases"]]
    grouped = defaultdict(list)
    for r in rows:
        route = r["route"]
        if route["status"] == "ready":
            grouped[json.dumps(route["parents"], sort_keys=True)].extend(route["selectors"])
    result = dict(
        batch=batch.name,
        contract=sha(batch / "contract.sha256"),
        rows=rows,
        jobs=[dict(parents=json.loads(k), selectors=v) for k, v in grouped.items()],
    )
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if run:
        for parents, selectors in grouped.items():
            subprocess.run(
                [str(HERE / "flywheel"), "run", *selectors],
                env={**os.environ, "H01_PARENTS": parents},
                check=True,
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        schedule(args.batch.resolve())
        sys.exit()
    with (HERE / "dojo_batch.py").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        schedule(args.batch.resolve(), args.run)
