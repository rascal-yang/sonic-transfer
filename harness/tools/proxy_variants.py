"""Read-only experiment audit for paired transfer runs, independent replays and admission."""

from pathlib import Path
import json
from hashlib import sha256

ROOT = Path(__file__).resolve().parents[1]
DAY = ROOT.parents[1] / "experiments/2026-12/14"
RUNS = ("0621", "0625", "0626", "0628", "0629", "0631")


def check(condition, evidence):
    if not condition:
        raise ValueError(str(evidence))


def read(path):
    return json.loads(path.read_bytes())


def frozen(p):
    for k, h in read(p / "contract.sha256").items():
        check(sha256((p / k).read_bytes()).hexdigest() == h, p / k)
    a = read(p / "execution_audit.json")
    check(a["passed"], p)
    return a


def hip_knee_share(a):
    """Full-clip squared error share, not an attribution of individual peak frames."""
    errors = {k: x["rms_rad"] ** 2 for k, x in a["by_joint"].items()}
    total = sum(errors.values())
    check(
        len(errors) == 29
        and total > 0
        and abs(total / 29 - a["deformation"]["joints_rad"]["rms"] ** 2) < 1e-9,
        "inconsistent joint RMS",
    )
    return sum(v for k, v in errors.items() if "hip_pitch" in k or "knee" in k) / total


def review():
    validation = DAY / "20261214_0623_replay_v22_check"
    verified = frozen(validation)["results"]
    contact = read(ROOT / "contact_quality.json")["rows"]
    signatures = {x["integration"] for x in verified if x["accepted"] and x["match"]}
    train = {a["source_id"] for a in read(ROOT / "training.json")["train"]}
    certificates = []
    timings = {validation.name: read(validation / "timing.json")}
    cases = []
    for t in RUNS:
        p = DAY / f"20261214_{t}_humano_replay"
        timings[p.name] = read(p / "timing.json")
        for k, status in frozen(p)["cases"].items():
            c = p / "cases" / k
            check(k not in train, c)
            rows = []
            commands = set()
            selected = None
            for f in sorted(c.glob("try*/result.json")):
                a = read(f)
                commands.add((a["token_sha"], a["hand_sha"]))
                key = a["integration_sha"]
                proof = f.with_name("replay.json")
                if proof.exists():
                    r = read(proof)
                    check(
                        selected is None
                        and r["exact"]
                        and r["certified"]
                        and r["integration_sha"] == key
                        and all(r["matched"].values()),
                        proof,
                    )
                    check(
                        a["accepted"]
                        and not r["pad_fidelity"]["training_allowed"]
                        and not r["support_audit"]["flags"],
                        proof,
                    )
                    matches = [
                        x
                        for x in contact
                        if x["integration"] == key
                        and x["experiment"] == p.name
                        and x["source_id"] == k
                    ]
                    check(
                        len(matches) == 1
                        and not matches[0]["keep"]
                        and matches[0]["contact"] == r["support_audit"]["contact"],
                        proof,
                    )
                    certificates.append(key)
                    selected = f.parent.name
                rows.append(
                    dict(
                        attempt=f.parent.name,
                        offset=read(f.with_name("plan.json"))["offset"],
                        physical=a["physical"],
                        hip_knee_share=hip_knee_share(a)
                        if k.startswith("hiw_") and a["physical"]
                        else None,
                        flags=a["flags"],
                        arm_violations=a["pad_fidelity"]["violations"],
                        support=a.get("support_audit"),
                        joints_rad=a["deformation"]["joints_rad"]["p95"],
                        right_rad=a["pad_fidelity"]["metrics"]["arm_rad"]["right"]["p95"],
                        external_N=a["metrics"]["external_peak"],
                        integration=key,
                    )
                )
            check(
                len(commands) == 1
                and len(rows) == status["attempts"]
                and selected == status["selected"],
                c,
            )
            token, hand = commands.pop()
            cases.append(
                dict(
                    experiment=p.name,
                    source=k,
                    selected=selected,
                    physical=sum(x["physical"] for x in rows),
                    token=token,
                    hand=hand,
                    attempts=rows,
                )
            )
    check(
        len(certificates) == len(signatures) == len(verified) and set(certificates) == signatures,
        validation,
    )
    return dict(
        timings=timings, cases=cases, independently_verified=len(certificates), training_additions=0
    )


if __name__ == "__main__":
    print(json.dumps(review(), ensure_ascii=False, indent=2))
