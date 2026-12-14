"""Audit executed XY attempts, command invariants, strict membership and exact export replays."""

from proxy_variants import DAY, ROOT, check, read, frozen
from hashlib import sha256
from collections import Counter
from pathlib import Path
import json, sys


def sha(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def audit(c, done, profile, strict):
    cases = []
    for f in sorted(c.glob("try*/result.json")):
        r = read(f)
        plan = read(f.parent / "plan.json")
        check(
            r["status"] == "complete"
            and r["steps"] == profile["ticks"] * 4
            and not r["copied"]
            and not r["mixed"]
            and (profile["source"] != "HumanoidDojo" or r["same_float32_bytes"] == 0)
            and r["hand_sha"] == profile["hand_sha"],
            f,
        )
        diag = r.get("faucet_fidelity", r.get("door_fidelity"))
        cases.append(
            dict(
                trial=f.parent.name,
                offset=plan["offset"],
                initial=r["initial_sha"],
                same_float32_bytes=r.get("same_float32_bytes"),
                mode=r["mode"],
                token=r["token_sha"],
                start=r["started_at"],
                end=r["ended_at"],
                steps=r["steps"],
                physical=r["physical"],
                quality=r["quality"],
                accepted=r["accepted"],
                **(
                    dict(
                        soap=r["soap"],
                        external_contact=r["peak_impacts"].get("external"),
                        contact_ticks=r["contact_frames"],
                        soap_contact=r.get("soap_contact"),
                    )
                    if profile["task"] == "soap"
                    else dict(angle=r["end"])
                ),
                **(
                    dict(warehouse=r["warehouse"], handle_phase=r.get("handle_phase"))
                    if profile["task"] == "warehouse"
                    else {}
                ),
                external=r["metrics"]["external_peak"],
                grip=r["metrics"]["grip_peak"],
                touch=r["first_touch"],
                flags=r["flags"],
                precision_flags=diag["flags"] if diag else None,
                warnings=r.get("warehouse", r.get("soap", {})).get("warnings", []),
            )
        )
    check(
        len(cases) == done["attempts"]
        and read(c / "done.json") == done
        and len(set(i["token"] for i in cases)) == 1,
        c,
    )
    res = dict(
        name=c.name,
        raw_sha=profile["raw_sha"],
        hand=profile["hand_sha"],
        done=done,
        attempts=len(cases),
        task=sum(i["physical"] for i in cases),
        quality=sum(i["quality"] for i in cases),
        flags=Counter(k for i in cases for k in i["flags"]),
        warnings=Counter(k for i in cases for k in i["warnings"]),
        trials=cases,
        strict=False,
    )
    if profile["task"] == "faucet":
        res.update(
            native_end=sum(abs(i["angle"]) > 0.7 for i in cases),
            early=sum(0 <= i["touch"] < 65 for i in cases),
            external_ok=sum("external_peak" not in i["flags"] for i in cases),
        )
    if done["selected"]:
        p = c / done["selected"]
        a = read(p / "replay.json")
        key = a["integration_sha"]
        check(
            a["exact"]
            and a["certified"]
            and all(a["matched"].values())
            and key == read(p / "result.json")["integration_sha"],
            p,
        )
        res.update(integration=key, strict=key in strict)
        if key in strict:
            s = strict[key]
            v = Path(s["verification"])
            check(
                s["path"] == str(p)
                and s["source_sha256"] == res["raw_sha"]
                and any(
                    i["integration"] == key and i["match"] and i["accepted"]
                    for i in frozen(v)["results"]
                )
                and sha(v / "execution_audit.json") == s["verification_audit_sha256"],
                v,
            )
            res.update(
                verification=v.name, verification_time=read(v / "timing.json"), frames=s["frames"]
            )
    return res


def report(roots):
    strict = {s["integration"]: s for s in read(ROOT / "strict.json")["train"]}
    out = []
    for root in roots:
        a = frozen(root)
        rows = []
        for r in read(root / "experiment.json")["cases"]:
            c = root / "cases" / r["name"]
            pins = read(root / "hashes.json")
            check(
                all(
                    sha(f) == pins[str(f)]
                    for f in (
                        c / "profile.json",
                        c / "scene.xml",
                        c / "reference.npz",
                        c / "input.npz",
                        Path(r["raw"]),
                    )
                ),
                c,
            )
            rows.append(audit(c, a["cases"][r["name"]], r, strict))
        out.append(dict(experiment=root.name, timing=read(root / "timing.json"), cases=rows))
    return out


if __name__ == "__main__":
    check(len(sys.argv) > 1, "provide experiment roots")
    print(json.dumps(report([Path(k).resolve() for k in sys.argv[1:]]), indent=1, allow_nan=False))
