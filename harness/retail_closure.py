"""One-factor blend of right closure targets toward measured Dex3 joint angles."""

import numpy as np
from sonic_transfer.source import model
from sonic_transfer.common import sha, read, require, indices, HAND
from retail_transfer import BASE as ORIGIN, HERE, build as transfer

BASE = ORIGIN.with_name("20261214_0613_humano_replay")


def adapt(h, measured, closure, weight, limits):
    require(
        0 < weight < 1
        and h.shape == (len(measured) + 100, 14)
        and limits.shape == (7, 2)
        and 100 < closure < len(measured) - 50
        and np.isfinite(measured).all(),
        "basket closure",
    )
    out = h.copy()
    t = np.clip((np.arange(len(measured)) - closure + 12) / 12, 0, 1)
    w = (weight * t * t * (3 - 2 * t))[:, None]
    start = 65 + closure - 12
    nominal = h[65:-35, 7:]
    adjusted = (1 - w) * nominal + w * np.clip(measured[:, 7:], *limits.T)
    out[start:-35, 7:] = adjusted[start - 65 :]
    out[-35:, 7:] = adjusted[-1]
    return out


def change(m, h, measured, r):
    return adapt(
        h,
        measured,
        r["closure"],
        r["closure_blend"],
        m.jnt_range[m.dof_jntid[indices(m, HAND)[7:] - 1]],
    )


def build(out, ep, pct):
    row, q, b, h = transfer(out, ep)
    row["closure_blend"] = pct / 100
    row["reference"] += (
        " Blend right finger targets toward same-frame measured angles at closure, from 12 ticks before onset, hold final value in tail."
    )
    with np.load(out / "reference.npz") as z:
        return row, q, b, change(model(out), h, z["measured"], row)


def check(folder, record, files):
    for k, h in read(BASE / "contract.sha256").items():
        require(sha(BASE / k) == h, "transfer contract")
    meta = read(BASE / "experiment.json")
    audit = read(BASE / "execution_audit.json")
    frozen = read(BASE / "hashes.json")
    require(
        audit["passed"]
        and all(record[k] == meta[k] for k in ("runtime", "control", "budget", "metrics"))
        and record["pipeline"]["basket_publication"] == meta["pipeline"]["basket_publication"]
        and record["physics"]["acceptance_thresholds"] == meta["physics"]["acceptance_thresholds"],
        "R02 setup",
    )
    files.extend(
        BASE / k
        for k in ("experiment.json", "contract.sha256", "hashes.json", "execution_audit.json")
    )
    for p in [
        BASE / "physics.json",
        *(
            HERE / k
            for k in (
                "retail.py",
                "retail_transfer.py",
                "tools/retail_start.py",
                "tools/review_basket.py",
                "gates.py",
                "dynamics.py",
                "tools/precision.py",
            )
        ),
    ]:
        require(frozen[str(p)] == sha(p), "transfer drift")
        files.append(p)
    for r in record["cases"]:
        p = BASE / "cases" / f"dojo_R02-{r['episode']}-transfer"
        c = folder / "cases" / r["name"]
        require(audit["cases"][p.name]["reason"] == "exhausted", "parent")
        for k in ("scene.xml", "reference.npz", "profile.json", "input.npz"):
            require(frozen[str(p / k)] == sha(p / k), "parent files")
            files.append(p / k)
        files.extend(p.glob("try*/result.json"))
        spec = read(c / "profile.json")
        require(
            all(
                v == spec[k]
                for k, v in read(p / "profile.json").items()
                if k not in ("name", "planning_s", "hand_sha", "reference")
            )
            and all(sha(c / k) == sha(p / k) for k in ("scene.xml", "reference.npz"))
            and read(folder / "physics.json")[c.name] == read(BASE / "physics.json")[p.name],
            "only hands",
        )
        with (
            np.load(p / "input.npz") as x,
            np.load(c / "input.npz") as y,
            np.load(c / "reference.npz") as ref,
        ):
            require(
                all(np.array_equal(x[k], y[k]) for k in ("body", "initial"))
                and np.array_equal(y["hands"], change(model(c), x["hands"], ref["measured"], r))
                and np.array_equal(x["hands"][:, :7], y["hands"][:, :7])
                and not np.array_equal(x["hands"], y["hands"]),
                "right closure",
            )
    record["purpose"].update(
        baseline_paths=[str(BASE)],
        hypothesis="Can tracking measured right finger closure reduce contact impacts or finger deviation while retaining stable lift?",
        planned_changes=[
            "Only right Dex3 command blend to measured angles during closure and hold. Cubic ramp in 12 ticks leading to closure. Keep scene, reset, targets, timing, SONIC, PD, budget, G and all acceptance unchanged. Original only at matched direct position. G projections on each new tape. No source tokens."
        ],
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "retail_closure.adapt and retail.project"
    )
