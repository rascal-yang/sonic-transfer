"""Shift the origin of the right wrist sweep without time warping or changing the stroke."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from clearance import vertical
from simple_turn import build as plain
from sonic_transfer.common import ROOT, read, require, sha, digest, save
from sonic_transfer.source import model


def window_fits(closure, ticks):
    """Same clock as body: 65 prep, source, 35 hold, one terminal sample."""
    return closure > 95 and 65 + closure + 40 < ticks - 1


def center(m, body, closure, cm):
    t = 65 + closure
    end = len(body) - 1
    require(window_fits(closure, len(body)) and cm in (0, 4, 5, 6, 7, 8), "centering window")
    if cm == 0:
        from simple_turn import sweep

        return sweep(m, body, dict(closure=closure, sweep_cm=16))
    # Positive Y before closure, then a 16 cm negative sweep over the same 40 ticks.
    knots = dict(
        left=[(0, 0), (end, 0)],
        right=[
            (0, 0),
            (t - 95, 0),
            (t - 30, cm * 0.01),
            (t, cm * 0.01),
            (t + 40, (cm - 16) * 0.01),
            (end, (cm - 16) * 0.01),
        ],
    )
    out, info = vertical(m, body, knots, direction=np.array([0.0, 1.0, 0.0]))
    require(
        np.array_equal(out[:, :29], body[:, :29]) and np.array_equal(out[: t - 94], body[: t - 94]),
        "scope",
    )
    return out, info


def inspect(c):
    from tempfile import TemporaryDirectory
    from tools.precision import wrists

    r = read(c / "profile.json")
    ep = r["episode"]
    with TemporaryDirectory() as tmp:
        p = Path(tmp)
        row, q, b, h = plain(p, ep)
        m = model(p)
        with np.load(c / "reference.npz") as z:
            pose = z["pose"]
    require(digest(q) == r["initial_sha"] and digest(h) == r["hand_sha"], "base inputs")
    ref = wrists(m, pose)[0][:, 1]
    result = {}
    for amount in (0, 4, 5, 6, 7, 8):
        plan, info = center(m, b, row["closure"], amount)
        if not amount:
            require(digest(plan) == r["body_sha"], "unshifted reconstruction")
        v = plan[65:-36]
        wrist = np.linalg.norm(wrists(m, v)[0][:, 1] - ref, axis=1)
        arm = np.mean((v[:, -7:] - pose[:, -7:]) ** 2, axis=1) ** 0.5
        result[amount] = dict(
            wrist_m=float(np.percentile(wrist, 95)),
            arm_rad=float(np.percentile(arm, 95)),
            peak_m=float(wrist.max()),
            ik=info["right"]["peak_errors_m_rad_and_delta_rad"],
        )
    return result


def parent(ep):
    matches = []
    for path in (ROOT / "experiments").glob(
        f"????-??/??/*_humano_replay*/cases/simple_faucet-{ep}-transfer"
    ):
        folder = path.parents[1]
        if not (folder / "execution_audit.json").exists():
            continue
        audit = read(folder / "execution_audit.json")
        if audit["passed"] and audit["cases"][path.name] == read(path / "done.json"):
            matches.append(path)
    require(len(matches) == 1, "one audited ranked parent required")
    return matches[0]


def prepared(out, ep, mode, src=None):
    from simple_screen import SEED

    if src is None:
        p = parent(ep)
        old = read(p / "profile.json")
    else:
        from tools.faucet_holdout import ANCHOR

        p = ANCHOR
        require(src["episode"] == ep and mode == "auto", "wrong episode")
        old = dict(
            read(p / "profile.json"),
            body_sha=src["unshifted_sha"],
            hand_sha=src["hand_sha"],
            initial_sha=src["initial_sha"],
        )
    require(
        old["simple_transfer"]
        and old["sweep_cm"] == 16
        and old["contact_bias"] == read(SEED / "profile.json")["contact_bias"],
        "center recipe",
    )
    row, q, b, h = plain(out, ep)
    m = model(out)
    baseline, _ = center(m, b, row["closure"], 0)
    require(
        digest(baseline) == old["body_sha"]
        and digest(q) == old["initial_sha"]
        and digest(h) == old["hand_sha"],
        "parent reconstruction",
    )
    predicted = {}
    plans = {}
    from tools.precision import wrists

    with np.load(out / "reference.npz") as z:
        pose = z["pose"]
    ref = wrists(m, pose)[0][:, 1]
    for cm in [7, 8] if mode == "auto" else [int(mode)]:
        require(cm in (4, 5, 6, 7, 8), "centering option")
        plan, log = center(m, b, row["closure"], cm)
        wrist = wrists(m, plan[65:-36])[0][:, 1]
        predicted[str(cm)] = float(np.percentile(np.linalg.norm(wrist - ref, axis=1), 95))
        plans[cm] = (plan, log)
    best = int(min(predicted, key=predicted.get))
    plan, log = plans[best]
    save(out / "ik.json", log)
    row.update(
        contact_bias=old["contact_bias"],
        sweep_cm=16,
        simple_transfer=True,
        sweep_parent=str(p),
        balance_cm=best,
        balance_mode=mode,
        nominal_wrist_p95_m=predicted,
    )
    row["reference"] += (
        f" DLS shift of sweep origin +{best} cm in Y by closure-30, ramp from closure-95. Same 16 cm -Y stroke in 40 ticks from closure and hold. Selected by {mode}. No timing changes."
    )
    return row, q, plan, h


def match(folder, record, files):
    files.extend(
        Path(__file__).with_name(name)
        for name in ("precision.py", "training.py", "dataset.py", "review_washer.py")
    )
    rows = record["cases"]
    require(len({r["balance_mode"] for r in rows}) == 1, "mixed centering rules")
    roots = set()
    for r in rows:
        p = parent(r["episode"])
        root = p.parents[1]
        roots.add(str(root))
        for k, h in read(root / "contract.sha256").items():
            require(sha(root / k) == h, "transfer parent contract")
        old = read(root / "experiment.json")
        require(
            old["source_selection"]["code"] == "simple:faucet"
            and all(old[k] == record[k] for k in ("metrics", "runtime", "control", "budget"))
            and old["physics"]["acceptance_thresholds"]
            == record["physics"]["acceptance_thresholds"]
            and old["physics"]["pd_parameters"] == record["physics"]["pd_parameters"],
            "unmatched parent control",
        )
        files.extend(
            root / k
            for k in ("contract.sha256", "hashes.json", "experiment.json", "execution_audit.json")
        )
        hashes = read(root / "hashes.json")
        for f in [
            root / "physics.json",
            root / "selection.json",
            *[
                p / k
                for k in ("profile.json", "scene.xml", "input.npz", "reference.npz", "ik.json")
            ],
        ]:
            require(sha(f) == hashes[str(f)], "parent file drift")
            files.append(f)
        files.append(p / "done.json")
        c = folder / "cases" / r["name"]
        prior = read(p / "profile.json")
        require(
            str(p) == r["sweep_parent"]
            and all(
                prior[k] == r[k]
                for k in (
                    "initial_sha",
                    "hand_sha",
                    "closure",
                    "tip",
                    "anchor",
                    "axis",
                    "sweep_cm",
                    "raw_sha",
                    "right_finger_gain",
                    "source",
                    "task",
                    "revision",
                    "ticks",
                    "prefix",
                    "tail",
                    "contact_bias",
                    "source_token_copy",
                    "source_token_mix",
                )
            )
            and sha(p / "scene.xml") == sha(c / "scene.xml")
            and read(root / "physics.json")[p.name] == read(folder / "physics.json")[c.name],
            "unmatched sweep",
        )
        for name in ("reference.npz", "input.npz"):
            with np.load(c / name) as z, np.load(p / name) as src:
                require(z.files == src.files, "schema")
                for k in z:
                    if k == "body":
                        require(
                            np.array_equal(src[k][:, :29], z[k][:, :29])
                            and np.array_equal(
                                src[k][: r["closure"] - 29], z[k][: r["closure"] - 29]
                            ),
                            "arm scope",
                        )
                    else:
                        require(np.array_equal(src[k], z[k]), "hand/state/reference change")
    mode = rows[0]["balance_mode"]
    rule = (
        "minimize nominal pelvis-relative right wrist P95 among 7 and 8 cm, earlier candidate breaks ties"
        if mode == "auto"
        else f"fixed {mode} cm"
    )
    record["purpose"].update(
        baseline_paths=sorted(roots),
        hypothesis="Distributing the wrist stroke across the original pose may reduce local deviations while retaining effective lever travel.",
        planned_changes=[
            "Only right wrist sweep origin in +Y, "
            + rule
            + ". Paired by episode and raw hash with recorded sweep_parent. Same 16 cm stroke, approach offset fades in from closure-95 to -30 ticks, retained through stroke and tail. Same seed, scene, G schedule, hands, timing, policy, acceptance and limits. Recompute G from actual motion."
        ],
    )
    record["control"]["stage_interfaces"][0]["target_source"] += (
        " Shifted wrist sweep origin per balance_cm, 65-tick cubic ramp before closure."
    )
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "tools.faucet_center.prepared after SIMPLE baseline reconstruction. "
        + rule
        + ". No prompt, no source token access."
    )


if __name__ == "__main__":
    results = {}
    for case in sys.argv[1:]:
        c = Path(case)
        results[c.name] = r = inspect(c)
        print(
            c.name,
            [
                (
                    k,
                    round(v["wrist_m"] * 100, 2),
                    round(v["arm_rad"], 3),
                    round(v["ik"][0] * 100, 2),
                )
                for k, v in r.items()
            ],
            flush=True,
        )
    save(Path(__file__).parents[1] / "faucet_center_fk.json", results)
