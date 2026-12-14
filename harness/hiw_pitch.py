"""Retarget non-grasping wrist pitch or full arm toward measured HIW angles during early carry."""

from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from clearance import profile
from mobile import targets, scheduled
from hiw_intake import build as stereo
from sonic_transfer.common import ROOT, sha, read, require, digest, BODY
from sonic_transfer.source import model

BASE = ROOT / "experiments/2026-12/13/20261213_2226_humano_replay"
CASE = BASE / "cases/hiw_8-11-avoid05-g78"
RAW_BASE = BASE.with_name("20261213_2121_humano_replay")
RAW = RAW_BASE / "cases/hiw_8-11-clear-g78"
PROOF = CASE / "try06"
HERE = Path(__file__).resolve().parent


def adjust(body, ref, row):
    require(
        BODY[-2] == "right_wrist_pitch_joint"
        and len(body) == len(ref) + 101
        and row["side"] == 0
        and row["proxy"],
        "pitch scope",
    )
    j = row["mobile"]["start"]
    n = len(body)
    envelope = profile(n, [(0, 0), (55, 0), (72, 1), (j + 95, 1), (j + 145, 0), (n - 1, 0)])
    if row.get("idle_scope") == "arm":
        with np.load(RAW / "input.npz") as raw:
            original = raw["body"]
        out = body.copy()
        out[:, -7:] += envelope[:, None] * row["pitch_relief"] * (original[:, -7:] - body[:, -7:])
        return out
    source = gaussian_filter1d(np.r_[ref[:, -2], ref[-1, -2]], 1.6)
    original = np.pad(source, (65, 35), mode="edge")
    out = body.copy()
    out[:, -2] += envelope * row["pitch_relief"] * (original - body[:, -2])
    return out


def build(out, pct, scope="pitch"):
    r, q, b, h = stereo(out, 0.78, "avoid05")
    with np.load(CASE / "input.npz") as old:
        require(
            np.array_equal(old["body"], b)
            and np.array_equal(old["hands"], h)
            and np.array_equal(old["initial"], q),
            "baseline reconstruction",
        )
    require(scope in ("arm", "pitch"), "idle arm factor")
    r["pitch_relief"] = pct / 100
    r["idle_scope"] = scope
    target = "arm IK" if scope == "arm" else "wrist pitch"
    with np.load(out / "reference.npz") as z:
        b = adjust(b, z["pose"], r)
    r.update(
        local_sha=digest(targets(model(out), b)),
        reference=r["reference"]
        + f" Reduce the non-grasping right {target} deviation from original measured posture over early carry only.",
        prediction="Reduce idle right arm RMS error while retaining left-hand pickup, contact and bin release. Same V2 gait and source alignment.",
    )
    return r, q, b, h


def freeze(folder, record, files):
    from openhlm_pad import fidelity
    from tools.precision import LIMITS
    from tools.contact_quality import LIMITS as contact_limits

    scopes = {r["idle_scope"] for r in record["cases"]}
    require(len(scopes) == 1, "one idle factor")
    target = "right wrist pitch"
    if scopes == {"arm"}:
        from clearance import vertical

        target = "all seven right arm IK joints"
        for k, h in read(RAW_BASE / "contract.sha256").items():
            require(sha(RAW_BASE / k) == h, "unmodified reference")
        files.extend(RAW_BASE / k for k in ("contract.sha256", "experiment.json", "hashes.json"))
        frozen = read(RAW_BASE / "hashes.json")
        for k in ("input.npz", "reference.npz", "scene.xml"):
            require(
                sha(RAW / k) == frozen[str(RAW / k)]
                and (k == "input.npz" or sha(CASE / k) == sha(RAW / k)),
                "same raw source",
            )
            files.append(RAW / k)
        with np.load(RAW / "input.npz") as x, np.load(CASE / "input.npz") as z:
            knots = {k: v["knots"] for k, v in read(CASE / "profile.json")["ik_plan"].items()}
            full, _ = vertical(model(CASE), x["body"], knots)
            require(
                np.array_equal(full, z["body"])
                and all(np.array_equal(x[k], z[k]) for k in ("hands", "initial")),
                "IK reconstruction",
            )
    for k, h in read(BASE / "contract.sha256").items():
        require(sha(BASE / k) == h, "HIW contract")
    old = read(BASE / "experiment.json")
    p = read(CASE / "profile.json")
    proof = read(PROOF / "replay.json")
    audit = read(BASE / "execution_audit.json")
    require(
        audit["passed"]
        and audit["cases"][CASE.name]["selected"] == PROOF.name
        and proof["certified"]
        and proof["exact"]
        and all(proof["matched"].values()),
        "HIW proof",
    )
    hashes = read(BASE / "hashes.json")
    for f in [
        BASE / "physics.json",
        *(CASE / k for k in ("scene.xml", "input.npz", "reference.npz", "profile.json")),
    ]:
        require(sha(f) == hashes[str(f)], "HIW pairing")
        files.append(f)
    files.extend(
        BASE / k
        for k in ("contract.sha256", "hashes.json", "execution_audit.json", "experiment.json")
    )
    files.extend(PROOF / k for k in ("replay.json", "frames.npz", "plan.json"))
    files.extend(HERE / "tools" / (k + ".py") for k in ("training", "dataset", "precision"))
    with np.load(PROOF / "frames.npz") as z, np.load(CASE / "reference.npz") as ref:
        require(digest(z["qpos"]) == proof["trace_sha"], "prior trace")
        prior = fidelity(model(CASE), ref, z["qpos"])
        require(prior["violations"] == ["arm_rad.right.p95"], "baseline quality")
    record["control"]["stage_interfaces"][0]["stage"] = "ticks 0..269 incl offline wrist IK"
    record["control"]["stage_interfaces"].insert(1, old["control"]["stage_interfaces"][1])
    require(
        record["control"] == old["control"]
        and record["runtime"] == old["runtime"]
        and all(
            record["physics"][k] == old["physics"][k]
            for k in ("acceptance_thresholds", "pd_parameters")
        ),
        "HIW setup",
    )
    for row in record["cases"]:
        c = folder / "cases" / row["name"]
        spec = read(c / "profile.json")
        require(
            all(
                spec[k] == v
                for k, v in p.items()
                if k
                not in {"name", "body_sha", "local_sha", "planning_s", "prediction", "reference"}
            )
            and 0 < row["pitch_relief"] < 1
            and all(sha(c / k) == sha(CASE / k) for k in ("scene.xml", "reference.npz"))
            and read(folder / "physics.json")[c.name] == read(BASE / "physics.json")[CASE.name],
            "HIW scene and reference",
        )
        with (
            np.load(CASE / "input.npz") as before,
            np.load(c / "input.npz") as after,
            np.load(c / "reference.npz") as ref,
        ):
            expected = adjust(before["body"], ref["pose"], row)
            require(
                np.array_equal(expected, after["body"])
                and not np.array_equal(expected, before["body"])
                and all(np.array_equal(before[k], after[k]) for k in ("initial", "hands"))
                and digest(targets(model(c), expected)) == spec["local_sha"],
                "isolated non-grasping arm",
            )
        record["budget"]["feedback_calls"] = (
            str(len(scheduled(row["mobile"], row["ticks"])))
            + " PLAN calls per complete direct run, none during G or independent replay"
        )
        require(record["budget"] == old["budget"], "HIW budget")
    record["metrics"]["endpoint_error_definition"] = old["metrics"]["endpoint_error_definition"]
    record["metrics"]["arm_and_support"] = dict(
        prior=prior,
        limits=LIMITS,
        contact=contact_limits,
        description="Source pelvis frame, both arms, full reference span. Same 50Hz support audit on physical successes. No measured Dex3. Proxy only.",
    )
    record["pipeline"]["ordered_steps"][1] = old["pipeline"]["ordered_steps"][1]
    record["pipeline"]["planner_identity_and_prompt_hash"] = (
        "hiw_pitch.adjust, mobile.Mobile and runner.proposals"
    )
    record["purpose"].update(
        baseline_paths=[str(CASE)],
        hypothesis=record["cases"][0]["prediction"],
        planned_changes=[
            f"Only {target} blended toward source. Ramp ticks 55..72, full to 365, fade to 415. Same left arm IK, commands, scene, reset, target, seed, timing, G search, physical and motion gates. Matched direct first. Additional wrist and support veto before proxy certification can extend search. No source latent."
        ],
    )
