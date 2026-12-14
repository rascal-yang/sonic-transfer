"""Bounded first-exposure search. Fresh mode0 generation for each new reference."""

import admission
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sonic_transfer.common import BODY, HAND, digest, indices, now, read, require, save, sha
from sonic_transfer.source import model
from sonic_transfer.simulation import robot_overlap
from sonic_transfer.planning import ramp
from autoqueue import CLOCK, HERE

RESERVE = 60
STENCIL = [
    (0, 0),
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (-1, -1),
    (1, -1),
    (-1, 1),
    (0, -2),
    (0, 2),
    (2, 0),
    (-2, 0),
]
# Arm tracking correction, elbow approach in rad, relative hand gain, hand lead in ticks.
RECIPES = dict(
    track=(0.46, 0.0, 1.0, 0),
    clear=(0.20, -0.075, 0.94, -3),
    engage=(0.0, 0.05, 1.07, 3),
    soft=(0.0, 0.0, 0.87, -2),
    close=(0.22, 0.0, 1.12, 5),
    reach=(0.24, 0.085, 1.0, 0),
)
ORDER = dict(
    impact=["clear", "soft", "track", "reach"],
    fidelity=["track", "soft", "clear", "engage"],
    miss=["reach", "clear", "engage", "track"],
    slip=["close", "engage", "soft", "track"],
)


def clock():
    return json.loads(os.environ.get(CLOCK, "{}"))


def freeze(record, files):
    from campaign import interface
    from tools import precision, contact_quality

    (row,) = record["cases"]
    require(not row.get("mobile") and not row.get("proxy"), "unsupported search scope")
    name = admission.policy(record["budget"]["trajectory"])
    if name == admission.PHYSICAL:
        require(row["task"] in admission.TASKS, "unsupported physical task")
    for p in (Path(admission.__file__), Path(__file__), Path(precision.__file__), Path(contact_quality.__file__)):
        record["physics"]["acceptance_source_and_hash"][str(p)] = sha(p)
        files.append(p)
    review = HERE.parents[1] / ".agents/skills/task-success-criteria-review/SKILL.md"
    record["pipeline"]["skill_versions_and_hashes"].append({str(review): sha(review)})
    files.append(review)
    record["purpose"]["planned_changes"].append(
        "Campaign overrides baseline retry schedules. One direct transfer then measured G. "
        "Re-encode each bounded local arm/wrist and hand variant at requested reset, reproject G on its own measured trajectory. "
        "Preserve scene, physics, original scoring reference, hand PD and native task gates. No controller ablation."
    )
    record["purpose"]["invariants"] = [
        s.replace("fixed per-case", "fixed per-variant") for s in record["purpose"]["invariants"]
    ]
    record["control"]["stage_interfaces"].insert(
        2,
        interface(
            "local repair",
            "mode0",
            "source + bounded smooth arm tracking error, elbow approach, finger gain and timing",
        ),
    )
    record["pipeline"].update(
        admission=name,
        optimization_enabled=True,
        allowed_retry_changes=[
            "XY only within G",
            "mode0 local parameter recipes in efficiency.py",
        ],
        feedback_and_reflection_rules="Classify all base trials, order up to four local recipes, each followed by new fixed-tape G. Stop at first strict candidate independently certified.",
        recipes=RECIPES,
        order=ORDER,
        stencil_cm=STENCIL,
    )
    record["pipeline"]["ordered_steps"].insert(
        3, "classify, local reference search with reprojected G, strict precheck"
    )
    record["budget"].update(
        attempts_per_case="direct + 13 G, up to 4 x (local direct + 9 G), plus certification and file verification",
        optimization_attempts=4,
        recovery_attempts=53,
        feedback_calls="one per complete generation",
        reserve_s=RESERVE,
        stage_targets_s=[30, 90, 420, 60],
        stage_policy="pooled except certification reserve",
    )
    record["physics"]["acceptance_thresholds"].update(
        strict_motion=precision.LIMITS,
        strict_contact=contact_quality.LIMITS,
        strict_bottle=precision.BOTTLE_LIMITS,
    )

    if name == admission.PHYSICAL:
        record["purpose"]["hypothesis"] = "Measure native task success after trajectory retargeting."
        record["purpose"]["planned_changes"].append(
            "Physical admission supersedes inherited publication rules. Motion fidelity, force "
            "and extra support reviews are diagnostic. Keep native task gates and both exact replays."
        )
        record["purpose"]["invariants"] = [
            "Preserve robot, controller, physics, original task predicate and exact commands on replay."
        ]
        record["pipeline"]["feedback_and_reflection_rules"] = (
            "Stop at the first complete physical pass. Independently certify and verify the export."
        )
        record["pipeline"]["ordered_steps"][3] = "G and local search, log quality diagnostics"
        record["physics"]["acceptance_thresholds"]["admission"] = (
            "physical_v1: complete native physical pass plus independent and file replay. "
            "Additional quality thresholds are diagnostic only."
        )


def classify(results):
    complete = [x for x in results if x["status"] == "complete"]
    if not complete:
        return "incomplete"
    if any(x["physical"] for x in complete):
        return "fidelity"
    if sum(
        any("peak" in f or "impact" in f for f in x.get("flags", [])) for x in complete
    ) * 2 >= len(complete):
        return "impact"
    return "slip" if max(x.get("contact_frames", 0) for x in complete) >= 4 else "miss"


def variant(m, row, z, ref, states, recipe):
    b, h = z["body"].copy(), z["hands"].copy()
    gain, elbow, grip, lead = RECIPES[recipe]
    n = len(ref["pose"])
    t = np.arange(len(b))
    w = ramp(t, 28, 70)[:, None]
    err = ref["pose"][:, -14:] - states[65 : 65 + n, indices(m, BODY)[-14:]]
    err = gaussian_filter1d(err, 4, axis=0)
    delta = np.clip(err[np.clip(t - 65, 0, n - 1)] * gain, -0.12, 0.12)
    for side in [0, 1] if row["task"] in ("carton", "basket") else [row.get("side", 1)]:
        delta[:, 7 * side + 3] += elbow
        s = slice(side * 7, side * 7 + 7)
        shifted = h[np.clip(t[:-1] + lead, 0, len(h) - 1), s]
        h[:, s] = h[:, s] + w[:-1] * (shifted - h[:, s] + (grip - 1) * (shifted - h[0, s]))
    b[:, -14:] += w * delta
    for a, names in ((b[:, -14:], BODY[-14:]), (h, HAND)):
        for j, key in enumerate(names):
            a[:, j] = np.clip(a[:, j], *m.joint(key).range)
    return dict(body=b, hands=h, initial=z["initial"])


def quality(m, row, ref, a, x):
    from tools.precision import features, aggregate, flags, bottle_flags
    from tools.contact_quality import measure, issues, PICKUPS
    from tools.review_marker import review

    r = ref["pose"]
    metrics = aggregate(features(m, r, ref["measured"], x[65 : 65 + len(r)]))
    problems = flags(metrics)
    if row["task"] == "bottle":
        problems += bottle_flags(
            dict(
                task="bottle",
                bottle=dict(
                    max_height_error_m=a["height_error_m"]["maximum"],
                    max_axis_error_rad=a["axis_error_rad"]["maximum"],
                ),
            )
        )
    if row["task"] == "marker":
        problems += review(m, x, a)["warnings"]
    if row["task"] in PICKUPS:
        problems += issues(row["task"], measure(m, row, x))
    return dict(metrics=metrics, issues=problems)


def positions(m, row, x, limit):
    from runner import proposals

    # Historical warehouse transfer used a fixed stencil. Always remeasure here.
    fresh = {k: v for k, v in row.items() if k != "transfer_sites"}
    if row.get("bulk") == "loco":
        from tools.bulk_sources import loco_center

        center = loco_center(m, row, x)
    elif row.get("bulk") == "mp":
        from tools.bulk_sources import mp_center

        center = mp_center(m, row, x)
    else:
        center = np.asarray(proposals(m, fresh, x)[0])
    require(center.shape == (2,) and np.isfinite(center).all(), "G center")
    return [(center + 0.01 * np.asarray(d)).tolist() for d in STENCIL[:limit]]


def shift(m, row, initial, xy):
    q = initial.copy()
    key = {"bottle": "payload_free", "marker": "O11_free", "can": "target"}.get(row["task"])
    i = m.joint(key).qposadr[0] if key else 0
    q[i : i + 2] += xy
    return q


def search(case):
    from runner import run, publishable

    t = time.monotonic()
    deadline = clock()["deadline"] - RESERVE
    row = read(case / "profile.json")
    z = dict(np.load(case / "input.npz"))
    ref = dict(np.load(case / "reference.npz"))
    m = model(case)
    attempts = []
    groups = []
    recipes = ["direct"]
    counter = 0
    states = None

    def finish(reason, selected=None):
        save(
            case / "done.json",
            dict(
                attempts=len(attempts),
                selected=selected,
                reason=reason,
                end=now(),
                wall_s=time.monotonic() - t,
                groups=groups,
            ),
        )

    for name in recipes:
        if time.monotonic() >= deadline:
            return finish("search_budget")
        cmd = z if name == "direct" else variant(m, row, z, ref, states, name)
        group = dict(
            recipe=name,
            first=f"try{counter:02}",
            hand_sha=digest(cmd["hands"]),
            body_sha=digest(cmd["body"]),
            start=now(),
        )
        groups.append(group)
        local = []
        offsets = [[0.0, 0.0]]
        tape = None
        for j, xy in enumerate(offsets):
            if time.monotonic() >= deadline:
                return finish("search_budget")
            path = case / f"try{counter:02}"
            counter += 1
            path.mkdir()
            q = shift(m, row, z["initial"], xy)
            save(
                path / "plan.json",
                dict(
                    initial=q,
                    offset=xy,
                    recipe=name,
                    generated=not j,
                    parent=group["first"] if j else "mode0",
                    hand_sha=group["hand_sha"],
                    body_sha=group["body_sha"],
                    start=now(),
                ),
            )
            d = mj.MjData(m)
            d.qpos[:] = q
            mj.mj_forward(m, d)
            if robot_overlap(m, d):
                require(j > 0, "prechecked reset overlapped")
                save(path / "invalid.json", dict(reason="overlap"))
                continue
            a, r, s = run(case, q, tape, cmd)
            if counter == 1 and clock()["job"] < 6 and a["status"] == "complete":
                # One video sample per initial cohort. No other failure traces retained.
                np.savez_compressed(path / "video_sample.npz", qpos=r["qpos"])
            attempts.append(a)
            local.append(a)
            if a["status"] == "complete":
                if not j:
                    tape = r["token_state"]
                    if name == "direct":
                        states = r["qpos"]
                require(
                    digest(tape) == a["token_sha"] and group["hand_sha"] == a["hand_sha"],
                    "G tape drift",
                )
                if publishable(a):
                    a["strict_precheck"] = quality(m, row, ref, a, r["qpos"])
            save(path / "result.json", a)
            print(name, path.name, a["status"], a["physical"], a.get("flags"), flush=True)
            if a["status"] != "complete":
                if not j:
                    break
                continue
            if publishable(a) and admission.precheck_pass(a):
                if time.monotonic() >= clock()["deadline"]:
                    return finish("timeout")
                np.savez_compressed(
                    path / "commands.npz",
                    initial=q,
                    hands=cmd["hands"],
                    tokens=tape,
                    body=cmd["body"],
                )
                np.savez_compressed(path / "start.npz", **s)
                np.savez_compressed(path / "frames.npz", **r)
                subprocess.run(
                    [sys.executable, "-B", HERE / "runner.py", "replay", path], check=True
                )
                group.update(end=now(), status="certified")
                return finish("certified", path.name)
            if not j:
                offsets.extend(positions(m, row, r["qpos"], 13 if name == "direct" else 9))
                save(
                    case / ("placement.json" if name == "direct" else f"placement_{name}.json"),
                    dict(
                        offsets=offsets,
                        method="measured center and 1 cm neighbors",
                        parent=a["trace_sha"],
                        **group,
                    ),
                )
        category = classify(local)
        group.update(status=category, end=now())
        if name == "direct":
            if states is None:
                return finish("incomplete tape")
            recipes.extend(ORDER[category])
    finish("exhausted")
