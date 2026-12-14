"""Audit support motion and withdrawal from frozen 50 Hz states, without integration."""

import json, os, sys, tempfile
from pathlib import Path
import numpy as np
import mujoco as mj

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sonic_transfer.common import digest, read, sha, require, now
from sonic_transfer.source import model
from tools.precision import PrecisionFrames
from tools.dataset import validate

HERE = Path(__file__).resolve().parents[1]
REPORT = HERE / "contact_quality.json"
# Per-task support bodies. Exclude articulated handle contact from rigid basket bottom.
PICKUPS = {
    "soap": ("H_soap", "left_bath_sink"),
    "can": ("target", "table"),
    "marker": ("O11", "O01"),
    "carton": ("H_carton", "dining_table"),
    "basket": ("R08", "R02"),
    "bottle": ("payload", "table"),
    "bin": ("payload", "table"),
    "redcan": ("payload", "white_table"),
}
FIXTURES = {"cycle", "lid", "oven", "faucet", "washer", "warehouse"}
LIMITS = dict(
    pickup_tangent_m=0.04, deposit_tangent_m=0.04, withdraw_tangent_m=0.04, release_grace_ticks=45
)


def tangent_step(points, normals, center, rotation, next_center, next_rotation):
    """One-step displacement of current material points relative to a static support."""
    D = next_rotation @ rotation.T
    d = (points - center) @ (D - np.eye(3)).T + next_center - center
    tangent = d - (d * normals).sum(axis=1, keepdims=True) * normals
    return float(np.median(np.linalg.norm(tangent, axis=1)))


def contact_motion(active, points, pose, begin, end):
    # Inclusive endpoints. No bridging a bounce or counting free flight as sliding.
    ticks = np.flatnonzero(active[begin : end + 1]) + begin
    adjacent = ticks[:-1][np.diff(ticks) == 1]
    x, R = pose
    motion = sum(tangent_step(*points[t], x[t], R[t], x[t + 1], R[t + 1]) for t in adjacent)
    return dict(
        first=int(ticks[0]) if len(ticks) else None,
        last=int(ticks[-1]) if len(ticks) else None,
        samples=len(ticks),
        intervals=len(adjacent),
        tangent_m=float(motion),
        center_path_m=float(np.linalg.norm(x[adjacent + 1, :2] - x[adjacent, :2], axis=1).sum()),
    )


def issues(task, a):
    if task in FIXTURES:
        require(a == {"scope": "fixture"}, "fixture")
        return []
    require(task in PICKUPS and a["scope"] == "free", "unknown contact task")
    warnings = [] if task == "soap" or a["lift"] is not None else ["lift.unobserved"]
    if task == "soap":
        require(a["late"]["observed"] == 50, "soap release span")
        if a["late"]["robot_ticks"]:
            warnings.append("late_robot_contact")
    for stage in ["pickup", "deposit", "withdraw"] if task == "redcan" else ["pickup"]:
        data = a[stage]
        value = data["tangent_m"]
        require(np.isfinite(value) and value >= 0, "contact path")
        require(0 <= data["intervals"] <= max(0, data["samples"] - 1), "contact interval count")
        if data["intervals"] == 0:
            warnings.append(stage + ".unobserved")
        elif value > LIMITS[stage + "_tangent_m"]:
            warnings.append(stage + ".tangent_m")
    if task in ("bin", "redcan"):
        require(a["late"]["observed"] > 0, "missing release span")
        if a["late"]["robot_ticks"]:
            warnings.append("late_robot_contact")
    return warnings


def measure(m, row, x):
    task = row["task"]
    payload, origin = PICKUPS[task]
    if row.get("lane") == "trash":
        origin = "world"
    obj = m.body(payload).id
    supports = {"pickup": m.body(origin).id}
    if task == "redcan":
        supports["deposit"] = m.body("orange_pad").id
    for idx in supports.values():
        require(m.body_weldid[idx] == 0, "support must be static")
    handroot = m.body("pelvis").id
    d = mj.MjData(m)
    n = len(x)
    require(x.shape == (n, m.nq) and np.isfinite(x).all(), "pose")
    points = {s: {} for s in supports}
    active = {s: np.zeros(n, bool) for s in supports}
    robot = np.zeros(n, bool)
    center = np.empty((n, 3))
    rot = np.empty((n, 3, 3))
    for t, q in enumerate(x):
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        center[t] = d.xpos[obj]
        rot[t] = d.xmat[obj].reshape(3, 3)
        found = {s: [] for s in supports}
        for c in d.contact:
            if c.dist > c.includemargin:
                continue
            i, j = m.geom_bodyid[c.geom]
            if i != obj and j != obj:
                continue
            other = i if j == obj else j
            if m.body_rootid[other] == handroot:
                robot[t] = True
            for key, idx in supports.items():
                if other == idx:
                    found[key].append((c.pos.copy(), c.frame[:3].copy()))
        for key, contacts in found.items():
            if contacts:
                active[key][t] = True
                points[key][t] = tuple(np.stack(z) for z in zip(*contacts))
    # End pickup at first 2cm rise with no support. Include placement only on destination.
    up = np.flatnonzero((center[:, 2] - center[0, 2] > 0.02) & ~active["pickup"])
    result = dict(scope="free", support=origin, lift=int(up[0]) if len(up) else None)
    stop = int(up[0]) if len(up) else n - 1
    if task == "soap":
        # Uprighting can pivot on the base. Cap total tangential travel over all
        # counter contact including the return, without insisting on free flight.
        stop = n - 1
        result["late"] = dict(observed=50, robot_ticks=int(robot[-50:].sum()))
    result["pickup"] = contact_motion(active["pickup"], points["pickup"], (center, rot), 0, stop)
    if task in ("bin", "redcan"):
        release = int(
            row["events"]["release"] if row.get("lane") == "trash" else row["release"] + 65
        )
        after = release + LIMITS["release_grace_ticks"]
        require(0 < stop < release < after < n, "release clock")
        late = np.flatnonzero(robot[after:]) + after
        result["late"] = dict(
            release=release,
            observed=n - after,
            robot_ticks=len(late),
            first=int(late[0]) if len(late) else None,
        )
        if task == "redcan":
            for key, begin, end in (("deposit", stop, release), ("withdraw", release, after)):
                result[key] = contact_motion(
                    active["deposit"], points["deposit"], (center, rot), begin, end
                )
    return result


def inspect(r):
    task = r["task"]
    if task in FIXTURES:
        return dict(scope="fixture")
    case = Path(r["path"]).parent
    root = case.parents[1]
    a = read(Path(r["path"]) / "replay.json")
    require(
        a["certified"]
        and a["exact"]
        and all(a["matched"].values())
        and a["integration_sha"] == r["integration"],
        "certificate",
    )
    for p, h in read(root / "contract.sha256").items():
        require(sha(root / p) == h, "contract")
    hashes = read(root / "hashes.json")
    for p in [case / "profile.json", case / "scene.xml"]:
        require(sha(p) == hashes[str(p)], "input")
    meta = read(case / "profile.json")
    require(meta["task"] == task and bool(meta.get("proxy")) == bool(r.get("proxy")), "task")
    with np.load(Path(r["path"]) / "frames.npz") as z:
        x = z["qpos"]
    require(digest(x) == a["trace_sha"] and len(x) == r["frames"] + 1, "trace")
    return measure(model(case), meta, x)


def signatures():
    return {
        k: sha(HERE / k)
        for k in [
            "training.json",
            "review_catalog.json",
            "motion_audit.json",
            "tools/contact_quality.py",
        ]
    }


def build():
    start = now()
    sig = signatures()
    base = PrecisionFrames()
    train = read(HERE / "training.json")["train"]
    review = read(HERE / "review_catalog.json")
    audit = read(HERE / "motion_audit.json")
    require(sig["review_catalog.json"] == audit["review_sha"], "stale review")
    eligible = {r["integration"] for r in base.rows}
    rows = []
    for r, v in zip(
        train + review["new"] + review["duplicates"], audit["train"] + audit["review"], strict=True
    ):
        require(
            v["integration"] == r["integration"]
            and v["task"] == r["task"]
            and bool(r.get("proxy")) == v["proxy"],
            "motion proof",
        )
        result = inspect(r)
        flags = issues(r["task"], result)
        rows.append(
            dict(
                experiment=r["experiment_id"],
                source_id=r["source_id"],
                integration=r["integration"],
                task=r["task"],
                proxy=v["proxy"],
                motion_flags=v["flags"],
                contact=result,
                flags=flags,
                keep=r["integration"] in eligible and not flags and not v["proxy"],
            )
        )
    require(sig == signatures(), "source changed during audit")
    report = dict(start=start, end=now(), physics_steps=0, signatures=sig, limits=LIMITS, rows=rows)
    with tempfile.NamedTemporaryFile(mode="w", dir=HERE, delete=False) as f:
        json.dump(report, f, indent=2, allow_nan=False)
    os.replace(f.name, REPORT)
    print("contact audit", len(rows), "kept", sum(r["keep"] for r in rows))


class ContactFrames(PrecisionFrames):
    def __init__(self):
        super().__init__()
        report = read(REPORT)
        require(
            report["signatures"] == signatures() and report["limits"] == LIMITS,
            "stale contact audit",
        )
        audit = read(HERE / "motion_audit.json")
        require(
            audit["review_sha"] == report["signatures"]["review_catalog.json"], "changed review"
        )
        for v, proof in zip(report["rows"], audit["train"] + audit["review"], strict=True):
            require(
                all(
                    v[k] == proof[k]
                    for k in ("integration", "experiment", "source_id", "task", "proxy")
                )
                and v["motion_flags"] == proof["flags"]
                and v["flags"] == issues(v["task"], v["contact"])
                and v["keep"] == (not v["proxy"] and not v["motion_flags"] and not v["flags"]),
                "contact row mismatch",
            )
        keyed = {r["integration"]: r for r in report["rows"]}
        require(len(keyed) == len(report["rows"]), "duplicate proof")
        rows, inputs = [], []
        count = 0
        for r, data in zip(self.rows, self.inputs, strict=True):
            v = keyed[r["integration"]]
            flags = issues(r["task"], v["contact"])
            require(
                not v["proxy"]
                and not v["motion_flags"]
                and v["task"] == r["task"]
                and v["flags"] == flags
                and v["keep"] == (not flags),
                "contact proof",
            )
            if flags:
                continue
            rows.append(dict(r, start=count, stop=count + r["frames"]))
            count += r["frames"]
            inputs.append(data)
        require(
            rows and len(rows) == sum(v["keep"] for v in report["rows"]), "empty or mixed split"
        )
        validate(rows, count)
        self.rows, self.inputs, self.ends = rows, inputs, [r["stop"] for r in rows]


if __name__ == "__main__":
    build()
