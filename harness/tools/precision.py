"""Optional local-arm fidelity screen. Never imports a review-only recording into training."""

from pathlib import Path
import tempfile, json, sys, os

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, mujoco as mj
import pyarrow.parquet as pq
from tools.dataset import TrainingFrames, validate
from tools.training import reference, frozen, check, here, loco_hands
from sonic_transfer.common import BODY, HAND, indices, digest, norm, stats, read, sha, require, now
from sonic_transfer.source import model

LIMITS = {
    "wrist_m": dict(p95=0.08, maximum=0.16),
    "rotation_deg": dict(p95=25.0, maximum=45.0),
    "arm_rad": dict(p95=0.20),
    "hand_rad": dict(p95=0.40),
}
SIDES = ("left", "right")


def angle_deg(A, B):
    return np.degrees(np.arccos(np.clip((np.sum(A * B, axis=(-2, -1)) - 1) * 0.5, -1, 1)))


def wrists(m, poses):
    ids = [m.body(k + "_wrist_yaw_link").id for k in SIDES]
    root = m.body("pelvis").id
    d = mj.MjData(m)
    b = indices(m, BODY)
    xyz = np.empty((len(poses), 2, 3))
    orientation = np.empty((len(poses), 2, 3, 3))
    for i, v in enumerate(poses):
        d.qpos[:7] = v[:7]
        d.qpos[b] = v[7:]
        mj.mj_kinematics(m, d)
        R = d.xmat[root].reshape(3, 3)
        xyz[i] = (d.xpos[ids] - d.xpos[root]) @ R
        orientation[i] = R.T @ d.xmat[ids].reshape(2, 3, 3)
    return xyz, orientation


def features(m, source, measured, x):
    require(len(source) == len(x) and len(measured) in (0, len(x)) and len(x) > 0, "source span")
    actual = np.c_[x[:, :7], x[:, indices(m, BODY)]]
    p, W = wrists(m, source)
    q, R = wrists(m, actual)
    v = dict(wrist_m=norm(p - q), rotation_deg=angle_deg(W, R))
    v["arm_rad"] = np.sqrt(
        np.mean((actual[:, -14:] - source[:, -14:]).reshape(-1, 2, 7) ** 2, axis=2)
    )
    if len(measured):
        v["hand_rad"] = np.sqrt(
            np.mean((x[:, indices(m, HAND)] - measured).reshape(-1, 2, 7) ** 2, axis=2)
        )
    require(
        all(np.isfinite(a).all() and a.shape == (len(source), 2) for a in v.values()), "metrics"
    )
    return v


def aggregate(v):
    return {
        name: {
            side: dict(**stats(a[:, j]), peak_frame=int(np.argmax(a[:, j])) + 65)
            for j, side in enumerate(SIDES)
        }
        for name, a in v.items()
    }


def flags(scores, proxy=False):
    issues = ["review_only"] if proxy else []
    for name, thresholds in LIMITS.items():
        if name not in scores:
            issues.append(name + ".unavailable")
            continue
        for side in SIDES:
            for k, bound in thresholds.items():
                actual = scores[name][side][k]
                require(np.isfinite(actual) and actual >= 0, "invalid score")
                if actual > bound:
                    issues.append(".".join((name, side, k)))
    return issues


BOTTLE_LIMITS = {"max_height_error_m": 0.05, "max_axis_error_rad": float(np.deg2rad(15))}


def bottle_flags(r):
    if r["task"] != "bottle":
        return []
    out = []
    for key, limit in BOTTLE_LIMITS.items():
        value = r["bottle"][key]
        require(np.isfinite(value) and value >= 0, "object error unavailable")
        if value > limit:
            out.append("bottle." + key)
    return out


def bottle_motion(r, meta, m, x, hashes):
    from sonic_transfer.common import rot
    from scipy.spatial.transform import Rotation

    path = Path(meta["grail_data"])
    check(path, hashes)
    i = m.joint("payload_free").qposadr[0]
    with np.load(path) as z:
        source = z["obj"]
        axis = Rotation.from_quat(z["quat"]).as_matrix()[:, :, 2]
        require(z["fps"] == 25 and len(source) * 2 - 1 == r["source_frames"], "object sampling")
    # Match native pre-control states, preserving the source time without phase fitting.
    obj = x[65 : 65 + r["source_frames"] : 2, i : i + 7]
    actual = rot(obj[:, 3:]).as_matrix()[:, :, 2]
    diff = obj[:, :3] - source
    reset = x[0, i : i + 3] - source[0]
    tail = x[-50:, i : i + 7]
    end_axis = rot(tail[:, 3:]).as_matrix()[:, :, 2]
    angle = np.arccos(np.clip(end_axis @ axis[-1], -1, 1))
    h = abs(tail[:, 2] - source[-1, 2])
    require(
        abs(h.max() - r["bottle"]["max_height_error_m"]) < 1e-8
        and abs(angle.max() - r["bottle"]["max_axis_error_rad"]) < 1e-8,
        "object tail drift",
    )
    return dict(
        native_frames=len(source),
        reset_m=reset.tolist(),
        absolute_m=stats(norm(diff)),
        relative_m=stats(norm(diff - reset)),
        height_m=stats(abs(diff[:, 2])),
        axis_deg=stats(np.degrees(np.arccos(np.clip(np.sum(axis * actual, axis=1), -1, 1)))),
        tail_axis_deg=float(np.degrees(angle.max())),
        tail_height_m=float(h.max()),
    )


def assess(r, proxy):
    p = Path(r["path"])
    case = p.parent
    meta = read(case / "profile.json")
    proof = read(p / "replay.json")
    require(
        bool(meta.get("proxy")) == proxy
        and bool(r.get("proxy")) == proxy
        and proof["certified"]
        and proof["exact"]
        and all(proof["matched"].values())
        and proof["integration_sha"] == r["integration"],
        "admission proof",
    )
    hashes = frozen(case.parents[1])
    for f in ("scene.xml", "profile.json"):
        check(case / f, hashes)
    raw, pose, h = reference(case, meta, hashes)
    if not len(h) and meta["source"] == "LocoManiLab":
        h = loco_hands(raw, pose)
    require(sha(raw) == (r["sha"] if proxy else r["source_sha256"]), "raw")
    if proxy:
        require(
            r["review"]["training_allowed"] is False and r["split"] == "review", "review partition"
        )
    root = Path(r["root"])
    parquet = root / r["dataset"] / f"data/chunk-000/episode_{r['episode']:06}.parquet"
    expected = (
        read(root / "verification.json")["files"][str(parquet.relative_to(root))]
        if proxy
        else r["parquet_sha256"]
    )
    require(sha(parquet) == expected, "parquet drift")
    with np.load(p / "frames.npz") as z:
        x = z["qpos"]
    q = np.stack(pq.read_table(parquet, columns=["sim.qpos"])["sim.qpos"].to_numpy())
    require(
        digest(x) == proof["trace_sha"]
        and len(x) == r["frames"] + 1
        and np.array_equal(x[:-1], q[:, : x.shape[1]])
        and len(pose) + 65 <= r["frames"],
        "recording",
    )
    m = model(case)
    v = features(m, pose, h, x[65 : 65 + len(pose)])
    baseline = (r["review"] if proxy else r)["deformation"]
    require(
        np.isclose(
            np.percentile(v["wrist_m"].max(1), 95),
            baseline["wrist_local_m"]["p95"],
            atol=1e-8,
            rtol=0,
        ),
        "frame alignment",
    )
    scores = aggregate(v)
    return dict(
        experiment=r["experiment_id"],
        source_id=r["source_id"],
        task=r["task"],
        source=r["source"],
        integration=r["integration"],
        frames=r["frames"],
        source_frames=len(pose),
        proxy=proxy,
        metrics=scores,
        bottle=bottle_motion(r, meta, m, x, hashes) if r["task"] == "bottle" else None,
        flags=flags(scores, proxy) + bottle_flags(r),
    )


def subset(rows, results):
    out = []
    start = 0
    for row, v in zip(rows, results, strict=True):
        require(
            not v["proxy"]
            and not row.get("proxy")
            and v["integration"] == row["integration"]
            and v["frames"] == row["frames"]
            and v["flags"] == flags(v["metrics"]) + bottle_flags(row),
            "mixed rows",
        )
        if v["flags"]:
            continue
        end = start + row["frames"]
        out.append(dict(row, start=start, stop=end))
        start = end
    require(len(out) > 0, "no eligible episode")
    validate(out, start)
    return out, start


def build():
    start = now()
    t = here / "training.json"
    p = here / "review_catalog.json"
    signatures = [sha(t), sha(p)]
    train = TrainingFrames(t)
    info = read(t)
    reviews = read(p)
    admitted = [assess(r, False) for r in train.rows]
    excluded = [assess(r, True) for r in reviews["new"] + reviews["duplicates"]]
    rows, frames = subset(train.rows, admitted)
    require(
        signatures == [sha(t), sha(p)] and train.rows == info["train"], "index changed during audit"
    )
    report = dict(
        start=start,
        end=now(),
        physics_steps=0,
        thresholds=LIMITS,
        bottle_limits=BOTTLE_LIMITS,
        implementation=sha(__file__),
        training_sha=signatures[0],
        review_sha=signatures[1],
        train=admitted,
        review=excluded,
        frames=frames,
    )
    with tempfile.NamedTemporaryFile(mode="w", dir=here, delete=False) as f:
        json.dump(report, f, allow_nan=False, indent=2)
    os.replace(f.name, here / "motion_audit.json")
    print("fidelity subset", len(rows), frames, "base", len(train.rows), "review", len(excluded))


class PrecisionFrames(TrainingFrames):
    """Always take rows from the validated base dataset. Only filter complete episodes."""

    def __init__(self):
        path = here / "training.json"
        report = read(here / "motion_audit.json")
        require(
            report["thresholds"] == LIMITS
            and report["bottle_limits"] == BOTTLE_LIMITS
            and report["implementation"] == sha(__file__)
            and report["training_sha"] == sha(path),
            "rebuild motion audit",
        )
        super().__init__(path)
        orig = {r["integration"]: x for r, x in zip(self.rows, self.inputs, strict=True)}
        self.rows, count = subset(self.rows, report["train"])
        self.ends = [r["stop"] for r in self.rows]
        self.inputs = [orig[r["integration"]] for r in self.rows]
        require(count == report["frames"] and sha(path) == report["training_sha"], "subset changed")


if __name__ == "__main__":
    build()
