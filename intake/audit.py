"""Read-only source review + offline ONNX diagnostic. No rollouts or training data."""

from pathlib import Path
import csv, json
import numpy as np
import pyarrow.parquet as pq
import mujoco as mj
from sonic_transfer.common import BODY, HAND, R, NET, ENC, DEC, sha, now, norm, rot, require
from sonic_transfer.source import feet, yaw
from sonic_transfer.encoding import Encoder
from sonic_transfer.quality import LIMITS

root = Path(__file__).resolve().parent
manifest = (
    "https://github.com/HumanoidDojo/HumanoidDojo-Benchmark/blob/main/portable/xr1_h01/release.json"
)
release = {
    ENC: "013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3",
    DEC: "c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed",
}


def review(d, m, e):
    dojo = d.name != "trash"
    repo = "HumanoidLab_HumanoidDojo" if dojo else "G1_Dex3_Trash_LocoManipulation"
    meta = json.loads((root / (repo + ".json")).read_text())
    info = json.loads((d / "info.json").read_text())
    f = d / "episode_000000.parquet"
    t = pq.read_table(f)
    n = len(t)

    def col(k):
        return np.stack(t[k].to_numpy())

    def select(k, joints):
        names = info["features"][k]["names"]
        return col(k)[:, [names.index(j) for j in joints]]

    require(
        info["fps"] == 50
        and (col("frame_index") == np.arange(n)).all()
        and (col("episode_index") == 0).all(),
        d,
    )
    time = col("timestamp")
    dt = np.diff(time.astype(float))
    require((dt > 0).all(), d)
    j = select("observation.state", BODY).astype(float)
    hand = select("observation.state", HAND)
    if dojo:
        ep = json.loads((d / "episodes.jsonl").read_text().splitlines()[0])
        require(ep["episode_index"] == 0 and ep["length"] == n, d)
        task = ep["tasks"][0]
        h = select("action", HAND)
        z = select("action", [f"motion_token_{k}" for k in range(64)])
        g = select("observation.state", ["gravity_" + k for k in "xyz"])
        a = g / norm(g)[:, None]
        angles = np.c_[
            np.arctan2(-a[:, 1], -a[:, 2]), np.arcsin(a[:, 0]), np.unwrap(yaw(feet(m, j)[:, 3:7]))
        ]
    else:
        task = "Trash loco-manipulation"
        z = col("action.motion_token")
        h = np.hstack(
            [
                col("teleop." + s + "_hand_joints")[:, [0, 1, 2, 5, 6, 3, 4]]
                for s in ("left", "right")
            ]
        )
        g = col("observation.projected_gravity")
        angles = rot(col("observation.root_orientation")).as_euler("xyz")
    require(
        z.shape == (n, 64)
        and h.shape == (n, 14)
        and np.isfinite(np.c_[z, j, g, h, hand, angles]).all(),
        d,
    )
    b = feet(m, j, angles)
    err = norm(rot(b[:, 3:7]).inv().apply([0, 0, -1]) - g)
    speed = np.max(np.abs(np.diff(j, axis=0)), axis=1) * 50
    peak, p95 = speed.max(), np.percentile(speed, 95)
    ix = np.linspace(0, n - 2, 9, dtype=int)
    generated = np.stack([e.encode(b, i, b[i, 3:7])[0] for i in ix])
    return dict(
        sample=d.name,
        task=task,
        frames=n,
        peak=round(peak, 4),
        p95=round(p95, 4),
        speed_review=int(peak > LIMITS["body_speed_peak"] or p95 > LIMITS["body_speed_p95"]),
        max_dt_error_s=float(np.max(abs(dt - 0.02))),
        gravity_error_max=err.max(),
        tokens64=len(z),
        hand14=len(h),
        offline_encodings=len(ix),
        same_token_bytes=sum(p.tobytes() == q.tobytes() for p, q in zip(z[ix], generated)),
        sha256=sha(f),
        repo=meta["id"],
        revision=meta["sha"],
    )


def main():
    start = now()
    require({k: sha(NET / k) for k in release} == release, "model mismatch")
    e = Encoder(NET / ENC)
    m = mj.MjModel.from_xml_path(str(R))
    rows = []
    for d in sorted((root / "dojo").glob("??[0-9]")) + [root / "trash"]:
        print(d, flush=True)
        rows.append(review(d, m, e))
    require(len(rows) == 41, "incomplete")
    with (root / "audit.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (root / "audit.json").write_text(
        json.dumps(
            dict(
                start=start,
                end=now(),
                script=sha(__file__),
                output=sha(root / "audit.csv"),
                comparison=manifest,
                models=release,
                encoder=e.evidence,
                source_token_copy=0,
                source_token_mix=0,
                description="Episode 0 only. Estimated Dojo heading from feet, tilt from gravity. No object, physics, replay, or task verdict. Nine diagnostic samples each.",
                speed_limits={k: v for k, v in LIMITS.items() if k.startswith("body_speed")},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
