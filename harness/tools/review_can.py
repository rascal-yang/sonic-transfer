"""Recheck MP reference alignment and geometry without advancing dynamics."""

import numpy as np
import mujoco as mj
from sonic_transfer.common import require, read


def review(p, m, x, pose, h, a, meta):
    from tools.precision import features, aggregate, flags

    metrics = aggregate(features(m, pose, h, x[65 : 65 + len(pose)]))
    issues = flags(metrics)
    verified = meta.get("lane") == "mp_can"
    out = dict(strict_flags=issues, reencoded=verified, integration=a["integration_sha"])
    if not verified:
        return out
    proof = a["can_audit"]
    source = read(p / "result.json")
    require(
        a["matched"]["can_audit"]
        and a["matched"]["can_fidelity"]
        and a["can_fidelity"] == dict(metrics=metrics, flags=issues) == source["can_fidelity"]
        and proof == source["can_audit"]
        and proof["native"]
        and proof["no_left_target"]
        and proof["terminal_simultaneous"]
        and 40 <= proof["last_50_simultaneous"] <= 50
        and proof["settle"] == a["settle"]
        and not issues,
        "MP certification",
    )
    start = np.array(meta["initial"])
    start[50:52] += read(p / "plan.json")["offset"]
    require(np.array_equal(x[0], start) and len(x) == len(pose) + 216, "MP initial or span")
    d = mj.MjData(m)
    target = m.body("target").id
    opposed = []
    other = set()
    for q in x[-50:]:
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        touches = set()
        for c in d.contact:
            u, v = m.geom_bodyid[c.geom]
            if v == target:
                u, v = v, u
            if u == target and c.dist <= c.includemargin:
                touches.add(m.body(v).name)
        opposed.append(
            any(t.startswith("right_hand_thumb") for t in touches)
            and any(t.startswith(("right_hand_index", "right_hand_middle")) for t in touches)
        )
        other.update(
            t for t in touches if not t.startswith(("right_hand_", "right_wrist_yaw_link"))
        )
    low = float(x[-100:, 52].min() - x[1, 52])
    require(abs(low - proof["settle"]["min_final_2s_m"]) < 1e-10, "MP held height")
    out.update(
        force=proof,
        geometry_ticks=sum(opposed),
        terminal=opposed[-1],
        other=sorted(other),
        min_lift=low,
    )
    return out
