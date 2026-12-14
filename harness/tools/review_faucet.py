"""Independent faucet inspection on the 50 Hz certified tape. No state integration."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import mujoco as mj
from sonic_transfer.common import digest, require, read
from sonic_transfer.source import model


def review(p, m, x, a):
    r = read(p.parent / "profile.json")
    require(
        r["lane"] == "simple_turn"
        and r["asset"] == "4"
        and r["source"] == "SIMPLE-Teleop"
        and len(x) == 1 + r["ticks"]
        and digest(x) == a["trace_sha"]
        and a["exact"]
        and a["matched"]["lever"]
        and a["lever"]["passed"],
        "lever certificate",
    )
    initial = np.array(r["initial"])
    delta = read(p / "plan.json")["offset"]
    initial[:2] += delta
    require(np.array_equal(x[0], initial), "only XY stance change")
    j = m.joint("articulate_joint_0")
    g = m.geom("link_0_collision").id
    require(m.geom_bodyid[g] == j.bodyid[0], "handle")
    angle = x[:, j.qposadr[0]]
    native = abs(angle[1:]) > 0.7
    require(
        angle[0] == 0
        and native[-15:].all()
        and native.sum() == a["native_frames"]
        and a["end"] == angle[-1]
        and a["lever"]["tail_speed"] <= 0.25,
        "native hold",
    )
    hand = np.zeros(len(x), bool)
    links = {}
    other = set()
    palm = set()
    d = mj.MjData(m)
    for i, q in enumerate(x):
        d.qpos[:] = q
        mj.mj_fwdPosition(m, d)
        for c in d.contact:
            if c.dist > c.includemargin or g not in c.geom:
                continue
            k = c.geom[0] if c.geom[1] == g else c.geom[1]
            name = m.body(m.geom_bodyid[k]).name
            if name.startswith("right_hand_"):
                links.setdefault(name, set()).add(i)
                hand[i] = True
            elif (
                name == "right_wrist_yaw_link"
                and m.geom_type[k] == mj.mjtGeom.mjGEOM_MESH
                and m.mesh(m.geom_dataid[k]).name == "right_hand_palm_link"
            ):
                palm.add(i)
            elif m.body_rootid[m.geom_bodyid[k]] == m.body("pelvis").id:
                other.add(name)
    active = hand[:-1] | hand[1:]
    travel = np.diff(angle) * np.sign(angle[-1])
    supported = float(travel[active].sum())
    first = int(np.argmax(native))
    require(
        a["lever"]["lever_ticks"] >= 2
        and 65 <= a["lever"]["first"] <= first
        and a["lever"]["pre_motion"] < 0.03,
        "lever phase",
    )
    flags = []
    if other or supported < 0.35 or not hand.any() or np.argmax(hand) < 65:
        flags.append("lever_geometry")
    return dict(
        integration=a["integration_sha"],
        reset_xy_m=delta,
        closure=r["closure"] + 65,
        sweep_cm=r.get("sweep_cm", 0),
        first_native=first,
        source_stop=r["ticks"] - r["tail"],
        lever=a["lever"],
        palm_ticks=len(palm),
        right_contacts={k: len(v) for k, v in links.items()},
        other_robot_links=sorted(other),
        turn_with_hand_rad=supported,
        min_abs_tail_rad=float(abs(angle[-15:]).min()),
        end_rad=float(angle[-1]),
        warnings=flags,
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        p = Path(arg)
        with np.load(p / "frames.npz") as z:
            print(review(p, model(p.parent), z["qpos"], read(p / "replay.json")))
