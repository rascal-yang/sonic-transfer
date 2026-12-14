from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from warehouse import HANDLE, LEAF, JOINT, model, read
from sonic_transfer.common import HAND, indices, require, digest
import numpy as np, mujoco as mj


def inspect(p):
    c = p.parent
    m = model(c)
    a = read(p / "replay.json")
    x = np.load(p / "frames.npz")["qpos"]
    require(digest(x) == a["trace_sha"], "states")
    cmd = np.load(p / "commands.npz")["hands"][:, 7:]
    z = np.load(c / "reference.npz")
    actual = x[:-1, indices(m, HAND)[7:]]
    src = z["measured"][:, 7:]
    print(c.name, "length", len(x), "touch", a["warehouse"]["handle_first"])
    d = mj.MjData(m)
    j = m.joint(JOINT).qposadr[0]
    g = {m.geom(HANDLE).id, m.geom("I06_handle_base_contact").id}
    L = m.body(LEAF).id
    for i in range(65, a["warehouse"]["crossed"]):
        d.qpos[:] = x[i]
        mj.mj_fwdPosition(m, d)
        parts = set()
        for ct in d.contact:
            u, v = ct.geom
            if m.geom_bodyid[u] == L:
                u, v = v, u
            if m.geom_bodyid[v] == L and ct.dist <= ct.includemargin:
                name = m.body(m.geom_bodyid[u]).name.replace("right_hand_", "").replace("_link", "")
                parts.add(("*" if v in g else "-") + name)
        if i % 25 == 0 or i % 5 == 0 and parts:
            print(
                i,
                round(x[i, j], 2),
                *(np.round(y[[3, 5]], 2) for y in [cmd[i], src[i - 65], actual[i]]),
                " ".join(sorted(parts)),
            )


if __name__ == "__main__":
    for p in sys.argv[1:]:
        inspect(Path(p))
