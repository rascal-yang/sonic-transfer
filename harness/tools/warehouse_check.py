import sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from warehouse import build, model, mj, np
from sonic_transfer.simulation import robot_overlap

for ep in map(int, sys.argv[1:]):
    with tempfile.TemporaryDirectory() as dr:
        d = Path(dr)
        row, q, b, h = build(d, ep)
        m = model(d)
        s = mj.MjData(m)
        s.qpos[:] = q
        mj.mj_forward(m, s)
        a = row["alignment"]
        print(
            ep,
            a["source_tick"],
            a["degrees"],
            np.round(a["xy"], 3),
            np.round(a["end"], 3),
            robot_overlap(m, s),
            m.ngeom,
        )
