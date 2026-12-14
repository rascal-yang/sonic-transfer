import sys, os

sys.path.insert(0, os.getcwd())
from adapters import cases
from contact_review import preflight
from sonic_transfer.source import model
import tempfile, sys
from pathlib import Path

for name, fn, args in cases(sys.argv[1:]):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        row, q, b, h = fn(p, *args)
        m = model(p)
        print(name, row["source_end_axis"], row["source_clearance_m"])
        import mujoco as mj

        dt = mj.MjData(m)
        dt.qpos[:] = q
        mj.mj_forward(m, dt)
        print([(c.dist, [m.body(i).name for i in m.geom_bodyid[c.geom]]) for c in dt.contact])
        print(
            [
                (r["source"], round(r["max_penetration_m"], 4))
                for r in preflight(m, row, q, b, h)["reference"]
            ]
        )
