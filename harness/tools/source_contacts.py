from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contact_review import *
from sonic_transfer.source import model
from sonic_transfer.common import read


def inspect(case):
    m = model(case)
    row = read(case / "profile.json")
    z = np.load(row["grail_data"])
    d = mj.MjData(m)
    hits = {}
    for i in range(len(z["obj"])):
        q = template(m, z, i)
        d.qpos[:] = q
        mj.mj_forward(m, d)
        for c in d.contact:
            a, b = sorted(m.body(j).name for j in m.geom_bodyid[c.geom])
            if a in ("world", "payload") or b in ("world", "payload"):
                continue
            k = (a, b)
            if k not in hits or hits[k][0] > c.dist:
                hits[k] = (round(c.dist, 5), i)
    print(case.name, sorted(hits.items(), key=lambda x: x[1])[:4])


for root in sys.argv[1:]:
    for p in sorted(Path(root).glob("cases/grail*")):
        inspect(p)
