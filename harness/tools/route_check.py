import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from route import *
from sonic_transfer.common import BODY, R
import mujoco as mj

body = np.load(Path(sys.argv[1]) / "input.npz")["body"]
m = mj.MjModel.from_xml_path(str(R))
lo, hi = np.array([m.joint(n).range for n in BODY[:12]]).T
for factor in [0.85, 1.15]:
    b, log = plan(body, factor)
    q = b[:, 7:19]
    print(max((lo - q).max(), (q - hi).max()), "bounds")
    print({k: v for k, v in log.items() if k != "plan"})
    for v in log["plan"][::6]:
        print(v["tick"], v["mode"], v["velocity"].round(2), v["xy"].round(2), v["goal"].round(2))
