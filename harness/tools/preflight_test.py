import os, sys

sys.path.insert(0, os.getcwd())
from contact_review import *
from sonic_transfer.common import ROOT, read
from sonic_transfer.source import model

f = ROOT / "experiments/2026-12/13/20261213_2037_humano_replay/cases/grail_alcohol_0__000"
z = np.load(f / "input.npz")
m = model(f)
for a in preflight(m, read(f / "profile.json"), z["initial"], z["body"], z["hands"])["reference"]:
    print(
        a["source"],
        np.round(a["center"], 3),
        np.round(a["axis"], 3),
        np.round(a["target"] - a["hand_ref"], 2),
        round(abs(a["bias_compensation_rad"]).max(), 4),
        round(a["max_penetration_m"], 4),
    )
