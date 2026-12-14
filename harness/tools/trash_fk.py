from stance_path import *
from sonic_transfer.source import model
from sonic_transfer.common import BODY, HAND, indices
from adapters import landmarks
from clearance import vertical
from hiw_intake import inspect

p = ROOT / "experiments/2026-12/13/20261213_2051_humano_replay/cases/sample_trash_wbc"
m = model(p)
z = np.load(p / "input.npz")
b = z["body"]
h = z["hands"]
print("arms", b[565, 22:29].round(3))
for cm in [0.05, 0.09, 0.13]:
    out, a = vertical(
        m,
        b,
        dict(
            left=[(0, 0), (504, 0), (556, -cm), (600, -cm), (663, 0), (len(b) - 1, 0)],
            right=[(0, 0), (50, 0.00001), (100, 0), (len(b) - 1, 0)],
        ),
    )
    print(cm, a["left"]["peak_errors_m_rad_and_delta_rad"], out[565, 22:29].round(3))
    for i in [525, 555, 565, 575, 590]:
        fk = landmarks(m, np.stack([b[i], out[i]]), np.stack([h[i], h[i]]))
        print(i, (fk[1, 0, 0] - fk[0, 0, 0]).round(3), fk[1, 0, 1:].mean(0).round(3))
print("limits")
for name in BODY:
    print(name, m.joint(name).range.round(3))
