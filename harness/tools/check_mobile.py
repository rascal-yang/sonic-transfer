from stance_path import *
from mobile import Mobile, config
from sonic_transfer.source import model
from sonic_transfer.common import indices, BODY, digest, ENC, NET
from sonic_transfer.encoding import Encoder

p = ROOT / "experiments/2026-12/13/20261213_2130_humano_replay/cases/hiw_8-11-lift-g78"
b = np.load(p / "input.npz")["body"]
m = model(p)
d = mj.MjData(m)
enc = Encoder(NET / ENC)
for g in (1.15, 1.75):
    policy = Mobile(m, b, config(g))
    z = []
    for i in range(270, len(b) - 1):
        d.qpos[:7] = b[i, :7]
        d.qpos[indices(m, BODY)] = b[i, 7:]
        token, e = policy.encode(i, d, enc)
        z.append(token)
    print(g, policy.loaded, digest(policy.local), np.max(np.abs(z)), len(policy.calls))
