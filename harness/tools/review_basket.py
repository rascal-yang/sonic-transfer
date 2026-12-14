"""Additional publication check for R02. Initial local task gate remains separately reported."""

import numpy as np
from sonic_transfer.common import rot, require

LIMITS = dict(whole_deg=45.0, hold_deg=30.0)


def posture(m, x):
    i = m.joint("R08_free").qposadr[0]
    require(len(x) > 65 and np.isfinite(x).all(), "basket samples")
    up = rot(x[:, i + 3 : i + 7]).as_matrix()[:, 2, 2]
    tilt = np.rad2deg(np.arccos(np.clip(up, -1, 1)))
    out = dict(
        whole_deg=float(tilt.max()),
        hold_deg=float(tilt[-50:].max()),
        end_deg=float(tilt[-1]),
        over45=int((tilt > 45).sum()),
    )
    out["warnings"] = ["basket." + k for k, v in LIMITS.items() if out[k] > v]
    return out
