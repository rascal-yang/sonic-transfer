"""Bilateral wrist correction for the final squeeze on a carton. No motor overrides."""

import numpy as np
from sonic_transfer.common import ROOT, read, require, digest, sha
from sonic_transfer.source import model
from clearance import vertical
from adapters import landmarks

base_dir = ROOT / "experiments/2026-12/14/20261214_0040_humano_replay"


def narrow(m, body, hands, cm):
    require(cm in (1, 2, 3, 4, 5, 6), "carton correction")
    n = len(body)
    pts = landmarks(m, body[:-1], hands)[:, :, 1:3, :].mean(2)
    height = pts[:, :, 2].mean(1)
    span = pts[:, 1, 1] - pts[:, 0, 1]
    low = np.flatnonzero((height < 0.98) & (span < 0.50) & (np.arange(len(pts)) >= 65))
    require(len(low) > 10 and height[-1] > 1.1, "no final lift")
    last = int(low[-1])
    knots = {
        s: [(0, 0), (last - 58, 0), (last - 18, sign * cm * 0.01), (n - 1, sign * cm * 0.01)]
        for s, sign in [("left", 1), ("right", -1)]
    }
    out, audit = vertical(m, body, knots, direction=np.array([0.0, 1.0, 0.0]))
    require(
        np.array_equal(out[: last - 57], body[: last - 57])
        and np.array_equal(out[:, :22], body[:, :22]),
        "arm correction scope",
    )
    return out, dict(last_low=last, span_m=float(span[last]), ik=audit)


if __name__ == "__main__":
    for c in sorted((base_dir / "cases").iterdir()):
        with np.load(c / "input.npz") as z:
            m = model(c)
            for cm in (1, 2, 3, 4):
                b, a = narrow(m, z["body"], z["hands"], cm)
                print(
                    c.name,
                    cm,
                    a["last_low"],
                    round(a["span_m"], 3),
                    np.round(
                        [row["peak_errors_m_rad_and_delta_rad"] for row in a["ik"].values()], 4
                    ).flatten(),
                )
