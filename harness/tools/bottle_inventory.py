"""Independently inventory upright pickup meshes before applying existing normalization checks."""

from pathlib import Path
import sys, json
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "assets/graillib"))
from pxr import Usd, UsdGeom

base = Path(__file__).resolve().parents[1] / "assets/grail"


def measure(d):
    stage = Usd.Stage.Open(str(d / "object_usd.usd"), load=Usd.Stage.LoadNone)
    mesh = UsdGeom.Mesh.Get(stage, "/model/geometry/mesh")
    v = np.asarray(mesh.GetPointsAttr().Get())
    dims = sorted(np.ptp(v, axis=0).tolist())
    assert np.isfinite(dims).all()
    return dims


if __name__ == "__main__":
    out = {}
    for d in sorted(base.iterdir()):
        if (d / "lineage.json").exists():
            try:
                out[d.name] = measure(d)
            except Exception as exc:
                print(d.name, str(exc))
    (base.parent / "bottle_dims.json").write_text(json.dumps(out, indent=1))
    print(len(out), len(set(x.split("__")[0] for x in out)))
