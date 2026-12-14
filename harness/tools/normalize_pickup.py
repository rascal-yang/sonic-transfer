"""Read pinned numerical joblib arrays. Reject custom classes, object arrays, and unknown layouts."""

from pathlib import Path
import sys, json, hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from joblib.numpy_pickle import NumpyUnpickler, NumpyArrayWrapper
from pxr import Usd, UsdGeom


class Plain(NumpyArrayWrapper):
    def read(self, *args, **kwargs):
        if (
            self.dtype.hasobject
            or self.dtype.kind not in "fiu"
            or self.subclass != np.ndarray
            or np.prod(self.shape, dtype=object) > 10_000_000
        ):
            raise ValueError("not a plain array")
        return super().read(*args, **kwargs)


class Arrays(NumpyUnpickler):
    def find_class(self, module, name):
        return {
            ("joblib.numpy_pickle", "NumpyArrayWrapper"): Plain,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
        }[(module, name)]


def load(p):
    with p.open("rb") as f:
        return Arrays(str(p), f, True).load()


def process(d, *, verify=False):
    provenance = json.loads((d / "lineage.json").read_text())
    for key, v in provenance.items():
        path = d / (key + (".usd" if key == "object_usd" else ".pkl"))
        if hashlib.sha256(path.read_bytes()).hexdigest() != v["sha256"]:
            raise ValueError("raw drift")
    rb = load(d / "robot.pkl")
    ob = load(d / "objects.pkl")
    meta = load(d / "meta.pkl")
    if len(rb) != 1 or rb.keys() != ob.keys():
        raise ValueError("unpaired")
    b = next(iter(rb.values()))
    o = next(iter(ob.values()))
    stage = Usd.Stage.Open(str(d / "object_usd.usd"), load=Usd.Stage.LoadNone)
    mesh = UsdGeom.Mesh.Get(stage, "/model/geometry/mesh")
    verts = np.asarray(mesh.GetPointsAttr().Get())
    if UsdGeom.GetStageMetersPerUnit(stage) != 1 or not np.allclose(
        np.array(UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(Usd.TimeCode.Default())),
        np.eye(4),
    ):
        raise ValueError("mesh transform")
    fields = {
        k: b[k]
        for k in [
            "fps",
            "dof",
            "root_trans_offset",
            "root_rot",
            "pose_aa",
            "hand_dof_pos",
            "hand_action_left",
            "hand_action_right",
        ]
    }
    if (
        o["fps"] != b["fps"]
        or len(o["root_pos"]) != len(b["dof"])
        or not np.allclose(meta["table_quat"], [0, 0, 0, 1])
    ):
        raise ValueError("unmatched")
    print(
        d.name,
        len(b["dof"]),
        meta["table_size"],
        verts.shape,
        np.round(verts.ptp(0) if hasattr(verts, "ptp") else np.ptp(verts, 0), 3),
    )
    # The exporter uses XYZW for robot and table, but WXYZ for objects.
    rot = Rotation.from_quat(np.roll(o["root_quat"][:, 0], -1, axis=1))
    axis = int(np.argmax(np.ptp(verts, 0)))
    dimensions = {
        "alcohol_0": [0.066, 0.066, 0.229],
        "alcohol_7": [0.063, 0.084, 0.189],
        "bottled_water_1": [0.066, 0.066, 0.232],
        "beer_6": [0.063, 0.063, 0.251],
        "alcohol_11": [0.0688, 0.0688, 0.2114],
        "beer_9": [0.0665, 0.0665, 0.2262],
        "bottled_water_2": [0.0708, 0.0708, 0.1995],
    }
    if axis not in [1, 2] or not np.allclose(
        np.sort(np.ptp(verts, 0)), dimensions[d.name.split("__")[0]], atol=0.002
    ):
        raise ValueError("unsupported mesh")
    basis = Rotation.from_euler("x", np.pi / 2 if axis == 1 else 0.0)
    vertices = basis.apply(verts)
    corrected = rot * basis.inv()
    for j in range(len(rot)):
        if not np.allclose(rot[j].apply(verts), corrected[j].apply(vertices), atol=1e-9, rtol=0):
            raise ValueError("coordinate change")
    clearance = (
        rot[0].apply(verts)[:, 2].min()
        + o["root_pos"][0, 0, 2]
        - meta["table_pos"][2]
        - 0.5 * meta["table_size"][2]
    )
    geometry = dict(
        clearance_m=float(clearance),
        up=float(corrected[0].as_matrix()[2, 2]),
        dimensions_m=np.ptp(verts, 0).tolist(),
    )
    if abs(clearance) > 1e-4 or geometry["up"] < 0.99:
        if verify and not (d / "source.npz").exists():
            return dict(**geometry, status="excluded", reason="source table contact")
        raise ValueError("source table contact")
    dest = d / "source.npz"
    arrays = dict(
        **fields,
        table_pos=meta["table_pos"],
        table_size=meta["table_size"],
        obj=o["root_pos"][:, 0],
        quat=corrected.as_quat(),
        vertices=vertices,
        clearance=clearance,
        raw_long_axis=axis,
    )
    if dest.exists():
        if not verify:
            raise FileExistsError(dest)
        with np.load(dest) as z:
            if set(z.files) != set(arrays) or not all(
                np.array_equal(z[k], v) for k, v in arrays.items()
            ):
                raise ValueError("normalization drift")
    else:
        with dest.open("xb") as f:
            np.savez_compressed(f, **arrays)
    return dict(
        **geometry, status="ready", source_sha=hashlib.sha256(dest.read_bytes()).hexdigest()
    )


if __name__ == "__main__":
    for k in sys.argv[1:]:
        process(Path(k))
