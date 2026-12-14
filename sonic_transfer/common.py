import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ.get("SONIC_WORKSPACE", Path(__file__).resolve().parents[2])).resolve()
H = Path(os.environ.get("CAP_SIM_HUMANO_ROOT", Path.home() / "HUMANO")).resolve()
S = Path(os.environ.get("SIMPLE_ROOT", ROOT.parent / "Psi0/third_party/SIMPLE")).resolve()
R = H / "data/robots/g1_sonic/g1_29dof_with_hand.xml"
BASELINE = ROOT / "experiments/2026-12/13/20261213_1317_simple_left_clearance"
PRE = 65
CALIBRATION_TAIL = 50
TAIL = 150
TZ = ZoneInfo("Asia/Shanghai")


def paired(parts):
    return tuple(f"{side}_{part}_joint" for side in ("left", "right") for part in parts.split())


BODY = (
    paired("hip_pitch hip_roll hip_yaw knee ankle_pitch ankle_roll")
    + ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
    + paired("shoulder_pitch shoulder_roll shoulder_yaw elbow wrist_roll wrist_pitch wrist_yaw")
)
HAND = paired(
    "hand_thumb_0 hand_thumb_1 hand_thumb_2 hand_index_0 hand_index_1 hand_middle_0 hand_middle_1"
)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def now():
    return datetime.datetime.now(TZ).isoformat(timespec="milliseconds")


def norm(x):
    return np.linalg.norm(x, axis=-1)


def nth(x, p=95):
    return float(np.percentile(x, p))


NET = H / "third_party/gear_sonic_deploy"
ENC = "policy/release/model_encoder.onnx"
DEC = "policy/release/model_decoder.onnx"
PLAN = "planner/target_vel/V2/planner_sonic.onnx"
CONFIG = NET / "policy/release/observation_config.yaml"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def save(p, v):
    Path(p).write_text(
        json.dumps(v, ensure_ascii=False, indent=1, allow_nan=False, default=lambda x: x.tolist())
    )


def yaw(q):
    return rot(q).as_euler("ZYX")[..., 0]


def stats(x):
    x = np.asarray(x)
    return dict(
        rms=float(np.mean(x * x) ** 0.5),
        p95=float(np.percentile(abs(x), 95)),
        maximum=float(np.max(abs(x))),
        end=float(x[-1]),
    )


def indices(m, names):
    return np.array([m.joint(k).qposadr[0] for k in names])


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def rot(q):
    return Rotation.from_quat(np.roll(q, -1, axis=-1))
