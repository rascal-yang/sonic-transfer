"""SONIC1.0 full-body mode0 encoder. Actual quaternion is mandatory at execution.
Offline calls with nominal source-root orientation are diagnostics, not replay proof.
"""

import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ENCODER_SHA = "013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3"


def encoder_observation(body, current_index, actual_quat, order):
    b = np.asarray(body, float)
    q = np.asarray(actual_quat, float)
    order = np.asarray(order)
    if b.ndim != 2 or b.shape[1] != 36 or len(b) < 2 or not np.isfinite(b).all():
        raise ValueError("Expected initial and at least one poststate body frame")
    if type(current_index) not in (int, np.int64, np.int32) or not 0 <= current_index < len(b) - 1:
        raise ValueError("Action index outside reference")
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > 1e-5:
        raise ValueError("Actual quaternion must be normalized wxyz")
    if (
        order.shape != (29,)
        or not np.issubdtype(order.dtype, np.integer)
        or sorted(order.tolist()) != list(range(29))
    ):
        raise ValueError("Invalid bodyjoint permutation")
    if np.max(abs(np.linalg.norm(b[:, 3:7], axis=1) - 1)) > 1e-5:
        raise ValueError("Invalid reference quaternion")
    indices = np.clip(current_index + 5 * np.arange(10), 0, len(b) - 1)
    future = np.clip(current_index + 5 * np.arange(10) + 0.5, 0, len(b) - 1)

    def sample(ix):
        result = np.stack([np.interp(ix, np.arange(len(b)), b[:, j]) for j in range(36)], axis=-1)
        # Slerp all time samples consistently; quaternion sign flips do not change poses.
        result[:, 3:7] = np.roll(
            Slerp(np.arange(len(b)), Rotation.from_quat(np.roll(b[:, 3:7], -1, axis=1)))(
                ix
            ).as_quat(),
            1,
            axis=1,
        )
        return result

    ref = sample(indices)
    nxt = sample(future)
    actual = Rotation.from_quat(np.roll(q, -1))
    relative = actual.inv() * Rotation.from_quat(np.roll(ref[:, 3:7], -1, axis=1))
    e = np.zeros(1762, np.float32)
    e[4:294] = ref[:, 7:36][:, order].reshape(-1)
    e[294:584] = ((nxt[:, 7:36] - ref[:, 7:36]) / 0.01)[:, order].reshape(-1)
    # Official mode0 required_observations excludes rootheight/singleanchor; remain zero.
    e[601:661] = relative.as_matrix()[:, :, :2].reshape(-1)
    return e


class Encoder:
    def __init__(self, model_path):
        import onnxruntime as ort

        model_path = Path(model_path)
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if digest != ENCODER_SHA:
            raise ValueError("SONIC1.0 encoder hash mismatch")
        from humano.mt.sonic.policy_parameters import mujoco_to_isaaclab

        self.order = mujoco_to_isaaclab.copy()
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        opt.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), sess_options=opt, providers=["CPUExecutionProvider"]
        )
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("Unexpected actual provider")
        self.evidence = dict(
            path=str(model_path.resolve()),
            sha256=digest,
            providers=self.session.get_providers(),
            mode=0,
            physics_steps=0,
        )

    def encode(self, body, index, actual_quat):
        obs = encoder_observation(body, index, actual_quat, self.order)
        z = self.session.run(None, {self.session.get_inputs()[0].name: obs[None]})[0][0]
        if z.shape != (64,) or not np.isfinite(z).all():
            raise ValueError("Invalid SONIC latent")
        return z.copy(), obs
