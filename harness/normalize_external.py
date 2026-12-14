"""Explicit conversion of real-world HIW channels. For GRAIL use tools/normalize_pickup.py."""

from pathlib import Path
import json
import numpy as np
from fetch_public import assets


def hiw():
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    import collections

    rows = collections.defaultdict(list)
    with (assets / "hiw.mcap").open("rb") as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()], validate_crcs=True)
        topics = [
            "/stamped/lowstate",
            "/stamped/dex1/left/state",
            "/stamped/dex1/right/state",
            "/lf/odommodestate",
            "/wbc_lerobot",
        ]
        for schema, c, m, d in r.iter_decoded_messages(topics=topics):
            if c.topic == topics[0]:
                values = [k.q for k in d.data.motor_state[:29]] + list(d.data.imu_state.quaternion)
            elif c.topic in topics[1:3]:
                values = [d.data.states[0].q]
            elif c.topic == topics[3]:
                values = list(d.position) + list(d.imu_state.quaternion)
            else:
                a = json.loads(d.data)["gripper_controls"]
                values = [a["left_trigger"], a["right_trigger"]]
            rows[c.topic].append([m.log_time] + values)
    d = {
        k: np.array(rows[t]) for k, t in zip(["state", "left", "right", "odom", "triggers"], topics)
    }
    for k, v in d.items():
        print(k, v.shape, np.stack([v[:, 1:].min(0), v[:, 1:].max(0)]).round(2))
    np.savez_compressed(assets / "hiw.npz", **d)


if __name__ == "__main__":
    hiw()
