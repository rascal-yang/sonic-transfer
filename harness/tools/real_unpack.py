"""Decode pinned HIW measured states, odometry and stereo frames. No control tokens imported."""

from real_evidence import *
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
import collections, struct


def unpack(base):
    root = out / base
    info = read(root / "info.json")
    src = root / (root.name + ".mcap")
    rows = collections.defaultdict(list)
    names = {}
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    files = [src, root / "info.json", root / "calibration/params/head_camera_params.yaml"]
    meta = dict(
        revision=read(intake / "HIW-500.json")["sha"],
        source=base,
        sha256={str(f.relative_to(root)): sha(f) for f in files},
    )
    with src.open("rb") as f:
        rdr = make_reader(f, decoder_factories=[DecoderFactory()], validate_crcs=True)
        summary = rdr.get_summary()
        topics = {
            c.topic: summary.statistics.channel_message_counts[i]
            for i, c in summary.channels.items()
        }
        print(topics)
        t0 = info["start_timestamp_ns"]
        for side in ["left", "right"]:
            for k in ["cmd", "state"]:
                names["/stamped/dex1/" + side + "/" + k] = side + ("_cmd" if k == "cmd" else "")
        names.update(
            {
                "/stamped/lowstate": "state",
                "/lf/odommodestate": "odom",
                "/camera/head/image/compressed": "head",
                "/camera/left_wrist/image/compressed": "lw",
                "/camera/right_wrist/image/compressed": "rw",
            }
        )
        for s, c, m, d in rdr.iter_decoded_messages(topics=list(names)):
            k = names[c.topic]
            if k in ["head", "lw", "rw"]:
                if not rows[k]:
                    print(k, d.format, bytes(d.data[:14]))
                p = root / k
                p.mkdir(exist_ok=True)
                if (m.log_time - t0) < -1000000:
                    raise ValueError("clock")
                if rows[k] and m.log_time - rows[k][-1][0] < 9e7:
                    continue
                name = f"{k}/{len(rows[k]):04d}.jpg"
                (root / name).write_bytes(d.data)
                row = [name]
            elif k == "state":
                row = [j.q for j in d.data.motor_state[:29]] + list(d.data.imu_state.quaternion)
            elif k == "odom":
                row = list(d.position) + list(d.imu_state.quaternion)
            elif k.endswith("_cmd"):
                if not hasattr(d.data, "cmds"):
                    continue
                row = [d.data.cmds[0].q]
            else:
                row = [d.data.states[0].q]
            rows[k].append([m.log_time, *row])
        print({k: len(v) for k, v in rows.items()})
        for k in ["left", "right", "left_cmd", "right_cmd"]:
            if rows.get(k):
                print(
                    k,
                    min(x[1] for x in rows[k]),
                    max(x[1] for x in rows[k]),
                    [
                        (round((b[0] - t0) / 1e9, 3), b[1])
                        for a, b in zip(rows[k], rows[k][1:])
                        if (b[1] > 2.2) != (a[1] > 2.2)
                    ][:12],
                )
        meta.update(topics=topics)
        (root / "channels.json").write_text(json.dumps(rows, separators=(",", ":")))
        meta.update(channels_sha=sha(root / "channels.json"))
        (root / "lineage.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    unpack(sys.argv[1])
