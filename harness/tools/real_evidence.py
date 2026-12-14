"""Pinned real robot RGB channels. Offline inspection only."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch_public import assets, read, intake, url, u, hashlib, block, cf, json

out = assets / "real"


def fetch():
    key = "G1_Dex3_Trash_LocoManipulation"
    rel = "videos/chunk-000/observation.images.ego_view/episode_000000.mp4"
    link = url(key, rel)
    dest = out / "trash0.mp4"
    with u.urlopen(u.Request(link, headers={"Range": "bytes=0-63"}), timeout=40) as r:
        size = int(r.headers["Content-Range"].split("/")[-1])
    print(size, flush=True)
    if not dest.exists():
        if size > 150000000:
            raise ValueError(size)
        part = dest.with_suffix(".partial")
        with cf.ThreadPoolExecutor(5) as pool, part.open("wb") as f:
            for b in pool.map(
                lambda i: block(link, i, min(i + 2**20, size) - 1), range(0, size, 2**20)
            ):
                f.write(b)
        if part.stat().st_size != size:
            raise ValueError(size)
        part.rename(dest)
    (out / "trash0.json").write_text(
        json.dumps(
            dict(url=link, bytes=size, sha256=hashlib.sha256(dest.read_bytes()).hexdigest()),
            indent=2,
        )
    )


def hiw():
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    info = read(assets / "hiw.json")
    start = info["meta"]["start_timestamp_ns"]
    with (assets / "hiw.mcap").open("rb") as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()], validate_crcs=True)
        samples = []
        seen = set()
        for s, c, m, d in r.iter_decoded_messages(
            topics=["/camera/" + k + "/image/compressed" for k in ["head", "left_wrist"]]
        ):
            camera = c.topic.split("/")[2]
            t = (m.log_time - start) / 1e9
            if camera not in seen:
                print(camera, d.format, bytes(d.data[:24]))
                seen.add(camera)
            if t >= 0 and round(t * 4) / 4 - t < 0.02 and 0 <= round(t * 4) / 4 - t:
                p = out / f"{camera}_{round(t * 4):03d}.jpg"
                p.write_bytes(d.data)
                samples.append([p.name, t, m.log_time])
        (out / "hiw_channels.json").write_text(json.dumps(samples))


if __name__ == "__main__":
    out.mkdir(exist_ok=True)
    globals()[sys.argv[1]]()
