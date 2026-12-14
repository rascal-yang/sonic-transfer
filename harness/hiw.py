from fetch_public import *
import io
from mcap.reader import make_reader


class Source(io.RawIOBase):
    def __init__(self, link, size):
        self.pos = 0
        self.link = link
        self.size = size
        self.cache = {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, buf):
        pos = self.pos
        end = min(self.size, pos + len(buf))
        if end <= pos:
            return 0
        for start, data in self.cache.items():
            if start <= pos and end <= start + len(data):
                buf[: end - pos] = data[pos - start : end - start]
                self.pos = end
                return end - pos
        start = max(0, pos - (65536 if end >= self.size - 1024 else 0))
        data = block(self.link, start, min(self.size, max(end, start + 65536)) - 1)
        self.cache = {start: data}
        buf[: end - pos] = data[pos - start : end - start]
        self.pos = end
        return end - pos


def reader():
    file = next(
        a["rfilename"]
        for a in read(intake / "HIW-500.json")["siblings"]
        if a["rfilename"].endswith("mcap")
    )
    return make_reader(io.BufferedReader(Source(url("HIW-500", file), 3068348781)))


if __name__ == "__main__":
    s = reader().get_summary()
    print(len(s.chunk_indexes), s.statistics)
    info = {
        i: dict(
            topic=c.topic,
            schema=s.schemas[c.schema_id].name,
            message=s.schemas[c.schema_id].data.decode(),
            count=s.statistics.channel_message_counts[i],
        )
        for i, c in s.channels.items()
    }
    (assets / "hiw_topics.json").write_text(json.dumps(info, indent=2))
    for i, v in info.items():
        print(i, v["topic"], v["schema"], v["count"])


def sample():
    from mcap_ros2.decoder import DecoderFactory

    r = reader()
    dec = DecoderFactory()
    seen = set()
    for s, c, m in r.iter_messages(
        topics=[
            "/stamped/lowstate",
            "/stamped/dex1/left/state",
            "/lf/odommodestate",
            "/wbc_lerobot",
        ]
    ):
        if c.topic in seen:
            continue
        seen.add(c.topic)
        data = dec.decoder_for(c.message_encoding, s)(m.data)
        print(c.topic, str(data)[:1050], flush=True)
        if len(seen) == 4:
            break
