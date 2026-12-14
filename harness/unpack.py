from fetch_public import *
import tarfile

p = assets / "full40.tar.gz"
j, x, _ = release()
with p.open("rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != x["sha256"]:
        raise ValueError("archive mismatch")
with tarfile.open(p, "r|gz") as t:
    for e in t:
        if not e.isfile():
            continue
        if (
            "/scenes/" in e.name
            and (e.name.endswith(".xml") or e.name.endswith(".json"))
            or "/tools/configs/" in e.name
            and e.name.endswith(".json")
            or "/initial-" in e.name
            and e.name.endswith("00.npz")
        ):
            t.extract(e, assets / "selected", filter="data")
