import tempfile

from sources import DAY, E, Path, cycle, from_accepted, mj, openhlm, read, teleop


def cases():
    for i in [241, 242, 539, 540, 638, 639, 737, 738, 930, 931]:
        yield str(i), teleop, (i,)
    for lane in ["almi", "heft", "scalebfm", "sonic"]:
        yield lane, cycle, (lane,)
    yield "openhlm", openhlm, ()
    for pair in [("lid_sonic", "try00"), ("lid_heft", "try06"), ("walk_heft", "try04")]:
        yield pair[0], from_accepted, (E, pair)
    for i in [215, 216, 217, 218]:
        origin = DAY / (
            "20261213_1417_simple_transfer_v1" if i < 217 else "20261213_1645_simple_transfer_v1"
        )
        if read(origin / "cases" / str(i) / "done.json")["selected"]:
            yield str(i), from_accepted, (origin, i)


if __name__ == "__main__":
    for name, func, args in cases():
        try:
            with tempfile.TemporaryDirectory() as f:
                row, q, b, h = func(Path(f), *args)
                m = mj.MjModel.from_xml_path(str(Path(f) / "scene.xml"))
                d = mj.MjData(m)
                d.qpos[:] = q
                mj.mj_forward(m, d)
                print(
                    name,
                    row["task"],
                    len(q),
                    b.shape,
                    h.shape,
                    h.dtype,
                    [
                        (m.body(m.geom_bodyid[a]).name, m.body(m.geom_bodyid[c]).name)
                        for a, c in (v.geom for v in d.contact)
                        if m.body("pelvis").id in m.body_rootid[m.geom_bodyid[[a, c]]]
                    ][:2],
                    flush=True,
                )
        except Exception as e:
            print(name, type(e), e, flush=True)
