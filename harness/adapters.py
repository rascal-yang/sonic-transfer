import re
from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from sonic_transfer.common import BODY, HAND, R, read, require, norm, rot, yaw, indices
from sonic_transfer.source import feet
import mujoco as mj

HERE = Path(__file__).resolve().parent
F = HERE.parent / "intake"
A = HERE / "assets"
SCENES = A / "selected/bundle/runtime_assets/humanoidbench/scenes"


def dojo(code, episode=0):
    d = F / "dojo" / code
    file = d / f"episode_{episode:06}.parquet"
    info = read(d / "info.json")
    t = pq.read_table(file)

    def take(k, names):
        fields = info["features"][k]["names"]
        return np.stack(t[k].to_numpy())[:, [fields.index(j) for j in names]]

    ep = json.loads((d / "episodes.jsonl").read_text().splitlines()[episode])
    require(
        info["fps"] == 50
        and ep["episode_index"] == episode
        and len(t) == ep["length"]
        and (t["episode_index"].to_numpy() == episode).all()
        and np.array_equal(t["frame_index"].to_numpy(), np.arange(len(t)))
        and np.max(abs(t["timestamp"].to_numpy() - np.arange(len(t)) / 50)) < 0.00005,
        "timebase",
    )
    j = take("observation.state", BODY).astype(float)
    # Main action names disagree with the physical action API. Observation names are valid.
    raw = np.stack(t["action"].to_numpy())
    require(
        raw.shape == (len(t), 78)
        and info["features"]["action"]["names"][:64] == [f"motion_token_{i}" for i in range(64)],
        "Dojo latent boundary",
    )
    h = raw[:, 64:].copy()
    measured = take("observation.state", HAND)
    require(np.mean(abs(measured[3:] - h[:-3])) < 0.25, "hand order or lag mismatch")
    g = take("observation.state", ["gravity_" + k for k in "xyz"])
    require(np.max(abs(norm(g) - 1)) < 0.001, "gravity")
    g = g / norm(g)[:, None]
    m = mj.MjModel.from_xml_path(str(R))
    angles = np.c_[
        np.arctan2(-g[:, 1], -g[:, 2]), np.arcsin(g[:, 0]), np.unwrap(yaw(feet(m, j)[:, 3:7]))
    ]
    r = feet(m, j, angles)
    return file, ep["tasks"][0], r, h, take("observation.state", HAND)


def landmarks(m, r, h):
    d = mj.MjData(m)
    b = indices(m, BODY)
    hi = indices(m, HAND)
    ids = [
        m.body(side + "_" + l + "_link").id
        for side in ["left", "right"]
        for l in ["wrist_yaw", "hand_index_1", "hand_middle_1", "hand_thumb_2"]
    ]
    vals = []
    for x, k in zip(r, h):
        d.qpos[:7] = x[:7]
        d.qpos[b] = x[7:]
        d.qpos[hi] = k
        mj.mj_kinematics(m, d)
        vals.append(d.xpos[ids].copy())
    return np.array(vals).reshape(len(vals), 2, 4, 3)


if __name__ == "__main__":
    import sys

    for task in sys.argv[1:]:
        f, desc, r, h, k = dojo(task)
        m = mj.MjModel.from_xml_path(str(R))
        pts = landmarks(m, r, k)
        print(task, desc, len(r))
        for i in range(0, len(r), max(15, len(r) // 18)):
            print(i, np.round(np.r_[r[i, :3], yaw(r[i, 3:7]), pts[i, :, 1:3].mean(1).flatten()], 2))

import xml.etree.ElementTree as ET
from sources import scene, initial, padded, cycle
from sonic_transfer.source import vec, model


def import_bodies(out, source, names):
    scene(out, {})
    dest = ET.parse(out / "scene.xml")
    src = ET.parse(source)
    w = dest.findall("worldbody")[-1]
    for name in names:
        obj = src.find(f'.//body[@name="{name}"]')
        require(obj is not None, name)
        for b in obj.iter("body"):
            for g in b.findall("geom"):
                if g.get("group") == "1":
                    b.remove(g)
                    continue
                require(
                    g.get("type") in ("box", "cylinder", "capsule", "sphere") and not g.get("mesh"),
                    g.attrib,
                )
                g.set(
                    "rgba",
                    ".65 .45 .22 1"
                    if name == "H_carton"
                    else ".22 .39 .63 1"
                    if b.get("name") == "washer_door_0"
                    else ".68 .67 .63 1",
                )
            for j in b.findall("joint"):
                if j.get("type") == "hinge":
                    j.set("range", vec(np.deg2rad(np.fromstring(j.get("range"), sep=" "))))
        w.append(obj)
    dest.write(out / "scene.xml")
    return model(out)


def world(r, xy, heading):
    p = Rotation.from_euler("z", heading)
    ref = r.copy()
    ref[:, :3] = p.apply(r[:, :3])
    ref[:, :2] += xy - ref[0, :2]
    ref[:, 3:7] = np.roll((p * rot(r[:, 3:7])).as_quat(), 1, axis=1)
    return ref


def prepare(out, r, h, hand, metadata):
    np.savez_compressed(out / "reference.npz", pose=r, measured=hand)
    s = np.vstack([r, r[-1]])
    s[:, 7:] = gaussian_filter1d(s[:, 7:], 1.6, axis=0)
    return s, h


def dojobuild(out, code, ep, recovery=False, squeeze_amount=None, hold_delay=None):
    f, desc, r, h, k = dojo(code, ep)
    src = SCENES / "reference_apartment/scene_g1.xml"
    mapping = A / "dojo_src/runtime/scene-bundles/full40-render-control/task-numbering.json"
    runtime = {"H04": "H07", "H05": "H04", "H01": "H01", "O03": "O02"}[code]
    require(read(mapping)["runtime_to_public"][runtime] == code, "mapping")
    if code == "H05":
        import soap

        task, target = "soap", soap.BOTTLE
        m = import_bodies(out, src, [soap.SINK, target])
        spawn, events, evidence = soap.configure(m, src, h)
        xy, heading = spawn["xy"], spawn["yaw"]
    elif code == "O03":
        src = SCENES / "office/scene_g1.xml"
        task = "marker"
        m = import_bodies(out, src, ["O01", "O11"])
        spawn = read(src.parent / "task40_authoring.json")["robot_spawns"][runtime]
        xy = spawn["xy"]
        heading = spawn["yaw"]
        target = "O11"
    elif code == "H04":
        task = "washer"
        m = import_bodies(out, src, ["washer"])
        xy = [3.0, 3.4]
        heading = np.pi / 2
        target = "washer_door_0"
    else:
        task = "carton"
        m = import_bodies(out, src, ["dining_table", "H_carton"])
        xy = [7.13, 4.32]
        heading = np.pi
        target = "H_carton"
    q = initial(m, xy, [np.cos(heading / 2), 0, 0, np.sin(heading / 2)])
    r = world(r, xy, heading)
    ref, h = prepare(out, r, h, k, {})
    body, h = padded(q, ref, h)
    meta = F / "HumanoidLab_HumanoidDojo.json"
    row = dict(
        source="HumanoidDojo",
        task=task,
        target=target,
        instruction=desc,
        raw=str(f),
        episode=ep,
        code=code,
        runtime_task=runtime,
        revision=read(meta)["sha"],
        inputs=list(
            map(
                str,
                [
                    src,
                    mapping,
                    src.parent / "task40_authoring.json",
                    HERE / "hand_audit.json",
                    mapping.parent / "runtime_assets/tools/g1_policy_api.py",
                    f.parent / "info.json",
                    f.parent / "episodes.jsonl",
                    A / "inventory.json",
                    F / "HumanoidLab_HumanoidDojo-Scenes/scene-bundles.json",
                ],
            )
        ),
        reference="Main action per policy API thumb-index-middle, state by name; washer authored spawn, carton estimated; source measured q, gravity, foot odometry; geometric placement; isolated task collision bodies from scene_g1, no room clutter or benchmark patches. Demo XY and heading not published.",
    )
    if code == "H05":
        row.update(events)
        row["inputs"].extend(map(str, evidence))
        row["reference"] = (
            "Public H05 runtime H04. Authored spawn and soap reset, local bath counter including basin and doors. Source measured joints, gravity and foot odometry, right pinch cue from raw hand commands. No full room or per-demo global positions."
        )
    if recovery and code == "H04":
        from tools.washer import recover

        require(code == "H04", "H04 recovery scope")
        h = recover(h, k)
        row["hand_recovery"] = 0.5
        row["reference"] += (
            " H04 right hand only, equal blend of same-frame measured fingers and action "
            "inside source window, unchanged intro and tail. No source latent."
        )
    if code == "O03":
        close = np.where(np.diff((h[65:-35, 10] > 0.4).astype(int)) == 1)[0]
        require(len(close) == 1, "ambiguous marker closure")
        i = m.joint("O11_free").qposadr[0]
        row.update(
            closure=int(close[0] + 1),
            side=1,
            object_start=q[i : i + 3],
            reference=row["reference"] + " O03 uses O02 authored spawn and O11 marker.",
        )
    if recovery and code != "H04":
        from dojo_lift import hands

        h = hands(code, h, k)
        row["lift_recovery"] = 0.5
        row["prediction"] = (
            "Measured hand blending reduces target/pose mismatch. Verify actual finger contact and held clearance independently."
        )
        row["reference"] += (
            " Same-frame 1:1 command and measured angle blend in source window, both hands for H01, right for O03."
        )
    if squeeze_amount is not None:
        from dojo_lift import squeeze

        require(recovery and code == "O03", "H50 first")
        h = squeeze(h, row["closure"], squeeze_amount)
        row["squeeze"] = squeeze_amount
        row["prediction"] = (
            "Reduced pressure may limit pen extrusion and prolong opposition. Check wrist-relative motion and sustained lift."
            if squeeze_amount < 0
            else "Stronger sustained thumb opposition after the closure cue reduces late slip. Excess can eject the pen."
        )
        row["reference"] += (
            f" Restore {squeeze_amount}% right thumb_1 toward final target from closure+30 to +46."
        )
    if hold_delay is not None:
        from dojo_lift import hold

        require(recovery and code == "O03" and squeeze_amount is None, "H50 marker only")
        h = hold(h, row["closure"], hold_delay)
        row.update(
            hold_delay=hold_delay,
            prediction="Latching the right hand before index contact is lost can stabilize the pen against rotation and late drop.",
        )
        row["reference"] += f" Hold right targets from closure+{hold_delay} to the end."
    return row, q, body, h


def carton_lift(out, ep, cm):
    from tools.carton_ik import narrow

    row, q, b, h = dojobuild(out, "H01", ep, True)
    b, audit = narrow(model(out), b, h, cm)
    row.update(
        inward_cm=cm,
        offline_ik=audit,
        prediction="Narrow the opposed grasp after descent, increasing bilateral contact without excess forearm impact.",
    )
    row["reference"] += (
        f" Offline paired wrist IK narrows gap by {cm}cm per hand during final squeeze and hold, preserving orientation target."
    )
    return row, q, b, h


def early_lift(out, ep, cm, delay=None, axial=False):
    from tools.lift_ik import advance

    row, q, b, h = dojobuild(out, "O03", ep, True, hold_delay=delay)
    b, diagnostic = advance(model(out), b, row["closure"], cm)
    row.update(
        rise_cm=cm,
        offline_ik=diagnostic,
        prediction="Earlier lift avoids tabletop pivoting after closure and keeps index finger in contact.",
    )
    row["reference"] += (
        f" Offline IK right wrist Z correction up to {cm} cm between closure+32 and +130. Preserve orientation target."
    )
    if delay:
        row["prediction"] = (
            "Holding an opposed grip during earlier lift can limit rotation without losing final clearance."
        )
    if axial:
        row.update(
            axial=True,
            prediction="Shift along marker axis to reduce its moment about the pinch. Monitor final contact, tilt and slip.",
        )
    return row, q, b, h


def locobuild(out, lane):
    row, q, b, h = cycle(out, lane)
    t = pq.read_table(row["raw"])
    x = np.stack(t["observation.state"].to_numpy())
    ref = b[65:-36].copy()
    ref[:, 7:] = x[:, np.r_[0:22, 29:36]]
    np.savez_compressed(out / "reference.npz", pose=ref, measured=np.empty((0, 14)))
    row.update(
        reference="recorded q, absolute orientation and stationary root XY approximation; measured hand comparison unavailable until source order check"
    )
    return row, q, b, h


def cases(ids):
    for case in ids:
        dataset, key = case.split(":")
        if dataset == "dojo" and (
            edit := re.fullmatch(
                r"H05-(0|[1-9]|[1-4][0-9])((?:-[0-9]{4}(?:_[0-9]{2})?(?:mix|raise|clear|back|land|slide|split|floor|brake)[0-9]{2,3})*)-([0-9]{4}(?:_[0-9]{2})?)(mix|raise|clear|back|land|slide|split|floor|brake)([0-9]{2,3})",
                key,
            )
        ):
            from soap_refine import build as refine_soap

            yield (
                case.replace(":", "_"),
                refine_soap,
                (int(edit[1]), edit[3], edit[2], edit[4], int(edit[5])),
            )
            continue
        if dataset == "dojo" and (soap_case := re.fullmatch(r"H05-(0|[1-9]|[1-4][0-9])", key)):
            yield case.replace(":", "_"), dojobuild, ("H05", int(soap_case[1]))
            continue
        if dataset == "dojo" and (
            swing := re.fullmatch(r"R02-([1-9][0-9]*)-smooth(16|20|24)", key)
        ):
            from tools.retail_smooth import build as smooth_basket

            yield case.replace(":", "_"), smooth_basket, (int(swing[1]), int(swing[2]))
            continue
        if dataset == "dojo" and (
            basket := re.fullmatch(r"R02-(0|[1-9]|[1-4][0-9])-transfer", key)
        ):
            from retail_transfer import build as basket_transfer

            yield case.replace(":", "_"), basket_transfer, (int(basket[1]),)
            continue
        if dataset == "dojo" and (opening := re.fullmatch(r"R02-(44|46|47|48)-opening", key)):
            from tools.retail_start import build as open_basket

            yield case.replace(":", "_"), open_basket, (int(opening[1]),)
            continue
        if dataset == "dojo" and (pick := re.fullmatch(r"R02-(0|[1-9][0-9]*)-bar", key)):
            from retail import ranked as ranked_basket

            yield case.replace(":", "_"), ranked_basket, (int(pick[1]),)
            continue
        if dataset == "dojo" and (
            blend := re.fullmatch(r"R02-(42|43|45|49)-blend(05|08|10|15|20|35|50|65|80)", key)
        ):
            from retail_closure import build as basket_blend

            yield case.replace(":", "_"), basket_blend, (int(blend[1]), int(blend[2]))
            continue
        if dataset == "dojo" and (basket := re.fullmatch(r"R02-(0|[1-9][0-9]*)", key)):
            from retail import build as lift_basket

            yield case.replace(":", "_"), lift_basket, (int(basket[1]),)
            continue
        if dataset == "mp" and (
            mp := re.fullmatch(
                r"can-(215|216|217)-roll(05|11|15)(?:-p(00|05|10|15))?(?:-e(05|10))?", key
            )
        ):
            from mp_can import build as can_plan

            yield (
                case.replace(":", "_"),
                can_plan,
                (int(mp[1]), int(mp[2]), int(mp[3] or 20), int(mp[4] or 0)),
            )
            continue
        if dataset == "grail" and key.endswith(("-soft16", "-soft20", "-soft24", "-soft28")):
            from grail_tension import build as soft_grip, parent

            name, width = key.rsplit("-soft", 1)
            parent(name)
            yield case.replace(":", "_"), soft_grip, (name, 75, int(width))
            continue
        if dataset == "grail" and key.endswith(("-tension82", "-tension90")):
            from grail_tension import build as late_grip, parent

            name, gain = key.rsplit("-tension", 1)
            parent(name)
            yield case.replace(":", "_"), late_grip, (name, int(gain))
            continue
        if dataset == "grail" and key.endswith("-surface"):
            from grail_contact import build as surface, seed

            name = key.removesuffix("-surface")
            seed(name)
            yield case.replace(":", "_"), surface, (name,)
            continue
        if dataset == "grail" and key.endswith("-delayed"):
            from grail_pose import delayed, parent

            name = key.removesuffix("-delayed")
            parent(name)
            yield case.replace(":", "_"), delayed, (name,)
            continue
        if dataset == "grail" and key.endswith(("-paired70", "-paired100")):
            from grail_pose import paired, parent

            name, gain = key.rsplit("-paired", 1)
            parent(name)
            yield case.replace(":", "_"), paired, (name, int(gain))
            continue
        if dataset == "grail" and key.endswith(("-pose70", "-pose100")):
            from grail_pose import build as bottle_pose, parent

            name, gain = key.rsplit("-pose", 1)
            parent(name)
            yield case.replace(":", "_"), bottle_pose, (name, int(gain))
            continue
        if dataset == "grail" and key.endswith(("-edge", "-hold80")):
            from grail_rescue import build as rescue, prev

            name, rule = key.rsplit("-", 1)
            require(prev(name).is_dir(), "unknown rescue parent")
            yield case.replace(":", "_"), rescue, (name, rule)
            continue
        if dataset == "grail" and key.endswith("-transfer"):
            from grail_screen import sources as sources_for_bottles, transfer as bottle_transfer

            name = key.removesuffix("-transfer")
            require(
                sources_for_bottles().get(name, {}).get("status") == "ready",
                "not a verified GRAIL bottle",
            )
            yield case.replace(":", "_"), bottle_transfer, (name,)
            continue
        if dataset == "simple" and (
            mix := re.fullmatch(
                r"faucet-([1-9][0-9]*)-from([0-9]{8}_[0-9]{4})-mix(15|20|25|30|35|40|50)", key
            )
        ):
            from tools.faucet_hand import build as paired_hand

            yield case.replace(":", "_"), paired_hand, (int(mix[1]), mix[2], int(mix[3]) / 100)
            continue
        if dataset == "simple" and (paired := re.fullmatch(r"faucet-([1-9][0-9]*)-hand50", key)):
            from tools.faucet_hand import build as paired_hand

            yield case.replace(":", "_"), paired_hand, (int(paired[1]),)
            continue
        if dataset == "simple" and (
            lateral := re.fullmatch(r"faucet-(581)-out(18|20|22|24|26|28|30)", key)
        ):
            from tools.faucet_approach import outward

            yield case.replace(":", "_"), outward, (int(lateral[1]), int(lateral[2]))
            continue
        if dataset == "simple" and (
            tucked := re.fullmatch(r"faucet-(581)-tuck(16|20|24|28|32)", key)
        ):
            from tools.faucet_approach import tuck

            yield case.replace(":", "_"), tuck, (int(tucked[1]), int(tucked[2]))
            continue
        if dataset == "simple" and (
            clear := re.fullmatch(r"faucet-([1-9][0-9]*)-raise([3-8])", key)
        ):
            from tools.faucet_approach import build as clear_table

            yield case.replace(":", "_"), clear_table, (int(clear[1]), int(clear[2]))
            continue
        if dataset == "simple" and (
            approach := re.fullmatch(r"faucet-([1-9][0-9]*)-approach", key)
        ):
            from tools.faucet_transfer import build as transfer_approach

            yield case.replace(":", "_"), transfer_approach, (int(approach[1]),)
            continue
        if dataset == "simple" and (held := re.fullmatch(r"faucet-([1-9][0-9]*)-balanced", key)):
            from tools.faucet_holdout import build as heldout

            yield case.replace(":", "_"), heldout, (int(held[1]),)
            continue
        if dataset == "simple" and (
            balanced := re.fullmatch(r"faucet-([1-9][0-9]*)-center(auto|04|05|06|07|08)", key)
        ):
            from tools.faucet_center import prepared

            yield case.replace(":", "_"), prepared, (int(balanced[1]), balanced[2])
            continue
        if dataset == "simple" and (match := re.fullmatch(r"faucet-([1-9][0-9]*)-transfer", key)):
            from simple_screen import remaining, transfer as faucet_transfer

            episode = int(match[1])
            require(episode in remaining(), "not a new SIMPLE faucet demonstration")
            yield case.replace(":", "_"), faucet_transfer, (episode,)
            continue
        if dataset == "simple" and (turn := re.fullmatch(r"faucet-(539|540)-sweep(08|12|16)", key)):
            from simple_turn import turn_build

            yield case.replace(":", "_"), turn_build, (int(turn[1]), int(turn[2]))
            continue
        if dataset == "simple" and re.fullmatch("faucet-(539|540)-side", key):
            from simple_turn import side_build

            yield case.replace(":", "_"), side_build, (int(key.split("-")[1]),)
            continue
        if dataset == "simple" and re.fullmatch("faucet-(539|540)", key):
            from simple_turn import build as turn

            yield case.replace(":", "_"), turn, (int(key.split("-")[1]),)
            continue
        if dataset == "openhlm":
            deposit = re.fullmatch("redcan-32-arc(0[1-9]|[12][0-9]|30)", key)
            if deposit:
                from deposit import build as carry_arc

                yield case.replace(":", "_"), carry_arc, (int(deposit[1]),)
                continue
            edge = re.fullmatch("redcan-32-edge(2[7-9]|3[0-9]|40)", key)
            if edge:
                from openhlm_return import build as return_path

                yield case.replace(":", "_"), return_path, (int(edge[1]),)
                continue
            withdraw = re.fullmatch("redcan-32-(clear|out)(0[5-9]|[1-4][0-9])", key)
            if withdraw:
                from openhlm_retreat import build as withdraw_transfer

                yield (
                    case.replace(":", "_"),
                    withdraw_transfer,
                    (int(withdraw[2]), "out" if withdraw[1] == "out" else "vertical"),
                )
                continue
            pad = re.fullmatch("redcan-32-pad([6-9][0-9])", key)
            if pad:
                from openhlm_pad import build as pad_transfer

                yield case.replace(":", "_"), pad_transfer, (int(pad[1]) / 100,)
                continue
            route = re.fullmatch("redcan-32-route(085|115|145|175|210)", key)
            if route:
                from openhlm_route import build as planned

                yield case.replace(":", "_"), planned, (int(route[1]) / 100,)
                continue
            turn = re.fullmatch(r"redcan-32-turn(05|08|10|12|14|16|18|20|24|28)", key)
            if turn:
                from openhlm_turn import build as turn_step

                yield case.replace(":", "_"), turn_step, (int(turn[1]),)
                continue
            grab = re.fullmatch(r"redcan-32-wrist(75|100|125)", key)
            if grab:
                from openhlm_wrist import build as release

                yield case.replace(":", "_"), release, (int(grab[1]) / 100,)
                continue
            from openhlm import build as can_transfer

            if not re.fullmatch("redcan-(1|32|36)(-register)?", key):
                raise ValueError(case)
            yield (
                case.replace(":", "_"),
                can_transfer,
                (int(key.split("-")[1]), key.endswith("-register")),
            )
        elif dataset == "bag" and re.fullmatch(r"(?:refine|deposit)(10|25|40|55)", key):
            from bag_refine import build as refine_bag

            yield case.replace(":", "_"), refine_bag, (int(key[-2:]), key.startswith("deposit"))
        elif dataset == "bag":
            from bag import build

            yield case.replace(":", "_"), build, (key,)
        elif dataset == "dojo":
            from placement_refine import origins, build as retry

            one_hand = re.fullmatch(r"H04-(0|7|48)-refine(25|50|75)", key)
            if one_hand:
                from tools.washer_refine import build as refine_hand

                yield case.replace(":", "_"), refine_hand, (int(one_hand[1]), int(one_hand[2]))
                continue
            if guided := re.fullmatch(r"I04-(1[2-9]|[2-4][0-9])-guided", key):
                from tools.door_general import build as guided_door

                yield case.replace(":", "_"), guided_door, (int(guided[1]),)
                continue
            if local := re.fullmatch(r"I04-49-fingers(50|65|80)-local", key):
                from door_local import build as refine_reset

                yield case.replace(":", "_"), refine_reset, (int(local[1]),)
                continue
            if fingers := re.fullmatch(r"I04-(46|47|48|49)-fingers(35|50|65|80)", key):
                from tools.door_fingers import build as refine_door

                yield case.replace(":", "_"), refine_door, (int(fingers[1]), int(fingers[2]))
                continue
            transfer_door = re.fullmatch(r"I04-(1[2-9]|[2-4][0-9])-transfer", key)
            if transfer_door:
                from dojo_screen import door

                yield case.replace(":", "_"), door, (int(transfer_door[1]),)
                continue
            if key in ("I04-2-phase", "I04-2-tip"):
                from warehouse_phase import build as register_phase

                yield case.replace(":", "_"), register_phase, (key.endswith("-tip"),)
                continue
            if key == "I04-2-settle":
                from warehouse_hold import build as settle_factory

                yield case.replace(":", "_"), settle_factory, ()
                continue
            if key in ("I04-0-reset", "I04-2-reset"):
                from warehouse_reset import build as adjust_factory

                yield case.replace(":", "_"), adjust_factory, (int(key.split("-")[1]),)
                continue
            if re.fullmatch(r"I04-([0-9]|[1-4][0-9])", key):
                from warehouse import build as enter

                yield case.replace(":", "_"), enter, (int(key.split("-")[-1]),)
                continue
            fine = re.fullmatch(r"H01-([0-9]|[1-4][0-9])-fine(early|late)", key)
            if fine:
                from carton_support import fine as refine_support

                yield case.replace(":", "_"), refine_support, (int(fine[1]), fine[2])
                continue
            tilt = re.fullmatch(r"H01-([0-9]|[1-4][0-9])-tilt(early|late)", key)
            if tilt:
                from carton_support import tilt as recover_tilt

                yield case.replace(":", "_"), recover_tilt, (int(tilt[1]), tilt[2])
                continue
            spread = re.fullmatch(r"H01-([0-9]|[1-4][0-9])-relief(2|4)", key)
            if spread:
                from carton_approach import widen

                yield case.replace(":", "_"), widen, (int(spread[1]), int(spread[2]))
                continue
            approach = re.fullmatch(r"H01-([0-9]|[1-4][0-9])-avoid(10|14|18)", key)
            if approach:
                from carton_approach import build as retract

                yield case.replace(":", "_"), retract, (int(approach[1]), int(approach[2]))
                continue
            arm = re.fullmatch(r"H01-([0-9]|[1-4][0-9])-arm(early|late)", key)
            if arm:
                from carton_support import unilateral

                yield case.replace(":", "_"), unilateral, (int(arm[1]), arm[2])
                continue
            extension = re.fullmatch(r"H01-([0-9]|[1-4][0-9])-support", key)
            if extension:
                from carton_support import build as support

                yield case.replace(":", "_"), support, (int(extension[1]),)
                continue
            if key == "H01-3-remaining":
                from carton_transfer import resume

                yield case.replace(":", "_"), resume, ()
                continue
            if key == "H01-3-reach3":
                from carton_elbow import forward

                yield case.replace(":", "_"), forward, ()
                continue
            probe = re.fullmatch("H01-3-elbow([24])", key)
            if probe:
                from carton_elbow import build as shift

                yield case.replace(":", "_"), shift, (int(probe[1]),)
                continue
            side_lift = re.fullmatch(r"H01-(0|[1-9][0-9]*)-transfer", key)
            if side_lift:
                from carton_transfer import transfer

                yield case.replace(":", "_"), transfer, (int(side_lift[1]),)
                continue
            yaw_probe = re.fullmatch(r"H01-7-yaw(20|35|45|55|65)", key)
            if yaw_probe:
                from carton_transfer import angled

                yield case.replace(":", "_"), angled, (int(yaw_probe[1]),)
                continue
            compression = re.fullmatch(r"H01-7-in([456])-spacing", key)
            if compression:
                from carton_transfer import build as spacing

                yield case.replace(":", "_"), spacing, (int(compression[1]),)
                continue
            if key in origins:
                yield case.replace(":", "_"), retry, (key,)
                continue
            tighten = re.fullmatch(r"O03-([0-9]+)-thumb([2468])", key)
            if tighten:
                from tools.marker_resume import grip

                yield case.replace(":", "_"), grip, (int(tighten[1]), int(tighten[2]))
                continue
            redo = re.fullmatch(r"O03-([0-9]+)-opposed", key)
            if redo:
                from tools.marker_resume import build as after_review

                yield case.replace(":", "_"), after_review, (int(redo[1]),)
                continue
            followup = re.fullmatch(
                r"O03-([0-9]+)-((?:depth75|approach100|gentle)-surface)-(fine|late)([0-9]+)", key
            )
            if followup:
                from marker_contact import follow

                yield (
                    case.replace(":", "_"),
                    follow,
                    (int(followup[1]), followup[2], followup[3], int(followup[4])),
                )
                continue
            surface = re.fullmatch(r"O03-([0-9]+)-(depth75|approach100|gentle)-surface", key)
            if surface:
                from marker_contact import build as contact_build

                yield case.replace(":", "_"), contact_build, (int(surface[1]), surface[2])
                continue
            pulse = re.fullmatch(r"O03-([0-9]+)-(depth|approach)(50|75|100|125|150)", key)
            if pulse:
                from marker_height import build as pulse_build

                yield case.replace(":", "_"), pulse_build, (int(pulse[1]), pulse[2], int(pulse[3]))
                continue
            impact = re.fullmatch(r"O03-([89]|[1-9][0-9]+)-impact([1-9][0-9]?)", key)
            if impact:
                from marker_transfer import impact_avoid

                yield case.replace(":", "_"), impact_avoid, (int(impact[1]), int(impact[2]))
                continue
            light = re.fullmatch(r"O03-([89]|[1-9][0-9]+)-gentle", key)
            if light:
                from marker_transfer import gentle

                yield case.replace(":", "_"), gentle, (int(light[1]),)
                continue
            soft = re.fullmatch(r"O03-([567])-soft(30|50|70|90)", key)
            if soft:
                from marker_transfer import soft_grasp

                yield case.replace(":", "_"), soft_grasp, (int(soft[1]), int(soft[2]))
                continue
            avoid = re.fullmatch(r"O03-([567])-clear([1-9][0-9]?)", key)
            if avoid:
                from marker_transfer import raised

                yield case.replace(":", "_"), raised, (int(avoid[1]), int(avoid[2]))
                continue
            transferred = re.fullmatch(r"O03-(0|[1-9][0-9]*)-transfer", key)
            if transferred:
                from marker_transfer import build as marker_build

                yield case.replace(":", "_"), marker_build, (int(transferred[1]),)
                continue
            narrow = re.fullmatch(r"H01-(7|11|14)-in([1-6])", key)
            if narrow:
                yield case.replace(":", "_"), carton_lift, (int(narrow[1]), int(narrow[2]))
                continue
            axial = re.fullmatch(r"O03-2-rise7-hold(35|45|55)-axial", key)
            if axial:
                yield case.replace(":", "_"), early_lift, (2, 7, int(axial[1]), True)
                continue
            combo = re.fullmatch(r"O03-2-rise7-hold(35|45|55)", key)
            if combo:
                yield case.replace(":", "_"), early_lift, (2, 7, int(combo[1]))
                continue
            rise = re.fullmatch(r"O03-([0-3])-rise(3|5|7)", key)
            if rise:
                yield case.replace(":", "_"), early_lift, (int(rise[1]), int(rise[2]))
                continue
            latch = re.fullmatch(r"O03-([0-3])-hold(35|45|55)", key)
            if latch:
                yield (
                    case.replace(":", "_"),
                    dojobuild,
                    ("O03", int(latch[1]), True, None, int(latch[2])),
                )
                continue
            m = re.fullmatch(r"O03-([0-3])-thumb(m?30|m?60|m?100)", key)
            if m:
                yield (
                    case.replace(":", "_"),
                    dojobuild,
                    ("O03", int(m[1]), True, int(m[2].replace("m", "-"))),
                )
                continue
            code, ep = key.removesuffix("-h50").split("-")
            if key.endswith("-h50"):
                require(code in ("H04", "H01", "O03"), "Dojo recovery scope")
                yield case.replace(":", "_"), dojobuild, (code, int(ep), True)
            else:
                yield case.replace(":", "_"), dojobuild, (code, int(ep))
        elif dataset == "hiw" and (
            hip := re.fullmatch(r"8-11-hip(3|6|9|12|15|18|21|24|27|30)", key)
        ):
            from hiw_align import hip as clear_hip

            yield case.replace(":", "_"), clear_hip, (int(hip[1]),)
        elif dataset == "hiw" and (align := re.fullmatch(r"8-11-align(5|10|15|20|25|30)", key)):
            from hiw_align import build as align_wrist

            yield case.replace(":", "_"), align_wrist, (int(align[1]),)
        elif dataset == "hiw" and (late := re.fullmatch(r"8-11-b22-late([1-9]|10)-g78", key)):
            from hiw_release import build as delay_release

            yield case.replace(":", "_"), delay_release, (int(late[1]),)
        elif dataset == "hiw" and (bend := re.fullmatch(r"8-11-gap06-b(19|2[0-9]|30)-g78", key)):
            from hiw_clearance import crouch

            yield case.replace(":", "_"), crouch, (int(bend[1]),)
        elif dataset == "hiw" and (gap := re.fullmatch(r"8-11-gap(0[6-9]|1[0-2])-g78", key)):
            from hiw_clearance import build as offset_route

            yield case.replace(":", "_"), offset_route, (int(gap[1]),)
        elif dataset == "hiw" and (
            pitch := re.fullmatch(r"8-11-(pitch|arm)(0[1-9]|[1-4][0-9]|50)-g78", key)
        ):
            from hiw_pitch import build as relieve

            yield case.replace(":", "_"), relieve, (int(pitch[2]), pitch[1])
        elif dataset == "hiw" and key in (
            "8-11-g78",
            "8-11-g90",
            "8-11-clear-g78",
            "8-11-clear-g90",
            "8-11-lift-g78",
            "8-11-lift-g90",
            "8-11-swing145-g78",
            "8-11-swing180-g78",
            "8-11-route68-g78",
            "8-11-route100-g78",
            "8-11-withdraw-g78",
            "8-11-step42-g78",
            "8-11-step70-g78",
            "8-11-mobile115-g78",
            "8-11-mobile175-g78",
            "8-11-blend35-g78",
            "8-11-blend60-g78",
            "8-11-full115-g78",
            "8-11-full175-g78",
            "8-11-bend18-g78",
            "8-11-bend30-g78",
            "8-11-avoid05-g78",
            "8-11-avoid07-g78",
            "8-11-avoid06-g78",
            "8-11-avoid10-g78",
        ):
            from hiw_intake import build

            yield (
                case.replace(":", "_"),
                build,
                (int(key[-2:]) / 100, key.split("-")[2] if key.count("-") == 3 else "default"),
            )
        elif dataset == "grail" and re.fullmatch(
            r"(?:alcohol_7__005|beer_6__002)-out(?:24|32)", key
        ):
            from tools.grail_shoulder import build as shoulder

            src, amt = key.split("-out")
            yield case.replace(":", "_"), shoulder, (src, int(amt))
        elif dataset == "grail" and key.endswith("-prep"):
            from grail_batch import build as prep, SOURCES

            require(key[:-5] in SOURCES, "GRAIL cohort")
            yield case.replace(":", "_"), prep, (key[:-5],)
        elif dataset == "grail" and re.fullmatch(
            r"alcohol_0__002-ramp(?:16|20|24|28)|bottled_water_1__000-bend(?:60|80|100|120)", key
        ):
            from grail_retry import control

            source, option = key.split("-")
            yield case.replace(":", "_"), control, (source, option[:4], int(option[4:]))
        elif dataset == "grail" and key == "alcohol_0__002-follow":
            from grail_retry import build as grail_recovery

            yield case.replace(":", "_"), grail_recovery, ("alcohol_0__002", 0, True)
        elif dataset == "grail" and re.fullmatch(
            r"alcohol_0__002-fine|bottled_water_1__000-away(?:03|06|09|12)", key
        ):
            from grail_retry import build as grail_recovery

            source, spec = key.split("-")
            yield (
                case.replace(":", "_"),
                grail_recovery,
                (source, 0 if spec == "fine" else int(spec[4:])),
            )
        elif dataset == "grail" and re.fullmatch(
            r"(?:alcohol_0|alcohol_7|bottled_water_1|beer_6)__[0-9]{3}(?:-g(?:68|70|72|73|74|75)|-y(?:03|05|07|09)(?:-g(?:77|78|79|80|82|84))?)?",
            key,
        ):
            from external import transfer

            src, _, gain = key.partition("-g")
            source, _, dy = src.partition("-y")
            yield (
                case.replace(":", "_"),
                transfer,
                ("grail_gain" + (gain or "75"), source, int(dy or 0) / 100),
            )
        elif dataset == "sample" and key in ("grail_gain75", "hiw", "trash", "trash_wbc"):
            from external import transfer

            yield case.replace(":", "_"), transfer, (key,)
        elif dataset == "loco" and key in ("heft-up3", "heft-up5"):
            from cycle_wrist import build as lift_wrist

            yield case.replace(":", "_"), lift_wrist, (int(key[-1]),)
        elif dataset == "loco" and key in ("heft-stable", "sonic-stable", "almi-stable"):
            from cycle_fixture import build as stable

            yield case.replace(":", "_"), stable, (key.split("-")[0],)
        elif dataset == "loco" and key in ("heft-stance50", "heft-stance100"):
            from cycle_balance import build as stabilize

            yield case.replace(":", "_"), stabilize, (int(key.split("stance")[1]),)
        elif dataset == "loco" and re.fullmatch(r"(sonic|heft)-avoid[46]", key):
            from cycle_approach import build as retract

            yield case.replace(":", "_"), retract, (key.split("-")[0], int(key[-1]))
        elif dataset == "loco" and key in ("heft-fine", "sonic-fine"):
            from lid_cycle import build as fine

            yield case.replace(":", "_"), fine, (key.split("-")[0],)
        elif dataset == "loco":
            yield case.replace(":", "_"), locobuild, (key,)
        else:
            raise ValueError(case)
