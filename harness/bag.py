"""Measured Dex3 floor pickup. Keep bag and bin physics fixed across controller variants."""

from pathlib import Path
import numpy as np
import mujoco as mj
from external import transfer
from sources import DAY
from adapters import A
from clearance import profile
from sonic_transfer.common import BODY, HAND, indices, read, save, sha, require, rot, norm
from sonic_transfer.source import model
from sonic_transfer.common import digest
from hiw_intake import balance_error


# Each treatment names a frozen matched condition, one change and the prediction.
def parent_case(c):
    from sonic_transfer.common import ROOT

    rel = Path(c["parent"])
    date = rel.parts[0][:8]
    require(
        date.isdigit()
        and len(rel.parts) == 3
        and rel.parts[1] == "cases"
        and ".." not in rel.parts,
        "bag parent",
    )
    return ROOT / "experiments" / (date[:4] + "-" + date[4:6]) / date[6:] / rel


def treatment(key):
    if key in ("settle45", "settle80"):
        return dict(
            parent="20261214_0125_humano_replay/cases/bag_hang55",
            factor="land",
            carry_parent=True,
            value=int(key[6:]) / 100,
            description="Vary only gain on release-window offline wrist XY correction opposite the observed final bag offset from hang55 try11. Preserve carry references, WBC and all placement and task settings.",
            prediction="Reducing the positive X landing error should improve final wall clearance without changing grip or carry phase. Verify no inversion, over-bin opposition, and stable containment.",
        )
    if key in ("hang40", "hang45", "hang50", "hang55"):
        return dict(
            parent="20261213_2346_humano_replay/cases/bag_land60",
            factor="hang",
            value=int(key[4:]) / 100,
            description="Only vary left elbow and wrist roll reference correction at 1:3 during carrying, no hand or timing changes.",
            prediction="Turn the gripped tie toward world up during carry. Expect zero inverted frames. Verify actual tilt, source fidelity, retention and controlled release.",
        )
    if key in ("squat24", "squat40"):
        return dict(
            parent="20261213_2051_humano_replay/cases/sample_trash_wbc",
            factor="squat",
            value=int(key[5:]) / 100,
            description="Symmetric squat reference correction over closure [-111,+134], hip/knee/ankle -0.56/+1/-0.44 times amplitude in rad, smooth taper. No torso, arm, clock or hand change.",
            prediction="Additional knee flexion near pickup will lower the measured fingers from 35cm to the bag handle before opposition, and allow lift. Check load and unintended early contact.",
        )
    if key in ("walk115", "walk175"):
        return dict(
            parent="20261213_2241_humano_replay/cases/bag_squat40",
            factor="walk",
            value=int(key[4:]) / 100,
            description="Use HIW full mode0 V2 online velocity tracking only in ticks 740..1249. Matched gain 1.15 vs 1.75. No change to reference pose, WBC hands, clock, G, or task. Rejoin source lower-body reference at 1250.",
            prediction="V2 stance during turning and walking can avoid ankle impacts and track lateral displacement toward the bin, preserving original squat and release.",
        )
    if key in ("grip74", "grip84"):
        return dict(
            parent="20261213_2245_humano_replay/cases/bag_walk115",
            factor="grip",
            value=int(key[4:]) / 100,
            description="Scale active left WBC grasp at ticks 567..1455 only, all seven joints. Preserve right, timing, squat40 and V2 walk115.",
            prediction="Less saturation may reduce initial impact and ejection during carry. Measure sustained opposition, slip, peak grip and release.",
        )
    if key in ("depth52", "depth60"):
        return dict(
            parent="20261213_2245_humano_replay/cases/bag_walk115",
            factor="depth",
            value=int(key[5:]) / 100 - 0.40,
            description="Increase the existing 0.40 rad squat amplitude with the same symmetric hip, knee, ankle taper and clipping. Values are increments. Unchanged WBC hands and V2 walk115.",
            prediction="Closer to the base of the handle, opposing contacts can form below the curved cap, delaying longitudinal slip. Monitor palm impact and movement fidelity.",
        )
    if key in ("dip08", "dip12"):
        return dict(
            parent="20261213_2245_humano_replay/cases/bag_walk115",
            factor="dip",
            value=int(key[3:]) / 100,
            description="Smooth additional squat after lateral approach, zero at tick 534, peak at 580, hold until 600 and taper until 695. Same hip/knee/ankle ratios and limits. WBC and V2 fixed.",
            prediction="Delay deepening until thumb is aligned to avoid knocking the bag over before tick 567. Measure first touch, axial grip, peak and duration of opposition.",
        )
    if key in ("curl80", "curl90"):
        return dict(
            parent="20261213_2253_humano_replay/cases/bag_dip12",
            factor="curl",
            value=int(key[4:]) / 100,
            description="Reduce only left index and middle flexion on ticks 567 through 1455. Thumb, timing and all body controls fixed.",
            prediction="Reduced index and middle tension may lessen overclosure, initial impact, saturation and release rebound. Check lift through final opening and settled position.",
        )
    if key in ("audit80", "audit76"):
        return dict(
            parent="20261213_2255_humano_replay/cases/bag_curl80",
            factor="audit",
            value=int(key[5:]) / 100,
            description="Compare left index/middle 80% (identical control to recover missing terminal geometry diagnostics) vs 76% of raw WBC. Measure last 20 poses by shape supports. Zero gate changes. Do not count identical control as new.",
            prediction="The old symmetric envelope may exclude a tilted object that fits. Test exact geometry independently. A further reduction may reduce impact but break carry.",
        )
    if key in ("spread06", "spread12", "spread21", "spread24"):
        return dict(
            parent="20261213_2304_humano_replay/cases/bag_episode46",
            factor="spread",
            value=int(key[6:]) / 100,
            description="Opening transition only: left shoulder roll outward via smooth envelope [open-50,open-12,open+22,open+92]. No hand, leg, planner or closing changes.",
            prediction="Early separation between left fingers and hip should reduce opening self-contact below 30 N. Check new trajectory drift, grip and containment.",
        )
    if key in ("right18", "right24"):
        return dict(
            parent="20261213_2308_humano_replay/cases/bag_spread24",
            factor="right",
            value=int(key[5:]) / 100,
            description="Only right shoulder roll outwards over the same hand opening envelope; left stays at 0.24, WBC and V2 unchanged.",
            prediction="The remaining right index to hip impact around tick 90 should decrease. Check both sides after movement and wrist deviation over the entire source window.",
        )
    if key in ("stride10", "stride18", "stride20", "stride23", "stride35", "stride60"):
        return dict(
            parent="20261213_2310_humano_replay/cases/bag_right24",
            factor="stride",
            value=int(key[6:]) / 100,
            description="Mode0 V2 window only. Interpolate planned leg angle and velocity references toward source-aligned joint poses and velocities at the declared pose_ratio. No original token. Planned root attitude, hand commands, reference and speed/heading logic unchanged.",
            prediction="Reducing planned leg deviation may reduce phase tracking error during walking. Check ankle collision, hold through release and bin alignment.",
        )
    if key in ("gain150", "gain185"):
        return dict(
            parent="20261213_2318_humano_replay/cases/bag_stride23",
            factor="gain",
            value=int(key[4:]) / 100,
            description="Increase only V2 XY feedback gain from 1.15, with prior 23% leg pose ratio, speed cap, shoulder compensation, clocks and WBC fixed.",
            prediction="Increasing path feedback may reduce drift and close the gap to the bin; watch for knee impact and renewed joint deviation.",
        )
    if key in ("lateral09", "lateral12", "lateral14", "lateral20"):
        return dict(
            parent="20261213_2323_humano_replay/cases/bag_gain185",
            factor="lateral",
            value=-int(key[7:]) / 100,
            description="Only V2 terminal waypoint Y. Smooth offset from stop-200 to stop-10, held through preview. Based on prior try11 release +23.3 cm Y miss. Keep source-clock fidelity references, bin location, hand targets, planner gain and all physics fixed.",
            prediction="A lateral goal offset should bring the gripped payload over the bin before commanded opening. Check leg clearance, path error and accidental drops.",
        )
    if key in ("ease04", "ease08"):
        return dict(
            parent="20261213_2325_humano_replay/cases/bag_lateral12",
            factor="ease",
            value=int(key[4:]),
            description="Smooth only the seven left WBC joints from grasp to open over 4 or 8 control ticks, starting at WBC release. Unchanged physical and quality gates. Publication additionally checks opposed-over-bin in all 20 ticks before opening and last opposition -1 through +9.",
            prediction="A gentler release over the opening may reduce rebound into the side wall. Verify unchanged pre-release grasp and clearance at rest.",
        )
    if key in ("center40", "center75", "center95", "center110"):
        return dict(
            parent="20261213_2325_humano_replay/cases/bag_lateral12",
            factor="center",
            value=int(key[6:]) / 100,
            description="Only left wrist reference via offline arm IK during deposit. Smooth teleop-relative shift toward bin by specified fraction of lateral12 try11 WBC release XY error, preserving reference orientation. No online IK or tape import. Check unchanged entry phases, clearance, release, all original gates and independent release timing before publication.",
            prediction="Moving the suspended payload nearer the bin center should clear the rim and let the tie settle without pressing against a side wall.",
        )
    if key in ("soft08", "soft14"):
        return dict(
            parent="20261213_2336_humano_replay/cases/bag_center75",
            factor="soft",
            value=int(key[4:]),
            description="Smooth the WBC closing step on seven left fingers only, cubic window centered on original WBC close. Preserve hold amplitude, release, arm IK reference, mobile and all gates.",
            prediction="Only the impact at closure exceeded grip limit on center75 try03. Reducing closing velocity may retain opposition without that peak. Evaluate actual landing and forces after full G.",
        )
    if key in ("separate1", "separate2"):
        return dict(
            parent="20261213_2336_humano_replay/cases/bag_center75",
            factor="separate",
            value=int(key[-1]),
            description="Open thumb first (1) or index/middle first (2) at WBC release, keep other digits in grasp for three extra ticks then open. Preserve pre-release wrist IK and all other actions. No object forces or parameter changes.",
            prediction="A three-tick split release may steer the tilted handle away from side contact, with opposing order controlling the direction. Measure opening impulse, last opposition and final clearance.",
        )
    if key in ("land60", "land100"):
        return dict(
            parent="20261213_2336_humano_replay/cases/bag_center75",
            factor="land",
            value=int(key[4:]) / 100,
            description="Add only an offline left wrist IK offset proportional to center75 try11 final XY miss, preserving per-frame wrist orientation, wrist correction envelope, hands, source clock and original gates.",
            prediction="An offset opposing the previous resting error may allow the tie to settle on the bin floor along the diagonal with positive side clearance. Check release timing and movement drift.",
        )
    raise ValueError(key)


def planner(c, prior):
    if c["factor"] == "walk":
        from mobile import config

        return dict(config(c["value"]), start=740, stop=1250, full=True, bend=0.18)
    if c["factor"] == "stride":
        return dict(prior["mobile"], pose_ratio=c["value"])
    if c["factor"] == "gain":
        return dict(prior["mobile"], gain=c["value"])
    if c["factor"] == "lateral":
        return dict(prior["mobile"], terminal_y=c["value"])
    return prior.get("mobile")


def transform(m, b, h, row, c):
    x = b.copy()
    u = h.copy()
    n = len(x)
    k = 65 + row["closure"]
    value = c["value"]
    if c["factor"] in ("squat", "depth", "dip"):
        ramp = profile(
            n, [(0, 0), (k - 111, 0), (k - 17, 1), (k + 38, 1), (k + 134, 0), (n - 1, 0)]
        )
        if c["factor"] == "dip":
            ramp = profile(
                n, [(0, 0), (k - 27, 0), (k + 19, 1), (k + 39, 1), (k + 134, 0), (n - 1, 0)]
            )
        ids = [7, 10, 11, 13, 16, 17]
        corr = value * ramp[:, None] * np.tile([-0.56, 1, -0.44], 2)
        low, high = np.array([m.joint(BODY[i - 7]).range for i in ids]).T
        x[:, ids] = np.clip(x[:, ids] + corr, low, high)
    elif c["factor"] in ("grip", "curl"):
        require(
            np.array_equal(
                np.where((np.diff(u[:, :7], axis=0) != 0).any(axis=1))[0] + 1, [97, 567, 1456, 1634]
            )
            and not u[1456, :7].any(),
            "WBC grasp window",
        )
        require(all("index" in name or "middle" in name for name in HAND[3:7]), "joint order")
        offset = 3 if c["factor"] == "curl" else 0
        u[567:1456, offset:7] *= value
    elif c["factor"] == "audit":
        if value != 0.8:
            u[567:1456, 3:7] *= value / 0.8
    elif c["factor"] in ("spread", "right"):
        t = row["events"]["opening"]
        ramp = profile(n, [(0, 0), (t - 50, 0), (t - 12, 1), (t + 22, 1), (t + 92, 0), (n - 1, 0)])
        side = "right" if c["factor"] == "right" else "left"
        if side == "right":
            value = -value
        j = BODY.index(side + "_shoulder_roll_joint")
        x[:, 7 + j] = np.clip(x[:, 7 + j] + value * ramp, *m.joint(BODY[j]).range)
    elif c["factor"] == "arm_refine":
        from bag_refine import plan as refine_arm

        x = refine_arm(m, b, row, c["value"], c.get("deposit_only", False))
    elif c["factor"] == "hang":
        x = carry_reference(m, b, value)
    elif c["factor"] in ("center", "land"):
        from phase_bag import center

        x, _ = center(m, b, row, c)
    elif c["factor"] == "separate":
        t = row["events"]["release"]
        ids = slice(3, 7) if value == 1 else slice(0, 3)
        require(not h[t : t + 3, :7].any() and h[t - 1, ids].any(), "left release edge")
        u[t : t + 3, ids] = h[t - 1, ids]
    elif c["factor"] == "soft":
        k = row["events"]["close"]
        a = k - value // 2
        stop = a + value
        require(np.all(u[a:k, :7] == 0) and np.all(u[k : stop + 1, :7] == u[k, :7]), "closing step")
        u[a : stop + 1, :7] = u[k, :7] * profile(value + 1, [(0, 0), (value, 1)])[:, None]
    elif c["factor"] == "ease":
        k = row["events"]["release"]
        require(np.all(h[k : k + value, :7] == 0) and np.any(h[k - 1, :7]), "WBC opening")
        u[k : k + value, :7] = h[k - 1, :7] * profile(value + 1, [(0, 1), (value, 0)])[1:, None]
    elif c["factor"] not in ("walk", "stride", "gain", "lateral"):
        raise ValueError(c)
    return x, u


def probe(m, b, u, q, k, release=1451, opening=97):
    d = mj.MjData(m)
    bi = indices(m, BODY)
    hi = indices(m, HAND)
    events = []
    for i in [0, opening + 2, k - 30, k - 6, k, k + 10, k + 35, k + 75, release]:
        d.qpos[:] = q
        d.qpos[:7] = b[i, :7]
        d.qpos[bi] = b[i, 7:]
        d.qpos[hi] = u[i]
        mj.mj_forward(m, d)
        residual = balance_error(m, d)
        require(
            np.isfinite(d.qacc).all() and not d.warning.number.any() and residual < 0.01,
            "bag static FK",
        )
        contacts = [
            (m.body(m.geom_bodyid[g]).name, m.body(m.geom_bodyid[t]).name, c.dist)
            for c in d.contact
            for g, t in [c.geom]
            if m.geom_bodyid[g] and m.geom_bodyid[t]
        ]
        events.append(
            dict(
                tick=i,
                wrist=d.body("left_wrist_yaw_link").xpos.copy(),
                digits=digits(d),
                bias_rad=d.qfrc_bias[hi[:7] - 1] / 1.5,
                residual=residual,
                contacts=contacts,
            )
        )
    return events


def digits(d):
    return np.stack(
        [d.body("left_hand_" + part + "_link").xpos for part in ("thumb_2", "index_1", "middle_1")]
    )


def build(out, key):
    if key.startswith("episode"):
        from phase_bag import build as phase_build

        return phase_build(out, int(key[7:]))
    c = treatment(key)
    if c["factor"] in (
        "spread",
        "right",
        "stride",
        "gain",
        "lateral",
        "ease",
        "center",
        "soft",
        "separate",
        "land",
        "hang",
    ):
        from phase_bag import updated

        row, q, b, h = updated(out, key, c)
        if c["factor"] == "hang":
            row["carry_projection"] = carry_projection(model(out), parent_case(c), c["value"])
            row["reference"] += (
                " Parent land60 includes offline left wrist IK at release. Left elbow and wrist roll reference change only for carry."
            )
        if c.get("carry_parent"):
            prior = read(parent_case(c) / "profile.json")
            row["carry_projection"] = prior["carry_projection"]
            row["reference"] += (
                " Inherit hang55 left elbow and wrist roll during carry. Adjust only end-phase offline wrist IK."
            )
        return row, q, b, h
    a = parent_case(c)
    row, q, b, h = transfer(out, "trash_wbc")
    m = model(out)
    base = np.load(a / "input.npz")
    prior = read(a / "profile.json")
    require(
        prior["raw_sha"] == sha(row["raw"]) and row["proxy"] and row["lane"] == "trash",
        "source mismatch",
    )
    require(
        np.array_equal(base["initial"], q)
        and all(sha(a / k) == sha(out / k) for k in ("reference.npz", "scene.xml")),
        "scene or reset drift",
    )
    if c["factor"] == "squat":
        require(
            np.array_equal(b, base["body"]) and np.array_equal(h, base["hands"]), "first parent"
        )
    for k in ("body", "hands", "initial"):
        require(
            digest(base[k])
            == prior[{"body": "body_sha", "hands": "hand_sha", "initial": "initial_sha"}[k]],
            "parent array",
        )
    cfg = planner(c, prior)
    x, u = transform(m, base["body"], base["hands"], row, c)
    rgb = A / "real/trash0.mp4"
    lineage = A / "real/trash0.json"
    require(sha(rgb) == read(lineage)["sha256"] and row["revision"] in read(lineage)["url"], "rgb")
    row["inputs"] += list(map(str, [rgb, lineage]))
    row.update(
        approach=key,
        treatment=c,
        prediction=c["prediction"],
        reference=row["reference"]
        + " 100g rigid bag proxy (ellipsoid plus capsule), floor and bin. No depth or measured mass. Review only.",
    )
    if c["factor"] == "audit":
        row["hand_interface"] += (
            f"; left index and middle only ticks 567..1455 scaled by {c['value']} relative to raw"
        )
    if c["factor"] == "curl":
        row["hand_interface"] += (
            f"; left index and middle only ticks 567..1455 scaled by {c['value']}"
        )
    if c["factor"] == "grip":
        row["hand_interface"] += f"; left ticks 567..1455 scaled by {c['value']}"
    if cfg:
        from mobile import targets

        row.update(mobile=cfg, local_sha=digest(targets(m, x)))
    delta = x - b
    row["reference_change"] = dict(
        max_abs_rad=np.max(abs(delta[:, 7:]), axis=0),
        joint_speed_peak_rad_s=50 * np.max(abs(np.diff(x[:, 7:], axis=0))),
        hand_delta_peak_rad=abs(u - h).max(),
    )
    save(out / "static_contact.json", probe(m, x, u, q, 65 + row["closure"]))
    return row, q, x, u


def freeze(folder, record, files, rt):
    rows = [r for r in record["cases"] if "treatment" in r]
    if not rows:
        return
    require(
        len(rows) == len(record["cases"])
        and len({(r["treatment"]["parent"], r["treatment"]["factor"]) for r in rows}) == 1,
        "separate single-factor cohorts",
    )
    c = rows[0]["treatment"]
    a = parent_case(c)
    parent = a.parents[1]
    old = read(parent / "experiment.json")
    require(
        read(parent / "execution_audit.json")["passed"]
        and read(parent / "runtime.json")["model_sha256"] == rt["model_sha256"],
        "parent",
    )
    for k, v in read(parent / "contract.sha256").items():
        require(sha(parent / k) == v, "parent contract")
    require(
        old["physics"]["acceptance_thresholds"] == record["physics"]["acceptance_thresholds"],
        "physical or motion gates changed",
    )
    files.extend(
        parent / k
        for k in [
            "experiment.json",
            "physics.json",
            "runtime.json",
            "execution_audit.json",
            "contract.sha256",
        ]
    )
    files.extend(a / k for k in ("scene.xml", "profile.json", "reference.npz", "input.npz"))
    frozen = read(parent / "hashes.json")
    for k in ("scene.xml", "profile.json", "reference.npz", "input.npz"):
        require(frozen[str(a / k)] == sha(a / k), "parent input hash " + k)
    files.append(parent / "hashes.json")
    if c["factor"] == "source":
        from phase_bag import compare

        compare(a, read(a / "profile.json"))
    z = np.load(a / "input.npz")
    for r in rows:
        case = folder / "cases" / r["name"]
        y = np.load(case / "input.npz")
        require(
            read(parent / "physics.json")[a.name] == read(folder / "physics.json")[case.name],
            "physics",
        )
        if c["factor"] == "source":
            compare(case, r)
            continue
        expect = transform(model(case), z["body"], z["hands"], r, r["treatment"])
        require(
            all(
                np.array_equal(y[k], v)
                for k, v in zip(("initial", "body", "hands"), (z["initial"], *expect))
            ),
            "treatment",
        )
        require(
            r.get("mobile") == planner(r["treatment"], read(a / "profile.json")), "planner config"
        )
    if rows[0].get("mobile"):
        from campaign import interface

        cfg = rows[0]["mobile"]
        start, stop = cfg["start"], cfg["stop"]
        count = len(range(start, stop, cfg["period"]))
        if c["factor"] == "source":
            start = "mobile.start"
            stop = "mobile.stop"
            count = {
                r["name"]: len(
                    range(r["mobile"]["start"], r["mobile"]["stop"], r["mobile"]["period"])
                )
                for r in rows
            }
        stages = record["control"]["stage_interfaces"]
        stages[0]["stage"] = f"reference mode0 before {start}"
        stage = interface(
            f"ticks [{start}, {stop})",
            "mode0",
            "Measured root vs V2 ten-orientation reference, source upper joint angles, WBC hands as declared per case under hand_interface",
        )
        stage.update(
            handoff_rule="Preserve controller history; initialize planner at measured pose, no fallback.",
            lower_body_interface="CPU V2 PLAN, replan every 15 ticks from actual root XY with 42 tick preview, 24 heading preview. Mode 1 velocity or mode 4 idle. Seeds from 17. Symmetric .18rad knee bias as HIW, no detour unless specified.",
        )
        if "pose_ratio" in cfg:
            stage["lower_body_interface"] += (
                " Leg pose and speeds after knee bias interpolated toward source-based body at each case mobile.pose_ratio."
            )
        stages.insert(1, stage)
        end = interface(
            f"ticks {stop} to end",
            "mode0",
            "Original re-encoded body reference and WBC hands per case hand_interface",
        )
        end["handoff_rule"] = "Uninterrupted history, actual root quaternion, no fallbacks"
        stages.insert(2, end)
        record["pipeline"]["planner_identity_and_prompt_hash"] = (
            "mobile.Mobile and native_sonic.Sonic.plan_legs, deterministic, no prompt"
        )
        record["budget"]["feedback_calls"] = (
            f"{count} planner calls in complete direct run, none during G or certification"
        )
    record["purpose"].update(
        baseline_paths=[str(parent)],
        planned_changes=[
            c["parent"] + " -> " + c["description"],
            "Additional static and selected-tick diagnostic measurements. Preserve G, object XY only on retries, fixed bin, PD, clock and quality gates.",
        ],
        known_confounders=[
            "Rigid proxy of a deformable bag. Scene from contact estimates. No training. G projects each new tape separately."
        ],
    )
    record["metrics"].update(
        endpoint_error_definition="Source-clock fidelity, first touch >=65, thumb and opposing digit at lift >.045m for >=15 ticks, XY carry >.35m under contact >=10 ticks, release over bin, stable containment last 20 ticks. Outer wrist and joint deviations include all non-manipulation phases. No IK."
    )
    record["control"]["stage_interfaces"][0]["target_source"] = (
        "Reference joints with declared single factor, measured root orientation, WBC commands per case hand_interface, no original latent."
    )

    if rows[0].get("ik_plan"):
        stages[2]["target_source"] = (
            "mode0 via original pose reference with left arm offline IK near release, actual quaternion and WBC hands per case hand_interface"
        )
        record["metrics"]["endpoint_error_definition"] = record["metrics"][
            "endpoint_error_definition"
        ].replace(
            "No IK.",
            "Offline reference IK, maximum translation and rotation residuals in cases/*/profile.json ik_plan. Executed pose compared to original.",
        )
        record["pipeline"]["planner_identity_and_prompt_hash"] += (
            "; phase_bag.center and clearance.vertical for trajectory retargeting"
        )
        record["purpose"]["planned_changes"].append(
            "Publication requires opposing contact over the bin for 20 ticks before WBC opening and last opposition from -1 to +9 ticks, independent of physical score."
        )
        files.append(Path(__file__).parent / "delivery/placement_review.py")
    if c["factor"] == "arm_refine":
        from bag_refine import check_pair

        check_pair(folder, record, files, old)
    if c["factor"] == "hang":
        check_carry(folder, record, files, old, parent, a)
    if c.get("carry_parent"):
        import json

        prior = read(a / "profile.json")
        require(
            old["budget"] == record["budget"]
            and old["physics"]["pd_parameters"]
            == json.loads(
                json.dumps(record["physics"]["pd_parameters"], default=lambda x: x.tolist())
            )
            and old["control"]["stage_interfaces"][2]["ik_used"]
            and old["control"]["stage_interfaces"][3:] == record["control"]["stage_interfaces"][3:],
            "paired carry release",
        )
        for row in rows:
            case = folder / "cases" / row["name"]
            require(
                row["treatment"].get("carry_parent")
                and all(
                    row[k] == prior[k]
                    for k in (
                        "raw_sha",
                        "revision",
                        "events",
                        "hand_sha",
                        "initial_sha",
                        "hand_interface",
                        "proxy",
                        "ticks",
                        "source_token_copy",
                        "source_token_mix",
                        "prefix",
                        "tail",
                        "release_review_required",
                        "mobile",
                        "carry_projection",
                    )
                )
                and sha(case / "scene.xml") == sha(a / "scene.xml")
                and sha(case / "reference.npz") == sha(a / "reference.npz"),
                "release match",
            )
            t = row["events"]["release"]
            with np.load(case / "input.npz") as data:
                require(
                    np.array_equal(data["body"][: t - 129], z["body"][: t - 129])
                    and np.array_equal(data["body"][t + 95 :], z["body"][t + 95 :]),
                    "release intervention",
                )
        record["control"] = old["control"]
        record["metrics"] = old["metrics"]
        record["purpose"]["hypothesis"] = (
            "Can a final-position correction compensate drift after the non-inverted carry without losing opposition, stable landing or fidelity? Proxy only."
        )
        record["purpose"]["planned_changes"][0] = (
            c["description"]
            + " Padded control ticks [1166,1390), preserve orientation target. Only adjust world XY amplitude as in the single-factor profiles. No motion change before or during the planner window."
        )


def geometry(m, row, x):
    """Minimum support-plane clearances in metres. For review only."""
    k = m.joint("payload_free").qposadr[0]
    return clearance(
        x[-20:, k : k + 3],
        rot(x[-20:, k + 3 : k + 7]).as_matrix(),
        row["bin_xy"],
        row["bin_height"],
    )


def clearance(position, rotation, bin_xy, height):
    axis = rotation[:, :, 2]
    results = {}
    for part, z, extent in [
        ("bag", -0.044, np.linalg.norm(rotation * np.array([0.073, 0.065, 0.09]), axis=-1)),
        ("tie", 0.094, 0.021 + 0.057 * abs(axis)),
    ]:
        c = position + z * axis
        results[part] = dict(
            wall_m=float((0.17 - abs(c[:, :2] - bin_xy) - extent[:, :2]).min()),
            rim_m=float((height - c[:, 2] - extent[:, 2]).min()),
            floor_m=float((c[:, 2] - 0.02 - extent[:, 2]).min()),
        )
    legacy = np.maximum(0.073 + 0.044 * abs(axis), 0.021 + 0.151 * abs(axis))
    results.update(
        frozen_wall_m=float((0.17 - abs(position[:, :2] - bin_xy) - legacy[:, :2]).min()),
        frozen_rim_m=float((height - position[:, 2] - legacy[:, 2]).min()),
        drift_m=float(norm(position - position[-1]).max()),
    )
    return results


def review(m, row, x, h, sides):
    from hiw_intake import review as basic

    events = basic(m, row, x, h, sides)
    d = mj.MjData(m)
    b = indices(m, BODY)
    hands = indices(m, HAND)
    force = np.array(sides)[:, 2:5].reshape(-1, 4, 3).max(1)
    pts = []
    frames = [
        95,
        99,
        108,
        250,
        420,
        485,
        525,
        545,
        555,
        561,
        566,
        570,
        575,
        580,
        590,
        605,
        625,
        655,
        700,
        750,
        890,
        950,
        995,
        1030,
        1090,
        1150,
        1200,
        1250,
        1337,
        1390,
        1451,
        1456,
        1460,
        1475,
        1550,
    ]
    release = 1456
    if "events" in row:
        e = row["events"]
        release = e["release"]
        frames = (
            [e["opening"] + t for t in (-2, 2, 11)]
            + [e["close"] + t for t in (-82, -42, -22, -12, -6, -1, 3, 8, 13, 23, 38, 58, 88, 133)]
            + [e["start"], e["stop"]]
            + list(range(e["start"] + 100, e["stop"], 100))
            + [release + t for t in (-65, -25, -5, 0, 4, 19, 50)]
        )
    for i in sorted(set(frames)):
        d.qpos[:] = x[i + 1]
        mj.mj_kinematics(m, d)
        w = d.body("left_wrist_yaw_link")
        obj = d.body("payload")
        pts.append(
            dict(
                tick=i,
                root=d.qpos[:3].copy(),
                knee=d.qpos[b[[3, 9]]],
                wrist=w.xpos.copy(),
                rotation=w.xmat.copy(),
                digits=digits(d),
                digit_N=force[i],
                observed=d.qpos[hands[:7]],
                command=h[i, :7],
                object=obj.xpos.copy(),
                handle_top=obj.xpos + obj.xmat.reshape(3, 3)[:, 2] * 0.172,
                grasp_axial=(digits(d) - obj.xpos) @ obj.xmat.reshape(3, 3)[:, 2],
                waist_elbow=d.qpos[b[[14, 18]]],
                grip_local=w.xmat.reshape(3, 3).T @ (obj.xpos - w.xpos),
            )
        )
    events["stages"] = pts
    events["geometry"] = geometry(m, row, x)
    if row.get("carry_projection"):
        events["tilt"] = tilt_summary(m, row, x)
    # A payload brushing a single finger over the bin after an earlier drop
    # must not get credit for a controlled placement in diagnostics.
    position = x[1:, m.joint("payload_free").qposadr[0] :][:, :3]
    digit = np.array(sides)[:, 2:5].reshape(-1, 4, 3) > 0.1
    opposed = (digit[:, :, 0] & digit[:, :, 1:].any(2)).any(1)
    over = (np.max(np.abs(position[:, :2] - row["bin_xy"]), axis=1) < 0.15) & (
        position[:, 2] > row["bin_height"]
    )
    release_digit = np.array(sides)[:, 2:5].reshape(-1, 4, 3)[release : release + 10]
    ix = m.joint("payload_free").qposadr[0]
    axes = rot(x[[release, release + 10, release + 25], ix + 3 : ix + 7]).as_matrix()[:, :, 2]
    events["release_summary"] = dict(
        handle_axis_start_200ms_500ms=axes,
        digit_normal_impulse_Ns=release_digit.sum((0, 1)) * 0.005,
        delta_position_m=position[release + 9] - position[release - 1],
    )
    events["opposed_over_bin"] = int((opposed & over).sum())
    events["opposed_over_bin_before_open"] = int((opposed & over)[release - 20 : release].sum())
    events["payload_max_speed_release_m_s"] = float(
        50 * norm(np.diff(position[release - 1 : release + 25], axis=0)).max()
    )
    return events


def carry_delta(n, amount):
    require(n == 1478 and amount in (0.4, 0.45, 0.5, 0.55), "carry correction belongs to bag 46")
    return profile(n, [(0, 0), (614, 0), (756, amount), (1035, amount), (1130, 0), (n - 1, 0)])


def carry_reference(m, body, amount):
    out = body.copy()
    wave = carry_delta(len(body), amount)
    for name, weight in [("left_elbow_joint", 0.25), ("left_wrist_roll_joint", 0.75)]:
        k = 7 + BODY.index(name)
        out[:, k] += weight * wave
        low, high = m.joint(name).range
        require(
            np.all((out[wave > 0, k] >= low) & (out[wave > 0, k] <= high)), "upper reference limits"
        )
    require(
        np.array_equal(out[:615], body[:615]) and np.array_equal(out[1130:], body[1130:]),
        "carry rejoin",
    )
    return out


def tilt_summary(m, row, x):
    first, last = row["events"]["close"], row["events"]["release"]
    i = m.joint("payload_free").qposadr[0]
    z = rot(x[first:last, i + 3 : i + 7]).as_matrix()[:, 2, 2]
    theta = np.degrees(np.arccos(np.clip(z, -1, 1)))
    return dict(
        window=[first, last],
        below_horizontal_frames=int((z < 0).sum()),
        max_tilt_deg=float(theta.max()),
        p95_tilt_deg=float(np.percentile(theta, 95)),
        below_horizontal_intervals=(np.flatnonzero(np.diff(np.r_[False, z < 0, False])) + first)
        .reshape(-1, 2)
        .tolist(),
    )


def carry_projection(m, parent, amount):
    """Apply a reference perturbation to measured parent poses, holding tie orientation fixed in the hand."""
    path = parent / "try11"
    cert = read(path / "replay.json")
    with np.load(path / "frames.npz") as f, np.load(parent / "reference.npz") as ref:
        x = f["qpos"]
        pose = ref["pose"]
    require(
        cert["certified"] and all(cert["matched"].values()) and digest(x) == cert["trace_sha"],
        "carry anchor",
    )
    d = mj.MjData(m)
    i = m.joint("payload_free").qposadr[0]
    k = indices(m, BODY)
    w = m.body("left_wrist_yaw_link").id

    def rotations(q):
        res = []
        for r in q[615:1130]:
            d.qpos[:] = r
            mj.mj_kinematics(m, d)
            res.append(d.xmat[w].reshape(3, 3).copy())
        return np.array(res)

    old = rotations(x)
    y = x.copy()
    y[:, k] = carry_reference(m, np.c_[x[:, :7], x[:, k]], amount)[:, 7:]
    new = rotations(y)
    a = rot(x[615:1130, i + 3 : i + 7]).as_matrix()[:, :, 2]
    changed = (new @ old.transpose(0, 2, 1) @ a[:, :, None])[:, :, 0]
    require(int((a[:, 2] < 0).sum()) == 348, "wrong inversion baseline")
    return dict(
        baseline_below_horizontal=348,
        window=[615, 1130],
        assumption="FK on measured poses with unchanged wrist-relative grip. Not physical execution.",
        min_predicted_z_cosine=float(changed[:, 2].min()),
        predicted_inverted_ticks=int((changed[:, 2] < 0).sum()),
        projected_joints_rad_p95=float(
            np.percentile(np.mean((y[65:-36, k] - pose[:, 7:]) ** 2, 1) ** 0.5, 95)
        ),
    )


def check_carry(folder, record, files, old, parent, base):
    import json

    prior = read(base / "profile.json")
    require(
        prior["release_review_required"]
        and prior["episode"] == 46
        and record["budget"] == old["budget"]
        and record["control"] == old["control"]
        and json.loads(json.dumps(record["physics"]["pd_parameters"], default=lambda x: x.tolist()))
        == old["physics"]["pd_parameters"],
        "carry setup",
    )
    files.extend([base / "try11/replay.json", base / "try11/frames.npz", base / "try11/plan.json"])
    for row in record["cases"]:
        case = folder / "cases" / row["name"]
        require(
            all(
                row[k] == prior[k]
                for k in (
                    "raw_sha",
                    "revision",
                    "events",
                    "hand_sha",
                    "initial_sha",
                    "hand_interface",
                    "proxy",
                    "ticks",
                    "source_token_copy",
                    "source_token_mix",
                    "prefix",
                    "tail",
                    "release_review_required",
                    "ik_plan",
                    "mobile",
                )
            )
            and sha(case / "scene.xml") == sha(base / "scene.xml")
            and sha(case / "reference.npz") == sha(base / "reference.npz"),
            "paired carry",
        )
        require(
            row["carry_projection"]["predicted_inverted_ticks"] == 0
            and row["carry_projection"]["projected_joints_rad_p95"] <= 0.19,
            "static projection",
        )
    record["purpose"]["hypothesis"] = (
        "Can a bounded carry-phase elbow and forearm rotation reduce inverted rigid-bag frames and preserve task, release, and motion quality? Same 100g proxy only."
    )
    record["purpose"]["planned_changes"][0] = (
        "Only vary scale of the fixed left elbow/wrist roll reference correction (1:3) over ticks 615..1129. Exact reference rejoin at 1130. Same release IK, fingers, G, feedback, acceptance and budget as land60. Separately record rigid tie tilt, no training."
    )
    for stage in record["control"]["stage_interfaces"][1:3]:
        stage["target_source"] += (
            " Left elbow and wrist roll reference correction during carry (ticks 615..1129 only)."
        )
    record["control"]["stage_interfaces"][2]["ik_used"] = True
    record["purpose"]["known_confounders"].append(
        "Parent uses offline release IK despite a false ik_used field. The new record declares the inherited IK. Posture correction may change later planner output, contact and placement."
    )
    record["metrics"]["orientation_error_definition"] += (
        ". Bag tilt from world +Z to local +Z on pre-control ticks [435,1295), degrees. Report maximum, P95, and negative vertical projection duration."
    )
