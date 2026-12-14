"""Compare trials by matching initial state, accounting for re-encoded closed-loop motion."""

import json
from hashlib import sha256
from pathlib import Path
from proxy_variants import DAY, ROOT, check, read, frozen


def audit():
    timings = {}
    cases = []
    selected = []
    comparison = []
    keys = set()
    for minute in ["0635", "0637", "0638", "0640"]:
        p = DAY / f"20261214_{minute}_humano_replay"
        timings[p.name] = read(p / "timing.json")
        for key, entry in frozen(p)["cases"].items():
            c = p / "cases" / key
            row = read(c / "profile.json")
            trials = []
            for path in sorted(c.glob("try*/result.json")):
                x = read(path)
                check(x["status"] == "complete" and x["copied"] == x["mixed"] == 0, path)
                check(
                    sum(u["stop"] - u["start"] for u in x["phase_tracking"])
                    == row["ticks"] - row["prefix"] - row["tail"],
                    path,
                )
                trials.append(
                    dict(
                        trial=path.parent.name,
                        initial=x["initial_sha"],
                        token=x["token_sha"],
                        hand=x["hand_sha"],
                        integration=x["integration_sha"],
                        steps=x["steps"],
                        physical=x["physical"],
                        quality=x["quality"],
                        flags=x["flags"],
                        joints_p95=x["deformation"]["joints_rad"]["p95"],
                        external_N=x["metrics"]["external_peak"],
                        above=x.get("above_bin"),
                        contained=x.get("contained"),
                        max_radius_m=max(a["radial_bound_m"] for a in x["bin_audit"]["envelopes"]),
                        bottom_m=min(a["bottom_m"] for a in x["bin_audit"]["envelopes"]),
                        over_ticks=sum(u["ticks_over"] for u in x["phase_tracking"]),
                    )
                )
            check(
                len(trials) == entry["attempts"]
                and len({(t["token"], t["hand"]) for t in trials}) == 1,
                c,
            )
            if row["bend_crad"] == 22:
                comparison.append(dict(source=key, delay=row.get("release_delay", 0), **trials[2]))
                keys.add(
                    (row["body_sha"], row["raw_sha"], trials[2]["initial"], trials[0]["initial"])
                )
            if entry["selected"]:
                s = c / entry["selected"]
                z = read(s / "replay.json")
                check(
                    z["certified"]
                    and z["exact"]
                    and all(z["matched"].values())
                    and not z["pad_fidelity"]["training_allowed"]
                    and z["phase_tracking"] == read(s / "result.json")["phase_tracking"],
                    s,
                )
                selected.append(z["integration_sha"])
            cases.append(
                dict(
                    experiment=p.name,
                    source=key,
                    physical=sum(t["physical"] for t in trials),
                    quality=sum(t["quality"] for t in trials),
                    selected=entry["selected"],
                    attempts=trials,
                )
            )
    check(len(keys) == 1 and sorted(x["delay"] for x in comparison) == [0, 4, 8], "pairing")
    verify = DAY / "20261214_0641_replay_v22_check"
    v = frozen(verify)
    timings[verify.name] = read(verify / "timing.json")
    check(
        len(selected) == 1
        and selected == [x["integration"] for x in v["results"] if x["match"] and x["accepted"]],
        verify,
    )
    catalog = read(ROOT / "review_catalog.json")
    (item,) = [x for x in catalog["new"] + catalog["duplicates"] if x["integration"] in selected]
    check(
        item["split"] == "review"
        and not item["review"]["training_allowed"]
        and all(
            x["integration"] not in selected and x["source_id"] != item["source_id"]
            for x in read(ROOT / "training.json")["train"]
        ),
        "proxy leak",
    )
    (video,) = read(DAY / item["experiment_id"] / "comparison_video_sources.json")
    check(
        all(
            sha256(Path(video[k]).read_bytes()).hexdigest() == video["sha256"]
            for k in ("path", "shallow")
        )
        and video["right"] == item["path"]
        and int(video["nb_read_frames"]) == item["frames"],
        "video",
    )
    return dict(
        timings=timings,
        comparison=comparison,
        carry=item["review"]["carry"],
        video=video,
        cases=cases,
    )


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
