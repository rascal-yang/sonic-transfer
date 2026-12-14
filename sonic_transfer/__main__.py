"""CLI for source reconstruction, simulation, and read-only evidence checks."""

import argparse
import sys
import time
import traceback
import unittest
from pathlib import Path

from .audit import audit, differences
from .common import BASELINE, now, read, require, save
from .evidence import load_accepted
from .pipeline import execute_case, replay
from .records import freeze, new_folder, verify_contract
from .source import prepare


def run(inputs, episodes, rounds):
    folder = new_folder()
    print(folder, flush=True)
    started = now()
    t = time.monotonic()
    try:
        freeze(folder, inputs, episodes, rounds)
        with (folder / "started.txt").open("x") as f:
            f.write(now())
        for s in read(folder / "experiment.json")["cases"]:
            verify_contract(folder)
            execute_case(folder / "cases" / str(s["ep"]), s["dls_rounds"])
        save(
            folder / "timing.json",
            dict(started_at=started, ended_at=now(), wall_s=time.monotonic() - t),
        )
        audit(folder)
        print(folder / "REPORT.md")
    except BaseException:
        save(
            folder / "technical_error.json",
            dict(
                ended_at=now(),
                started_at=started,
                wall_s=time.monotonic() - t,
                error=traceback.format_exc(),
            ),
        )
        raise


def main():
    if sys.argv[1:2] == ["_replay"]:
        path = Path(sys.argv[2]).resolve()
        require(
            not (path / "replay.json").exists() and read(path / "result.json")["accepted"],
            "Requires a new qualified candidate",
        )
        replay(path)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("test", help="offline tests, zero simulation steps")
    for name, description in [
        ("prepare", "convert raw MP references without stepping physics"),
        ("run", "freeze, simulate and audit the complete pipeline"),
        ("verify", "read-only verification of an existing certificate"),
    ]:
        p = commands.add_parser(name, help=description)
        p.add_argument("--episodes", type=int, nargs="+", default=[215, 216])
        if name == "verify":
            p.add_argument("--archive", type=Path, default=BASELINE)
        else:
            p.add_argument("--inputs", type=Path, default=BASELINE / "inputs")
        if name == "prepare":
            p.add_argument("--out", type=Path, required=True)
        if name == "run":
            p.add_argument(
                "--rounds",
                type=int,
                choices=[1, 2, 3],
                help="DLS rounds, defaults to 3 except 216 uses 2",
            )
    args = parser.parse_args()
    if args.action == "test":
        suite = unittest.defaultTestLoader.discover(
            str(Path(__file__).resolve().parents[1] / "tests")
        )
        require(suite.countTestCases() > 0, "Tests unavailable")
        sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
    require(
        len(set(args.episodes)) == len(args.episodes) and min(args.episodes) >= 0,
        "Use distinct nonnegative IDs",
    )
    if args.action == "run":
        run(args.inputs.resolve(), args.episodes, args.rounds)
    if args.action == "prepare":
        args.out.mkdir(parents=True, exist_ok=False)
        for i in args.episodes:
            prepare(args.inputs.resolve(), i, args.out / str(i))
    if args.action == "verify":
        for i in args.episodes:
            item = load_accepted(args.archive, i)
            if args.archive.resolve() == BASELINE.resolve():
                require(
                    not differences(args.archive / "cases" / str(i)),
                    "Baseline fingerprint mismatch",
                )
            print(
                f"{i} verified, {len(item['finger_targets'])} ticks, slip {item['settling']['slip_last_s_m'] * 1000:.3f} mm"
            )


if __name__ == "__main__":
    main()
