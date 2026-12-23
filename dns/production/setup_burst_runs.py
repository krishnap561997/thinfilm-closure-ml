#!/usr/bin/env python3
"""Set up burst restarts (docs/plans/lumped-burst-plan.md, task 1) and write a run list.

A burst restarts a production broadband case from one dump with filmflow_restart_profiles
and runs DURATION (default 1.0) time units, writing 1D column profiles every T_PROF (0.01).
Dumps are disabled. A 2D snapshot at the burst end is written only for T0 in SNAP_TIMES
(T0 = 300, 800, 1300, 1800: every 10th restart time, ~10 % of bursts) or with --snapshot.

    setup_burst_runs.py --times 1000 --snapshot --list smoke          # smoke test
    setup_burst_runs.py --list full                                    # all remaining bursts
    setup_burst_runs.py --root stepburst --cases train22 --duration 5 --n-step 11 --t-block 0.5 \
        --include-excluded --no-snap-times --list full                 # step bursts (step-burst-plan.md)
    sbatch --array=0-$((N-1)) dns/production/run_burst_array.sh $BURST/lists/<list>.txt

Layout: $THINFILM_DATA/BasC/DNS/burst/<case>/run_t<T0>/. Existing run directories are
skipped (so the full list leaves out the smoke-test bursts). Dump hygiene: a dump is
skipped if the cache-v2 dropped_t list of its case has a snapshot dropped as "overwritten
by unforced 10 Nov restart" in (T0 - 50, T0], since that dump may have been written by the
unforced run. Cases in BURST_EXCLUDE are skipped entirely. Nothing is submitted.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml/structured_closure"))
from data import split  # noqa: E402

DATA = Path(os.environ["THINFILM_DATA"])
STORE = Path(os.environ["THINFILM_STORE"])
PARAM = DATA / "BasC/DNS/param_space"
BURST = DATA / "BasC/DNS/burst"
# 22-case training set of the final models: extended development split minus the three low-We extra cases (11 Dec)
TRAIN22_DROP = ("Re020_Ca0_002_theta90", "Re040_Ca0_002_theta45", "Re040_Ca0_002_theta6_4")
SNAP_TIMES = {300, 800, 1300, 1800}
# Cases left out of the bursts (docs/decisions.md, 7 Dec 2026): the source record after t = 350 is an unforced
# restart (inlet RMS ~0.002 against 0.025), so every dump from t >= 350 holds a state of the unforced run.
BURST_EXCLUDE = {"Re080_Ca0_010_theta45": "source record unforced after t = 350 (decisions.md, 7 Dec)"}


def dropped_times(case):
    with h5py.File(STORE / f"codes/ml-models/cache_v2/{case}.h5") as f:
        return [t for t, why in json.loads(f.attrs["dropped_t"]) if "unforced" in why]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default="dev", help="'dev', 'train22' or comma-separated names")
    ap.add_argument("--root", default="burst", help="run root under BasC/DNS (default burst)")
    ap.add_argument("--build", default=None, help="build dir with filmflow_restart_profiles (default <root>/build "
                    "if it exists, else setup_profile_run.sh's default)")
    ap.add_argument("--n-step", type=int, default=0, help="step bursts: N_STEP (0 = off)")
    ap.add_argument("--t-block", type=float, default=0.5)
    ap.add_argument("--skip-steps", type=int, default=5)
    ap.add_argument("--include-excluded", action="store_true", help="ignore BURST_EXCLUDE")
    ap.add_argument("--no-snap-times", action="store_true", help="no 2D snapshots at SNAP_TIMES")
    ap.add_argument("--times", default="300:2000:50", help="start:stop:step or comma-separated T0")
    ap.add_argument("--duration", type=float, default=1.0)
    ap.add_argument("--t-prof", type=float, default=0.01)
    ap.add_argument("--snapshot", action="store_true", help="2D snapshot at the end of every burst")
    ap.add_argument("--list", required=True, help="run-list name, written to $BURST/lists/<name>.txt")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    global BURST
    BURST = DATA / "BasC/DNS" / a.root
    build = a.build or (str(BURST / "build") if (BURST / "build").is_dir() else None)
    if a.cases == "dev":
        cases = split()[0]
    elif a.cases == "train22":
        cases = split(extended=True, drop=TRAIN22_DROP)[0]
    else:
        cases = a.cases.split(",")
    # step bursts: one profile at T_END keeps a timed event alive until T_END (Basilisk stops when none is left)
    t_prof = a.duration if a.n_step > 0 else a.t_prof
    if ":" in a.times:
        t0, t1, dt = (int(v) for v in a.times.split(":"))
        times = list(range(t0, t1 + 1, dt))
    else:
        times = [int(v) for v in a.times.split(",")]

    runs, skipped = [], []
    for case in cases:
        if case in BURST_EXCLUDE and not a.include_excluded:
            skipped.append((case, "all", BURST_EXCLUDE[case]))
            continue
        bad = dropped_times(case)
        for T0 in times:
            run = BURST / case / f"run_t{T0}"
            dump = PARAM / case / f"dump-{T0:06d}"
            if not dump.exists():
                skipped.append((case, T0, "no dump"))
                continue
            if any(T0 - 50 < t <= T0 for t in bad):
                skipped.append((case, T0, "dump hygiene (unforced 10 Nov restart)"))
                continue
            if run.exists():
                skipped.append((case, T0, "run dir exists"))
                continue
            tout = a.duration if (a.snapshot or (T0 in SNAP_TIMES and not a.no_snap_times)) else 100000
            if not a.dry_run:
                run.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["bash", str(ROOT / "dns/production/setup_profile_run.sh"), case, str(T0),
                                str(a.duration), str(run), str(t_prof), str(tout)] + ([build] if build else []),
                               check=True, stdout=subprocess.DEVNULL)
                if a.n_step > 0:
                    with open(run / "params.in", "a") as fp:
                        fp.write(f"N_STEP = {a.n_step}\nT_BLOCK = {a.t_block}\nSKIP_STEPS = {a.skip_steps}\n")
            runs.append(str(run))

    lst = BURST / "lists" / f"{a.list}.txt"
    if not a.dry_run:
        lst.parent.mkdir(parents=True, exist_ok=True)
        lst.write_text("\n".join(runs) + "\n")
    by_reason = {}
    for c, t, why in skipped:
        by_reason.setdefault(why, []).append(f"{c}@{t}")
    print(f"{len(runs)} bursts -> {lst}{' (dry run)' if a.dry_run else ''}")
    for why, v in by_reason.items():
        print(f"skipped ({why}): {len(v)}" + (f"  {' '.join(v)}" if why != "no dump" or len(v) <= 20 else ""))


if __name__ == "__main__":
    main()
