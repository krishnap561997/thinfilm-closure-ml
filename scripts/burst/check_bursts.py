#!/usr/bin/env python3
"""Smoke-test check of burst runs (docs/plans/lumped-burst-plan.md, task 2, Gate S).

One line per run in a run list (setup_burst_runs.py):
  nprof   number of profile files (expected 100: T0+0.01 .. T0+1.00; no profile at T0)
  MB      mean profile size
  dt      PASS if time_minus < time and h_m != h in the last profile (event-order fix)
  inlet   relative RMS difference of the restart inlet signal against the source run
  snap    check_profile_restart.py result (inlet + profile vs 2D snapshot at T_END), if a snapshot exists
  budget  profile_budget.py, method b, σ 0.5: momentum residual at 1 step, Δ 0.1, 0.25, 0.45
  exit    exit line of the SLURM log (burst/logs)

    python scripts/burst/check_bursts.py $THINFILM_DATA/BasC/DNS/burst/lists/smoke.txt [--no-budget]
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "pipeline/extract_closures"
PARAM = Path(os.environ["THINFILM_DATA"]) / "BasC/DNS/param_space"
DELTAS = "0.1,0.25,0.45"


def run_py(args):
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def check(run, budget):
    run = Path(run)
    case = run.parent.name
    out = {"run": f"{case}/{run.name}"}
    profs = sorted((run / "profiles").glob("profile_*.h5"))
    out["nprof"] = len(profs)
    out["MB"] = np.mean([p.stat().st_size for p in profs]) / 1e6 if profs else 0
    if profs:
        with h5py.File(profs[-1]) as f:
            t, tm = (float(f["parameters"][k][()].squeeze()) for k in ("time", "time_minus"))
            dh = np.max(np.abs(f["h"][:] - f["h_m"][:]))
        out["dt"] = "PASS" if (tm < t and dh > 0) else f"FAIL(t-tm={t - tm:.2g},dh={dh:.2g})"
    else:
        out["dt"] = "-"
    if list((run / "output").glob("snapshot_*.h5")):
        rc, txt = run_py([EXT / "check_profile_restart.py", run, PARAM / case])
        m = re.search(r"rel RMS diff ([\d.eE+-]+)", txt)
        out["inlet"] = m.group(1) if m else "?"
        out["snap"] = "PASS" if rc == 0 else "FAIL"
    else:
        out["inlet"], out["snap"] = "-", "-"
    if budget and len(profs) > 2:
        with tempfile.NamedTemporaryFile(suffix=".csv") as tf:
            rc, txt = run_py([EXT / "profile_budget.py", run / "profiles", "--deltas", DELTAS,
                              "--x0", 50, "--centre-step", 0.05, "--csv", tf.name])
            rows = list(csv.reader(open(tf.name))) if rc == 0 else []
        if rows:
            hdr = rows[0]
            ib = next(i for i, h in enumerate(hdr) if h.startswith("mom b s"))
            out["budget"] = " ".join(f"{float(r[ib]):.3f}" for r in rows[1:])
        else:
            out["budget"] = "ERR"
    logs = sorted((Path(os.environ["THINFILM_DATA"]) / "BasC/DNS/burst/logs").glob("burst_*.out"))
    out["exit"] = "?"
    for lg in logs:
        txt = lg.read_text(errors="ignore")
        if str(run) in txt:
            m = re.search(r"exit (\d+)", txt)
            out["exit"] = m.group(1) if m else "running?"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_list", type=Path)
    ap.add_argument("--no-budget", action="store_true")
    a = ap.parse_args()
    runs = [l.strip() for l in a.run_list.read_text().splitlines() if l.strip()]
    cols = ["run", "nprof", "MB", "dt", "inlet", "snap", "exit"] + ([] if a.no_budget else ["budget"])
    print(f"budget columns: 1 step, Δ = {DELTAS} (method b, σ 0.5, x > 50)")
    print(" | ".join(cols))
    for r in runs:
        o = check(r, not a.no_budget)
        print(" | ".join(f"{o.get(c, '-'):.2f}" if c == "MB" else str(o.get(c, "-")) for c in cols), flush=True)


if __name__ == "__main__":
    main()
