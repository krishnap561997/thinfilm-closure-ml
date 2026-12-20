"""Per-model C2/C5 table from the time-marched solitary runs (solitary_march.py make lists).

  python solitary_table.py full_a full_b [--window 100] [--steady 1e-2] [--csv out.csv]

Status per run from run.log: running (no exit line yet), blew up (exit != 0 or non-finite crest data),
unsteady (exit 0 but |dc/c| between the last two windows > --steady), ok. Errors are c/3 against Chakraborty's
c_inf (C2) or the delta = 10 DNS c (C5), and h_m against the DNS h_m (C5), over ok runs only.
"""
import argparse
import csv
import math
import os
from collections import defaultdict

import numpy as np

from solitary_march import SOL


def run_status(d, window, steady):
    log = os.path.join(d, "run.log")
    txt = open(log).read() if os.path.exists(log) else ""
    ex = txt.split("\nexit ")[-1].split()[0] if "\nexit " in txt else None
    cs = dict(l.split(None, 1) for l in open(os.path.join(d, "case.txt")).read().splitlines())
    rec = dict(set=cs["set"], ref_c=float(cs["ref_c"]), ref_hm=float(cs["ref_hm"]), err_c=math.nan, err_hm=math.nan,
               t_end=math.nan, drift=math.nan)
    if ex is None:
        rec["status"] = "running"; return rec
    fn = os.path.join(d, "crest.csv")
    try:
        A = np.loadtxt(fn, delimiter=",", skiprows=1, unpack=True)
        t, x, hm = A[0], A[1], A[2]
    except (OSError, ValueError, IndexError):
        rec["status"] = "blew up"; return rec
    rec["t_end"] = t[-1] if t.size else 0.0
    if ex != "0" or t.size < 10 or t[-1] < 2 * window or not np.all(np.isfinite(x[-50:])):
        rec["status"] = "blew up"; return rec
    w1 = t > t[-1] - window
    w0 = (t > t[-1] - 2 * window) & ~w1
    c1 = np.polyfit(t[w1], x[w1], 1)[0]; c0 = np.polyfit(t[w0], x[w0], 1)[0]
    rec["drift"] = (c1 - c0) / c1
    rec["err_c"] = c1 / 3 / rec["ref_c"] - 1
    if not math.isnan(rec["ref_hm"]):
        rec["err_hm"] = hm[w1].mean() / rec["ref_hm"] - 1
    rec["status"] = "ok" if abs(rec["drift"]) <= steady else "unsteady"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lists", nargs="+")
    ap.add_argument("--window", type=float, default=100.0)
    ap.add_argument("--steady", type=float, default=1e-2)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    rows = []
    for name in a.lists:
        for d in open(os.path.join(SOL, name + ".txt")).read().split():
            tag, case = os.path.relpath(d, SOL).split("/", 1)
            r = run_status(d, a.window, a.steady)
            r.update(tag=tag, case=case); rows.append(r)
    by = defaultdict(list)
    for r in rows:
        by[r["tag"]].append(r)
    med = lambda v: np.median(np.abs(v)) if len(v) else math.nan  # noqa: E731
    mx = lambda v: np.max(np.abs(v)) if len(v) else math.nan  # noqa: E731
    print(f"{'model':48s} {'n':>3s} {'ok':>3s} {'uns':>3s} {'blow':>4s} {'run':>3s} | "
          f"{'C2 n':>4s} {'med|e|':>7s} {'max|e|':>7s} {'bias':>7s} | {'C5 n':>4s} {'c med':>6s} {'hm med':>6s}")
    for tag in sorted(by):
        R = by[tag]
        cnt = lambda s: sum(r["status"] == s for r in R)  # noqa: E731
        ok = [r for r in R if r["status"] == "ok"]
        e2 = np.array([r["err_c"] for r in ok if r["set"] == "c2"])
        c5 = [r for r in ok if r["set"] == "c5"]
        e5c = np.array([r["err_c"] for r in c5]); e5h = np.array([r["err_hm"] for r in c5])
        print(f"{tag:48s} {len(R):3d} {cnt('ok'):3d} {cnt('unsteady'):3d} {cnt('blew up'):4d} {cnt('running'):3d} | "
              f"{len(e2):4d} {med(e2):7.3f} {mx(e2):7.3f} {np.median(e2) if len(e2) else math.nan:+7.3f} | "
              f"{len(c5):4d} {med(e5c):6.3f} {med(e5h):6.3f}")
    if a.csv:
        keys = ["tag", "case", "set", "status", "t_end", "drift", "err_c", "err_hm", "ref_c", "ref_hm"]
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
