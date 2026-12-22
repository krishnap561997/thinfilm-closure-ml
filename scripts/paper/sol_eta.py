"""Remaining time of the running solitary marches (sol_march array tasks), from each run's t_end and the last run.log line.

    python scripts/paper/sol_eta.py JOBID=LIST [JOBID=LIST ...]     e.g. 55975096=full_b 56155841=linqxx
LIST is the run list under rom/solitary (<LIST>.txt, one run dir per line, line i = array index i).
Prints per job: running count, elapsed, estimated remaining (min / median / max, at the run's mean rate so far),
time-limit hits, and the slowest runs.
"""
import os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(__file__))
from style import SC

SOL = SC / "rom/solitary"


def secs(s):
    d = 0
    if "-" in s:
        d, s = s.split("-"); d = int(d)
    p = [int(x) for x in s.split(":")]
    while len(p) < 3:
        p = [0] + p
    return d * 86400 + p[0] * 3600 + p[1] * 60 + p[2]


def main():
    lists = dict(a.split("=") for a in sys.argv[1:])
    L = {j: [l.split()[0] for l in open(SOL / f"{n}.txt") if l.strip()] for j, n in lists.items()}
    out = subprocess.run(["squeue", "-u", os.environ["USER"], "-h", "-t", "R", "-o", "%i %M %l"],
                         capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        jid, el, lim = line.split()
        if "_" not in jid or jid.split("_")[0] not in L:
            continue
        a, i = jid.split("_"); d = L[a][int(i)]
        try:
            te = float([l for l in open(os.path.join(d, "input.txt")) if l.startswith("t_end")][0].split("=")[1])
            last = open(os.path.join(d, "run.log")).read().splitlines()[-1]
            t = float(re.search(r" t ([\d.e+-]+)", last).group(1)); w = float(re.search(r"wall ([\d.e+-]+)", last).group(1))
            left = (te - t) / (t / w) / 3600 if t > 0 else float("nan")
        except Exception:
            t = te = left = float("nan")
        rows.append((a, os.path.relpath(d, SOL), secs(el) / 3600, secs(lim) / 3600, t, te, left))
    for a in L:
        g = [r for r in rows if r[0] == a]
        if not g:
            print(f"{a} ({lists[a]}): nothing running"); continue
        lf = sorted(r[6] for r in g if r[6] == r[6])
        over = [r for r in g if r[6] == r[6] and r[2] + r[6] > r[3]]
        print(f"{a} ({lists[a]}): {len(g)} running, elapsed {min(r[2] for r in g):.0f}-{max(r[2] for r in g):.0f} h; "
              + (f"remaining min {lf[0]:.1f} h, median {lf[len(lf) // 2]:.1f} h, max {lf[-1]:.1f} h ({len(lf)} with estimates)"
                 if lf else "no estimates yet")
              + (f"; {len(over)} will hit the time limit" if over else ""))
        for r in sorted(g, key=lambda r: -(r[6] if r[6] == r[6] else 0))[:3]:
            print(f"   slowest: {r[1]}  t {r[4]:.0f}/{r[5]:.0f}  ~{r[6]:.1f} h left (limit in {r[3] - r[2]:.0f} h)")


if __name__ == "__main__":
    main()
