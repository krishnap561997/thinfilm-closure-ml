"""One table of all broadband held-out results (PDF distance per case, mean, crest ratio, crashes).

Merges every rom/broadband/broadband_*.csv written by `ml/structured_closure/broadband.py analyse`.
When the same (case, closure) appears in several CSVs, the row with the latest t_last wins (ties: newest file).
Each run's status comes from its run directory: ok (reached t_end), crash@t (crash_states.h5 present),
running@t / partial@t (otherwise).

  python broadband_table.py                          # all closures found in the CSVs
  python broadband_table.py --closure lavalle 'mlp_lumped_*_sg2'   # glob patterns, in this order
  python broadband_table.py --update mlp_lumped_s0.5_L10_seed2_sg2 # analyse these runs first (writes broadband_upd_<name>.csv)
  python broadband_table.py --md table.md            # also write a markdown table

Mean PDF distance is over the cases that reached t_end; n_ok counts them (crashes are listed, not averaged).

Noise floor (plan P5, D3): runs named <closure>_ns<k> are the same closure with ROM inlet noise_seed k. They are left
out of the main rows (unless a --closure pattern names them); each listed closure that has them gets a row
"<closure> ±noise": per case the sd of pdf_dist over the realisations (the run without suffix is seed 1), then the
sd of the case-mean PDF distance and of the mean crest ratio over the realisations that finished every case.
"""
import argparse, csv, fnmatch, glob, os, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ml", "structured_closure"))
import broadband as BB  # noqa: E402

SHORT = {"Re020_Ca0_010_theta45": "Re20", "Re040_Ca0_040_theta45": "Re40", "Re080_Ca0_005_theta6_4": "Re80b6",
         "Re080_Ca0_010_theta90": "Re80b90", "Re120_Ca0_010_theta45": "Re120b45", "Re120_Ca0_020_theta90": "Re120b90",
         "Re200_Ca0_010_theta6_4": "Re200b6"}
T_END = 2000.0
NS = re.compile(r"_ns\d+$")


def load_rows():
    best = {}
    for fn in sorted(glob.glob(os.path.join(BB.OUT, "broadband_*.csv")), key=os.path.getmtime):
        with open(fn) as f:
            for r in csv.DictReader(f):
                if r["closure"] == "DNS":
                    continue
                key = (r["case"], r["closure"]); r["t_last"] = float(r["t_last"])
                if key not in best or r["t_last"] >= best[key]["t_last"]:
                    best[key] = r
    return best


def status(closure, case, t_last):
    d = os.path.join(BB.OUT, closure, case)
    if t_last is not None and t_last >= T_END - 1e-6:
        return "ok"
    if os.path.exists(os.path.join(d, "crash_states.h5")):
        return "crash" + ("" if t_last is None else f"@{t_last:.0f}")
    if t_last is None:
        return "missing" if not os.path.isdir(d) else "no-data"
    return f"partial@{t_last:.0f}"


def noise_row(n, reals, best, cases):
    """Row '<n> ±noise': sd over the inlet-noise realisations (sample sd, n-1)."""
    ok = {(c, r): float(best[(c, r)]["pdf_dist"]) for c in cases for r in reals
          if (c, r) in best and status(r, c, best[(c, r)]["t_last"]) == "ok"}
    cells, notes = [], []
    for c in cases:
        v = [ok[(c, r)] for r in reals if (c, r) in ok]
        cells.append(f"{statistics.stdev(v):.3f}" if len(v) > 1 else "-")
        if len(v) < len(reals): notes.append(f"{SHORT[c]} {len(v)}/{len(reals)}")
    full = [r for r in reals if all((c, r) in ok for c in cases)]
    means = [statistics.mean(ok[(c, r)] for c in cases) for r in full]
    crests = [statistics.mean(float(best[(c, r)]["crest_ratio"]) for c in cases) for r in full]
    sd = lambda v, f: f"{statistics.stdev(v):{f}}" if len(v) > 1 else "-"
    notes.insert(0, f"sd over {len(full)} noise realisations")
    return [f"{n} ±noise"] + cells + [sd(means, ".3f"), f"{len(full)}/{len(reals)}", sd(crests, ".3f"), "; ".join(notes)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--closure", nargs="+", help="closure names or glob patterns (order kept)")
    ap.add_argument("--update", nargs="+", default=[], help="run broadband.analyse on these closures first")
    ap.add_argument("--t0", type=float, default=1000.0)
    ap.add_argument("--md", help="also write a markdown table here")
    a = ap.parse_args()

    for name in a.update:
        BB.analyse([name], BB.CASES, a.t0, os.path.join(BB.OUT, f"broadband_upd_{name}.csv"))
    best = load_rows()
    found = sorted({c for _, c in best} | set(a.update))
    if a.closure:
        names = []
        for p in a.closure:
            names += [c for c in found if fnmatch.fnmatch(c, p) and c not in names
                      and (not NS.search(c) or NS.search(p))] or ([p] if "*" not in p else [])
    else:
        names = [c for c in found if not NS.search(c)]

    cases = BB.CASES
    head = ["closure"] + [SHORT[c] for c in cases] + ["mean", "n_ok", "crest", "notes"]
    table = []
    for n in names:
        cells, pd, cr, notes = [], [], [], []
        for c in cases:
            r = best.get((c, n)); st = status(n, c, r["t_last"] if r else None)
            if st == "ok":
                pd.append(float(r["pdf_dist"])); cr.append(float(r["crest_ratio"])); cells.append(f"{pd[-1]:.3f}")
            else:
                cells.append("x" if st.startswith("crash") else "-"); notes.append(f"{SHORT[c]} {st}")
        mean = f"{sum(pd) / len(pd):.3f}" if pd else "-"
        crest = f"{sum(cr) / len(cr):.2f}" if cr else "-"
        table.append([n] + cells + [mean, f"{len(pd)}/{len(cases)}", crest, "; ".join(notes)])
        reals = [n] + sorted((c for c in found if NS.sub("", c) == n and c != n), key=lambda c: int(c.rsplit("_ns", 1)[1]))
        if len(reals) > 1:
            table.append(noise_row(n, reals, best, cases))

    w = [max(len(str(row[i])) for row in [head] + table) for i in range(len(head) - 1)]
    for row in [head] + table:
        print(" ".join(f"{v:>{w[i]}s}" if i else f"{v:<{w[i]}s}" for i, v in enumerate(row[:-1])) + "  " + row[-1])
    print("\npdf_dist = Wasserstein distance of h PDFs / DNS std (t >= t0); x = crash; - = not finished/missing;"
          " mean and crest (mean crest-height ratio ROM/DNS) over finished cases only;"
          " ±noise rows: sd over inlet-noise realisations (_ns<k> runs; n_ok = realisations finishing all cases)")
    if a.md:
        with open(a.md, "w") as f:
            f.write("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n")
            for row in table:
                f.write("| " + " | ".join(row) + " |\n")
        print("wrote", a.md)


if __name__ == "__main__":
    main()
