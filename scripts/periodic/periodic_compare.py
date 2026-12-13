"""ROM vs DNS on the periodic set (01-plan.md A8).

Per (case, closure), each source fitted on its own run:
  linear stage   forced Fourier mode n: growth and phase speed over t > TMIN until 2|h_n| first reaches LIN_MAX
                 (per-case windows in WINDOW override this, e.g. a long start-up transient);
  saturated wave last TAIL of the run: mean h_max, h_min, crest speed (mode phase), and the crest-aligned,
                 time-averaged profiles of h and q (NP points per box) -> e_h, e_q = rms(ROM - DNS) / (DNS h_max - h_min).
Errors are relative to the DNS: g_err = growth_ROM / growth_DNS - 1, c_err, hmax_err = hmax_ROM / hmax_DNS - 1, ...

The DNS is cached per case in rom/periodic/dns_cache/<case>.npz. DNS_ALIAS maps a case to a better DNS run of the same
ROM box (Re20 k0.285 n2: the AR 8 rerun, 13 Dec).

  python scripts/periodic/periodic_compare.py [--closure lavalle 'mlp_*_sg2' ...] [--csv out.csv]
  python scripts/periodic/periodic_compare.py --fig fig.png --fig_cases C1 C2 ... --fig_closures lavalle mlp_..._sg2
Prints one row per closure group (seeds pooled: _seed<k> removed) with the mean |error| over the validation and test
lists, and writes the per-run CSV (default rom/periodic/compare.csv).
"""
import argparse, csv, fnmatch, glob, os, re, sys
import numpy as np
import h5py

DNS = os.path.join(os.environ["THINFILM_DATA"], "BasC/DNS/periodic")
OUT = os.path.join(os.environ["THINFILM_STORE"], "codes/ml-models/structured_closure/rom/periodic")
TMIN, LIN_MAX, TAIL, NP = 15.0, 0.25, 0.2, 256
WINDOW = {"Re040_Ca0_002_theta45_k0p140_n1": (20.0, 35.0)}   # start-up transient to t ~20, harmonic jump at t ~40
DNS_ALIAS = {"Re020_Ca0_010_theta45_k0p285_n2": "Re020_Ca0_010_theta45_k0p285_n2_ar8"}


def load_dns(case):
    src = DNS_ALIAS.get(case, case)
    fn = os.path.join(OUT, "dns_cache", f"{src}.npz")
    if os.path.exists(fn):
        z = np.load(fn); return z["t"], z["h"], z["q"], float(z["lx"]), int(z["n"])
    files = sorted(glob.glob(os.path.join(DNS, src, "profiles", "profile_*.h5")))
    T, H, Q = [], [], []
    for f in files:
        with h5py.File(f) as g:
            T.append(float(g["parameters"]["time"][0])); H.append(g["h"][()]); Q.append(g["q"][()])
            lx, n = float(g["parameters"]["lx"][0]), int(round(float(g["parameters"]["nwaves"][0])))
    t, h, q = np.array(T), np.array(H), np.array(Q)
    os.makedirs(os.path.dirname(fn), exist_ok=True); np.savez(fn, t=t, h=h, q=q, lx=lx, n=n)
    return t, h, q, lx, n


def load_rom(d):
    fn = os.path.join(d, "thinfilm_training_data.h5")
    if not os.path.exists(fn):
        return None
    with h5py.File(fn) as f:
        return f["time"][:], np.asarray(f["h"]), np.asarray(f["q"])


def stats(case, t, h, q, lx, n):
    k = 2 * np.pi * n / lx
    Hn = np.fft.rfft(h, axis=1)[:, n] / h.shape[1]
    A, ph = 2 * np.abs(Hn), np.unwrap(np.angle(Hn))
    if case in WINDOW:
        lo, hi = WINDOW[case]; w = (t >= lo) & (t <= hi)
    else:
        over = np.nonzero(2 * A >= LIN_MAX)[0]; t_end = t[over[0]] if over.size else np.inf
        w = (t > TMIN) & (t < t_end)
    g = c = np.nan
    if w.sum() >= 5:
        g = np.polyfit(t[w], np.log(A[w]), 1)[0]; c = -np.polyfit(t[w], ph[w], 1)[0] / k
    tail = t >= t[0] + (1 - TAIL) * (t[-1] - t[0])
    c_late = -np.polyfit(t[tail], ph[tail], 1)[0] / k
    xs = (np.arange(NP) + 0.5) / NP
    hp, qp = np.zeros(NP), np.zeros(NP)
    idx = np.nonzero(tail)[0][:: max(1, tail.sum() // 100)]
    for i in idx:
        x = (np.arange(h.shape[1]) + 0.5) / h.shape[1]
        s = x[np.argmax(h[i])] - 0.5                       # crest to mid-box
        hp += np.interp(xs + s, x, h[i], period=1.0); qp += np.interp(xs + s, x, q[i], period=1.0)
    return dict(growth=g, c=c, c_late=c_late, hmax=h[tail].max(1).mean(), hmin=h[tail].min(1).mean(),
                hprof=hp / len(idx), qprof=qp / len(idx), t_lin=(t[w][0], t[w][-1]) if w.sum() else (np.nan, np.nan))


def group(name):
    return re.sub(r"_seed\d+", "", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--closure", nargs="+", default=["*"])
    ap.add_argument("--csv", default=os.path.join(OUT, "compare.csv"))
    ap.add_argument("--fig", default=None)
    ap.add_argument("--fig_cases", nargs="+", default=[])
    ap.add_argument("--fig_closures", nargs="+", default=["lavalle"])
    a = ap.parse_args()
    lists = {s: [l.strip() for l in open(os.path.join(DNS, "lists", f"{s}.txt")) if l.strip()] for s in ("validation", "test")}
    cases = lists["validation"] + lists["test"]
    closures = sorted({os.path.basename(p) for p in glob.glob(os.path.join(OUT, "*")) if os.path.isdir(p)} - {"dns_cache"})
    closures = [c for pat in a.closure for c in closures if fnmatch.fnmatch(c, pat)]
    closures = list(dict.fromkeys(closures))

    rows, S = [], {}
    for case in cases:
        t, h, q, lx, n = load_dns(case)
        D = stats(case, t, h, q, lx, n); S[(case, "DNS")] = D
        amp = D["hmax"] - D["hmin"]
        for cl in closures:
            r = load_rom(os.path.join(OUT, cl, case))
            if r is None:
                continue
            R = stats(case, *r, lx, n); S[(case, cl)] = R
            rows.append(dict(case=case, set="validation" if case in lists["validation"] else "test", closure=cl,
                             growth=R["growth"], growth_dns=D["growth"], c=R["c"], c_dns=D["c"],
                             g_err=R["growth"] / D["growth"] - 1, c_err=R["c"] / D["c"] - 1,
                             hmax=R["hmax"], hmax_dns=D["hmax"], hmin=R["hmin"], hmin_dns=D["hmin"],
                             hmax_err=R["hmax"] / D["hmax"] - 1, hmin_err=R["hmin"] / D["hmin"] - 1,
                             clate_err=R["c_late"] / D["c_late"] - 1,
                             e_h=np.sqrt(np.mean((R["hprof"] - D["hprof"]) ** 2)) / amp,
                             e_q=np.sqrt(np.mean((R["qprof"] - D["qprof"]) ** 2)) / amp))
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    keys = ["g_err", "c_err", "hmax_err", "hmin_err", "clate_err", "e_h", "e_q"]
    print(f"mean |error| over cases (and seeds); val = {len(lists['validation'])} cases, test = {len(lists['test'])}")
    print(f"{'closure group':34s} {'set':>4s} {'n':>4s} " + " ".join(f"{k:>9s}" for k in keys))
    for gname in dict.fromkeys(group(c) for c in closures):
        for s in ("validation", "test"):
            sel = [r for r in rows if group(r["closure"]) == gname and r["set"] == s]
            if not sel:
                continue
            print(f"{gname:34s} {s[:4]:>4s} {len(sel):4d} " + " ".join(f"{np.nanmean([abs(r[k]) for r in sel]):9.3f}" for k in keys))
    print(f"per-run rows: {a.csv}")

    if a.fig:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "savefig.dpi": 220, "savefig.bbox": "tight"})
        nc = len(a.fig_cases); fig, ax = plt.subplots(nc, 2, figsize=(8, 1.8 * nc), squeeze=False)
        xs = (np.arange(NP) + 0.5) / NP
        for i, case in enumerate(a.fig_cases):
            for j, (key, lab) in enumerate((("hprof", "h"), ("qprof", "q"))):
                ax[i, j].plot(xs, S[(case, "DNS")][key], "k", lw=1.4, label="DNS")
                for cl in a.fig_closures:
                    if (case, cl) in S:
                        ax[i, j].plot(xs, S[(case, cl)][key], lw=0.9, label=group(cl))
                ax[i, j].set_ylabel(lab); ax[i, j].set_xlim(0, 1)
            ax[i, 0].set_title(case, fontsize=7, loc="left")
        ax[0, 1].legend(fontsize=6, frameon=False); ax[-1, 0].set_xlabel("x / L_box (crest-aligned, time mean over last 20 %)")
        ax[-1, 1].set_xlabel("x / L_box")
        fig.tight_layout(); fig.savefig(a.fig); print("wrote", a.fig)


if __name__ == "__main__":
    main()
