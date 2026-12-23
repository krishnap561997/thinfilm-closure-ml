"""Broadband held-out statistics for the paper (Table 3b, Figures 14, 15b, 16b, 18b); cached as a pickle.

Per case and source (DNS; ROM: Lavalle, final model seeds 0-4 with `_sg2`, double precision; the 5-seed ensemble when
its runs exist), over t >= T0 (1000) and X0 < x < X1 (20-760), ROM grid (DNS interpolated as in broadband.py):

  whole-domain stats (broadband.stats): mean, std, skewness of h, main-crest height mean and p90 (prominence >= std h),
      mean wavelength (spectral centroid), PDF distance to the DNS (Wasserstein-1 / std h_DNS);
  substrate thickness: mean of the minimum of h between consecutive main crests (Chang et al. 1996);
  pulse speed: shift of the windowed cross-correlation of h between snapshots 10 time units apart, searched over
      1 < c < 4.5 only (output every 10 time units; a speed is only unambiguous for pulses farther apart than 35 h_N,
      i.e. the large downstream pulses), median over windows of 100 h_N for x > 300;
  x-binned (bins of 60 h_N): mean main-crest height, mean substrate, mean crest spacing, pulse speed;
  crest-aligned mean profile of the top-tercile main crests (+-40 h_N), for the a posteriori wave-shape comparison
      (different noise realisations: a pointwise ROM - DNS error is not defined, so shapes are compared on average).
    python scripts/paper/broadband_stats.py [--cases ...]  -> structured_closure/paper/broadband_stats.pkl
"""
import argparse, os, pickle, sys
import numpy as np
from scipy.signal import find_peaks
sys.path.insert(0, os.path.dirname(__file__))
from style import SC, ROOT, LUMPED, STEPB
sys.path.insert(0, str(ROOT / "ml/structured_closure"))
import broadband as BB  # noqa: E402

T0 = 1000.0
BINS = np.arange(40.0, 761.0, 60.0)
HALF = 40.0
OUT = SC / "paper/broadband_stats.pkl"
ENS = "mlp_lumped_s0.5_L10_ext22_osfull_ens5_sg2"
MXTW = "abl22_tgt_mxtw_osfull_seed{}"   # ΔM_x + ΔT_w target, same inputs/constraints/band
LINQ = "abl22_tgt_mxtw_osfull_linqxx_seed{}"   # ΔM_x + ΔT_w + linear-only q_xx term


def sources():
    s = {"lavalle": BB.OUT + "/lavalle"}
    s.update({f"seed{k}": BB.OUT + "/" + LUMPED.format(k) + "_sg2" for k in range(5)})
    s["ensemble"] = BB.OUT + "/" + ENS
    s.update({f"mxtw{k}": BB.OUT + "/" + MXTW.format(k) + "_sg2" for k in range(5)})
    s.update({f"linq{k}": BB.OUT + "/" + LINQ.format(k) + "_sg2" for k in range(5)})   # linear-only q_xx (linqxx)
    s.update({f"sb{k}": BB.OUT + "/" + STEPB.format(k) + "_sg2" for k in range(3)})   # lumped, 11-step d_t q
    return s


def crests_troughs(x, row, s):
    pk, _ = find_peaks(row, prominence=max(s, 1e-6))
    tr = [pk[i] + int(np.argmin(row[pk[i]:pk[i + 1]])) for i in range(len(pk) - 1)]
    return pk, np.array(tr, int)


def pulse_speed(x, H, t, xlo, xhi, cmin=1.0, cmax=4.5):
    dx = x[1] - x[0]; dt = np.median(np.diff(t)); m = (x >= xlo) & (x < xhi); out = []
    lags = np.arange(int(cmin * dt / dx), int(cmax * dt / dx) + 1)
    for i in range(len(t) - 1):
        a = H[i, m] - H[i, m].mean(); idx = np.nonzero(m)[0]
        cc = []
        for L in lags:
            j = idx + L
            if j[-1] >= len(x): cc.append(-np.inf); continue
            b = H[i + 1, j] - H[i + 1, j].mean()
            cc.append(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        k = int(np.argmax(cc))
        if cc[k] > 0.5: out.append(lags[k] * dx / dt)
    return np.median(out) if out else np.nan


def analyse(x, H, t):
    st = BB.stats(x, H); s = st["std"]
    m = (x > BB.X0) & (x < BB.X1); xm = x[m]; Hm = H[:, m]
    sub, crest_pos, crest_h, sub_pos, spac, spac_pos = [], [], [], [], [], []
    segs = []; amps = []; nh = int(HALF / (x[1] - x[0]))
    for row in Hm:
        pk, tr = crests_troughs(xm, row, s)
        crest_pos += list(xm[pk]); crest_h += list(row[pk])
        sub += list(row[tr]); sub_pos += list(xm[tr])
        spac += list(np.diff(xm[pk])); spac_pos += list(0.5 * (xm[pk][1:] + xm[pk][:-1]))
        for j in pk:
            if nh <= j < len(row) - nh: segs.append(row[j - nh:j + nh + 1]); amps.append(row[j])
    crest_pos, crest_h, sub, sub_pos, spac, spac_pos = map(np.array, (crest_pos, crest_h, sub, sub_pos, spac, spac_pos))
    amps = np.array(amps); segs = np.array(segs); top = amps >= np.quantile(amps, 2 / 3) if len(amps) else []
    binned = {}
    for k, (v, p) in {"crest": (crest_h, crest_pos), "substrate": (sub, sub_pos), "spacing": (spac, spac_pos)}.items():
        binned[k] = np.array([v[(p >= a) & (p < b)].mean() if ((p >= a) & (p < b)).any() else np.nan for a, b in zip(BINS[:-1], BINS[1:])])
    binned["speed"] = np.array([pulse_speed(x, H, t, a, b) if a >= 100 else np.nan for a, b in zip(BINS[:-1], BINS[1:])])
    st.update(substrate=sub.mean(), spacing_mean=spac.mean(),
              speed=np.nanmedian([pulse_speed(x, H, t, a, a + 100) for a in range(300, 700, 100)]),
              binned=binned, shape=segs[top].mean(0) if len(segs) else None, shape_n=int(np.sum(top)),
              xi=(np.arange(-nh, nh + 1)) * (x[1] - x[0]))
    return st


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cases", nargs="+", default=BB.CASES)
    ap.add_argument("--names", nargs="+", default=None, help="only these sources (default: all)"); a = ap.parse_args()
    R = pickle.load(open(OUT, "rb")) if OUT.exists() else {}
    for case in a.cases:
        ref = BB.load_rom(os.path.join(BB.OUT, "lavalle", case), T0)
        xr = ref[1]
        td, Hd = BB.load_dns(case, T0, xr)
        D = analyse(xr, Hd, td); R[(case, "dns")] = D
        for name, d in sources().items():
            if a.names and name not in a.names: continue
            r = BB.load_rom(os.path.join(d, case), T0)
            if r is None or r[0][-1] < 1999 or not np.all(np.isfinite(r[2][-1])):
                print(f"{case} {name}: incomplete, skipped"); continue
            S = analyse(r[1], np.asarray(r[2]), r[0])
            S["pdf_dist"] = BB.wasserstein(S["values"], D["values"]) / D["std"]
            R[(case, name)] = S
        for name in ["dns"] + list(sources()):
            if (case, name) in R:
                v = R[(case, name)]
                print(f"{case} {name:9s} mean {v['mean']:.3f} std {v['std']:.3f} skew {v['skew']:.2f} crest {v['crest_mean']:.2f}/"
                      f"{v['crest_p90']:.2f} substrate {v['substrate']:.3f} lambda {v['wavelength']:.1f} speed {v['speed']:.2f} "
                      f"pdf {v.get('pdf_dist', 0):.3f}")
    for v in R.values():
        v.pop("values", None); v.pop("env", None)
    OUT.parent.mkdir(parents=True, exist_ok=True); pickle.dump(R, open(OUT, "wb")); print("wrote", OUT)


if __name__ == "__main__":
    main()
