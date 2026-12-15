"""Compare our Liu & Gollub (1994) DNS (Re 19.33, Ca 0.009534, beta 6.4 deg, monochromatic 1.5/3/4.5/7 Hz from a flat
film, AMP 0.03) with their digitised wave profiles (figs 3, 6, 7, 8) and nonlinear wave speed (fig. 9).

Scaling: their h0 = h_N; 1 cm = 7.82 h_N (h_N = 1.279 mm); c/u_N = 1.5 c/u0 (digitised CSV has both).
From our snapshots (every 10 time units, last --window time units of each run):
  wavelength lambda = first maximum of the spatial autocorrelation of h' in the x window (dominant spacing; robust
  for multipeaked waves and for 7 Hz, where a crest moves ~1 wavelength between snapshots so tracking would alias);
  c = lambda * f* (waves periodic at the forcing frequency);
  h_max, h_min = mean of main crests / deepest troughs (at least 0.6 experimental wavelengths apart) in the window;
  profile: snapshot and x shift (within one wavelength) that minimise the rms against the experimental profile.
Windows: experimental figures inside the domain (x <= 100 cm, domain 102 cm) are compared in their own x range
(clipped at 100 cm); figures beyond the domain (120-170 cm) are compared with our saturated waves at 75-100 cm.
Their forcing amplitude is unknown (ours 0.03): it sets where waves saturate, not the saturated wave.
Usage: python liu_gollub_compare.py [--window 200] [--out DIR]
"""
import argparse, glob, os, sys
import numpy as np, h5py
from scipy.signal import find_peaks

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "pipeline", "extract_closures"))
from extract_closure_terms import compute_cell_centers, build_cartesian_cell_grid, scalar_to_matrix

STORE = os.environ.get("THINFILM_STORE", "/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml")
ODIR = f"{STORE}/datasets/BasC/DNS/oracle"; VDIR = f"{STORE}/datasets/BasC/DNS/validation/liu_gollub"
CM = 7.82  # h_N per cm
RUNS = {1.5: "f1_5Hz", 3.0: "f3Hz", 4.5: "f4_5Hz", 7.0: "f7Hz"}
FIGS = {1.5: ["fig3a", "fig3b", "fig3c"], 3.0: ["fig6"], 4.5: ["fig7a", "fig7b", "fig7c"], 7.0: ["fig8"]}
XMAX_CM = 100.0; SAT = (75.0, 100.0)
# experimental wavelength [cm] from the autocorrelation of the longest profile per frequency (figs 3c, 6, 7c, 8);
# used for the crest spacing rule (one main crest and one deepest trough per wavelength)
LAMBDA_EXP = {1.5: 19.76, 3.0: 8.74, 4.5: 5.34, 7.0: 3.17}


def params(path):
    p = {}
    for line in open(path):
        if "=" in line: k, v = line.split("=", 1); p[k.strip()] = v.split("#")[0].strip()
    return p


def load(freq, window):
    rd = f"{ODIR}/Re019_33_Ca0_00953_theta6_4_{RUNS[freq]}/run_t0"; p = params(f"{rd}/params.in")
    paths = sorted(glob.glob(f"{rd}/output/snapshot_*.h5")); tl = int(os.path.basename(paths[-1])[9:15])
    grid = None; out = []
    for pth in paths:
        if int(os.path.basename(pth)[9:15]) < tl - window: continue
        with h5py.File(pth, "r") as s:
            if grid is None:
                grid = build_cartesian_cell_grid(compute_cell_centers(s["Geometry/Points"][...], s["Topology"][...]))
            xm, ym, idx = grid
            f = scalar_to_matrix(s["Cells/f"][...], idx, xm.shape); t = float(np.asarray(s["Parameters/time"]).squeeze())
            T0 = float(np.asarray(s["Parameters/t0"]).squeeze())  # time scale [s]
        out.append((t, np.clip(f, 0, 1).sum(0) * (ym[1, 0] - ym[0, 0])))
    return xm[0] / CM, out, float(p["FREQ"]) * T0  # x [cm], [(t, h)], f*


def wavelength(x, h, lo, hi):
    w = (x >= lo) & (x <= hi); y = h[w] - h[w].mean(); dx = x[1] - x[0]
    ac = np.correlate(y, y, "full")[len(y) - 1:]; ac /= ac[0]
    pk, _ = find_peaks(ac, height=0.2)
    return pk[0] * dx if len(pk) else np.nan  # [cm]


def stats(x, snaps, lo, hi, fs, lam_e):
    """main crests / deepest troughs: peaks at least 0.6 lam_e (experimental wavelength, cm) apart."""
    hx, hn, lam = [], [], []
    for t, h in snaps:
        w = (x >= lo) & (x <= hi); d = max(1, int(0.6 * lam_e / (x[1] - x[0])))
        pk, _ = find_peaks(h[w], prominence=0.05, distance=d); tr, _ = find_peaks(-h[w], prominence=0.05, distance=d)
        hx += list(h[w][pk]); hn += list(h[w][tr]); lam.append(wavelength(x, h, lo, hi))
    lam = np.nanmedian(lam)
    return np.mean(hx), np.std(hx), np.mean(hn), np.std(hn), lam, lam * CM * fs  # c/u_N = lambda[h_N] f*


def best_profile(x, snaps, xe, he, lam):
    best = (np.inf, None)
    for t, h in snaps:
        for s in np.linspace(-lam, lam, 201):
            r = np.sqrt(np.mean((np.interp(xe, x + s, h) - he)**2))
            if r < best[0]: best = (r, (t, s, h))
    return best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--window", type=float, default=200)
    ap.add_argument("--out", default=f"{VDIR}/comparison"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    P = np.genfromtxt(f"{VDIR}/digitized/liu1994_profiles.csv", delimiter=",", names=True, dtype=None, encoding=None)
    V = np.genfromtxt(f"{VDIR}/digitized/liu1994_fig9_velocity.csv", delimiter=",", names=True, dtype=None, encoding=None)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    figs = [(fq, fg) for fq in RUNS for fg in FIGS[fq]]
    fig, axs = plt.subplots(len(figs), 1, figsize=(9, 1.9 * len(figs)), squeeze=False)
    print(f"{'f':>4s} {'fig':6s} {'x range cm':>13s} {'ours window':>12s} {'hmax ours':>10s} {'Exp':>6s} {'hmin ours':>10s} {'Exp':>6s} "
          f"{'lam ours cm':>11s} {'Exp':>6s} {'profile rms':>11s}")
    ctab = []; dump = {}   # dump: plotted curves for the paper figure (scripts/paper/fig03_validation.py)
    for k, (fq, fg) in enumerate(figs):
        if k == 0 or figs[k - 1][0] != fq:
            x, snaps, fs = load(fq, a.window)
            ve = V[(V["series"] == "nonlinear_exp")]; cexp = ve["c_over_uN"][np.argsort(abs(ve["f_Hz"] - fq))[:3]]
            cexp = cexp[abs(ve["f_Hz"][np.argsort(abs(ve["f_Hz"] - fq))[:3]] - fq) < 0.3]
            lam_f = LAMBDA_EXP[fq]; lo_s, hi_s = SAT; S = stats(x, snaps, lo_s, hi_s, fs, lam_f)
            ctab.append((fq, fs, snaps[0][0], snaps[-1][0], S, cexp))
        m = P["figure"] == fg; xe, he = P["x_cm"][m], P["h_over_h0"][m]
        o = np.argsort(xe); xe, he = xe[o], he[o]
        inside = xe.min() < XMAX_CM
        if inside:
            k_ = xe <= XMAX_CM; xe_c, he_c = xe[k_], he[k_]; lo, hi = xe_c.min(), xe_c.max()
        else:
            xe_c, he_c = xe, he; lo, hi = SAT
        S = stats(x, snaps, lo, hi, fs, lam_f)
        # experimental extrema (same rule) and wavelength in the same (clipped) range
        d = max(1, int(0.6 * lam_f / np.median(np.diff(xe_c))))
        pk, _ = find_peaks(he_c, prominence=0.05, distance=d); tr, _ = find_peaks(-he_c, prominence=0.05, distance=d)
        xg = np.linspace(xe_c.min(), xe_c.max(), 2000); lam_e = wavelength(xg, np.interp(xg, xe_c, he_c), xg[0], xg[-1])
        if inside:
            r, (t, s, h) = best_profile(x, snaps, xe_c, he_c, S[4]); xs, prof_lab = x + s, f"t = {t:.0f}, shifted {s:+.1f} cm"
        else:  # compare shape only: shift our 75-100 cm waves onto their window
            xe_sh = xe_c - xe_c.min() + SAT[0]; r, (t, s, h) = best_profile(x, snaps, xe_sh, he_c, S[4])
            xs, prof_lab = x + s + (xe_c.min() - SAT[0]), f"t = {t:.0f}, our {SAT[0]:.0f}-{SAT[1]:.0f} cm moved onto {xe_c.min():.0f} cm"
        print(f"{fq:4.1f} {fg:6s} {lo:6.0f}-{hi:5.0f} {('own' if inside else 'sat 75-100'):>12s} {S[0]:6.3f}±{S[1]:.2f} {np.mean(he_c[pk]):6.3f} "
              f"{S[2]:6.3f}±{S[3]:.2f} {np.mean(he_c[tr]):6.3f} {S[4]:11.2f} {lam_e:6.2f} {r:11.3f}")
        ax = axs[k, 0]; ax.plot(xe, he, color="k", lw=1.2, label="Liu & Gollub (1994)")
        w = (xs >= xe.min()) & (xs <= xe.max()); ax.plot(xs[w], h[w], color="#2a6fdb", lw=1.0, label="present DNS")
        dump.update({f"{fg}_xe": xe, f"{fg}_he": he, f"{fg}_xs": xs[w], f"{fg}_h": h[w], f"{fg}_f": fq, f"{fg}_inside": inside, f"{fg}_rms": r})
        ax.set_xlim(xe.min(), xe.max()); ax.set_ylabel("$h/h_N$"); ax.text(0.01, 0.85, f"{fq:g} Hz, {fg}: {prof_lab}", transform=ax.transAxes, fontsize=8)
        if inside: ax.axvline(XMAX_CM, color="0.8", lw=1)
    axs[-1, 0].set_xlabel("x [cm]"); axs[0, 0].legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout(); fn = f"{a.out}/liu_gollub_profiles.png"; fig.savefig(fn, dpi=130); print("wrote", fn)
    np.savez(f"{a.out}/liu_gollub_profiles.npz", **dump); print("wrote", f"{a.out}/liu_gollub_profiles.npz")
    print(f"\nwave speed (saturated waves, 75-100 cm): c = lambda f*")
    print(f"{'f':>4s} {'f*':>7s} {'t range':>10s} {'lambda h_N':>10s} {'c/u_N ours':>10s} {'Exp (fig 9)':>14s} {'hmax':>6s} {'hmin':>6s}")
    for fq, fs, t0, t1, S, cexp in ctab:
        print(f"{fq:4.1f} {fs:7.4f} {t0:4.0f}-{t1:4.0f} {S[4]*CM:10.1f} {S[5]:10.3f} {', '.join(f'{c:.2f}' for c in cexp):>14s} {S[0]:6.3f} {S[2]:6.3f}")


if __name__ == "__main__":
    main()
