"""Compare our Denner et al. (2018) validation DNS (cases C3, C6) with the digitised experiment and Denner's DNS.

Quantities near x_m = 0.256 m: h_max/h_N, h_min/h_N, c/u_N (their Fig. 11) and the instantaneous h(x), u_s(x)
profiles (their Figs. 9-10). From our snapshots (every 5 time units, t >= --t0):
  h(x)   = column integral of f;  u_s(x) = u in the topmost cell with f >= 0.5;
  h_max, h_min = mean height of local maxima / minima of h(x) within x_m +- one wavelength, over all snapshots;
  c      = crest displacement between consecutive snapshots (crest nearest x_m), median;
  profile: last snapshot with a crest within lambda/2 of the experimental crest, shifted (<= lambda/4) to minimise the h rms vs the experiment.
Also Dhopeshwar et al. (2025) Fig. 4 (digitize_dhopeshwar.py) when its CSV exists: single-profile max/min/rms table, figure.
Usage: python denner_compare.py [--t0 400] [--out DIR]
"""
import argparse, glob, os, sys
import numpy as np, h5py
from scipy.signal import find_peaks

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "pipeline", "extract_closures"))
from extract_closure_terms import compute_cell_centers, build_cartesian_cell_grid, scalar_to_matrix, vector_x_to_matrix

STORE = os.environ.get("THINFILM_STORE", "/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml")
VDIR = f"{STORE}/datasets/BasC/DNS/validation/denner2018"
CASES = {"C3": "C3_Re45.1_f7Hz", "C6": "C6_Re77.0_f7Hz"}
XM = 0.256  # measurement position [m]
PICK = "last"
DHF = f"{STORE}/datasets/BasC/DNS/validation/dhopeshwar2025/digitized/dhopeshwar2025_fig4_digitized.csv"
DH = np.genfromtxt(DHF, delimiter=",", names=True, dtype=None, encoding=None) if os.path.exists(DHF) else None


def dget(case, q):
    m = (DH["case"] == case) & (DH["quantity"] == q) & (DH["source"] == "Dhopeshwar")
    return DH["x_m"][m], DH["value"][m]


def params(path):
    p = {}
    for line in open(path):
        if "=" in line:
            k, v = line.split("=", 1); p[k.strip()] = v.split("#")[0].strip()
    return p


def scales(p):
    nu = float(p["MU_L"]) / float(p["RHO_L"]); Re = float(p["RE"]); b = np.radians(float(p["ANGLE_DEG"]))
    hN = (3 * nu**2 * Re / (9.81 * np.sin(b)))**(1 / 3); uN = Re * nu / hN
    return hN, uN, float(p["FREQ"]) * hN / uN


def read(path, grid):
    with h5py.File(path, "r") as s:
        if grid[0] is None:
            cc = compute_cell_centers(s["Geometry/Points"][...], s["Topology"][...]); grid[:] = build_cartesian_cell_grid(cc)
        xm, ym, idx = grid
        f = scalar_to_matrix(s["Cells/f"][...], idx, xm.shape); u = vector_x_to_matrix(s["Cells/u.x"][...], idx, xm.shape)
        t = float(np.asarray(s["Parameters/time"]).squeeze())
    dy = ym[1, 0] - ym[0, 0]
    h = np.clip(f, 0, 1).sum(0) * dy
    liq = f >= 0.5; jtop = liq.shape[0] - 1 - np.argmax(liq[::-1], 0)
    us = u[jtop, np.arange(u.shape[1])]
    return t, xm[0], h, us


def extrema(x, h, lo, hi, lam):
    d = max(1, int(0.5 * lam / (x[1] - x[0])))
    pk, _ = find_peaks(h, distance=d, prominence=0.05); tr, _ = find_peaks(-h, distance=d, prominence=0.05)
    sel = lambda i: i[(x[i] >= lo) & (x[i] <= hi)]
    return sel(pk), sel(tr), pk


def run_case(name, t0, out):
    rd = f"{VDIR}/{CASES[name]}/run_t0"; p = params(f"{rd}/params.in"); hN, uN, fs = scales(p)
    paths = sorted(glob.glob(f"{rd}/output/snapshot_*.h5"))
    grid = [None, None, None]; snaps = []
    for pth in paths:
        if int(os.path.basename(pth)[9:15]) < t0: continue
        snaps.append(read(pth, grid))
    xm = XM / hN
    hmx, hmn, cs, ref = [], [], [], None
    for k, (t, x, h, us) in enumerate(snaps):
        lam0 = 2.4 / fs
        pk, tr, allpk = extrema(x, h, xm - lam0, xm + lam0, lam0)
        hmx += list(h[pk]); hmn += list(h[tr])
        if k + 1 < len(snaps):
            t2, _, h2, _ = snaps[k + 1]; _, _, allpk2 = extrema(x, h2, 0, x[-1], lam0)
            if len(pk) and len(allpk2):
                xc = x[pk[np.argmin(abs(x[pk] - xm))]]; d = x[allpk2] - xc; d = d[(d > 0) & (d < 0.6 * lam0 + 0.5 * 5 * 3)]
                if len(d): cs.append(d.min() / (t2 - t))
    c = float(np.median(cs)); lam = c / fs
    D = np.genfromtxt(f"{VDIR}/digitized/denner2018_fig9_fig10_digitized.csv", delimiter=",", names=True, dtype=None, encoding=None)
    F = np.genfromtxt(f"{VDIR}/digitized/denner2018_fig11_digitized.csv", delimiter=",", names=True, dtype=None, encoding=None)
    F = F[F["case"] == name][0]
    get = lambda q, s: (lambda m: (D["x_m"][m], D["value"][m]))((D["case"] == name) & (D["quantity"] == q) & (D["source"] == s))
    xe, he = get("h/hN", "Exp"); xce = xe[np.argmax(he)] / hN  # experimental crest [h_N]
    # profile: last snapshot with a crest within lam/2 of the experimental crest; shift crest onto it
    # pick = last: last snapshot with a crest within lam/2 of the experimental crest; pick = mean: among those, the one
    # whose crest height is nearest the mean crest height (a typical wave rather than whichever is last)
    cand = []
    for t, x, h, us in snaps[::-1]:
        _, _, allpk = extrema(x, h, 0, x[-1], lam)
        j = allpk[np.argmin(abs(x[allpk] - xce))]
        if abs(x[j] - xce) < 0.5 * lam: cand.append((abs(h[j] - np.mean(hmx)), t, x, h, us, j))
    _, t, x, h, us, j = cand[0] if PICK == "last" else min(cand, key=lambda c: c[0])
    # refine: shift (within +-lam/4 of crest alignment) minimising the h rms vs the experiment
    sh = np.linspace(-0.25 * lam, 0.25 * lam, 401)
    err = [np.mean((np.interp(xe / hN, x - x[j] + xce + s, h) - he)**2) for s in sh]
    ref = (t, (x - x[j] + xce + sh[int(np.argmin(err))]) * hN, h, us)
    rows = {"h_max/h_N": (np.mean(hmx), np.std(hmx), F["hmax_exp"], F["hmax_dns"]),
            "h_min/h_N": (np.mean(hmn), np.std(hmn), F["hmin_exp"], F["hmin_dns"]),
            "c/u_N": (c, np.std(cs), F["c_exp"], F["c_dns"])}
    print(f"\n{name}: Re {p['RE']}, h_N {hN*1e3:.3f} mm, u_N {uN:.3f} m/s, f* {fs:.4f}, x_m {xm:.0f} h_N, "
          f"{len(snaps)} snapshots t {snaps[0][0]:.0f}-{snaps[-1][0]:.0f}, lambda {lam:.1f} h_N ({lam*hN*1e3:.1f} mm), "
          f"{len(hmx)} crests / {len(hmn)} troughs / {len(cs)} c samples")
    print(f"{'quantity':10s} {'ours':>7s} {'+-sd':>6s} {'Exp':>7s} {'DennerDNS':>9s} {'ours-Exp':>9s} {'DDNS-Exp':>9s}")
    for k, (o, sd, e, dd) in rows.items():
        print(f"{k:10s} {o:7.3f} {sd:6.3f} {e:7.3f} {dd:9.3f} {100*(o-e)/e:+8.1f}% {100*(dd-e)/e:+8.1f}%")
    # single-profile comparison vs experiment at the experimental points: ours (best-fit shift), Denner's DNS and
    # Dhopeshwar et al. (2025) Fig. 4 (digitised, as published), if available
    t, xs, h, us = ref
    srcs = {"ours": lambda q: (xs, h if q == "h/hN" else us), "Denner DNS": lambda q: get(q, "DNS")}
    if DH is not None: srcs["Dhopeshwar"] = lambda q: dget(name, q)
    print(f"single profile (ours t {t:.0f}): rms vs Exp as plotted / after the x shift (|dx| <= 10 mm) that minimises the"
          f" h rms (same shift for u_s), profile max, min downstream of the crest (x < 0.28 m)")
    xh_, vh_ = get("h/hN", "Exp"); shifts = {}
    for k, f in srcs.items():
        xx, vv = f("h/hN"); o = np.argsort(xx); sh = np.linspace(-0.01, 0.01, 801)
        shifts[k] = sh[np.argmin([np.mean((np.interp(xh_, xx[o] + d, vv[o]) - vh_)**2) for d in sh])]
    for q in ("h/hN", "us/uN"):
        xe_, ve = get(q, "Exp")
        print(f"  {q:6s} Exp: max {ve.max():.3f}, min {ve[np.argmax(ve):].min():.3f}")
        for k, f in srcs.items():
            xx, vv = f(q); o = np.argsort(xx); xx, vv = xx[o], vv[o]; w = (xx >= 0.2) & (xx <= 0.28)
            jc = np.argmax(np.where(w, vv, -np.inf)); dn = w & (xx > xx[jc])
            r = np.sqrt(np.mean((np.interp(xe_, xx, vv) - ve)**2)); r2 = np.sqrt(np.mean((np.interp(xe_, xx + shifts[k], vv) - ve)**2))
            print(f"  {q:6s} {k:11s} rms {r:.3f} / {r2:.3f} (dx {1e3*shifts[k]:+.2f} mm), max {vv[jc]:.3f}, min {vv[dn].min():.3f}")
    return name, ref, get, rows


def figure(results, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, len(results), figsize=(5.5 * len(results), 6), sharex="col", squeeze=False)
    dump = {}   # plotted curves for the paper figure (scripts/paper/fig03_validation.py)
    for c, (name, (t, xs, h, us), get, _) in enumerate(results):
        for r, (q, arr, lab) in enumerate((("h/hN", h, "$h/h_N$"), ("us/uN", us, "$u_s/u_N$"))):
            a = ax[r, c]; m = (xs >= 0.2) & (xs <= 0.3)
            xd, vd = get(q, "DNS"); o = np.argsort(xd)
            a.plot(xd[o], vd[o], color="0.6", lw=2, label="Denner et al. DNS")
            if DH is not None:
                xh, vh = dget(name, q); a.plot(xh, vh, color="#d9480f", lw=1.2, ls="--", label="Dhopeshwar et al. (2025)")
            a.plot(xs[m], arr[m], color="#2a6fdb", lw=1.5, label=f"present DNS (t = {t:.0f}, shifted to best fit)")
            xe, ve = get(q, "Exp"); a.plot(xe, ve, "kD", ms=4, mfc="none", label="experiment")
            k_ = f"{name}_{q.split('/')[0]}"
            dump.update({k_ + "_ours_x": xs[m], k_ + "_ours": arr[m], k_ + "_dnsD_x": xd[o], k_ + "_dnsD": vd[o], k_ + "_exp_x": xe, k_ + "_exp": ve})
            if DH is not None: dump.update({k_ + "_dh_x": xh, k_ + "_dh": vh})
            a.set_ylabel(lab); a.axvline(XM, color="0.85", lw=1, zorder=0)
            if r == 0: a.set_title(name)
            if r == 1: a.set_xlabel("x [m]")
    ax[1, 0].legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout(); fn = f"{out}/denner_C3_C6_profiles{'' if PICK == 'last' else '_' + PICK}.png"; fig.savefig(fn, dpi=150); print("wrote", fn)
    np.savez(fn.replace(".png", ".npz"), **dump); print("wrote", fn.replace(".png", ".npz"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--t0", type=float, default=400); ap.add_argument("--out", default=f"{VDIR}/comparison")
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--pick", choices=["last", "mean"], default="last", help="profile snapshot: last, or crest height nearest the mean")
    a = ap.parse_args(); PICK = a.pick; os.makedirs(a.out, exist_ok=True)
    figure([run_case(n, a.t0, a.out) for n in a.cases], a.out)
