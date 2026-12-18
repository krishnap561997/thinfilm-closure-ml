#!/usr/bin/env python3
"""dpx-fix Stage 2 evaluation: periodic boxes run with VOF + tension.h ($THINFILM_DATA/BasC/DNS/periodic_vof/<case>)
against the CLS-VOF runs of the same boxes ($THINFILM_DATA/BasC/DNS/periodic/<case>) and Orr-Sommerfeld.

Per case (the CLS run is cut to the time span of the VOF run, so partial runs compare like with like):
  growth, c         linear-stage growth and phase speed of the forced mode (scripts/periodic/periodic_compare.py stats),
                    against OS (periodic_cases.csv);
  hmax, hmin, c_late  saturated wave over the last 20 % of the span; e_h = rms of the crest-aligned mean h profile
                    difference / (hmax - hmin) of the CLS run;
  spike ratio       near-face / mid-cell rms of band-passed (G_0.5 - G_2) I_p, linear stage (2|h_n| < 0.25);
  spike rms         rms of band-passed I_p in the linear stage, VOF / CLS;
  budget            one-step momentum residual ||(q - q_m)/dt - (RHS + RHS_m)/2|| / ||(q - q_m)/dt|| with the
                    liquid-pressure I_p (profile_budget.rhs_parts, method b), median over profiles, linear stage and
                    last 20 %, raw and σ 0.5 (5 % of the box at each end excluded: non-periodic stencils).
Mesh (case with an _L8 twin): rel. L2 of G_0.5(I_p - I_static) and of h - <h> between L8 (interpolated to the L7 grid,
shifted per time by the h cross-correlation peak, sub-cell parabolic fit) and L7, at common times, linear stage and last 20 %;
I_static = -h κ_x/We + cosβ/Fr² h h_x (κ from G_0.5 h).

    python periodic_dpx_fix.py [--cases ...]
"""
import argparse, csv, glob, os, sys
from pathlib import Path
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/periodic")); sys.path.insert(0, str(ROOT / "pipeline/extract_closures"))
import periodic_compare as PC  # noqa: E402
from profile_budget import rhs_parts, scalar  # noqa: E402

DATA = os.environ["THINFILM_DATA"]
CLS = os.path.join(DATA, "BasC/DNS/periodic"); VOF = os.path.join(DATA, "BasC/DNS/periodic_vof")


def Gp(a, s, dx):
    return gaussian_filter1d(a, s / dx, axis=-1, mode="wrap")


def load(run, tmax=np.inf):
    T, H, Q, IP, RES = [], [], [], [], []
    for fn in sorted(glob.glob(os.path.join(run, "profiles", "profile_*.h5"))):
        with h5py.File(fn) as g:
            t = scalar(g["parameters/time"])
            if t > tmax + 1e-9:
                break
            x = g["x"][:]; Re = scalar(g["parameters/Re"]); Ca = scalar(g["parameters/Ca"])
            beta = scalar(g["parameters/angle"]); lx = scalar(g["parameters/lx"]); n = int(round(scalar(g["parameters/nwaves"])))
            dt = t - scalar(g["parameters/time_minus"])
            h, q, _, _, rb = rhs_parts(x, g, "", Re, 3.0)
            hm, qm, _, _, rbm = rhs_parts(x, g, "_m", Re, 3.0)
            dx = x[1] - x[0]
            ip = np.gradient(g["int_pl_dy"][:], dx) - g["p_liq_interface"][:] * np.gradient(h, dx)
        T.append(t); H.append(h); Q.append(q); IP.append(ip)
        RES.append(((q - qm) / dt, 0.5 * (rb + rbm)) if dt > 0 else None)
    return dict(t=np.array(T), h=np.array(H), q=np.array(Q), ip=np.array(IP), res=RES, x=x, lx=lx, n=n,
                Re=Re, We=Re * Ca, beta=beta)


def xcorr_shift(xv, hv, xf, hf, lx):
    """Shift s (periodic) such that hf(x + s) best matches hv(x): peak of the circular cross-correlation of
    h - <h> on the xv grid, refined by a parabola through the peak and its neighbours."""
    a = hv - hv.mean(); b = np.interp(xv, xf, hf, period=lx); b = b - b.mean()
    c = np.fft.irfft(np.conj(np.fft.rfft(a)) * np.fft.rfft(b), a.size)
    m = int(np.argmax(c)); cm, c0, cp = c[m - 1], c[m], c[(m + 1) % a.size]
    d = 0.5 * (cm - cp) / (cm - 2 * c0 + cp) if (cm - 2 * c0 + cp) != 0 else 0.0
    return ((m + d) * (xv[1] - xv[0]) + 0.5 * lx) % lx - 0.5 * lx


def i_static(R):
    dx = R["x"][1] - R["x"][0]; h = R["h"]
    hs = Gp(h, 0.5, dx); hx = np.gradient(hs, dx, axis=1); kap = np.gradient(hx, dx, axis=1) / (1 + hx ** 2) ** 1.5
    gc = np.cos(R["beta"]) * 3.0 / (R["Re"] * np.sin(R["beta"]))
    return -h * np.gradient(kap, dx, axis=1) / R["We"] + gc * h * np.gradient(h, dx, axis=1)


def phases(R):
    Hn = np.fft.rfft(R["h"], axis=1)[:, R["n"]] / R["h"].shape[1]
    return 2 * np.abs(Hn), np.angle(Hn)


def spike(R, m):
    dx = R["x"][1] - R["x"][0]
    B = Gp(R["ip"][m], 0.5, dx) - Gp(R["ip"][m], 2.0, dx); ph = np.mod(R["h"][m] / dx, 1.0)
    near = (ph < 0.1) | (ph > 0.9); mid = (ph > 0.4) & (ph < 0.6)
    return np.sqrt(np.mean(B ** 2)), np.sqrt(np.mean(B[near] ** 2)) / np.sqrt(np.mean(B[mid] ** 2))


def budget(R, m):
    dx = R["x"][1] - R["x"][0]; nx = R["x"].size; e = slice(int(0.05 * nx), int(0.95 * nx))
    raw, sm = [], []
    for i in np.nonzero(m)[0]:
        if R["res"][i] is None:
            continue
        lhs, rhs = R["res"][i]
        raw.append(np.linalg.norm((lhs - rhs)[e]) / np.linalg.norm(lhs[e]))
        sm.append(np.linalg.norm(Gp(lhs - rhs, 0.5, dx)[e]) / np.linalg.norm(Gp(lhs, 0.5, dx)[e]))
    return (np.median(raw), np.median(sm)) if raw else (np.nan, np.nan)


def lin_mask(R):
    A, _ = phases(R)
    over = np.nonzero(2 * A >= PC.LIN_MAX)[0]
    return R["t"] < (R["t"][over[0]] if over.size else np.inf)


def tail_mask(R):
    t = R["t"]; return t >= t[0] + 0.8 * (t[-1] - t[0])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cases", nargs="*")
    a = ap.parse_args()
    cases = a.cases or [c.strip() for c in open(os.path.join(VOF, "cases.txt")) if c.strip()]
    os_tab = {r["name"]: r for r in csv.DictReader(open(os.path.join(CLS, "periodic_cases.csv")))}
    rows = []
    for case in cases:
        if case.endswith("_L8"):
            continue
        V = load(os.path.join(VOF, case))
        if V["t"].size < 10:
            print(f"{case}: only {V['t'].size} profiles, skipped"); continue
        C = load(os.path.join(CLS, case), tmax=V["t"][-1])
        o = os_tab[case]; g_os, c_os = float(o["growth_os"]), float(o["c_os"])
        print(f"\n{case}  (We {V['We']:g}; t 0-{V['t'][-1]:g} of {float(o['t_end']):g}; OS growth {g_os:.4f}, c {c_os:.3f})")
        S = {}
        for nm, R in (("CLS", C), ("VOF", V)):
            st = PC.stats(case, R["t"], R["h"], R["q"], R["lx"], R["n"])
            ml, mt = lin_mask(R), tail_mask(R)
            S[nm] = dict(st=st, spike=spike(R, ml), bud_lin=budget(R, ml), bud_tail=budget(R, mt), nlin=ml.sum())
        amp = S["CLS"]["st"]["hmax"] - S["CLS"]["st"]["hmin"]
        e_h = np.sqrt(np.mean((S["VOF"]["st"]["hprof"] - S["CLS"]["st"]["hprof"]) ** 2)) / amp
        print(f"{'':6s} {'growth':>8s} {'g/OS-1':>7s} {'c':>7s} {'c/OS-1':>7s} {'c_late':>7s} {'hmax':>7s} {'hmin':>7s} "
              f"{'spk rms':>8s} {'ratio':>6s} {'bud lin':>13s} {'bud tail':>13s} {'n_lin':>5s}")
        for nm in ("CLS", "VOF"):
            s = S[nm]; st = s["st"]
            print(f"{nm:6s} {st['growth']:8.4f} {st['growth'] / g_os - 1:7.3f} {st['c']:7.3f} {st['c'] / c_os - 1:7.3f} "
                  f"{st['c_late']:7.3f} {st['hmax']:7.3f} {st['hmin']:7.3f} {s['spike'][0]:8.2e} {s['spike'][1]:6.2f} "
                  f"{s['bud_lin'][0]:6.3f}/{s['bud_lin'][1]:6.3f} {s['bud_tail'][0]:6.3f}/{s['bud_tail'][1]:6.3f} {s['nlin']:5d}")
        print(f"VOF vs CLS: spike rms {S['VOF']['spike'][0] / S['CLS']['spike'][0]:.3f}; growth {S['VOF']['st']['growth'] / S['CLS']['st']['growth'] - 1:+.3f}; "
              f"hmax {S['VOF']['st']['hmax'] / S['CLS']['st']['hmax'] - 1:+.3f}; e_h {e_h:.3f}  (saturated values over the last 20 % of the span)")
        rows.append(case)

        L8 = os.path.join(VOF, case + "_L8")
        if os.path.isdir(os.path.join(L8, "profiles")):
            F = load(L8)
            tc = np.intersect1d(np.round(V["t"], 4), np.round(F["t"], 4))
            if tc.size < 5:
                print(f"  L8: {F['t'].size} profiles, too few common times"); continue
            iv = np.isin(np.round(V["t"], 4), tc); jf = np.isin(np.round(F["t"], 4), tc)
            dV, dF = i_static(V)[iv], i_static(F)[jf]
            DV, DF = V["ip"][iv] - dV, F["ip"][jf] - dF
            dxv, dxf = V["x"][1] - V["x"][0], F["x"][1] - F["x"][0]
            out = {"lin": [], "tail": []}
            mlv = lin_mask(V)[iv]; mtv = tail_mask(V)[iv] if True else None
            for k in range(tc.size):
                sh = xcorr_shift(V["x"], V["h"][iv][k], F["x"], F["h"][jf][k], V["lx"])   # L8(x + sh) ~ L7(x)
                fD = np.interp(V["x"] + sh, F["x"], Gp(DF[k], 0.5, dxf), period=V["lx"])
                fh = np.interp(V["x"] + sh, F["x"], F["h"][jf][k], period=V["lx"])
                vD = Gp(DV[k], 0.5, dxv); vh = V["h"][iv][k]
                r = (np.linalg.norm(fD - vD) / np.linalg.norm(vD), np.linalg.norm(fh - vh) / np.linalg.norm(vh - vh.mean()))
                if mlv[k]: out["lin"].append(r)
                if V["t"][iv][k] >= V["t"][0] + 0.8 * (V["t"][-1] - V["t"][0]): out["tail"].append(r)
            for ph_, lst in out.items():
                if lst:
                    a_ = np.array(lst)
                    print(f"  mesh L8 vs L7 ({ph_}, {len(lst)} times, t <= {tc[-1]:g}): G0.5(I_p - I_static) rel L2 median "
                          f"{np.median(a_[:, 0]):.3f}; h - <h> rel L2 median {np.median(a_[:, 1]):.3f}")


if __name__ == "__main__":
    main()
