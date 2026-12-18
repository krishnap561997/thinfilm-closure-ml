#!/usr/bin/env python3
"""ΔP_x from the velocity field, step 1: are the velocities (and the y-momentum terms that would rebuild
the pressure) also spiky where the interface crosses a cell face?

Idea under test: replace the DNS pressure by the y-momentum balance integrated down from the interface,
    p(x, y) = p_l(h) + cosβ/Fr² (h - y) - ∫_y^h N dy',   N = -(v_t + u v_x + v v_y) + ∇²v / Re,
so the non-hydrostatic part of I_p = ∫_0^h ∂_x p dy is
    I_N = -∂_x ∫_0^h y N dy        (inner integral vanishes at y = h; integration by parts).
This only helps if N is clean where p spikes (spike_diag.py: p jumps at face crossings in every row).

Per data set (2D snapshots, current state t and previous solver state t - dt for v_t), in the near-flat
(linear) film 20 < x < x_lin:
  2D fields p, p_x, u, v, u_x, v_x, v_y, lap_v, v_t, adv = u v_x + v v_y, N: per liquid row, band-pass in x
     B = G_0.5 - G_2 (h_N), rms of B binned by the interface phase frac(h/Δ) of the column;
     ratio = rms(phase < 0.1 or > 0.9) / rms(0.4 < phase < 0.6)  (spike_diag: ≈ 3-5 for I_p, ≈ 10 for p rows).
     Also lin/nl = rms(B, linear columns) / rms(B, nonlinear columns), same row.
  1D: I_p (v2, Leibniz liquid pressure), D = I_p - I_static (I_static = -h κ_x/We + cosβ/Fr² h h_x, κ from
     G_0.5-smoothed h), I_N and its parts (v_t, adv, visc): same phase ratio; and on the nonlinear waves the
     correlation and rms ratio of G_0.5(I_N) against G_0.5(D) (rough: D also carries the interface viscous
     normal stress, which I_N omits).

    python velocity_spike_diag.py run --snapdir DIR --times 550:650:10 --label mono_L14 --out OUT [--xlin 130]
    python velocity_spike_diag.py summary OUT
"""
import argparse, csv, glob, os, sys
from pathlib import Path
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline/extract_closures"))
from extract_closure_terms import (  # noqa: E402
    build_cartesian_cell_grid, compute_cell_centers, depth_integral, extrapolate_top, first_derivative_x,
    get_param, ip_liquid_leibniz, liquid_top_index, scalar_to_matrix, trapz_to, PX_GAP,
)

X_IN, A_LIN = 20.0, 0.05
F2D = ["p", "p_x", "u", "v", "u_x", "v_x", "v_y", "lap_v", "v_t", "adv", "N"]
F1D = ["I_p", "D", "I_N", "I_vt", "I_adv", "I_visc"]


def G(a, s, dx):
    return gaussian_filter1d(a, s / dx, axis=-1, mode="nearest")


def bandpass(a, dx):
    return G(a, 0.5, dx) - G(a, 2.0, dx)


def ddx(a, dx):
    return np.gradient(a, dx, axis=-1)


def ddy(a, dy):
    return np.gradient(a, dy, axis=0)


def parse_times(spec):
    a, b, c = (float(v) for v in spec.split(":"))
    return np.arange(a, b + 0.5 * c, c)


def load(path, idx, shape, minus=False):
    s = "_minus" if minus else ""
    with h5py.File(path) as F:
        f = scalar_to_matrix(F[f"Cells/f{s}"][...], idx, shape)
        U = np.asarray(F[f"Cells/u{s}.x"][...])
        p = scalar_to_matrix(F[f"Cells/p{s}"][...], idx, shape)
        t = get_param(F, "time_minus" if minus else "time")
    u = U[idx, 0].reshape(shape); v = U[idx, 1].reshape(shape)
    return f, u, v, p, t


def phase_ratio(B, ph):
    """B, ph same shape (pooled samples). Near-face / mid-cell rms and the 10-bin profile."""
    bins = np.minimum((ph * 10).astype(int), 9)
    prof = np.array([np.sqrt(np.mean(B[bins == b] ** 2)) if (bins == b).any() else np.nan for b in range(10)])
    near = (ph < 0.1) | (ph > 0.9); mid = (ph > 0.4) & (ph < 0.6)
    return np.sqrt(np.mean(B[near] ** 2)) / np.sqrt(np.mean(B[mid] ** 2)), prof


def run(a):
    snap = Path(a.snapdir)
    paths = [snap / f"snapshot_{int(round(t)):06d}.h5" for t in parse_times(a.times)]
    paths = [p for p in paths if p.is_file()]
    if not paths:
        raise SystemExit("no snapshots")
    with h5py.File(paths[0]) as s0:
        xm, ym, idx = build_cartesian_cell_grid(compute_cell_centers(s0["Geometry/Points"][...], s0["Topology"][...]))
        Re = get_param(s0, "Re"); Ca = get_param(s0, "Ca"); beta = get_param(s0, "angle")
        Lam = get_param(s0, "Lambda", 3.0)
    shape = xm.shape; x = xm[0].copy(); dx = x[1] - x[0]; dy = ym[1, 0] - ym[0, 0]; ny = shape[0]
    We, gc = Re * Ca, np.cos(beta) * Lam / (Re * np.sin(beta))
    Y = ym
    print(f"{a.label}: Re={Re:g} Ca={Ca:g} We={We:g} nx={x.size} ny={ny} dx={dx:.4g} {len(paths)} snapshots", flush=True)

    H, R2, R1 = [], {k: [] for k in F2D}, {k: [] for k in F1D}
    for pth in paths:
        f, u, v, p, t = load(pth, idx, shape)
        _, _, vm, _, tm = load(pth, idx, shape, minus=True)
        _, h = depth_integral(xm, ym, f, 0.0)
        fl = {"p": p, "p_x": np.vstack([first_derivative_x(x, r) for r in p]), "u": u, "v": v,
              "u_x": ddx(u, dx), "v_x": ddx(v, dx), "v_y": ddy(v, dy)}
        fl["lap_v"] = ddx(fl["v_x"], dx) + ddy(fl["v_y"], dy)
        fl["v_t"] = (v - vm) / (t - tm)
        fl["adv"] = u * fl["v_x"] + v * fl["v_y"]
        fl["N"] = -fl["v_t"] - fl["adv"] + fl["lap_v"] / Re
        H.append(h)
        for k in F2D:
            R2[k].append(fl[k][: ny // 2].astype(np.float32))   # film rows only (h < ny/2 Δ everywhere used)
        # 1D
        jb = liquid_top_index(h - PX_GAP * dy, dy, ny)

        def I_of(F):
            yF = Y * F
            top = extrapolate_top(yF, jb, h, dy)
            return -first_derivative_x(x, trapz_to(yF, jb, h, 0.0, top, dy))

        Ip, _ = ip_liquid_leibniz(x, ym, p, h)
        hs = G(h, 0.5, dx); hx = ddx(hs, dx); kap = ddx(hx, dx) / (1 + hx ** 2) ** 1.5
        R1["I_p"].append(Ip)
        R1["D"].append(Ip - (-h * ddx(kap, dx) / We + gc * h * ddx(h, dx)))
        R1["I_vt"].append(I_of(-fl["v_t"])); R1["I_adv"].append(I_of(-fl["adv"]))
        R1["I_visc"].append(I_of(fl["lap_v"] / Re))
        R1["I_N"].append(R1["I_vt"][-1] + R1["I_adv"][-1] + R1["I_visc"][-1])
        print(f"  t={t:g} dt={t - tm:.3g} h {h.min():.3f}-{h.max():.3f}", flush=True)

    H = np.array(H)
    if a.xlin:
        xl = a.xlin
    else:
        amp = uniform_filter1d(np.sqrt(np.mean((H - H.mean(0)) ** 2, axis=0)), int(round(5 / dx)))
        over = (amp > A_LIN) & (x > X_IN)
        xl = x[np.argmax(over)] if over.any() else 0.95 * x[-1]
    ml = (x > X_IN) & (x < xl); mn = (x > xl + 20) & (x < 0.9 * x[-1])
    ph = np.mod(H / dy, 1.0)
    jmin = int(liquid_top_index(H[:, ml].min() - PX_GAP * dy, dy, ny))
    rows_sel = {"wall": 0, "mid": jmin // 2, "top": jmin}
    print(f"  x_lin={xl:.0f}  liquid rows in linear film 0..{jmin}  nonlinear cols {mn.sum()}", flush=True)

    out = []
    for k in F2D:
        A = np.array(R2[k])                      # (nt, ny/2, nx)
        B = bandpass(A, dx)
        rat = []
        for j in range(jmin + 1):
            rat.append(phase_ratio(B[:, j][:, ml].ravel(), ph[:, ml].ravel())[0])
        rec = {"label": a.label, "We": We, "x_lin": xl, "kind": "2D", "field": k, "ratio_median": np.median(rat)}
        for nm, j in rows_sel.items():
            rec[f"ratio_{nm}"] = rat[j]
            rl = np.sqrt(np.mean(B[:, j][:, ml] ** 2)); rn = np.sqrt(np.mean(B[:, j][:, mn] ** 2)) if mn.any() else np.nan
            rec[f"lin_nl_{nm}"] = rl / rn
        out.append(rec)
    Dn = None
    for k in F1D:
        A = np.array(R1[k]); B = bandpass(A, dx)
        r, prof = phase_ratio(B[:, ml].ravel(), ph[:, ml].ravel())
        rl = np.sqrt(np.mean(B[:, ml] ** 2)); rn = np.sqrt(np.mean(B[:, mn] ** 2)) if mn.any() else np.nan
        rec = {"label": a.label, "We": We, "x_lin": xl, "kind": "1D", "field": k, "ratio_median": r,
               "lin_nl_mid": rl / rn, "phase_prof": " ".join(f"{v:.2f}" for v in prof / np.nanmean(prof))}
        if mn.any():
            S = G(A, 0.5, dx)[:, mn]
            if k == "D":
                Dn = S
            elif Dn is not None and k.startswith("I_"):
                rec["corr_D_nl"] = np.corrcoef(S.ravel(), Dn.ravel())[0, 1]
                rec["rms_over_D_nl"] = S.std() / Dn.std()
        out.append(rec)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in out for k in r}, key=lambda s: (s not in ("label", "We", "x_lin", "kind", "field"), s))
    with open(Path(a.out) / f"{a.label}_velspike.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(out)
    print("wrote", Path(a.out) / f"{a.label}_velspike.csv")


def summary(a):
    rows = []
    for fn in sorted(glob.glob(os.path.join(a.out, "*_velspike.csv"))):
        rows += list(csv.DictReader(open(fn)))
    labs = list(dict.fromkeys(r["label"] for r in rows))
    def tab(kind, fields, col):
        print(f"\n{kind} {col}  (near-face / mid-cell rms of band-passed field, linear film)" if col.startswith("ratio")
              else f"\n{kind} {col}")
        print(f"{'field':8s} " + " ".join(f"{l[:13]:>13s}" for l in labs))
        for fd in fields:
            vals = []
            for l in labs:
                r = [q for q in rows if q["label"] == l and q["field"] == fd and q["kind"] == kind]
                v = r[0].get(col, "") if r else ""
                vals.append(f"{float(v):13.2f}" if v not in ("", None) else f"{'-':>13s}")
            print(f"{fd:8s} " + " ".join(vals))
    print("We:", " ".join(f"{l}={[q for q in rows if q['label'] == l][0]['We']}" for l in labs))
    tab("2D", F2D, "ratio_median"); tab("2D", F2D, "ratio_wall"); tab("2D", F2D, "ratio_top")
    tab("2D", F2D, "lin_nl_mid")
    tab("1D", F1D, "ratio_median"); tab("1D", F1D, "lin_nl_mid")
    tab("1D", F1D[2:], "corr_D_nl"); tab("1D", F1D[2:], "rms_over_D_nl")


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("--snapdir", required=True); r.add_argument("--times", required=True)
    r.add_argument("--label", required=True); r.add_argument("--out", required=True)
    r.add_argument("--xlin", type=float, default=0.0)
    s = sp.add_parser("summary"); s.add_argument("out")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else summary(a)


if __name__ == "__main__":
    main()
