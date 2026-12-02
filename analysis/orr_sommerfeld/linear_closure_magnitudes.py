#!/usr/bin/env python3
"""Size of the four closure corrections in the linear regime of the DNS.

pdf      : broadband closure files (ClosureData, those with delta_Px_ML_v2), t >= T0. Linear region per case:
           20 < x < x_lin, x_lin = first x where the local wave amplitude a(x) = rms_t(h - <h>_t) (5 h_N running
           mean) exceeds A_LIN. Each correction is divided by a(x) (per unit wave amplitude, the DNS analogue of
           the OS values per unit eta). (a) pooled PDFs of dMx, dTw, S = dMx + dTw, dPx v2, dDx; (b) per case
           rms(dPx v2)/rms(S), rms(dDx)/rms(S) and rms(dMx)/rms(S) against We.
snapshot : one time of one closure file: h(x) and the corrections against x, with the linear limit marked.

dMx, dTw and dDx are filtered with the same Gaussian as dPx v2 (sigma 0.5 h_N) so that all four carry the same
smoothing; --raw skips this.

    python linear_closure_magnitudes.py pdf --out lin_pdf.png [--a_lin 0.05] [--csv lin.csv]
    python linear_closure_magnitudes.py snapshot --file closures.h5 --t 1850 --x_lin 130 --out snap.png
"""
import argparse, glob, os
import numpy as np
import h5py
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = os.path.join(os.environ["THINFILM_DATA"], "BasC/DNS/param_space/ClosureData")
SIG, X_IN, T0 = 0.5, 20.0, 300.0
TERMS = [("dMx", "ΔM$_x$", "#4FB0C6"), ("dTw", "ΔT$_w$", "#F2A541"), ("S", "ΔM$_x$ + ΔT$_w$", "#0B3C5D"),
         ("dPx", "ΔP$_x$ (v2)", "#E4572E"), ("dDx", "ΔD$_x$", "#6A4C93")]


def style():
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def terms(f, sl, dx, raw):
    """Corrections on columns sl (x slice) for all stored times: dict name -> (nx, nt)."""
    g = (lambda a: a) if raw else (lambda a: gaussian_filter1d(a, SIG / dx, axis=0, mode="nearest"))
    d = {"dMx": g(f["delta_Mx_ML"][:]), "dTw": g(f["delta_Tw_ML"][:]), "dDx": g(f["delta_Dx_ML"][:]),
         "dPx": f["delta_Px_ML_v2"][:], "dPx_v1": g(f["delta_Px_ML"][:])}
    d = {k: v[sl] for k, v in d.items()}
    d["S"] = d["dMx"] + d["dTw"]
    return d


def case_params(f):
    p = f["parameters"]
    v = lambda k: float(np.asarray(p[k][()]).squeeze())
    return v("Re"), v("Ca"), v("angle")


def pdf(a):
    rows, pooled = [], {k: [] for k, _, _ in TERMS}
    for fn in sorted(glob.glob(os.path.join(DATA, "thinfilm_closure_data_*.h5"))):
        case = os.path.basename(fn)[22:-3]
        with h5py.File(fn) as f:
            if "delta_Px_ML_v2" not in f:
                continue
            t, x = f["t"][:], f["x"][:]; dx = x[1] - x[0]
            k = np.where(t >= T0)[0]
            if len(k) < 20:
                continue
            h = f["h"][:, k[0]:k[-1] + 1]
            amp = uniform_filter1d(h.std(axis=1), int(round(5 / dx)))
            over = (amp > a.a_lin) & (x > X_IN)
            x_lin = x[np.argmax(over)] if over.any() else x[-1] * 0.95
            if x_lin - X_IN < a.min_span:
                rows.append(dict(case=case, x_lin=x_lin, used=0)); continue
            m = (x > X_IN) & (x < x_lin)
            d = terms(f, slice(None), dx, a.raw)
            Re, Ca, beta = case_params(f)
        r = dict(case=case, Re=Re, Ca=Ca, We=Re * Ca, beta=np.degrees(beta), x_lin=x_lin, used=1,
                 a_mean=amp[m].mean())
        for name in [n for n, _, _ in TERMS] + ["dPx_v1"]:
            v = d[name][m][:, k[0]:k[-1] + 1] / amp[m][:, None]
            r["rms_" + name] = float(np.sqrt((v ** 2).mean()))
            if name in pooled:
                pooled[name].append(v.ravel())
        rows.append(r)
    used = [r for r in rows if r["used"]]
    print(f"A_LIN {a.a_lin}: {len(used)} cases used, {len(rows) - len(used)} skipped (linear span < {a.min_span})")
    hdr = f"{'case':26s} {'We':>6s} {'x_lin':>6s} {'a':>6s} " + " ".join(f"{n:>8s}" for n in ["dMx", "dTw", "S", "dPx", "dDx", "dPx_v1"])
    print(hdr + "   (rms per unit amplitude)")
    for r in used:
        print(f"{r['case']:26s} {r['We']:6.2f} {r['x_lin']:6.0f} {r['a_mean']:6.3f} " +
              " ".join(f"{r['rms_' + n]:8.4f}" for n in ["dMx", "dTw", "S", "dPx", "dDx", "dPx_v1"]))
    if a.csv:
        import csv
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=sorted({k for r in used for k in r})); w.writeheader(); w.writerows(used)
    med = lambda n: np.median([r["rms_" + n] / r["rms_S"] for r in used])
    print("median rms ratio to S: " + ", ".join(f"{n} {med(n):.3f}" for n in ["dMx", "dTw", "dPx", "dDx", "dPx_v1"]))

    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
    ax = axs[0]
    allv = np.concatenate(pooled["S"]); lim = np.percentile(abs(allv), 99.5)
    bins = np.linspace(-lim, lim, 161)
    for n, lab, c in TERMS:
        v = np.concatenate(pooled[n])
        p, e = np.histogram(v, bins=bins, density=True)
        ax.plot(0.5 * (e[1:] + e[:-1]), p, color=c, lw=2.4 if n == "S" else 1.6,
                    label=f"{lab}  (rms {np.sqrt((v ** 2).mean()):.3f})")
    ax.set_xlabel("correction / local wave amplitude a(x)"); ax.set_ylabel("PDF")
    ax.set_title(f"(a) linear region, {len(used)} broadband cases pooled", loc="left", fontsize=12)
    ax.legend(fontsize=10, loc="upper right")
    ax = axs[1]
    We = np.array([r["We"] for r in used])
    for n, lab, c, mk in [("dMx", "ΔM$_x$", "#4FB0C6", "s"), ("dPx", "ΔP$_x$ (v2)", "#E4572E", "o"),
                          ("dDx", "ΔD$_x$", "#6A4C93", "D")]:
        ax.loglog(We, [r["rms_" + n] / r["rms_S"] for r in used], mk, color=c, ms=7, alpha=0.85, label=lab)
    ax.axhline(1, color="#0B3C5D", lw=1.2); ax.text(We.max(), 1.08, "ΔM$_x$ + ΔT$_w$", ha="right", color="#0B3C5D", fontsize=10)
    ax.set_xlabel("We = Re Ca"); ax.set_ylabel("rms(correction) / rms(ΔM$_x$ + ΔT$_w$)")
    ax.set_title("(b) per case, linear region", loc="left", fontsize=12); ax.legend(fontsize=10, loc="lower left")
    fig.suptitle(f"Linear region: 20 < x < x$_{{lin}}$, a(x) < {a.a_lin}, t ≥ {T0:g}" +
                 ("" if a.raw else f"; ΔM$_x$, ΔT$_w$, ΔD$_x$ filtered like ΔP$_x$ v2 (σ {SIG} h$_N$)"), fontsize=12, y=1.01)
    fig.tight_layout(); save(fig, a.out)


def snapshot(a):
    with h5py.File(a.file) as f:
        t, x = f["t"][:], f["x"][:]; dx = x[1] - x[0]; it = int(np.argmin(abs(t - a.t)))
        d = terms(f, slice(None), dx, a.raw); h = f["h"][:, it]
        Re, Ca, beta = case_params(f)
    m = (x > 0) & (x < a.x_max)
    fig, axs = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.4]))
    ax = axs[0]; ax.plot(x[m], h[m], color="#0B3C5D", lw=1.4); ax.set_ylabel("h")
    ax.set_title(f"DNS, Re {Re:g}, Ca {Ca:g}, β {np.degrees(beta):.3g}°, t = {t[it]:g}", loc="left", fontsize=12)
    ax = axs[1]
    for n, lab, c in TERMS:
        ax.plot(x[m], d[n][m, it], color=c, lw=2.2 if n == "S" else 1.3, label=lab)
    ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("x"); ax.set_ylabel("correction")
    ml = x[m] < a.x_lin
    yl = 1.3 * max(abs(d[n][m, it][ml]).max() for n in ["dMx", "dTw"])
    ax.set_ylim(-yl, yl) if a.zoom else None
    ax.legend(fontsize=10, ncol=5, loc="upper left")
    for ax in axs:
        ax.axvspan(0, a.x_lin, color="#7A8B94", alpha=0.10, lw=0)
    axs[0].text(a.x_lin / 2, axs[0].get_ylim()[1], "linear region", ha="center", va="top", fontsize=11, color="#555")
    fig.tight_layout(); save(fig, a.out)
    ml = (x > X_IN) & (x < a.x_lin)
    print("rms in linear region (x %.0f-%.0f): " % (X_IN, a.x_lin) +
          ", ".join(f"{n} {np.sqrt((d[n][ml, it] ** 2).mean()):.2e}" for n in ["dMx", "dTw", "S", "dPx", "dDx", "dPx_v1"]))


def save(fig, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); fig.savefig(out); print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pdf", "snapshot"]); ap.add_argument("--out", required=True)
    ap.add_argument("--raw", action="store_true", help="do not filter dMx, dTw, dDx")
    ap.add_argument("--a_lin", type=float, default=0.05); ap.add_argument("--min_span", type=float, default=15.0)
    ap.add_argument("--csv")
    ap.add_argument("--file"); ap.add_argument("--t", type=float); ap.add_argument("--x_lin", type=float, default=130.0)
    ap.add_argument("--x_max", type=float, default=300.0); ap.add_argument("--zoom", action="store_true")
    a = ap.parse_args(); style()
    {"pdf": pdf, "snapshot": snapshot}[a.cmd](a)


if __name__ == "__main__":
    main()
