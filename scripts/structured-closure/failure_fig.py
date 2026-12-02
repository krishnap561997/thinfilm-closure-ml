#!/usr/bin/env python3
"""A posteriori failures of the flat-film-exact MLP on the broadband held-out cases (seed 0).

crashes : the two runs that stopped (σ 0.5 on Re80 Ca0.01 β90 at t 401, σ 0.25 on Re40 Ca0.04 β45 at t 641).
          Per case: (a) h(x) at the crash: DNS (own noise realisation), MLP at its last frame (crash_states.h5,
          olddisc reproduction), the same MLP with the safeguard at that time; (b) min_x h(t) for DNS, Lavalle, MLP,
          MLP + safeguard, with the training minimum of h and the taper band; (c) h(x) near the thinnest cell over
          the last 5 time units before the crash.
other   : runs that complete but fail: σ 0.5 on Re40 Ca0.04 β45 (crests too high), σ 0.5 on Re200 β6.4 (waves too
          long). Per case: (a) h(x) at t = 2000, (b) PDF of h for t >= 1000, (c) wavenumber spectrum of h for
          t >= 1000.

    python scripts/structured-closure/failure_fig.py crashes --out crashes.png
    python scripts/structured-closure/failure_fig.py other --out other.png
"""
import argparse, os, sys
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.insert(0, os.path.join(ROOT, "ml/structured_closure"))
from broadband import OUT, load_dns, load_rom, X0, X1, CLOSURE_DATA  # noqa: E402

CRASH = os.path.join(os.path.dirname(OUT), "crash_diag", "olddisc")
NAVY, GRAY, CORAL, TEAL, GOLD = "#0B3C5D", "#7A8B94", "#E4572E", "#1D7874", "#F2A541"
H_TRAIN_MIN, TAPER = 0.209, (0.15, 0.25)   # safeguard clip_h lower bound (0.01 percentile), taper_h


def label(case):
    re, ca, th = case.split("_Ca")[0][2:], case.split("_Ca")[1].split("_theta")[0], case.split("theta")[1]
    return f"Re {int(re)}, Ca {ca.replace('_', '.')}, β {th.replace('_', '.')}°"


def style():
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def rom_all(name, case):
    with h5py.File(os.path.join(OUT, name, case, "thinfilm_training_data.h5")) as f:
        return f["time"][:], f["x"][:], f["h"][:]


def dns_all(case):
    with h5py.File(os.path.join(CLOSURE_DATA, f"thinfilm_closure_data_{case}.h5")) as f:
        return f["t"][:], f["x"][:], np.asarray(f["h"][:]).T   # (nt, nx)


def minh(x, H):
    m = (x > X0) & (x < X1)
    return H[:, m].min(axis=1)


def crashes(a):
    runs = [("Re080_Ca0_010_theta90", "mlp_s0.5_L10_seed0", "σ 0.5"), ("Re040_Ca0_040_theta45", "mlp_s0.25_L10_seed0", "σ 0.25")]
    fig, axs = plt.subplots(2, 3, figsize=(17, 9.5), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    for i, (case, name, sig) in enumerate(runs):
        with h5py.File(os.path.join(CRASH, name, case, "crash_states.h5")) as f:
            tc, xc, Hc = f["time"][:], f["x"][:], f["h"][:]
        tcr = tc[-1]
        ts, xs, Hs = rom_all(name + "_sg", case)
        tl, xl, Hl = rom_all("lavalle", case)
        tr, xr, Hr = rom_all(name, case)
        td, xd, Hd = dns_all(case)
        m = (xc > X0) & (xc < X1)
        # (a) h(x) at the crash
        ax = axs[i, 0]; off = 2.5
        kd = np.argmin(abs(td - tcr)); ks = np.argmin(abs(ts - tcr))
        rows = [(f"DNS, t {td[kd]:.0f}", NAVY, xd, Hd[kd]), (f"MLP {sig}, t {tcr:.1f} (crash)", CORAL, xc, Hc[-1]),
                (f"MLP {sig} + safeguard, t {ts[ks]:.0f}", TEAL, xs, Hs[ks])]
        for k, (lab, c, x, h) in enumerate(rows):
            mm = (x > X0) & (x < X1); o = off * (len(rows) - 1 - k)
            ax.plot(x[mm], h[mm] + o, color=c, lw=1.1)
            ax.axhline(o + H_TRAIN_MIN, color=c, lw=0.6, ls=":")
            ax.text(X1 + 10, o + 1, lab.replace(", t", "\nt"), color=c, fontsize=10.5, va="center")
        ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("x")
        ax.set_title(f"{label(case)}: h(x), dotted = training min h", loc="left", fontweight="bold", fontsize=12)
        # (b) min h over time
        ax = axs[i, 1]
        ax.plot(td, minh(xd, Hd), color=NAVY, lw=2, label="DNS")
        ax.plot(tl, minh(xl, Hl), color=GRAY, lw=1.4, label="Lavalle")
        ax.plot(ts, minh(xs, Hs), color=TEAL, lw=1.4, label=f"MLP {sig} + safeguard")
        ax.plot(np.r_[tr, tc], np.r_[minh(xr, Hr), minh(xc, Hc)], color=CORAL, lw=1.4, label=f"MLP {sig}")
        ax.plot(tcr, minh(xc, Hc)[-1], "x", color=CORAL, ms=10, mew=2)
        ax.axhline(H_TRAIN_MIN, color="k", lw=0.8, ls="--"); ax.axhspan(*TAPER, color=TEAL, alpha=0.12, lw=0)
        ax.text(10, H_TRAIN_MIN + 0.01, "training min h", ha="left", va="bottom", fontsize=10)
        ax.text(10, TAPER[0] + 0.005, "taper", ha="left", va="bottom", fontsize=10, color=TEAL)
        ax.set_xlim(0, 2000); ax.set_ylim(0, 1.0); ax.set_xlabel("t"); ax.set_ylabel("min$_x$ h")
        ax.legend(fontsize=10, loc="upper right")
        # (c) zoom at the thinnest cell, last 5 time units
        ax = axs[i, 2]; j0 = np.argmin(np.where(m, Hc[-1], np.inf)); x0 = xc[j0]
        z = (xc > x0 - 25) & (xc < x0 + 10)
        sel = np.where(tc >= tcr - 5 - 1e-9)[0][::10]
        cm = plt.get_cmap("Reds")
        for n, k in enumerate(sel):
            ax.plot(xc[z], Hc[k, z], color=cm(0.3 + 0.7 * n / max(len(sel) - 1, 1)), lw=1.2, label=f"t {tc[k]:.1f}")
        ax.axhline(H_TRAIN_MIN, color="k", lw=0.8, ls="--")
        ax.set_xlabel("x"); ax.set_ylabel("h"); ax.set_ylim(0, None); ax.legend(fontsize=9, ncol=2)
        ax.set_title(f"MLP {sig}: last 5 time units", loc="left", fontsize=12)
    fig.tight_layout(); save(fig, a.out)


def spectrum(x, H):
    m = (x > X0) & (x < X1); h = H[:, m] - H[:, m].mean(axis=1, keepdims=True)
    w = np.hanning(m.sum()); P = (abs(np.fft.rfft(h * w, axis=1)) ** 2).mean(axis=0)
    k = 2 * np.pi * np.fft.rfftfreq(m.sum(), d=x[1] - x[0])
    return k[1:], P[1:] / P[1:].sum()


def other(a):
    runs = [("Re040_Ca0_040_theta45", [("mlp_s0.5_L10_seed0", "MLP σ 0.5 seed 0", CORAL), ("mlp_s0.25_L10_seed1", "MLP σ 0.25 seed 1", GOLD)],
             "crests 16% high (σ 0.5 seed 0)"),
            ("Re200_Ca0_010_theta6_4", [("mlp_s0.5_L10_seed0", "MLP σ 0.5 seed 0", CORAL)], "waves about twice too long")]
    fig, axs = plt.subplots(2, 3, figsize=(17, 9), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    for i, (case, mlps, what) in enumerate(runs):
        r0 = load_rom(os.path.join(OUT, "lavalle", case), 1000.0); x = r0[1]; m = (x > X0) & (x < X1)
        td, HD = load_dns(case, 1000.0, x)
        curves = [("DNS", NAVY, HD), ("Lavalle", GRAY, np.asarray(r0[2]))] + \
                 [(lab, c, np.asarray(load_rom(os.path.join(OUT, n, case), 1000.0)[2])) for n, lab, c in mlps]
        ax = axs[i, 0]; off = 2.2
        zoom = (x > 300) & (x < 500)
        for k, (lab, c, H) in enumerate(curves):
            o = off * (len(curves) - 1 - k)
            ax.plot(x[zoom], H[-1][zoom] + o, color=c, lw=1.2)
            ax.text(502, 1 + o, lab, color=c, fontsize=11, va="center")
        ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("x")
        ax.set_title(f"{label(case)}: {what}; h(x) at t 2000, 300 < x < 500", loc="left", fontweight="bold", fontsize=12)
        ax = axs[i, 1]; bins = np.linspace(0, max(H[:, m].max() for _, _, H in curves) * 1.02, 70)
        for lab, c, H in curves:
            p, e = np.histogram(H[:, m].ravel(), bins=bins, density=True)
            ax.plot(0.5 * (e[1:] + e[:-1]), p, color=c, lw=2.2 if lab == "DNS" else 1.5, label=lab)
        ax.set_xlabel("h"); ax.set_ylabel("PDF of h, t ≥ 1000"); ax.set_ylim(0, None); ax.legend(fontsize=10)
        ax = axs[i, 2]
        for lab, c, H in curves:
            k, P = spectrum(x, H); ax.loglog(k, P, color=c, lw=2.2 if lab == "DNS" else 1.5, label=lab)
        ax.set_xlim(0.05, 5); ax.set_ylim(1e-6, None); ax.set_xlabel("wavenumber k"); ax.set_ylabel("normalised spectrum of h")
    fig.tight_layout(); save(fig, a.out)


def save(fig, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); fig.savefig(out); print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["crashes", "other"]); ap.add_argument("--out", required=True)
    a = ap.parse_args(); style()
    {"crashes": crashes, "other": other}[a.cmd](a)


if __name__ == "__main__":
    main()
