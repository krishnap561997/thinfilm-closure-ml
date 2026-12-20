"""Per-box linear growth: DNS, Orr-Sommerfeld, and for each model its own linearised prediction (the dispersion
relation used by the OS penalty, b3_neutral.Disp) and its closed-loop ROM growth in the same periodic box.

Separates a model's linear error (linearised vs OS) from closed-loop effects (ROM vs linearised: safeguard, input
clamps, discretisation) and from the DNS departing from OS (DNS vs OS).

    python scripts/paper/growth_check.py [--models run ...]
    python scripts/paper/growth_check.py --diag     # the diagnostic runs of scripts/periodic/diag_growth_make.py
Writes $THINFILM_STORE/.../paper/scores/growth_check.csv and docs/results/figures/b3/growth_check.png.
"""
import argparse, math, os, re, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import b3_neutral as B  # noqa: E402
sys.path.insert(0, str(B.ROOT / "scripts/periodic"))
import periodic_compare as PC  # noqa: E402

MODELS = {"lavalle": "Lavalle", "mlp_lumped_s0.5_L10_ext22_osfull_seed0": "lumped s0",
          "abl22_tgt_mxtw_osfull_seed0": "ΔMx+ΔTw s0", "abl22_tgt_mxtw_osfull_linqxx_seed0": "linqxx s0",
          "abl22_in_qxx_osfull_seed0": "q_xx input s0"}


def params(case):
    m = re.match(r"Re(\d+)_Ca(\d+)_(\d+)_theta([\d_]+)_k", case)
    return float(m[1]), float(f"{m[2]}.{m[3]}"), float(m[4].replace("_", "."))


def main():
    import os_solver as osv
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--diag", action="store_true"); a = ap.parse_args()
    if a.diag:
        return diag()
    for m in a.models:
        if m != "lavalle":
            B.MODEL_CACHE[m] = B.load_run(os.path.join(B.D.BASE, "runs", m)); B.MODEL_CACHE[m][0].eval()
    subs = {s: [l.strip() for l in open(os.path.join(PC.DNS, "lists", f"{s}.txt")) if l.strip()]
            for s in ("validation", "test")}
    rows = []
    for sub, cases in subs.items():
        for case in cases:
            if case.endswith("_n2"): continue
            Re, Ca, b = params(case)
            t, h, q, lx, n = PC.load_dns(case); k = 2 * np.pi * n / lx
            gD = PC.stats(case, t, h, q, lx, n)["growth"]
            gO = k * osv.temporal(k, Re, Ca, 1 / math.tan(math.radians(b)), do_polish=True).imag
            for m in a.models:
                cl = m if m == "lavalle" else m + "_sg2"
                r = PC.load_rom(os.path.join(PC.OUT, cl, case))
                gR = PC.stats(case, *r, lx, n)["growth"] if r is not None else np.nan
                gL = float(B.Disp(m, Ca, b, Re).omega(k).imag[0])
                rows.append(dict(subset=sub, case=case, Re=Re, Ca=Ca, beta=b, k=k, model=m,
                                 g_dns=gD, g_os=gO, g_lin=gL, g_rom=gR))
    R = pd.DataFrame(rows); R.to_csv(B.OUT / "growth_check.csv", index=False)
    R["dns/os"] = R.g_dns / R.g_os - 1; R["lin/os"] = R.g_lin / R.g_os - 1
    R["rom/lin"] = R.g_rom / R.g_lin - 1; R["rom/dns"] = R.g_rom / R.g_dns - 1
    pd.set_option("display.width", 200)
    print("relative differences per box (dns/os: DNS vs OS; lin/os: model linearised vs OS; rom/lin: closed loop vs "
          "linearised; rom/dns: the scored growth error, signed)")
    for m in a.models:
        s = R[R.model == m]
        print(f"\n{MODELS.get(m, m)}")
        print(s[["subset", "case", "dns/os", "lin/os", "rom/lin", "rom/dns"]].round(3).to_string(index=False))
    print("\nmedian |.| over the 19 boxes")
    print(R.assign(**{c: R[c].abs() for c in ("dns/os", "lin/os", "rom/lin", "rom/dns")})
          .groupby("model")[["dns/os", "lin/os", "rom/lin", "rom/dns"]].median().rename(index=MODELS).round(3).to_string())
    plot(R, a.models)


def diag():
    """ROM growth of the diagnostic variants against the standard run, the linearised model, the DNS and OS."""
    import os_solver as osv
    sys.path.insert(0, str(B.ROOT / "scripts/periodic"))
    import diag_growth_make as DG
    rows = []
    for r in DG.RUNS:
        B.MODEL_CACHE[r] = B.load_run(os.path.join(B.D.BASE, "runs", r)); B.MODEL_CACHE[r][0].eval()
        for case in DG.CASES:
            Re, Ca, b = params(case)
            t, h, q, lx, n = PC.load_dns(case); k = 2 * np.pi * n / lx
            row = dict(model=MODELS[r], case=case.replace("_n1", ""), dns=PC.stats(case, t, h, q, lx, n)["growth"],
                       os=k * osv.temporal(k, Re, Ca, 1 / math.tan(math.radians(b)), do_polish=True).imag,
                       lin=float(B.Disp(r, Ca, b, Re).omega(k).imag[0]))
            for v, d in [("std", os.path.join(PC.OUT, r + "_sg2", case))] + \
                        [(v, os.path.join(PC.OUT, "diag_growth", v, r + o["sg"], case)) for v, o in DG.VARIANTS.items()]:
                x = PC.load_rom(d); row[v] = PC.stats(case, *x, lx, n)["growth"] if x is not None else np.nan
            rows.append(row)
    R = pd.DataFrame(rows); R.to_csv(B.OUT / "growth_diag.csv", index=False)
    pd.set_option("display.width", 200)
    print("growth rates (omega_i); std = standard closed-loop run (_sg2, dx 0.2, DNS amplitude)")
    print(R.round(5).to_string(index=False))
    print("\nrelative to the linearised model (closed loop - linear) / linear")
    T = R[["model", "case"]].copy()
    for c in ("dns", "os", "std", "raw", "dx01", "amp10"):
        T[c] = R[c] / R.lin - 1
    print(T.round(3).to_string(index=False))


def plot(R, models):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cases = R.drop_duplicates("case").sort_values(["subset", "Re", "beta", "k"])
    x = np.arange(len(cases)); pos = dict(zip(cases.case, x))
    fig, ax = plt.subplots(len(models), 1, figsize=(12, 2.4 * len(models)), sharex=True)
    for i, m in enumerate(models):
        s = R[R.model == m]; xi = s.case.map(pos)
        ax[i].axhline(1, color="k", lw=1.5, label="Orr–Sommerfeld")
        ax[i].plot(xi, s.g_dns / s.g_os, "ks", mfc="none", ms=6, label="DNS")
        ax[i].plot(xi, s.g_lin / s.g_os, "o", color="#1f77b4", ms=5, label="model, linearised")
        ax[i].plot(xi, s.g_rom / s.g_os, "^", color="#d62728", ms=6, label="model, closed-loop ROM")
        ax[i].set_ylabel("growth / OS"); ax[i].set_title(MODELS.get(m, m), fontsize=10, loc="left")
        ax[i].set_ylim(0, 2.2); ax[i].grid(alpha=0.3)
        nv = (cases.subset == "test").sum(); ax[i].axvline(nv - 0.5, color="0.6", ls=":")
    ax[0].legend(fontsize=8, ncol=4, loc="upper right")
    ax[-1].set_xticks(x); ax[-1].set_xticklabels([c.replace("_n1", "") for c in cases.case], rotation=70, fontsize=7)
    fig.suptitle("Linear growth per periodic box, relative to Orr–Sommerfeld (left of dotted line: test, right: validation)",
                 fontsize=10)
    fig.tight_layout()
    fn = B.ROOT / "docs/results/figures/b3/growth_check.png"; fig.savefig(fn, dpi=100); print(f"figure -> {fn}")


if __name__ == "__main__":
    main()
