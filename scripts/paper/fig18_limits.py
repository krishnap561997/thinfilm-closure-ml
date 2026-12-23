"""Figure 18: the two open limits.

(a-c) Merging in the two-wave periodic boxes (scripts/periodic/merging.py): amplitude A_1 = 2|h_1| of the box mode
      (subharmonic, k/2) against t, DNS, Lavalle, final model seed 0 and seeds 1-4 (thin), dM_x + dT_w and lumped (seed 1).
(d)   Seed spread at Re 200, Ca 0.01, beta 6.4 (broadband held-out, the final model's largest spread): crest-aligned mean
      top-tercile profile, DNS, final model seeds 0-4 (seed 1 fails A3, flux) and the two comparison models.
(e)   Same case: PDF distance to the DNS; grey band, realisation spread (forced-band lumped model seed 0 run with noise
      seeds 1-5, broadband_noise_floor.csv), as in Figure 15(a).
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from style import apply, save, MODEL, W1, panel, legend_east, ROOT, GREY, MXTW, MSEED, FINAL, FKEY, CAND
sys.path.insert(0, str(ROOT / "scripts/periodic"))
import merging as MG  # noqa: E402
from bb_common import stats, short
sys.path.insert(0, str(ROOT / "ml/structured_closure"))
import broadband as BB  # noqa: E402

CASE_D = "Re200_Ca0_010_theta6_4"   # largest seed spread of the final model (was Re 120, Ca 0.02, beta 90 for lumped)


def main():
    apply()
    fig = plt.figure(figsize=(W1, 4.5))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.42)
    for i, (case, (re, ca, b)) in enumerate(MG.CASES.items()):
        ax = fig.add_subplot(gs[0, i])
        for src, m, lw, al, lab in ([("DNS", "dns", 1.1, 1, "DNS"), ("lavalle", "lavalle", 1.1, 1, "Lavalle")]
                                    + [(CAND["run"].format(CAND["shown"]) + "_sg2", "cand", 0.9, 1, CAND["label"]),
                                       (MXTW.format(MSEED) + "_sg2", "mxtw", 0.9, 1, MODEL["mxtw"]["label"])]
                                    + [(FINAL.format(s) + "_sg2", "learned", 1.1 if s == 0 else 0.5, 1 if s == 0 else 0.45,
                                        "Learned (seed 0)" if s == 0 else ("seeds 1--4" if s == 1 else None)) for s in range(5)]):
            r = MG.modes(src, case)
            if r is None: continue
            t, A1, _ = r
            ax.semilogy(t, np.maximum(A1, 1e-8), color=MODEL[m]["color"], ls=MODEL[m]["ls"], lw=lw, alpha=al, label=lab)
        ax.set_xlabel(r"$t$"); ax.set_ylim(1e-5, 2)
        if i == 0: ax.set_ylabel(r"$A_1 = 2|\hat h_1|$")
        k = case.split("_k")[1].split("_")[0].replace("p", ".")
        ax.set_title(rf"$\mathit{{Re}}={re}$, $\beta={b:g}^\circ$" + "\n" + rf"$k={k}$, two waves", fontsize=7, pad=2)
        panel(ax, "abc"[i], y=1.22)
        if i == 2: legend_east(ax)
    R = stats()
    d = fig.add_subplot(gs[1, :2])
    v = R[(CASE_D, "dns")]; d.plot(v["xi"], v["shape"], "k", label="DNS")
    for key, m in ((f"{CAND['key']}{CAND['shown']}", "cand"), (f"mxtw{MSEED}", "mxtw")):
        v = R[(CASE_D, key)]; d.plot(v["xi"], v["shape"], color=MODEL[m]["color"], ls=MODEL[m]["ls"], lw=0.9, label=MODEL[m]["label"])
    for s in range(5):
        v = R[(CASE_D, f"{FKEY}{s}")]
        d.plot(v["xi"], v["shape"], color=MODEL["learned"]["color"], lw=1.1 if s == 0 else 0.5,
               alpha=1 if s == 0 else 0.5, label="Learned (seed 0)" if s == 0 else ("seeds 1--4" if s == 1 else None))
    d.set_xlim(-25, 25); d.set_xlabel(r"$x - x_{\mathrm{crest}}$"); d.set_ylabel(r"$\langle h\rangle_{\mathrm{top}}$")
    d.set_title(short(CASE_D), fontsize=7, pad=2); panel(d, "d"); d.legend(loc="upper right", fontsize=6.5)
    e = fig.add_subplot(gs[1, 2])
    nf = pd.read_csv(BB.OUT + "/broadband_noise_floor.csv")
    v = nf[(nf.case == CASE_D) & nf.closure.str.startswith("mlp_lumped_s0.5_L10_ext22_seed0_sg2")].pdf_dist
    srcs = [("lavalle", "Lav.", MODEL["lavalle"]["color"])] + \
           [(f"{FKEY}{k}", str(k), MODEL["learned"]["color"]) for k in range(5)] + \
           [(f"{CAND['key']}{CAND['shown']}", f"{CAND['letter']}{CAND['shown']}", MODEL["cand"]["color"]),
            (f"mxtw{MSEED}", f"M{MSEED}", MODEL["mxtw"]["color"])]
    e.axhspan(v.min(), v.max(), color=GREY, alpha=0.3, lw=0)
    for i, (k, lab, c) in enumerate(srcs):
        e.bar(i, R[(CASE_D, k)]["pdf_dist"], 0.7, color=c, alpha=1 if k != "lavalle" else 0.85)
    e.set_xticks(range(len(srcs)), [x[1] for x in srcs], fontsize=6, rotation=60)
    e.set_xlabel(rf"Learned, seeds 0--4; {CAND['letter']}, M: comparison models", fontsize=6)
    e.set_ylabel(r"$d_{\mathrm{PDF}}(h)$"); e.set_xlim(-0.6, len(srcs) - 0.4); e.set_ylim(0, None)
    panel(e, "e")
    save(fig, "fig18_limits")
    for s in ["dns"] + [x[0] for x in srcs]:
        if (CASE_D, s) in R: print(s, round(R[(CASE_D, s)].get("pdf_dist", 0), 3), round(R[(CASE_D, s)]["crest_p90"], 2))


if __name__ == "__main__":
    main()
