"""Figure 4: (a-c) DNS cases in (Re, Ca) for each inclination, by role (development, extra development, held-out
broadband test, excluded, periodic validation / test boxes); (d) h(x) snapshots of one held-out broadband DNS run
(Re 120, Ca 0.01, beta 45 deg; the same case appears as ROM in Figure 14).
module load texlive/2023; python scripts/paper/fig04_param_space.py
"""
import csv, json, os, re, sys
import numpy as np
import h5py
sys.path.insert(0, os.path.dirname(__file__))
from style import apply, save, W1, SC, DATA, ROOT, panel, legend_east, BLUE, ORANGE, RED, GREEN, VIOLET, GREY
sys.path.insert(0, str(ROOT / "ml/structured_closure"))
import data as D  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

LOWWE = {"Re020_Ca0_002_theta90", "Re040_Ca0_002_theta45", "Re040_Ca0_002_theta6_4"}
XT_CASE = "Re120_Ca0_010_theta45"


def parse(c):
    m = re.match(r"Re(\d+)_Ca(\d)_(\d+)_theta(\d+)(?:_(\d+))?", c)
    return int(m.group(1)), float(f"{m.group(2)}.{m.group(3)}"), float(m.group(4) + ("." + m.group(5) if m.group(5) else ""))


def main():
    apply()
    cfg = json.load(open(ROOT / "ml/functional_mlp/data_config.json"))
    ext = [c for c in cfg["extra_development_cases"] if c not in LOWWE]
    per = {}
    for r in csv.DictReader(open(SC / "rom/periodic/compare.csv")):
        base = re.sub(r"_k0p.*$", "", r["case"]); per.setdefault(r["set"], set()).add(base)
    roles = [("Development", cfg["development_cases"], dict(marker="o", facecolor=BLUE, edgecolor="none")),
             ("Extra development", ext, dict(marker="s", facecolor=GREEN, edgecolor="none")),
             (r"Dropped (low $\mathrm{We}$)", sorted(LOWWE), dict(marker="s", facecolor="none", edgecolor=GREEN)),
             ("Held-out broadband", cfg["heldout_cases"], dict(marker="D", facecolor=RED, edgecolor="none")),
             ("Excluded", sorted(D.EXCLUDE), dict(marker="x", color=GREY)),
             ("Periodic, validation", sorted(per.get("validation", [])), dict(marker="o", facecolor="none", edgecolor="k", s=60, lw=0.7)),
             ("Periodic, test", sorted(per.get("test", [])), dict(marker="o", facecolor="none", edgecolor=ORANGE, s=95, lw=0.7))]
    fig = plt.figure(figsize=(W1, 4.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.0], hspace=0.6, wspace=0.08)
    betas = [6.4, 45.0, 90.0]
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for i, (a, b) in enumerate(zip(axs, betas)):
        for lab, cs, kw in roles:
            pts = [parse(c) for c in cs if abs(parse(c)[2] - b) < 1e-6]
            if not pts:
                a.scatter([], [], label=lab, **({"s": 22} | kw)); continue
            a.scatter([p[0] for p in pts], [p[1] for p in pts], label=lab, zorder=3, **({"s": 22} | kw))
        rec = 5 / 6 / np.tan(np.radians(b))
        if rec > 1:
            a.axvline(rec, color="0.6", ls="--", lw=0.7)
            a.text(rec * 1.08, 0.1, rf"$\mathrm{{Re}}_c={rec:.1f}$", color="0.35", fontsize=7)
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(4, 400); a.set_ylim(7e-4, 0.15)
        a.set_title(rf"$\beta={b:g}^\circ$"); a.set_xlabel(r"$\mathrm{Re}$")
        if i: a.tick_params(labelleft=False)
        panel(a, "abc"[i])
    axs[0].set_ylabel(r"$\mathrm{Ca}$")
    legend_east(axs[2], fontsize=6.5, handletextpad=0.3)
    # (d) waterfall of h(x) snapshots (output every 10 time units is too coarse for an x-t diagram)
    with h5py.File(DATA / f"BasC/DNS/param_space/ClosureData/thinfilm_closure_data_{XT_CASE}.h5") as f:
        t, x = f["t"][:], f["x"][:]
        T = [1500, 1510, 1520, 1530, 1540, 1550]
        H = {tt: np.asarray(f["h"][:, int(np.argmin(abs(t - tt)))]) for tt in T}
    a = fig.add_subplot(gs[1, :])
    for k, tt in enumerate(T):
        a.plot(x, H[tt] + 1.5 * k, color="k", lw=0.5)
        a.text(805, 1.0 + 1.5 * k, rf"$t={tt}$", fontsize=7, va="center")
    a.set_xlim(0, 800); a.set_xlabel(r"$x$"); a.set_ylabel(r"$h + 1.5\,n$")
    a.set_title(rf"DNS, $\mathrm{{Re}}=120$, $\mathrm{{Ca}}=0.01$, $\beta=45^\circ$", fontsize=8)
    panel(a, "d")
    save(fig, "fig04_param_space")


if __name__ == "__main__":
    main()
