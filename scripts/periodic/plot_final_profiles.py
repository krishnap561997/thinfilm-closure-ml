"""Late-time film profiles of periodic DNS cases, one panel per case.

Black: last profile. Grey: --nback earlier profiles from the last --tail fraction of the run, each shifted so its
crest sits at the same x (shows whether the wave is steady). x is in units of the box length.

Usage: python scripts/periodic/plot_final_profiles.py <periodic_data_dir> CASE [CASE ...] -o out.png
"""
import argparse, glob, os
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("cases", nargs="+")
ap.add_argument("-o", "--out", required=True)
ap.add_argument("--tail", type=float, default=0.2)
ap.add_argument("--nback", type=int, default=8)
a = ap.parse_args()

plt.rcParams.update({"font.size": 9, "savefig.dpi": 220, "savefig.bbox": "tight"})
fig, axes = plt.subplots(len(a.cases), 1, figsize=(7, 1.9 * len(a.cases)), sharey=True, squeeze=False)


def load(fn):
    with h5py.File(fn) as f:
        p = {k: float(f["parameters"][k][0]) for k in f["parameters"]}
        return f["h"][()], p


for ax, name in zip(axes[:, 0], a.cases):
    files = sorted(glob.glob(os.path.join(a.data, name, "profiles", "profile_*.h5")))
    tail = files[int((1 - a.tail) * len(files)):]
    pick = [tail[i] for i in np.linspace(0, len(tail) - 1, a.nback + 1).astype(int)]
    for j, fn in enumerate(pick):
        h, p = load(fn)
        x = (np.arange(h.size) + 0.5) / h.size
        h = np.roll(h, h.size // 2 - int(np.argmax(h)))  # crest at mid-box
        last = j == len(pick) - 1
        ax.plot(x, h, color="k" if last else "0.75", lw=1.1 if last else 0.6, zorder=3 if last else 1,
                label=f"t = {p['time']:.0f}" if last else None)
    t0 = load(pick[0])[1]["time"]
    ax.axhline(1.0, color="tab:blue", lw=0.5, ls=":")
    ax.set_title(f"{name}   (grey: t = {t0:.0f}–{p['time']:.0f}, crest-aligned)", fontsize=8, loc="left")
    ax.set_ylabel("h / h_N"); ax.set_xlim(0, 1); ax.legend(loc="upper right", fontsize=7, frameon=False)
axes[-1, 0].set_xlabel("x / L_box   (flow left to right)")
fig.tight_layout()
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
fig.savefig(a.out)
print("wrote", a.out)
