"""Shape of the late-time wave in periodic DNS cases: is it a solitary wave?

For each case prints, averaged over the last --tail fraction of the run (sampled --nsamp profiles):
  k/kc       box wavenumber over the cut-off (from periodic_cases.csv)
  hmax hmin  crest and trough heights; hmax/hmin
  hump       fraction of one wavelength where h > mean h (sinusoid 0.5, solitary hump << 0.5)
  sub        fraction of one wavelength where h is within 10 % of the wave height above h_min (flat substrate)
  rip        capillary ripples per wavelength (local minima deeper than 2 % of the wave height)
  H2/H1      second over first harmonic amplitude of the box mode
  mode       dominant Fourier index (n = forced; another index means coarsening or a sideband)
  dhmax      relative std of hmax over the tail (small = steady travelling wave)

Usage: python scripts/periodic/wave_shape.py <periodic_data_dir> [--list lists/all.txt]
"""
import argparse, csv, glob, os
import numpy as np
import h5py

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("--list", default="lists/all.txt")
ap.add_argument("--tail", type=float, default=0.2)
ap.add_argument("--nsamp", type=int, default=20)
a = ap.parse_args()

meta = {r["name"]: r for r in csv.DictReader(open(os.path.join(a.data, "periodic_cases.csv")))}
names = [l.strip() for l in open(os.path.join(a.data, a.list)) if l.strip()]

print(f"{'case':34s} {'k/kc':>5s} {'hmax':>5s} {'hmin':>5s} {'ratio':>5s} {'hump':>5s} {'sub':>5s} "
      f"{'rip':>4s} {'H2/H1':>5s} {'mode':>4s} {'dhmax':>6s}")
for name in names:
    files = sorted(glob.glob(os.path.join(a.data, name, "profiles", "profile_*.h5")))
    if not files:
        print(f"{name:34s} (no profiles)"); continue
    tail = files[int((1 - a.tail) * len(files)):]
    tail = [tail[i] for i in np.linspace(0, len(tail) - 1, min(a.nsamp, len(tail))).astype(int)]
    with h5py.File(files[0]) as f:
        n = int(round(float(f["parameters"]["nwaves"][0])))
    R = []
    for fn in tail:
        with h5py.File(fn) as f:
            h = f["h"][()]
        H = np.abs(np.fft.rfft(h - h.mean())) / h.size
        m = int(np.argmax(H[1:]) + 1)
        hmax, hmin = h.max(), h.min(); amp = hmax - hmin
        # per-wavelength quantities: the box holds m waves of the dominant mode
        hump = np.mean(h > h.mean())
        sub = np.mean(h < hmin + 0.1 * amp)
        hp = np.r_[h[-1], h, h[0]]
        imin = np.nonzero((hp[1:-1] < hp[:-2]) & (hp[1:-1] <= hp[2:]))[0]
        # depth of each local minimum: smaller rise to the neighbouring maxima on either side (periodic)
        deep = 0
        for i in imin:
            hh = np.roll(h, -i)
            # nearest maxima: walk until h stops rising
            r = 1
            while r < h.size // 2 and hh[r + 1] >= hh[r]: r += 1
            l = 1
            while l < h.size // 2 and hh[-l - 1] >= hh[-l]: l += 1
            if min(hh[r], hh[-l]) - hh[0] > 0.02 * amp: deep += 1
        rip = max(deep / m - 1, 0)  # one minimum per wave is the main trough
        h2h1 = H[2 * m] / H[m] if 2 * m < H.size else np.nan
        R.append([hmax, hmin, hmax / hmin, hump, sub, rip, h2h1, m])
    R = np.array(R); mu = R.mean(0)
    modes = np.unique(R[:, 7].astype(int))
    dh = R[:, 0].std() / R[:, 0].mean()
    kk = float(meta[name]["k_over_kc"]) if name in meta else np.nan
    print(f"{name:34s} {kk:5.2f} {mu[0]:5.2f} {mu[1]:5.2f} {mu[2]:5.2f} {mu[3]:5.2f} {mu[4]:5.2f} "
          f"{mu[5]:4.1f} {mu[6]:5.2f} {'/'.join(map(str, modes)):>4s} {dh:6.3f}")
