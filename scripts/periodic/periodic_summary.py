"""Short summary of a periodic-box DNS run (dns/periodic/filmflow_periodic.c).

Reads profiles/profile_*.h5 of one case directory and prints:
  - box and parameters;
  - mass conservation (mean h) and flux (mean q) drift;
  - amplitude of the forced Fourier mode |h_n| against time, the linear growth rate fitted
    while 2|h_n| < --lin_max (default 0.1), and the OS temporal growth rate at the box k
    (analysis/orr_sommerfeld/os_solver.py) if --os is given;
  - phase speed of the mode (linear stage and last 10 % of the run);
  - final state: h_max, h_min, crest speed, wall time from the SLURM log if found.

Usage: python scripts/periodic/periodic_summary.py <case_dir> [--os] [--every N] [--csv out.csv]
"""
import argparse, glob, os, re, sys
import numpy as np
import h5py

ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("--os", action="store_true", help="compare with the OS temporal growth rate")
ap.add_argument("--every", type=int, default=1, help="use every N-th profile")
ap.add_argument("--lin_max", type=float, default=0.25, help="peak-to-peak limit of the linear fit")
ap.add_argument("--tmin", type=float, default=15.0, help="skip the initial-condition transient")
ap.add_argument("--csv", default=None, help="write t, amplitude, phase, hmax, hmin")
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.case, "profiles", "profile_*.h5")))[::a.every]
if not files:
    sys.exit(f"no profiles in {a.case}/profiles")

with h5py.File(files[0]) as f:
    P = {k: float(f["parameters"][k][0]) for k in f["parameters"]}
n = int(round(P["nwaves"])); LX = P["lx"]; k = 2 * np.pi * n / LX

rows = []
for fn in files:
    with h5py.File(fn) as f:
        h = f["h"][()]; q = f["q"][()]; t = float(f["parameters"]["time"][0])
    H = np.fft.rfft(h) / h.size
    rows.append((t, h.mean(), q.mean(), 2 * abs(H[n]), np.angle(H[n]), h.max(), h.min(),
                 x_crest := (np.argmax(h) + 0.5) * LX / h.size))
R = np.array(rows)
t, hm, qm, A, ph, hmax, hmin, xc = R.T
nx = h.size

print(f"case: {a.case}")
print(f"Re {P['Re']:g}  Ca {P['Ca']:g}  beta {np.degrees(P['angle']):.2f}  k {k:.5f}  "
      f"nwaves {n}  LX {LX:.4f}  nx {nx}  dx {LX/nx:.5f}  amp0 {P['amp']:g}")
print(f"profiles: {len(files)}  t {t[0]:.3f} -> {t[-1]:.3f}")
print(f"mean h: {hm[0]:.6f} -> {hm[-1]:.6f} (max drift {np.max(abs(hm - hm[0])):.2e})")
print(f"mean q: {qm[0]:.5f} -> {qm[-1]:.5f}  (Nusselt 1; the travelling wave changes it)")

# linear stage: amplitude well above the initial transient and below lin_max
# first contiguous stretch only: stop at the first time 2A reaches lin_max (later dips are nonlinear)
over = np.nonzero(2 * A >= a.lin_max)[0]
t_end = t[over[0]] if over.size else np.inf
ok = (t > a.tmin) & (t < t_end) & (A > 0)
growth = c_lin = np.nan
if ok.sum() >= 5:
    growth = np.polyfit(t[ok], np.log(A[ok]), 1)[0]
    # mode phase speed: h_n ~ exp(-i k c t) for exp(i(kx - wt)) -> d(phase)/dt = -k c
    c_lin = -np.polyfit(t[ok], np.unwrap(ph[ok]), 1)[0] / k
    print(f"linear fit: t {t[ok][0]:.1f}-{t[ok][-1]:.1f} ({ok.sum()} pts)  growth {growth:.5f}  c {c_lin:.4f}")
else:
    print("linear fit: not enough points below lin_max")

if a.os:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "analysis", "orr_sommerfeld"))
    import os_solver as o
    c_os = o.temporal(k, P["Re"], P["Ca"], 1 / np.tan(P["angle"]))
    g_os = (k * c_os).imag
    print(f"OS temporal: growth {g_os:.5f}  c {c_os.real:.4f}  ->  DNS/OS growth {growth/g_os:.3f}, "
          f"c {c_lin/c_os.real:.3f}")

last = t >= t[0] + 0.9 * (t[-1] - t[0])
c_late = -np.polyfit(t[last], np.unwrap(ph[last]), 1)[0] / k if last.sum() > 2 else np.nan
print(f"final: peak-to-peak {hmax[-1]-hmin[-1]:.4f}  h_max {hmax[-1]:.4f}  h_min {hmin[-1]:.4f}  "
      f"mode amp {A[-1]:.4f}  c (last 10%) {c_late:.4f}")
for frac in (0.25, 0.5, 0.75, 1.0):
    i = min(len(t) - 1, int(frac * (len(t) - 1)))
    print(f"  t {t[i]:8.2f}: h_max {hmax[i]:.4f}  h_min {hmin[i]:.4f}  |h_n| {A[i]:.4f}")

logs = sorted(glob.glob(os.path.join(a.case, "*.out"))) + sorted(glob.glob(os.path.join(a.case, "run.log")))
if logs:
    txt = open(logs[-1], errors="ignore").read()
    m = re.findall(r"^([\d.e+-]+) ([\d.e+-]+) \d+ \d+ ([\d.e+-]+) ([\d.e+-]+)$", txt, re.M)
    if m:
        tt, dt, wall, _ = map(float, m[-1])
        print(f"log: t {tt:g}  dt {dt:.2e}  wall {wall/3600:.2f} h  ({wall/max(tt,1e-9):.1f} s per time unit)")
    print("errors/nan in log:", len(re.findall(r"nan|error|abort", txt, re.I)))

if a.csv:
    np.savetxt(a.csv, np.c_[t, A, ph, hmax, hmin, hm, qm], delimiter=",",
               header="t,amp,phase,hmax,hmin,hmean,qmean", comments="")
    print(f"wrote {a.csv}")
