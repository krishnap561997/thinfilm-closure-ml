"""How often the run-time safeguard (`_sg`/`_sg2`) acts in a finished broadband ROM run, from its saved snapshots.

Rebuilds the safeguard weight w(h, q) of FlatMLPClosure::add_source (rom/lavalle-cpp/src/closures/structured_closure.cpp)
from the run's closure.txt: thin-film taper (taper_h), q-envelope fade (env_h, env_qlo, env_qhi, env_dq) and the
fade above h (fade_h); and the input clamps (clip_h, clip_dq, clip_h_x, clip_q_x, clip_h_xx). Derivatives use
scipy's Gaussian derivative at the closure's sigma (the ROM uses a zero-sum variant; h_xx differs by ~3.5e-3, which is
negligible for clamp activity). Cell-time fractions over t >= T0 and 20 < x < 760 (snapshots every t_save).

  python scripts/structured-closure/sg_activity.py Re120_Ca0_020_theta90 mlp_..._seed4_sg2 [more closures]
"""
import os, sys
import h5py
import numpy as np
from scipy.ndimage import gaussian_filter1d

BB = os.path.join(os.environ["THINFILM_STORE"], "codes/ml-models/structured_closure/rom/broadband")
T0, X0, X1 = 1000.0, 20.0, 760.0


def read_cfg(fn):
    kv = {}
    for line in open(fn):
        line = line.split("#")[0]
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    num = lambda k: np.array(kv[k].split(), float) if k in kv else None
    return kv, num


def ss(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3 - 2 * s)


def activity(case, name):
    d = os.path.join(BB, name, case)
    kv, num = read_cfg(os.path.join(d, "closure.txt"))
    sigma = float(kv.get("sigma", 0.5))
    with h5py.File(os.path.join(d, "thinfilm_training_data.h5")) as f:
        t, x = f["time"][:], f["x"][:]
        k = np.where(t >= T0 - 1e-9)[0]
        H, Q = f["h"][k[0]:k[-1] + 1], f["q"][k[0]:k[-1] + 1]
    dx = x[1] - x[0]; m = (x > X0) & (x < X1)
    s = sigma / dx
    hx = gaussian_filter1d(H, s, axis=1, order=1, mode="nearest") / dx
    qx = gaussian_filter1d(Q, s, axis=1, order=1, mode="nearest") / dx
    hxx = gaussian_filter1d(H, s, axis=1, order=2, mode="nearest") / dx ** 2
    h, q, hx, qx, hxx = H[:, m], Q[:, m], hx[:, m], qx[:, m], hxx[:, m]
    dq = q - h ** 3
    # weights, as in add_source / env_weight
    w_taper = np.ones_like(h); w_env = np.ones_like(h); w_fh = np.ones_like(h)
    if num("taper_h") is not None:
        a, b = num("taper_h"); w_taper = ss((h - a) / (b - a))
    if num("fade_h") is not None:
        a, b = num("fade_h"); w_fh = ss((b - h) / (b - a))
    if num("env_h") is not None:
        eh, lo, hi, edq = num("env_h"), num("env_qlo"), num("env_qhi"), float(kv["env_dq"])
        qlo, qhi = np.interp(h, eh, lo), np.interp(h, eh, hi)   # constant beyond the ends, as in the ROM
        dist = np.maximum(qlo - q, 0) + np.maximum(q - qhi, 0)
        w_env = ss(1 - dist / edq)
    w = w_taper * w_env * w_fh
    clips = {}
    for key, v in (("clip_h", h), ("clip_dq", dq), ("clip_h_x", hx), ("clip_q_x", qx), ("clip_h_xx", hxx)):
        if num(key) is not None:
            a, b = num(key); clips[key[5:]] = ((v < a) | (v > b)).mean()
    anyclip = np.zeros_like(h, bool)
    for key, v in (("clip_h", h), ("clip_dq", dq), ("clip_h_x", hx), ("clip_q_x", qx), ("clip_h_xx", hxx)):
        if num(key) is not None:
            a, b = num(key); anyclip |= (v < a) | (v > b)
    # per snapshot: fraction of cells with w < 0.5 (to see whether it is steady or episodic)
    per_t = (w < 0.5).mean(1)
    return dict(n=len(k), w_mean=w.mean(), w_lt99=(w < 0.99).mean(), w_lt50=(w < 0.5).mean(), w0=(w == 0).mean(),
                taper=(w_taper < 0.99).mean(), env=(w_env < 0.99).mean(), fadeh=(w_fh < 0.99).mean(),
                h_lt15=(h < 0.15).mean(), hmin=h.min(), anyclip=anyclip.mean(), clips=clips,
                snap_med=np.median(per_t), snap_max=per_t.max())


def main():
    case, names = sys.argv[1], sys.argv[2:]
    short = lambda n: n.replace("mlp_lumped_s0.5_L10_ext22_", "").replace("_sg2", "")
    print(f"{case}: safeguard activity, cell-time fractions over t >= {T0:g}, {X0:g} < x < {X1:g}")
    print(f"{'closure':14s} {'n':>4s} {'<w>':>6s} {'w<.99':>6s} {'w<.5':>6s} {'w=0':>6s} | {'taper':>6s} {'env_q':>6s} {'fadeH':>6s}"
          f" {'h<.15':>6s} {'hmin':>5s} | {'clip':>6s}  clips by input (h, dq, h_x, q_x, h_xx) | w<.5 per snap med/max")
    for n in names:
        try:
            r = activity(case, n)
        except Exception as e:
            print(f"{short(n):14s} failed: {e}"); continue
        c = r["clips"]
        print(f"{short(n):14s} {r['n']:4d} {r['w_mean']:6.3f} {r['w_lt99']:6.3f} {r['w_lt50']:6.3f} {r['w0']:6.3f} | "
              f"{r['taper']:6.3f} {r['env']:6.3f} {r['fadeh']:6.3f} {r['h_lt15']:6.3f} {r['hmin']:5.2f} | {r['anyclip']:6.3f}  "
              + " ".join(f"{c.get(k, float('nan')):.3f}" for k in ("h", "dq", "h_x", "q_x", "h_xx"))
              + f" | {r['snap_med']:.3f}/{r['snap_max']:.3f}")


if __name__ == "__main__":
    main()
