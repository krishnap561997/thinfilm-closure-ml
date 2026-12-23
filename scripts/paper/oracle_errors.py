"""Oracle-case errors for Figures 7 and 13 (cached as npz): Re120 Ca0.01 beta45, 10 Hz, ROM restarted from the Level 14
DNS state at t = 1800 with the DNS inlet. Per run and saved time: pointwise h error (rms over 20 < x < 760, relative to
std h_DNS), per-wavelength aligned error (oracle_phase.local_align), max h ratio; plus h profiles at chosen times.
Runs: Lavalle, exact DNS corrections (dT_w alone, dM_x + dT_w, all four terms), final model seeds 0-4 and the
dM_x + dT_w target (abl22_tgt_mxtw_osfull) seeds 0-4, linqxx seeds 0-4, all without the safeguard.
    python scripts/paper/oracle_errors.py        -> $THINFILM_STORE/codes/ml-models/structured_closure/paper/oracle_errors.npz
"""
import os, sys
import numpy as np
import h5py
sys.path.insert(0, os.path.dirname(__file__))
from style import SC, DATA, ROOT, LUMPED
sys.path.insert(0, str(ROOT / "scripts/structured-closure"))
from oracle_phase import local_align  # noqa: E402

O = DATA / "BasC/DNS/oracle/Re120_Ca0_010_theta45_f10Hz/rom"
RUNS = {"lavalle": O / "runs/lavalle", "Tw": O / "runs/Tw", "TwMx": O / "runs/Tw_Mx", "all": O / "runs/all"}
RUNS.update({f"seed{k}": SC / "rom" / LUMPED.format(k) / "oracle" for k in range(5)})
RUNS.update({f"mxtw{k}": SC / "rom" / f"abl22_tgt_mxtw_osfull_seed{k}" / "oracle" for k in range(5)})
RUNS.update({f"linq{k}": SC / "rom" / f"abl22_tgt_mxtw_osfull_linqxx_seed{k}" / "oracle" for k in range(5)})   # linqxx
RUNS.update({f"sb{k}": SC / "rom" / f"stepb_e2e_lumped_osfull_seed{k}" / "oracle" for k in range(3)})   # 11-step d_t q
SNAP = (5.0, 20.0, 50.0, 100.0)
OUT = SC / "paper/oracle_errors.npz"


def main():
    with h5py.File(O / "rom_forcing.h5") as f:
        tD, x = f["t"][:], f["x"][:]; H = f["dns/h"]
        m = (x > 20) & (x < 760)
        h0 = H[0][m] - H[0][m].mean(); dx = x[1] - x[0]
        ac = np.correlate(h0, h0, "full")[len(h0) - 1:]
        lam = (np.argmax(ac[int(30 / dx):int(200 / dx)]) + int(30 / dx)) * dx
        out = dict(x=x, lam=lam)
        for tt in SNAP:
            out[f"dns_h_{tt:g}"] = H[int(np.argmin(abs(tD - tD[0] - tt)))]
        for name, d in RUNS.items():
            fn = d / "thinfilm_training_data.h5"
            if not fn.exists():
                print(name, "missing"); continue
            with h5py.File(fn) as r:
                tR = r["time"][:]; rows = []
                for i in range(len(tR)):
                    k = int(np.argmin(abs(tD - tR[i])))
                    if abs(tD[k] - tR[i]) > 1e-6: continue
                    hd, hr = H[k], r["h"][i]
                    if not np.all(np.isfinite(hr)): break
                    e = np.sqrt(np.mean((hr[m] - hd[m]) ** 2)) / hd[m].std()
                    el, _ = local_align(hr, hd, x, lam)
                    rows.append((tR[i] - tD[0], e, el, hr[m].max() / hd[m].max()))
                for tt in SNAP:
                    j = int(np.argmin(abs(tR - tD[0] - tt)))
                    if abs(tR[j] - tD[0] - tt) < 0.6 and np.all(np.isfinite(r["h"][j])):
                        out[f"{name}_h_{tt:g}"] = r["h"][j]
            R = np.array(rows); out[name] = R
            print(f"{name:8s} {len(R):4d} times to t = {R[-1, 0]:.1f}; err at t~10/50/100: "
                  + " ".join(f"{R[np.argmin(abs(R[:, 0] - t)), 1]:.2f}/{R[np.argmin(abs(R[:, 0] - t)), 2]:.2f}" for t in (10, 50, 100)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **out); print("wrote", OUT)


if __name__ == "__main__":
    main()
