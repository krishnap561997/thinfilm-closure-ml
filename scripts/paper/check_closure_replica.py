"""Check solitary.py's numpy FlatMLP closure against the C++ FlatMLPClosure (rom/lavalle-cpp/flatmlp_check) on a
solitary-wave profile, for given models with and without the _sg2 safeguard. Prints max |S_py - S_cpp| per case.

usage: python check_closure_replica.py <profiles.npz> <c> <Re> <Ca> <beta_deg> <dx> <model> [<model> ...]
"""
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "ml", "structured_closure"))
import solitary as S  # noqa: E402

EXE = os.path.join(ROOT, "rom", "lavalle-cpp", "flatmlp_check")
NG = 32


def main():
    npz, c, Re, Ca, beta, dx = sys.argv[1], *map(float, sys.argv[2:7])
    models = sys.argv[7:]
    d = np.load(npz)
    h = d[list(d.keys())[0]].astype(float)
    q = c * h + (1.0 - c)                      # travelling wave, h = q = 1 far away
    P = S.Params(Re, Ca, beta)
    hg, qg = np.concatenate([h[-NG:], h, h[:NG]]), np.concatenate([q[-NG:], q, q[:NG]])  # periodic ghosts
    print(f"profile {os.path.basename(npz)}: N {h.size}, h {h.min():.3f}..{h.max():.3f}, c {c}")
    with tempfile.TemporaryDirectory() as tmp:
        st = os.path.join(tmp, "state.txt")
        with open(st, "w") as f:
            f.write(f"{dx!r} {Re!r} {Ca!r} {P.theta!r} {NG} {hg.size}\n")
            for a, b in zip(hg, qg):
                f.write(f"{a!r} {b!r}\n")
        for m in models:
            for sg in ("none", "sg2"):
                cfg = os.path.join(S.RUNS, m, "rom", "sc_flatmlp_sg2.txt" if sg == "sg2" else "sc_flatmlp.txt")
                out = os.path.join(tmp, "out.txt")
                r = subprocess.run([EXE, cfg, st, out], capture_output=True, text=True)
                if r.returncode:
                    print(f"{m} {sg}: flatmlp_check failed: {r.stderr.strip()[:200]}")
                    continue
                s_cpp = -np.loadtxt(out)[NG:NG + h.size]      # source added to rhs_q
                s_py = S.Closure(cfg).add(h, q, dx, P)
                err = np.abs(s_py - s_cpp).max()
                print(f"{m:45s} {sg:4s}  max|S| {np.abs(s_cpp).max():.3e}  max|S_py - S_cpp| {err:.3e}"
                      f"  (rel {err / max(np.abs(s_cpp).max(), 1e-300):.1e})")


if __name__ == "__main__":
    main()
