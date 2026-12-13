"""Check the C++ FlatMLPClosure (rom/lavalle-cpp, tools/flatmlp_check) against Python on ROM states.

For each snapshot of a ROM output file and each closure config (plain export and the _sg2 safeguard), S from
flatmlp_check is compared with a numpy replica of FlatMLPClosure: zero-sum Gaussian derivatives (crash_diag.gd0),
neighbourhood inputs (sigma2 derivatives, h and q at x + a with the interior clamp), clamps, taper, envelope fade
and N0. With n0_table = 0 the replica is exact up to rounding; with the table N0 is interpolated in h (step 1e-4).
For the plain config S is also compared with the PyTorch model (train.py run, double precision).

    python scripts/structured-closure/flatmlp_check.py RUN H5 [--snaps 100 500 900] [--ng 2] [--amp 3]
RUN: a train.py run with rom/ exported (safeguard.py config RUN_sg2). Run from the repo root.
"""
import argparse, math, os, subprocess, sys, tempfile
sys.path.insert(0, "scripts/structured-closure"); sys.path.insert(0, "ml/structured_closure")
import numpy as np, h5py, torch
from crash_diag import gd0, kv
from mlp_np import MLP
import data as D
from model import load_run

TOOL = os.path.join("rom", "lavalle-cpp", "flatmlp_check")


def ss(s):
    s = np.clip(s, 0.0, 1.0); return s * s * (3 - 2 * s)


def inputs(h, q, cl, names, dx, ng, clamp):
    """Input columns (dict name -> array over all cells) as FlatMLPClosure builds them; clamp: safeguarded path."""
    sig = float(cl["sigma"]); n = len(h); lo, hi = ng, n - ng - 1
    G = lambda f, s, m: gd0(f[None], s, dx, m)[0]  # noqa: E731
    rng = lambda k: [float(v) for v in cl[k].split()] if (clamp and k in cl) else None  # noqa: E731
    c = lambda v, k: v if rng(k) is None else np.clip(v, *rng(k))  # noqa: E731
    hc = c(h, "clip_h"); qc = hc ** 3 + c(q - h ** 3, "clip_dq")
    X = dict(h=hc, q=qc, h_x=c(G(h, sig, 1), "clip_h_x"), q_x=c(G(q, sig, 1), "clip_q_x"), h_xx=c(G(h, sig, 2), "clip_h_xx"))

    def shifted(F, a):
        s = a / dx
        if abs(s - round(s)) < 1e-9: s = round(s)
        i0 = math.floor(s); w = s - i0; i = np.arange(n)
        j0, j1 = np.clip(i + i0, lo, hi), np.clip(i + i0 + 1, lo, hi)
        return F[j0] if w == 0 else (1 - w) * F[j0] + w * F[j1]
    for nm in names:
        if nm in X or nm in ("Re", "Ca", "angle"):
            continue
        if nm == "q_xx":   # QXX (12 Dec): local-sigma zero-sum second derivative of q
            X[nm] = c(G(q, sig, 2), "clip_q_xx"); continue
        s2 = float(cl.get("sigma2", "nan"))
        for pre, f, m in (("h_xx_s", h, 2), ("h_x_s", h, 1), ("q_x_s", q, 1)):
            if nm.startswith(pre):
                X[nm] = c(G(f, s2, m), "clip_" + nm); break
        else:
            a = (-1 if nm[2] == "m" else 1) * float(nm[3:].replace("p", "."))
            ha = shifted(h, a)
            X[nm] = c(ha, "clip_h") if nm[0] == "h" else c(ha, "clip_h") ** 3 + c(shifted(q, a) - ha ** 3, "clip_dq")
    return X


def role(nm):
    """Flat-reference role of an input: 'h' (local or offset h -> local h), 'q' (-> h^3), '0' (derivatives)."""
    return "h" if nm == "h" or nm[:3] in ("h_m", "h_p") else "q" if nm == "q" or nm[:3] in ("q_m", "q_p") else "0"


def flat(h, names):
    return {nm: h if role(nm) == "h" else h ** 3 if role(nm) == "q" else np.zeros_like(h)
            for nm in names if nm not in ("Re", "Ca", "angle")}


def replica(h, q, cl, par, dx, ng, table):
    net = MLP(cl["flat_mlp"]); names = net.inputs
    clamp = any(k.startswith("clip_") for k in cl) or "taper_h" in cl or "env_h" in cl or "fade_h" in cl
    X = inputs(h, q, cl, names, dx, ng, clamp)
    N = net(**{nm: X[nm] for nm in names if nm in X}, **par)
    F = flat(X["h"], names)
    if table:   # N0 table: nodes t0 + j*1e-4 with h = 1 a node, linear interpolation inside [0.02, 8]
        tdh = 1e-4; below = round((1 - 0.02) / tdh); above = round((8 - 1) / tdh); t0 = 1 - below * tdh
        hn = t0 + np.arange(below + above + 1) * tdh; hn[below] = 1.0
        T0 = net(**flat(hn, names), **par)
        s = (X["h"] - t0) / tdh; inside = (s >= 0) & (s < len(hn) - 1)
        j = np.clip(s.astype(int), 0, len(hn) - 2); w = s - j
        N0 = np.where(inside, np.where(w == 0, T0[j], (1 - w) * T0[j] + w * T0[j + 1]), net(**F, **par))
    else:
        N0 = net(**F, **par)
    if cl.get("flat_subtract", "1").strip() == "0":   # ablation: no flat-film subtraction
        N0 = np.zeros_like(h)
    w = np.ones_like(h)
    if "taper_h" in cl:
        a, b = (float(v) for v in cl["taper_h"].split()); w = ss((h - a) / (b - a))
    if "fade_h" in cl:
        a, b = (float(v) for v in cl["fade_h"].split()); w = w * ss((b - h) / (b - a))
    if "env_h" in cl:
        eh, elo, ehi = (np.array(cl[k].split(), float) for k in ("env_h", "env_qlo", "env_qhi"))
        lo, hi = np.interp(h, eh, elo), np.interp(h, eh, ehi)
        d = np.maximum.reduce([np.zeros_like(h), lo - q, q - hi]); w = w * ss(1 - d / float(cl.get("env_dq", 0.5)))
    S = w * (N - N0); S[:ng] = 0; S[len(h) - ng:] = 0
    return S


def cpp(cf, h, q, dx, par, ng, extra=""):
    with tempfile.TemporaryDirectory() as td:
        st, out, c2 = (os.path.join(td, f) for f in ("state.txt", "S.txt", "sc.txt"))
        open(c2, "w").write(open(cf).read() + extra)
        with open(st, "w") as f:
            f.write(f"{dx!r} {par['Re']!r} {par['Ca']!r} {par['angle']!r} {ng} {len(h)}\n")
            np.savetxt(f, np.stack([h, q], 1), fmt="%.17g")
        r = subprocess.run([TOOL, c2, st, out], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr[-2000:])
        return np.loadtxt(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("h5")
    ap.add_argument("--snaps", type=int, nargs="+", default=[100, 500, 900]); ap.add_argument("--ng", type=int, default=2)
    ap.add_argument("--amp", type=float, default=1.0, help="stress test: h, q -> mean + amp (h, q - mean), to reach the clamps")
    a = ap.parse_args()
    rd = os.path.join(D.BASE, "runs", a.run); inp = kv(os.path.join(os.path.dirname(a.h5), "input.txt"))
    par = dict(Re=float(inp["Re_input"]), Ca=float(inp["Ca_input"]), angle=math.radians(float(inp["theta_deg"])))
    m, cfg = load_run(rd)
    p = torch.tensor(D.pfeat(par["Re"], par["Ca"], par["angle"]), dtype=torch.float64)
    with h5py.File(a.h5) as f:
        x = f["x"][:].ravel(); dx = float(x[1] - x[0]); H, Q = f["h"], f["q"]
        snaps = [(H[j].astype(float), Q[j].astype(float)) for j in a.snaps]
    snaps = [(h.mean() + a.amp * (h - h.mean()), q.mean() + a.amp * (q - q.mean())) for h, q in snaps]
    print(f"{a.run}: {len(m.NAMES)} inputs, dx {dx:g}, ng {a.ng}, {len(snaps)} snapshots of {a.h5}")
    for j, (h0, q0) in zip(a.snaps, snaps):
        h = np.concatenate([[h0[0]] * a.ng, h0, [h0[-1]] * a.ng]); q = np.concatenate([[q0[0]] * a.ng, q0, [q0[-1]] * a.ng])
        I = slice(a.ng, len(h) - a.ng)
        for tag in ("sc_flatmlp.txt", "sc_flatmlp_sg2.txt"):
            cf = os.path.join(rd, "rom", tag)
            if not os.path.exists(cf):
                continue
            cl = kv(cf)
            Sc0 = cpp(cf, h, q, dx, par, a.ng, "n0_table = 0\n"); Sp0 = replica(h, q, cl, par, dx, a.ng, False)
            Sc1 = cpp(cf, h, q, dx, par, a.ng); Sp1 = replica(h, q, cl, par, dx, a.ng, True)
            rms = np.sqrt(np.mean(Sp0[I] ** 2))
            msg = (f"snap {j:4d} {tag:20s} rms S {rms:.3e}  max|C++ - numpy|/rms: direct N0 {np.abs(Sc0 - Sp0)[I].max() / rms:.1e}, "
                   f"N0 table {np.abs(Sc1 - Sp1)[I].max() / rms:.1e}")
            if tag == "sc_flatmlp.txt":
                X = inputs(h, q, cl, MLP(cl["flat_mlp"]).inputs, dx, a.ng, False)
                t = lambda k: torch.tensor(X[k][I])  # noqa: E731
                ex = torch.stack([t(k) for k in m.NAMES[5:-3]], 1) if len(m.NAMES) > 8 else None
                n_ = I.stop - I.start
                with torch.no_grad():
                    St, _ = m(t("h"), t("q"), t("h_x"), t("q_x"), t("h_xx"), p.expand(n_, 3), None, None,
                              **({"ex": ex} if ex is not None else {}))
                msg += f", torch {np.abs(Sc0[I] - St.numpy()).max() / rms:.1e}"
            if tag.endswith("sg2.txt"):
                lo, hi = (float(v) for v in cl["clip_h_x"].split())
                Gx = gd0(h[None], float(cl["sigma"]), dx, 1)[0][I]
                msg += f"  (h_x clamped in {np.mean((Gx < lo) | (Gx > hi)):.1%} of cells)"
            print(msg)


if __name__ == "__main__":
    main()
