"""Export a flat-film-exact MLP run (train.py --model mlp) for lavalle-cpp.

Writes <run>/rom/flat_mlp.txt in the format of the ROM's MLP class (ml_closure.cpp: inputs, x_mean, x_std,
y_mean, y_std, layers, W, b; tanh hidden layers) and <run>/rom/sc_flatmlp.txt with keys
    flat_mlp = <file>      selects the FlatMLPClosure (S = N(state) - N(h, h^3, 0, 0, 0), added as -S)
    sigma = <sigma>        D_G width of the gradients (zero-sum operator), as in training
    sigma2 = <sigma2>      (--nbr ms/both) D_G width of the extra derivative inputs h_x_s*, q_x_s*, h_xx_s*
    offsets = <a ...>      (--nbr off/both) offsets (h_N) of the inputs h_m*/h_p*, q_m*/q_p* (h, q at x + a)
    fast_mlp = 1           single-precision block evaluation of the MLP (14 Dec; same broadband result as double,
                           about 5x faster; set fast_mlp = 0 in the config for the double-precision path)
The model takes Re, Ca, angle from the ROM parameters, so one file serves every case.
Usage: python export_mlp.py RUN
"""
import os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import data as D  # noqa: E402
from model import load_run  # noqa: E402


def export_mlp(run):
    rd = os.path.join(D.BASE, "runs", run)
    m, cfg = load_run(rd)
    out = os.path.join(rd, "rom"); os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, "flat_mlp.txt")
    lin = [l for l in list(m.body) + [m.out] if isinstance(l, torch.nn.Linear)]
    with open(fn, "w") as f:
        f.write("targets S_flat_exact\n")
        f.write(f"inputs {len(m.NAMES)} {' '.join(m.NAMES)}\n")
        f.write("x_mean " + " ".join(f"{v:.12g}" for v in m.xm.tolist()) + "\n")
        f.write("x_std " + " ".join(f"{v:.12g}" for v in m.xs.tolist()) + "\n")
        f.write("y_mean 0\n" + f"y_std {float(m.ys):.12g}\n" + f"layers {len(lin)}\n")
        for j, l in enumerate(lin):
            W, b = l.weight.detach(), l.bias.detach()
            if j == 0 and hasattr(m, "mask"):   # ablation input mask (12 Dec): dropped inputs get zero weights
                W = W * m.mask[None, :]
            f.write(f"W {W.shape[0]} {W.shape[1]}\n" + " ".join(f"{v:.12g}" for v in W.flatten().tolist()) + "\n")
            f.write(f"b {b.numel()}\n" + " ".join(f"{v:.12g}" for v in b.tolist()) + "\n")
    cf = os.path.join(out, "sc_flatmlp.txt")
    txt = f"flat_mlp = {fn}\nsigma = {cfg['sigma']}\nfast_mlp = 1\n"
    if cfg.get("no_flat", False):   # ablation (12 Dec): plain MLP, FlatMLPClosure without the flat-film subtraction
        txt += "flat_subtract = 0\n"
    if getattr(m, "n_ex", 0):      # neighbourhood inputs (train.py --nbr): second derivative width and offsets
        # q_xx (--nbr qxx / both_qxx): FlatMLPClosure input "q_xx" at the local sigma (12 Dec, QXX); no extra keys
        _, kinds = D.nbr_layout(m.nbr)
        offs = sorted({v for k, v in kinds if k == "h"})
        txt += f"# neighbourhood inputs (--nbr {m.nbr}): input names *_s<sigma2> and h_/q_ m|p <offset in h_N>\n"
        if any(k == "hx" for k, _ in kinds):
            txt += f"sigma2 = {D.NBR_SIGMA:g}\n"
        if offs:
            txt += "offsets = " + " ".join(f"{a:g}" for a in offs) + "\n"
    if getattr(m, "linq", False):   # linqxx (19 Dec): S += e q_xx, e = sum_j c_j phi_j(Re, Ca, angle) (model.FlatExactMLP.phi)
        txt += "lin_qxx_poly = " + " ".join(f"{v:.12g}" for v in m.lin_qxx.detach().tolist()) + "\n"
    open(cf, "w").write(txt)
    print(f"{run}: -> {fn}")
    return cf


if __name__ == "__main__":
    for r in sys.argv[1:]:
        export_mlp(r)
