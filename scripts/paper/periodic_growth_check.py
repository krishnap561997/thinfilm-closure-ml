"""Periodic-box linear growth (fig 11d) against both references: the DNS fit and the Orr-Sommerfeld temporal growth
omega_i = k c_i at the box wavenumber. Explains why a model can match OS on the comb (B2) but not the DNS on the boxes.

Per n = 1 box: k, Re, Ca, beta, k/k_c, DNS growth, OS growth, Lavalle analytic growth, and each closure's ROM growth
(seeds pooled per model or listed). Summary: mean |growth / DNS - 1| and mean |growth / OS - 1| per model.

    python scripts/paper/periodic_growth_check.py [--seeds 0 1 2 3 4] [--per_box]
"""
import argparse, csv, math, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from style import SC, ROOT
sys.path.insert(0, str(ROOT / "analysis/orr_sommerfeld"))
import os_solver as osv  # noqa: E402

P = SC / "rom/periodic"
MODELS = {"lumped": ("compare.csv", "mlp_lumped_s0.5_L10_ext22_osfull_seed{}_sg2"),
          "mxtw": ("compare_mxtw.csv", "abl22_tgt_mxtw_osfull_seed{}_sg2"),
          "linqxx": ("compare_linqxx.csv", "abl22_tgt_mxtw_osfull_linqxx_seed{}_sg2")}


def parse(case):
    m = re.match(r"Re(\d+)_Ca(\d+)_(\d+)_theta(\d+)(?:_(\d+))?_k(\d+)p(\d+)_n(\d)", case)
    Re, Ca = float(m.group(1)), float(f"{m.group(2)}.{m.group(3)}")
    beta = float(m.group(4) + ("." + m.group(5) if m.group(5) else ""))
    return Re, Ca, beta, float(f"{m.group(6)}.{m.group(7)}"), int(m.group(8))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--per_box", action="store_true"); a = ap.parse_args()
    rows = {}
    for mdl, (fn, pat) in MODELS.items():
        names = {pat.format(s): s for s in a.seeds}
        for r in csv.DictReader(open(P / fn)):
            if r["closure"] in names:
                rows.setdefault(r["case"], {}).setdefault(mdl, []).append(float(r["growth"]))
            if r["closure"] == "lavalle":
                rows.setdefault(r["case"], {})["lavalle_rom"] = [float(r["growth"])]
            rows.setdefault(r["case"], {})["dns"] = float(r["growth_dns"])
            rows[r["case"]]["set"] = r["set"]
    out = []
    for case, d in sorted(rows.items()):
        Re, Ca, beta, k, n = parse(case)
        if n != 1 or not all(m in d for m in MODELS):
            continue
        cotb = 1 / math.tan(math.radians(beta))
        try:
            c = osv.temporal(k, Re, Ca, cotb); g_os = k * c.imag
            kc = osv.neutral_k(Re, Ca, cotb) if hasattr(osv, "neutral_k") else np.nan
        except Exception:
            g_os, kc = np.nan, np.nan
        g_lav = k * osv.lavalle_temporal(k, Re, Ca, cotb).imag
        out.append(dict(case=case, set=d["set"], Re=Re, Ca=Ca, beta=beta, k=k, dns=d["dns"], os=g_os, lav_an=g_lav,
                        **{m: np.array(d[m]) for m in MODELS}))
    print(f"{len(out)} n=1 boxes with all three models (seeds {a.seeds})\n")
    if a.per_box:
        print(f"{'case':34s} {'set':5s} {'DNS':>8s} {'OS':>8s} {'DNS/OS':>7s} " + " ".join(f"{m + '/OS':>11s}" for m in MODELS))
        for o in out:
            print(f"{o['case'][:34]:34s} {o['set'][:5]:5s} {o['dns']:8.4f} {o['os']:8.4f} {o['dns'] / o['os']:7.3f} "
                  + " ".join(f"{np.median(o[m]) / o['os']:11.3f}" for m in MODELS))
        print()
    dns_os = np.array([o["dns"] / o["os"] for o in out])
    print(f"DNS vs OS: mean |DNS/OS - 1| {np.nanmean(np.abs(dns_os - 1)):.3f}, median DNS/OS {np.nanmedian(dns_os):.3f}")
    print(f"{'model':8s} {'|g/DNS-1| mean':>15s} {'|g/OS-1| mean':>14s}   (per seed, then pooled)")
    for m in MODELS:
        e_d = np.array([np.abs(o[m] / o["dns"] - 1) for o in out]); e_o = np.array([np.abs(o[m] / o["os"] - 1) for o in out])
        per = " ".join(f"s{s}:{e_d[:, i].mean():.3f}/{np.nanmean(e_o[:, i]):.3f}" for i, s in enumerate(a.seeds) if i < e_d.shape[1])
        print(f"{m:8s} {e_d.mean():15.3f} {np.nanmean(e_o):14.3f}   {per}")
    e_l = np.array([abs(o["lav_an"] / o["os"] - 1) for o in out])
    print(f"{'Lavalle analytic':16s} vs OS {np.nanmean(e_l):.3f}")


if __name__ == "__main__":
    main()
