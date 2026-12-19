"""Growth diagnostic (19 Dec 2026): why closed-loop ROM growth departs from the model's linearised growth
(scripts/paper/growth_check.py). For 3 periodic boxes x 2 closures, three variants of the standard run:
  raw   - closure without the _sg2 safeguard (plain export), dx 0.2
  dx01  - _sg2, dx 0.1 (dt 0.00125)
  amp10 - _sg2, initial amplitude / 10
Run dirs: rom/periodic/diag_growth/<variant>/<closure>/<case>; list rom/periodic/runs_diag_growth.txt.
All in double precision (fast_mlp removed). Score with growth_check.py --diag.
"""
import os, re, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rom_periodic as RP
CASES = ["Re080_Ca0_010_theta90_k0p282_n1", "Re120_Ca0_020_theta90_k0p389_n1", "Re200_Ca0_010_theta6_4_k0p298_n1"]
RUNS = ["mlp_lumped_s0.5_L10_ext22_osfull_seed0", "abl22_tgt_mxtw_osfull_linqxx_seed0"]
VARIANTS = {"raw": dict(sg="", dx=0.2, dt=None, amp=1.0), "dx01": dict(sg="_sg2", dx=0.1, dt=0.00125, amp=1.0),
            "amp10": dict(sg="_sg2", dx=0.2, dt=None, amp=0.1)}
dirs = []
for v, o in VARIANTS.items():
    for r in RUNS:
        name = r + o["sg"]; cf = RP.BB.closure_file(name, None)
        for case in CASES:
            d = os.path.join(RP.OUT, "diag_growth", v, name, case); os.makedirs(d, exist_ok=True)
            s = RP.input_txt(case, o["dx"])
            if o["dt"]: s = re.sub(r"^dt\s*=.*$", f"dt     = {o['dt']:g}", s, flags=re.M)
            if o["amp"] != 1.0:
                a = float(re.search(r"^init_amp\s*=\s*(\S+)", s, re.M)[1])
                s = re.sub(r"^init_amp\s*=.*$", f"init_amp    = {a * o['amp']:g}", s, flags=re.M)
            open(os.path.join(d, "input.txt"), "w").write(s)
            c = [l for l in open(cf) if not l.strip().startswith("fast_mlp")]
            open(os.path.join(d, "closure.txt"), "w").writelines(c)
            dirs.append(d)
open(os.path.join(RP.OUT, "runs_diag_growth.txt"), "w").write("\n".join(dirs) + "\n")
print(f"{len(dirs)} run directories -> {RP.OUT}/runs_diag_growth.txt")
