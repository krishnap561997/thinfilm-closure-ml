# Structured-closure / flat-MLP a posteriori figures

Made 17-19 Nov 2026 for `docs/results/structured-closure.md`; models `mlp_*_L10_seed0` (runs in
`$THINFILM_STORE/codes/ml-models/structured_closure/`). Moved here from `.../structured_closure/rom/figures/` on 3 Dec 2026.

| Figure | What it shows | Script (`scripts/structured-closure/`) |
|---|---|---|
| `oracle_snapshots_mlp.png` | ROM vs DNS h(x) snapshots, oracle restart Re120 Ca0.01 β45 10 Hz | `oracle_snapshots.py` |
| `oracle_phase_mlp.png` | Phase shift, shifted error and crest height over time, same oracle runs | `oracle_phase.py` |
| `comb_growth_mlp.png` | ROM comb-inlet growth rates vs Orr–Sommerfeld and comb DNS | `comb_growth_fig.py` |
| `dense_error_mlp.png` | A posteriori error of ROM runs started from the dense DNS restarts (10 time units) | `dense_error_fig.py` |
| `broadband_metrics.png` | Broadband held-out cases: PDF distance (W1/std) and main-crest ratio, t 1000-2000 | `broadband_fig.py metrics` |
| `broadband_waves.png` | Broadband held-out cases: h(x) and h PDFs, ROM vs DNS | `broadband_fig.py waves` |
