# ΔP_x despike diagnostics (3 Dec 2026)

For the section "The near-flat-film spikes are a DNS artefact" in `docs/results/dpx-closure.md`.

| Figure | What it shows | Script (`scripts/dpx_despike/`) |
|---|---|---|
| `spike_vs_jumps.png` | Band-passed I_p in the linear region against h and the cell-face crossings of the interface (mesh study L14/L15, 4 dense broadband runs) | `spike_diag.py` |
| `spike_persistence.png` | Lagged correlation of band-passed I_p vs band-passed h: linear-region spikes flicker, waves persist | `spike_diag.py` |
| `despike_mesh_W1.0.png`, `despike_mesh_W1.5.png` | ΔP_x v2 vs face-crossing-despiked v3 at L14/L15 (w = 1 and 1.5 h_N); despike does not restore mesh agreement | `despike_test.py --W` |
