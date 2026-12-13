# Periodic-box DNS (Paper 1 controlled validation)

`filmflow_periodic.c`: the production two-phase solver in a box periodic in x, started from a Nusselt film with
one Fourier mode, h = 1 + AMP cos(2π NWAVES x/LX), and run to a saturated travelling wave. Plan:
`docs/paper-writing/00-argument_v2.md` §5.

- Box: LX = NWAVES·2π/K; AR = round(LX/HBOX) blocks of 2^LEVEL_BLOCK cells (default 128 cells over ~6.25 h_N,
  as level 14 in production). The box height is LX/AR, so dx varies slightly with K (printed at start).
- Initial velocity: cell average of the local Nusselt profile, so the grid flux is q = h³ (centre sampling gave
  1.6 % less).
- Output: column profiles every T_PROF (`profiles/`), 2D snapshots every T_OUT, dumps every T_DUMP (and `dump`
  for restarts).
- Params (`params.in`): RE, CA, ANGLE_DEG, RHO_L, MU_L, K, NWAVES, HBOX, LEVEL_BLOCK, AMP, CFL, DT, T_END, T_OUT,
  T_DUMP, T_PROF. Fluid defaults are those of the oracle runs (ρ_l 1072, μ_l 6.73e-3).
- Build `make`; run `sbatch --job-name=NAME -o <case>/%x_%j.out run_periodic.sh <case>` (4 cores, qos bala1s).
- Summary: `python scripts/periodic/periodic_summary.py <case> --os` (mass, flux, linear growth and phase speed
  vs OS temporal, final wave, wall time).
- Note: `int_px_dy` in the profiles uses one-sided x-stencils at the two ends; recompute it periodically in Python
  if ΔP_x is needed there.
