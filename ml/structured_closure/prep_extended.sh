#!/bin/bash
# Build the training npz (sigma 0.5 inputs, lumped target) of the extended split's extra cases and the safeguard
# ranges/envelope of the 25-case split, once, before the SWEEP=lumpext GPU array (parallel tasks would otherwise
# write the same npz). Usage: sbatch ml/structured_closure/prep_extended.sh
#SBATCH --job-name=sc_prep_ext
#SBATCH --account=bala1s
#SBATCH --qos=bala1s
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=03:00:00
#SBATCH --output=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/logs/prep_ext_%j.out
source /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml/env.sh
export LD_LIBRARY_PATH=$THINFILM_ENV/lib HDF5_USE_FILE_LOCKING=FALSE
cd $THINFILM_ROOT/ml/structured_closure
$THINFILM_ENV/bin/python - <<'PY' || exit 1
import time, numpy as np, data as D, safeguard as SG
dev, _ = D.split(extended=True)
for c in dev:
    t = time.time(); d = D.load_case(c, sigma=0.5, target="lumped")
    print(f"{c:24s} points {d['S'].size:9d}  S rms {np.sqrt(np.nanmean(d['S']**2)):.3g}  nan {int(np.isnan(d['S']).sum())}  {time.time()-t:.0f} s", flush=True)
R = SG.ranges(0.5, dev); E = SG.envelope(0.5, dev)
R0 = SG.ranges(0.5)
for k in SG.VARS: print(f"clip {k:5s} 15 cases [{R0[k][0]:.4g}, {R0[k][1]:.4g}]  25 cases [{R[k][0]:.4g}, {R[k][1]:.4g}]")
print("envelope nodes", len(E["h"]), "h max", E["h"][-1])
PY
