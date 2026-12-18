#!/bin/bash
# Re 250 periodic box (Re250_Ca0_010_theta45_k0p328_n1) for extra seeds of the dMx + dTw target (abl22_tgt_mxtw_osfull,
# trained by run_sweep.sh SWEEP=mxtwseeds): make the run directories (exports the network and the _sg2 config), drop
# fast_mlp so the network runs in double precision like seeds 0-2, then run them one after another.
#   SEEDS="3 4 5 6 7 8 9" sbatch --export=ALL --dependency=afterok:<train job> scripts/periodic/run_mxtw_re250.sh
#SBATCH --job-name=mxtw_re250
#SBATCH --account=bala1s
#SBATCH --qos=bala1s-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=4gb
#SBATCH --time=04:00:00
#SBATCH --output=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/logs/mxtw_re250_%j.out
source /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml/env.sh
module load gcc/14.2.0 hdf5
export OMP_NUM_THREADS=1
CASE=Re250_Ca0_010_theta45_k0p328_n1
SEEDS=${SEEDS:-"3 4 5 6 7 8 9"}
NAMES=$(for s in $SEEDS; do echo -n "abl22_tgt_mxtw_osfull_seed${s}_sg2 "; done)
cd $THINFILM_ROOT
$THINFILM_ENV/bin/python -I scripts/periodic/rom_periodic.py make --closure $NAMES --cases $CASE --list runs_mxtw_re250.txt || exit 1
BIN=$THINFILM_ROOT/rom/lavalle-cpp/thinfilm
for D in $(cat $THINFILM_STORE/codes/ml-models/structured_closure/rom/periodic/runs_mxtw_re250.txt); do
  sed -i '/^ *fast_mlp/d' "$D/closure.txt"
  cd "$D" || continue; SECONDS=0
  "$BIN" input.txt none closure.txt > run.log 2>&1; rc=$?; echo "exit $rc" >> run.log
  echo "$(basename "$(dirname "$D")") exit $rc ${SECONDS}s"
done
