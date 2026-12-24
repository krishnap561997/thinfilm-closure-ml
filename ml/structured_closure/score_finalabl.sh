#!/bin/bash
# Scores of the closed-loop ablation about the final model (run_finalabl_chain.sh) with its reference rows, seeds 0-2.
#SBATCH --job-name=ablF_score
#SBATCH --account=bala1s
#SBATCH --qos=bala1s-b
#SBATCH --cpus-per-task=3
#SBATCH --mem=48gb
#SBATCH --time=04:00:00
#SBATCH --output=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/logs/ablF_score_%j.out
cd /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml; source env.sh
export LD_LIBRARY_PATH=$THINFILM_ENV/lib OMP_NUM_THREADS=1
PY=$THINFILM_ENV/bin/python; S=$THINFILM_STORE/codes/ml-models/structured_closure/paper/scores/${SDIR:-finalabl}; mkdir -p $S
N=""; SG=""; for m in ${RUNS:-abl22_tgt_mxtw_osfull abl22_tgt_mxtw_osfull_linqxx ablF_in_qxxnet ablF_in_both ablF_con_forced ablF_con_flat}; do
  for s in ${SCSEEDS:-0 1 2}; do N="$N ${m}_seed$s"; SG="$SG ${m}_seed${s}_sg2"; done; done
$PY scripts/paper/score_controlled.py --families lavalle ${FAM:-mxtw_full linqxx_full ablF_qxxnet ablF_both ablF_forced ablF_flat} --summary ${SDIR:-finalabl}/summary.md > $S/controlled.txt 2>&1 &
$PY ml/structured_closure/broadband.py analyse --closure lavalle $SG --csv $S/broadband.csv > $S/broadband.txt 2>&1 &
$PY ml/structured_closure/rom_tests.py analyse $N > $S/rom_tests.txt 2>&1 &
wait
grep -il "traceback" $S/*.txt; echo done
