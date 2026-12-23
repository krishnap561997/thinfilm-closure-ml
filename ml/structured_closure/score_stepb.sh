#!/bin/bash
# FAM / A3 / RUNS / SDIR override the default model set (run_stepb_linqxx_chain.sh).
# Scores of the step-burst lumped models against mxtw, lumped and Lavalle, seeds 0-2 (docs/plans/step-burst-plan.md, task 5).
#SBATCH --job-name=stepb_score
#SBATCH --account=bala1s
#SBATCH --qos=bala1s-b
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=04:00:00
#SBATCH --output=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/logs/stepb_score_%j.out
cd /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml; source env.sh
export LD_LIBRARY_PATH=$THINFILM_ENV/lib OMP_NUM_THREADS=2
PY=$THINFILM_ENV/bin/python; S=$THINFILM_STORE/codes/ml-models/structured_closure/paper/scores/${SDIR:-stepb}; mkdir -p $S
N=""; for m in ${RUNS:-mlp_lumped_s0.5_L10_ext22_osfull abl22_tgt_mxtw_osfull stepb_one_lumped_osfull stepb_e2e_lumped_osfull}; do for s in ${SEEDS:-0 1 2}; do N="$N ${m}_seed$s"; done; done
SG=""; for n in $N; do SG="$SG ${n}_sg2"; done
$PY scripts/paper/score_controlled.py --families lavalle ${FAM:-final mxtw_full stepb_one stepb_e2e} --summary ${SDIR:-stepb}/summary.md > $S/controlled.txt 2>&1 &
$PY ml/structured_closure/broadband.py analyse --closure lavalle $SG --csv $S/broadband.csv > $S/broadband.txt 2>&1 &
wait
$PY ml/structured_closure/dense_aposteriori.py analyse --closure lavalle $SG --csv $S/dense.csv > $S/dense.txt 2>&1 &
$PY ml/structured_closure/rom_tests.py analyse $N > $S/rom_tests.txt 2>&1 &
wait
$PY scripts/paper/a3_admissibility.py --models lavalle ${A3:-lumped mxtw stepb_one stepb_e2e} --seeds ${SEEDS:-0 1 2} > $S/a3.txt 2>&1 &
$PY scripts/paper/sg2_activity.py --models ${A3:-lumped mxtw stepb_one stepb_e2e} --seeds ${SEEDS:-0 1 2} --csv ${SDIR:-stepb}/sg2_activity.csv > $S/sg2.txt 2>&1 &
wait
[ -n "$ORASG" ] && $PY scripts/paper/oracle_sg2.py $SG > $S/oracle_sg2.txt 2>&1
grep -il "traceback" $S/*.txt; echo done
