#!/bin/bash
# Step-burst models, seeds 3-4 (equal seeds with the reference models): ROM tests as run_stepb_linqxx_chain.sh, dense restarts of
# the reference seeds that have none, and the oracle with _sg2 for seeds 0-4 of all six models; then scores to paper/scores/stepb5.
#SBATCH --job-name=stepb_chain
#SBATCH --account=bala1s
#SBATCH --qos=bala1s-b
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=02:00:00
#SBATCH --output=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/logs/chain_%j.out
cd /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml; source env.sh
export LD_LIBRARY_PATH=$THINFILM_ENV/lib
PY=$THINFILM_ENV/bin/python; SC=ml/structured_closure; O=$THINFILM_STORE/codes/ml-models/structured_closure/rom; L=runs_stepb34.txt
REFS="mlp_lumped_s0.5_L10_ext22_osfull abl22_tgt_mxtw_osfull abl22_tgt_mxtw_osfull_linqxx"
NEW="stepb_one_lumped_osfull stepb_e2e_lumped_osfull stepb_e2e_linqxx_osfull"
N=""; SG=""; for m in $NEW; do for s in 3 4; do N="$N ${m}_seed$s"; SG="$SG ${m}_seed${s}_sg2"; done; done
DR=""; for m in $REFS; do for s in 3 4; do [ -d $O/dense/${m}_seed${s}_sg2 ] || DR="$DR ${m}_seed${s}_sg2"; done; done
ALL=""; for m in $REFS $NEW; do for s in 0 1 2 3 4; do ALL="$ALL ${m}_seed${s}_sg2"; done; done
set -e
$PY $SC/rom_tests.py make $N; cp $O/runs.txt $O/$L
$PY $SC/rom_tests.py make $ALL; grep '/oracle$' $O/runs.txt >> $O/$L
$PY $SC/broadband.py make --closure $SG --list $L
$PY scripts/periodic/rom_periodic.py make --closure $SG --list $L
$PY $SC/dense_aposteriori.py make --closure $SG $DR; cp $O/dense/runs.txt $O/dense/$L
while read d; do sed -i '/^fast_mlp/d' $d/sc.txt; done < $O/$L
for k in broadband periodic; do while read d; do sed -i '/^fast_mlp/d' $d/closure.txt; done < $O/$k/$L; done
n() { echo $(( $(wc -l < $1) - 1 )); }
unset SLURM_MEM_PER_NODE SLURM_CPUS_PER_TASK SLURM_NTASKS
R=$(LIST=$L sbatch --parsable --export=ALL --qos=bala1s-b --partition=hpg-default --time=08:00:00 --array=0-$(n $O/$L) $SC/run_rom_tests.sh)
B=$(LIST=$L sbatch --parsable --export=ALL --array=0-$(n $O/broadband/$L) $SC/run_broadband.sh)
P=$(CHUNK=9 LIST=$L sbatch --parsable --export=ALL --array=0-$(( ($(wc -l < $O/periodic/$L) - 1) / 9 )) scripts/periodic/run_rom_periodic.sh)
E=$(LIST=../dense/$L sbatch --parsable --export=ALL --time=02:00:00 --array=0-$(n $O/dense/$L) $SC/run_broadband.sh)
S=$(SDIR=stepb5 SEEDS="0 1 2 3 4" ORASG=1 FAM="final mxtw_full linqxx_full stepb_one stepb_e2e stepb_linqxx" \
  A3="lumped mxtw linqxx stepb_one stepb_e2e stepb_linqxx" RUNS="$REFS $NEW" \
  sbatch --parsable --export=ALL --time=06:00:00 --dependency=afterany:$R:$B:$P:$E $SC/score_stepb.sh)
echo "rom=$R bb=$B per=$P dense=$E score=$S"
