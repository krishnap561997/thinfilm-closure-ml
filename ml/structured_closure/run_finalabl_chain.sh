#!/bin/bash
# After SWEEP=finalabl training: closed-loop tests of four rows (q_xx in the network, neighbourhood, forced-band OS, no OS), seeds
# 0-2: uniform / comb / oracle, broadband, periodic (double precision, as the final model); scores to paper/scores/finalabl.
#SBATCH --job-name=ablF_chain
#SBATCH --account=bala1s
#SBATCH --qos=bala1s-b
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=02:00:00
#SBATCH --output=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/logs/chain_%j.out
cd /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml; source env.sh
export LD_LIBRARY_PATH=$THINFILM_ENV/lib
PY=$THINFILM_ENV/bin/python; SC=ml/structured_closure; B=$THINFILM_STORE/codes/ml-models/structured_closure; O=$B/rom; L=${RL:-runs_ablF.txt}
ROWS=${ROWS:-"ablF_in_qxxnet ablF_in_both ablF_con_forced ablF_con_flat"}   # seeds 3-4 (24 Dec): ROWS, SEEDS, RL and SDIR / RUNS / SCSEEDS for the scoring
N=""; SG=""; for m in $ROWS; do for s in ${SEEDS:-0 1 2}; do N="$N ${m}_seed$s"; SG="$SG ${m}_seed${s}_sg2"; done; done
for n in $N; do [ -f $B/runs/$n/metrics.json ] || { echo "missing training run $n"; exit 1; }; done
set -e
$PY $SC/rom_tests.py make $N; cp $O/runs.txt $O/$L
$PY $SC/broadband.py make --closure $SG --list $L
$PY scripts/periodic/rom_periodic.py make --closure $SG --list $L
while read d; do sed -i '/^fast_mlp/d' $d/sc.txt; done < $O/$L
for k in broadband periodic; do while read d; do sed -i '/^fast_mlp/d' $d/closure.txt; done < $O/$k/$L; done
n() { echo $(( $(wc -l < $1) - 1 )); }
unset SLURM_MEM_PER_NODE SLURM_CPUS_PER_TASK SLURM_NTASKS
R=$(LIST=$L sbatch --parsable --export=ALL --qos=bala1s-b --partition=hpg-default --time=08:00:00 --array=0-$(n $O/$L) $SC/run_rom_tests.sh)
D=$(LIST=$L sbatch --parsable --export=ALL --array=0-$(n $O/broadband/$L) $SC/run_broadband.sh)
P=$(CHUNK=9 LIST=$L sbatch --parsable --export=ALL --array=0-$(( ($(wc -l < $O/periodic/$L) - 1) / 9 )) scripts/periodic/run_rom_periodic.sh)
S=$(sbatch --parsable --export=ALL --dependency=afterany:$R:$D:$P $SC/score_finalabl.sh)
echo "rom=$R bb=$D per=$P score=$S"
