#!/bin/bash
# After SWEEP=stepburst LINQ=1 training: export stepb_e2e_linqxx_osfull seeds 0-2 and submit the ROM tests of the step-burst
# models (step-burst-plan.md §7: double precision except dense), then the scores. DEP: extra job the scoring waits for.
#SBATCH --job-name=stepb_chain
#SBATCH --account=bala1s
#SBATCH --qos=bala1s-b
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=01:00:00
#SBATCH --output=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/logs/chain_%j.out
cd /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml; source env.sh
export LD_LIBRARY_PATH=$THINFILM_ENV/lib
PY=$THINFILM_ENV/bin/python; SC=ml/structured_closure; O=$THINFILM_STORE/codes/ml-models/structured_closure/rom; L=runs_stepblinq.txt
F=stepb_e2e_linqxx_osfull; N="${F}_seed0 ${F}_seed1 ${F}_seed2"; SG="${F}_seed0_sg2 ${F}_seed1_sg2 ${F}_seed2_sg2"
REF=""; for m in abl22_tgt_mxtw_osfull_linqxx; do for s in 0 1 2; do [ -d $O/dense/${m}_seed${s}_sg2 ] || REF="$REF ${m}_seed${s}_sg2"; done; done
set -e
$PY $SC/rom_tests.py make $N; cp $O/runs.txt $O/$L
$PY $SC/broadband.py make --closure $SG --list $L
$PY scripts/periodic/rom_periodic.py make --closure $SG --list $L
$PY $SC/dense_aposteriori.py make --closure $SG $REF; cp $O/dense/runs.txt $O/dense/$L
while read d; do sed -i '/^fast_mlp/d' $d/sc.txt; done < $O/$L
for k in broadband periodic; do while read d; do sed -i '/^fast_mlp/d' $d/closure.txt; done < $O/$k/$L; done
n() { echo $(( $(wc -l < $1) - 1 )); }
unset SLURM_MEM_PER_NODE SLURM_CPUS_PER_TASK SLURM_NTASKS
R=$(LIST=$L sbatch --parsable --export=ALL --qos=bala1s-b --partition=hpg-default --time=08:00:00 --array=0-$(n $O/$L) $SC/run_rom_tests.sh)
B=$(LIST=$L sbatch --parsable --export=ALL --array=0-$(n $O/broadband/$L) $SC/run_broadband.sh)
P=$(CHUNK=9 LIST=$L sbatch --parsable --export=ALL --array=0-$(( $(wc -l < $O/periodic/$L) / 9 )) scripts/periodic/run_rom_periodic.sh)
E=$(LIST=../dense/$L sbatch --parsable --export=ALL --time=02:00:00 --array=0-$(n $O/dense/$L) $SC/run_broadband.sh)
S=$(SDIR=stepb_linqxx FAM="mxtw_full linqxx_full stepb_e2e stepb_linqxx" A3="mxtw linqxx stepb_e2e stepb_linqxx" \
  RUNS="abl22_tgt_mxtw_osfull abl22_tgt_mxtw_osfull_linqxx stepb_e2e_lumped_osfull $F" \
  sbatch --parsable --export=ALL --dependency=afterany:$R:$B:$P:$E${DEP:+:$DEP} $SC/score_stepb.sh)
echo "rom=$R bb=$B per=$P dense=$E score=$S"
