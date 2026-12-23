#!/bin/bash
# DNS-only sum of the four terms vs lumped residual: one task per case and data source (0-43), plus the figure (44).
#   sbatch --array=0-44 scripts/burst/run_sum_vs_lumped.sh
#SBATCH --job-name=sumlump
#SBATCH --account=bala1s
#SBATCH --qos=bala1s-b
#SBATCH --cpus-per-task=1
#SBATCH --mem=8gb
#SBATCH --time=00:40:00
#SBATCH --output=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/paper/scores/sum_vs_lumped/log/%a.out
cd /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml; source env.sh
export LD_LIBRARY_PATH=$THINFILM_ENV/lib OMP_NUM_THREADS=1
O=$THINFILM_STORE/codes/ml-models/structured_closure/paper/scores/sum_vs_lumped; S=scripts/burst/sum_vs_lumped_dns.py; i=$SLURM_ARRAY_TASK_ID
if [ $i = 44 ]; then $THINFILM_ENV/bin/python $S --fig-only --fig docs/results/figures/sum_vs_lumped_dns.png; exit; fi
C=($(ls $THINFILM_STORE/datasets/BasC/DNS/stepburst | grep ^Re)); SRC=(rec burst); c=${C[$((i / 2))]}; s=${SRC[$((i % 2))]}
$THINFILM_ENV/bin/python $S --cases $c --src $s --every 5 --csv $O/part/${c}_$s.csv
