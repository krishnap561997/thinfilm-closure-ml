#!/bin/bash
# C3 tail and ripple eigenvalues (scripts/paper/c3_tails.py), one case per CPU.
#   sbatch --export=ALL scripts/paper/run_c3.sh
#SBATCH --job-name=c3_tails
#SBATCH --account=bala1s
#SBATCH --qos=bala1s-b
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=10
#SBATCH --mem=16gb
#SBATCH --time=06:00:00
#SBATCH --output=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/logs/c3_tails_%j.out
export LD_LIBRARY_PATH=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/software/envs/thinfilm-ml-py311/lib:$LD_LIBRARY_PATH
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml
/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/software/envs/thinfilm-ml-py311/bin/python scripts/paper/c3_tails.py --ncpu 10
