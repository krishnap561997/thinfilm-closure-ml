#!/bin/bash
# C.2 sweep of the structured closure V1: lam_lin {0, 10} x lam_F {0, 0.1} x sigma {0.5, 0.25}, one seed.
# Submit (8 runs, GPU, 4 at a time):
#   sbatch --array=0-7%4 ml/structured_closure/run_sweep.sh            # seed 0
#   SEED=1 sbatch --export=ALL --array=0-7%4 ml/structured_closure/run_sweep.sh   # backup seed
#   SWEEP=power sbatch --export=ALL --array=0-3 ml/structured_closure/run_sweep.sh # power penalty runs
#   SWEEP=mlp sbatch --export=ALL --array=0-3 ml/structured_closure/run_sweep.sh   # flat-film-exact MLP runs
#   SWEEP=all sbatch --export=ALL --array=0-4%1 ml/structured_closure/run_sweep.sh # flat MLP on all four terms (data.TARGETS)
#   SWEEP=lumped sbatch --export=ALL --array=0-1%2 ml/structured_closure/run_sweep.sh # flat MLP on the lumped Lavalle residual
#   SWEEP=lumpseed sbatch --export=ALL --array=0-2%2 ml/structured_closure/run_sweep.sh # lumped sigma 0.5, seeds 2-4
#   SWEEP=lumpext sbatch --export=ALL --array=0-4%2 ml/structured_closure/run_sweep.sh # lumped sigma 0.5, 25-case extended split, seeds 0-4 (after prep_extended.sh)
#   SWEEP=paperseeds sbatch --export=ALL --array=0-11%2 ml/structured_closure/run_sweep.sh # no-OS lumped s1-4, dC+OS s2-4, ext22 lumped s0-4
#   SWEEP=nbrcheck sbatch --export=ALL --array=0-1%2 ml/structured_closure/run_sweep.sh # --nbr none reproduction + --nbr both seed 0
#   SWEEP=nbr sbatch --export=ALL --array=0-1%2 ml/structured_closure/run_sweep.sh      # --nbr both seeds 1-2 (SEED0, NBR to change)
#   SWEEP=qxx sbatch --export=ALL --array=0-5%2 ml/structured_closure/run_sweep.sh       # q_xx input: --nbr qxx and both_qxx, seeds 0-2
#   SWEEP=noos sbatch --export=ALL --array=0-1%2 ml/structured_closure/run_sweep.sh   # sigma 0.5, no OS constraint: dC, lumped
#   SWEEP=burst sbatch --export=ALL --time=02:00:00 --array=0-3%2 ml/structured_closure/run_sweep.sh # burst window + one-step loss
#   SWEEP=burst EPOCHS=400 ES=1 sbatch --export=ALL --time=02:00:00 --array=0-3%2 ml/structured_closure/run_sweep.sh  # longer, early stop
#   SWEEP=ablation22 sbatch --export=ALL --time=02:00:00 --array=0-35%2 ml/structured_closure/run_sweep.sh  # paper ablation, 12 rows x 3 seeds (01-plan.md C1)
#   LR=2e-3 SWEEP=ablation22 sbatch --export=ALL --time=02:00:00 --array=27-29%2 ml/structured_closure/run_sweep.sh  # 3x128 at lower lr
#   SWEEP=osfull sbatch --export=ALL --time=02:00:00 --array=0-2%2 ml/structured_closure/run_sweep.sh  # final model, OS band to 0.95 omega_c, seeds 0-2
#   OSF=full SWEEP=ablation22 sbatch --export=ALL --time=02:00:00 --array=6-26%2 ...; then OSF=full LR=2e-3 ... --array=27-29%2  # OS rows, full band
#   SWEEP=mxtwseeds sbatch --export=ALL --time=02:00:00 --array=0-6%2 ml/structured_closure/run_sweep.sh  # dMx+dTw full band, seeds 3-9
#   SWEEP=stepburst sbatch --export=ALL --time=02:00:00 --array=0-5%2 ml/structured_closure/run_sweep.sh  # step-burst lumped: one-step / least-squares, seeds 0-2 (21 Dec)
#   SWEEP=linqxx sbatch --export=ALL --time=02:00:00 --array=0 ml/structured_closure/run_sweep.sh  # dMx+dTw + linear-only q_xx, seed 0 (19 Dec)
#   SWEEP=finalabl sbatch --export=ALL --time=02:00:00 --array=0-29%2 ml/structured_closure/run_sweep.sh  # ablation about the final model (linqxx), 10 rows x 3 seeds (23 Dec)
#SBATCH --job-name=sc_sweep
#SBATCH --account=bala1s
#SBATCH --qos=bala1s
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48gb
#SBATCH --time=01:00:00
#SBATCH --output=/blue/bala1s/krishnap.kalivel/TLFHydrodynamics/thinfilm-closure-ml/codes/ml-models/structured_closure/logs/sweep_%A_%a.out
source /blue/bala1s/krishnap.kalivel/TLFHydrodynamics/code/thinfilm-closure-ml/env.sh
SEED=${SEED:-0}
i=${SLURM_ARRAY_TASK_ID}
LL=(0 10); LF=(0 0.1); SG=(0.5 0.25); LP=(10 100)
EXTRA=""
if [ "${SWEEP:-base}" = all ]; then           # SWEEP=all: flat MLP, lam_lin 10, S = dMx + dTw - dPx - dDx; tasks 0-4 =
  AT=(all_v1 all_v1 all_v2 all_v2 all_v2t); AS=(0.25 0.5 0.25 0.5 0.5)   # (v1,.25) (v1,.5) (v2,.25) (v2,.5) (v2 tapered,.5)
  sigma=${AS[$i]}; lam_lin=10; lam_F=0; lam_P=0; EXTRA="--model mlp --lr 1e-2 --target ${AT[$i]}"
  name="mlp_${AT[$i]}_s${sigma}_L${lam_lin}_seed${SEED}"
elif [ "${SWEEP:-base}" = lumped ]; then        # SWEEP=lumped: flat MLP, lam_lin 10, S = RHS_ROM - d_t q (data.lumped_target); tasks 0-1 = sigma 0.5, 0.25
  AS=(0.5 0.25); sigma=${AS[$i]}; lam_lin=10; lam_F=0; lam_P=0; EXTRA="--model mlp --lr 1e-2 --target lumped"
  name="mlp_lumped_s${sigma}_L${lam_lin}_seed${SEED}"
elif [ "${SWEEP:-base}" = lumpseed ]; then      # SWEEP=lumpseed (9 Dec): lumped sigma 0.5, lam_lin 10; task i = seed SEED0+i (default 2)
  sigma=0.5; lam_lin=10; lam_F=0; lam_P=0; SEED=$(( ${SEED0:-2} + i )); EXTRA="--model mlp --lr 1e-2 --target lumped"
  name="mlp_lumped_s${sigma}_L${lam_lin}_seed${SEED}"
elif [ "${SWEEP:-base}" = lumpext ]; then       # SWEEP=lumpext (10 Dec): lumpseed on the extended split (+10 cases, data.split(extended=True)); task i = seed SEED0+i (default 0)
  sigma=0.5; lam_lin=10; lam_F=0; lam_P=0; SEED=$(( ${SEED0:-0} + i )); EXTRA="--model mlp --lr 1e-2 --target lumped --extended"
  name="mlp_lumped_s${sigma}_L${lam_lin}_ext25_seed${SEED}"
elif [ "${SWEEP:-base}" = paperseeds ]; then   # SWEEP=paperseeds (11 Dec, referee weak points 1, 2, 5), sigma 0.5, one array of 12 tasks:
  sigma=0.5; lam_F=0; lam_P=0                   # 0-3 no-OS lumped seeds 1-4; 4-6 dC with OS seeds 2-4 (seed 1 exists);
  if [ "$i" -lt 4 ]; then SEED=$(( i + 1 )); lam_lin=0; EXTRA="--model mlp --lr 1e-2 --target lumped"   # 7-11 lumped OS, 25-case split
    name="mlp_lumped_s${sigma}_L0_seed${SEED}"                                                     # minus the three low-We cases, seeds 0-4
  elif [ "$i" -lt 7 ]; then SEED=$(( i - 2 )); lam_lin=10; EXTRA="--model mlp --lr 1e-2"; name="mlp_s${sigma}_L10_seed${SEED}"
  else SEED=$(( i - 7 )); lam_lin=10
    EXTRA="--model mlp --lr 1e-2 --target lumped --extended --drop Re020_Ca0_002_theta90 Re040_Ca0_002_theta45 Re040_Ca0_002_theta6_4"
    name="mlp_lumped_s${sigma}_L10_ext22_seed${SEED}"; fi
elif [ "${SWEEP:-base}" = nbrcheck ]; then      # SWEEP=nbrcheck (12 Dec, nbr-inputs-rom-plan.md S1): lumped sigma 0.5, lam_lin 10, seed 0;
  sigma=0.5; lam_lin=10; lam_F=0; lam_P=0; SEED=0   # task 0 = --nbr none (must reproduce mlp_lumped_s0.5_L10_seed0), 1 = --nbr both
  NB=(none both); EXTRA="--model mlp --lr 1e-2 --target lumped --nbr ${NB[$i]}"
  if [ "$i" = 0 ]; then name="mlp_lumped_s${sigma}_L${lam_lin}_repro_seed${SEED}"; else name="mlp_lumped_nbrboth_s${sigma}_L${lam_lin}_seed${SEED}"; fi
elif [ "${SWEEP:-base}" = nbr ]; then           # SWEEP=nbr (12 Dec): lumped sigma 0.5, lam_lin 10, --nbr ${NBR:-both}; task i = seed SEED0+i (default 1)
  sigma=0.5; lam_lin=10; lam_F=0; lam_P=0; SEED=$(( ${SEED0:-1} + i )); EXTRA="--model mlp --lr 1e-2 --target lumped --nbr ${NBR:-both}"
  name="mlp_lumped_nbr${NBR:-both}_s${sigma}_L${lam_lin}_seed${SEED}"
elif [ "${SWEEP:-base}" = qxx ]; then           # SWEEP=qxx (12 Dec, OS B.8 extended fit): lumped sigma 0.5, lam_lin 10, q_xx input;
  sigma=0.5; lam_lin=10; lam_F=0; lam_P=0; SEED=$(( i % 3 ))   # tasks 0-2 = --nbr qxx seeds 0-2, 3-5 = --nbr both_qxx seeds 0-2
  NB=(qxx qxx qxx both_qxx both_qxx both_qxx); EXTRA="--model mlp --lr 1e-2 --target lumped --nbr ${NB[$i]}"
  name="mlp_lumped_nbr${NB[$i]}_s${sigma}_L${lam_lin}_seed${SEED}"
elif [ "${SWEEP:-base}" = ablation22 ]; then    # SWEEP=ablation22 (12 Dec, 01-plan.md C1): one-factor ablation about the final model
  # (lumped, all inputs, 2x64, flat-exact, lam_lin 10, sigma 0.5, 22-case split); its seeds 0-2 are the existing
  # mlp_lumped_s0.5_L10_ext22_seed{0,1,2}, so they are not rerun.  Task i = row i/3, seed i%3.  Rows:
  #  0 mx (lam 0)  1 tw (lam 0)  2 mxtw = dC (lam 10)  3 inputs h,h_x  4 inputs h,q,h_x,q_x  5 + q_xx  6 + neighbours (both)
  #  7 1x16  8 2x32  9 3x128  10 no constraint (no flat subtraction, lam 0)  11 flat-exact only (lam 0)
  sigma=0.5; lam_F=0; lam_P=0; SEED=$(( i % 3 )); r=$(( i / 3 ))
  RT=(mx tw mxtw lumped lumped lumped lumped lumped lumped lumped lumped lumped)
  RL=(0 0 10 10 10 10 10 10 10 10 0 0)
  RX=("" "" "" "--inputs h_hx" "--inputs no_hxx" "--nbr qxx" "--nbr both" "--mlp_width 16 --mlp_depth 1"
      "--mlp_width 32 --mlp_depth 2" "--mlp_width 128 --mlp_depth 3" "--no_flat" "")
  RN=(tgt_mx tgt_tw tgt_mxtw in_h_hx in_no_hxx in_qxx in_both arch_1x16 arch_2x32 arch_3x128 con_none con_flat)
  lam_lin=${RL[$r]}
  # LR=x overrides the learning rate (default 1e-2) and adds _lr<x> to the name (13 Dec: 3x128 diverged at 1e-2)
  # OSF=full (14 Dec, final model now full-band OS): --os_file os_dispersion_full.json, adds _osfull to the name
  # (rows with lam 10 only: 2-9)
  EXTRA="--model mlp --lr ${LR:-1e-2} --target ${RT[$r]} ${RX[$r]} ${OSF:+--os_file os_dispersion_$OSF.json} --extended --drop Re020_Ca0_002_theta90 Re040_Ca0_002_theta45 Re040_Ca0_002_theta6_4"
  name="abl22_${RN[$r]}${OSF:+_os$OSF}${LR:+_lr$LR}_seed${SEED}"
elif [ "${SWEEP:-base}" = mxtwseeds ]; then     # SWEEP=mxtwseeds (18 Dec): extra seeds of the ablation22 row 2 with OSF=full
  # (dMx + dTw target, full-band OS, lam 10, 2x64, 22-case split), same name as that row; task i = seed SEED0+i (default 3)
  sigma=0.5; lam_F=0; lam_P=0; lam_lin=10; SEED=$(( ${SEED0:-3} + i ))
  EXTRA="--model mlp --lr 1e-2 --target mxtw --os_file os_dispersion_full.json --extended --drop Re020_Ca0_002_theta90 Re040_Ca0_002_theta45 Re040_Ca0_002_theta6_4"
  name="abl22_tgt_mxtw_osfull_seed${SEED}"
elif [ "${SWEEP:-base}" = linqxx ]; then     # SWEEP=linqxx (19 Dec, B3 cut-off): dMx + dTw full band as mxtwseeds, plus a q_xx term
  # entering only linearly, S = MLP(local inputs) + e(Re, Ca, beta) q_xx (--nbr linqxx); task i = seed SEED0+i (default 0)
  sigma=0.5; lam_F=0; lam_P=0; lam_lin=10; SEED=$(( ${SEED0:-0} + i ))
  EXTRA="--model mlp --lr 1e-2 --target mxtw --nbr linqxx --os_file os_dispersion_full.json --extended --drop Re020_Ca0_002_theta90 Re040_Ca0_002_theta45 Re040_Ca0_002_theta6_4"
  name="abl22_tgt_mxtw_osfull_linqxx_seed${SEED}"
elif [ "${SWEEP:-base}" = finalabl ]; then   # SWEEP=finalabl (23 Dec): one-factor ablation about the final model (SWEEP=linqxx: dMx + dTw,
  # linear-only q_xx, 2x64, full-band OS, lam 10, 22-case split; its seeds 0-2 are not rerun). Task i = row i/3, seed i%3. Rows:
  #  0 inputs h,h_x  1 no h_xx  (both keep the linear q_xx)  2 q_xx as a network input (--nbr qxx)
  #  3 neighbourhood inputs without any q_xx (--nbr both; compare with abl22_tgt_mxtw_osfull)
  #  4 1x16  5 2x32  6 3x128 (lr 2e-3)  7 OS penalty on the forced band only  8 flat-exact only (lam 0)  9 no constraint
  sigma=0.5; lam_F=0; lam_P=0; SEED=$(( i % 3 + ${SEEDOFF:-0} )); r=$(( i / 3 ))   # seeds 3-4: SEEDOFF=3, tasks 3r and 3r+1
  RN=(in_h_hx in_no_hxx in_qxxnet in_both arch_1x16 arch_2x32 arch_3x128 con_forced con_flat con_none)
  RL=(10 10 10 10 10 10 10 10 0 0); RB=(linqxx linqxx qxx both linqxx linqxx linqxx linqxx linqxx linqxx)
  RX=("--inputs h_hx" "--inputs no_hxx" "" "" "--mlp_width 16 --mlp_depth 1" "--mlp_width 32 --mlp_depth 2" "--mlp_width 128 --mlp_depth 3" "" "" "--no_flat")
  OSJ=os_dispersion_full.json; [ $r = 7 ] && OSJ=os_dispersion.json; RLR=1e-2; [ $r = 6 ] && RLR=2e-3; lam_lin=${RL[$r]}
  EXTRA="--model mlp --lr $RLR --target mxtw --nbr ${RB[$r]} ${RX[$r]} --os_file $OSJ --extended --drop Re020_Ca0_002_theta90 Re040_Ca0_002_theta45 Re040_Ca0_002_theta6_4"
  name="ablF_${RN[$r]}_seed${SEED}"
elif [ "${SWEEP:-base}" = stepburst ]; then  # SWEEP=stepburst (21 Dec, step-burst-plan.md task 5): lumped, full-band OS, lam 10, 2x64,
  # 22-case split, trained on step-burst states only (one centre profile per block); task i = target VAR[i/3], seed i%3
  # (0-2 one-step, 3-5 least-squares, 6-8 end-to-end; submitted 22 Dec: --array=0-2,6-8%2)
  sigma=0.5; lam_F=0; lam_P=0; lam_lin=10; SEED=$(( ${SEED0:-0} + i % 3 )); VARS=(one ls e2e); v=${VARS[$(( i / 3 ))]}
  EXTRA="--model mlp --lr 1e-2 --target burst --burst_tag step_${v}_w0p5_x50_st8 --lam_win 0 --lam_one 1 --one_every 1 --max_minutes 105 --os_file os_dispersion_full.json --extended --drop Re020_Ca0_002_theta90 Re040_Ca0_002_theta45 Re040_Ca0_002_theta6_4"
  name="stepb_${v}_lumped_osfull_seed${SEED}"
  # LINQ=1 (22 Dec): plus the linear-only q_xx term (--nbr linqxx), as SWEEP=linqxx but on the lumped step-burst target
  [ "${LINQ:-0}" = 1 ] && { EXTRA="$EXTRA --nbr linqxx"; name="stepb_${v}_linqxx_osfull_seed${SEED}"; }
elif [ "${SWEEP:-base}" = osfull ]; then        # SWEEP=osfull (14 Dec, argument v3 limitation 1): the final model with the OS
  # penalty over the full band (omega up to 0.95 omega_c, os_dispersion.py --band full --out os_dispersion_full.json)
  # instead of omega <= 2 omega_max; task i = seed i
  sigma=0.5; lam_F=0; lam_P=0; lam_lin=10; SEED=$i
  EXTRA="--model mlp --lr 1e-2 --target lumped --os_file os_dispersion_full.json --extended --drop Re020_Ca0_002_theta90 Re040_Ca0_002_theta45 Re040_Ca0_002_theta6_4"
  name="mlp_lumped_s${sigma}_L10_ext22_osfull_seed${SEED}"
elif [ "${SWEEP:-base}" = noos ]; then          # SWEEP=noos (9 Dec): flat MLP, sigma 0.5, lam_lin 0 (flat-film constraint only); task 0 = dC target, 1 = lumped
  sigma=0.5; lam_lin=0; lam_F=0; lam_P=0
  if [ "$i" = 0 ]; then EXTRA="--model mlp --lr 1e-2"; name="mlp_s${sigma}_L0_seed${SEED}"
  else EXTRA="--model mlp --lr 1e-2 --target lumped"; name="mlp_lumped_s${sigma}_L0_seed${SEED}"; fi
elif [ "${SWEEP:-base}" = burst ]; then         # SWEEP=burst: flat MLP, lam_lin 10, window + one-step burst loss (lumped-burst-plan.md task 5);
  BS=(0.5 0.5 0.25 0.25); BO=(0.1 1 0.1 1)     # tasks 0-3 = (sigma, lam_one) (0.5,0.1) (0.5,1) (0.25,0.1) (0.25,1); lam_win 1
  sigma=${BS[$i]}; lam_lin=10; lam_F=0; lam_P=0
  EXTRA="--model mlp --lr 1e-2 --target burst --lam_win 1 --lam_one ${BO[$i]} --one_every 10 --win_every 2 --max_minutes 105"
  name="mlp_burst_s${sigma}_o${BO[$i]}_L${lam_lin}_seed${SEED}"
  # EPOCHS=N: longer training (overrides --epochs 100 below); ES=1: early stopping on every 5th burst held out
  # (patience 5 checks = 50 epochs, best-validation weights kept). Both add a suffix to the run name.
  [ -n "$EPOCHS" ] && { EXTRA="$EXTRA --epochs $EPOCHS"; name="${name}_ep${EPOCHS}"; }
  [ "${ES:-0}" = 1 ] && { EXTRA="$EXTRA --val_bursts 5 --patience 5"; name="${name}_es"; }
elif [ "${SWEEP:-base}" = fd ]; then            # SWEEP=fd: flat MLP with finite-difference gradients (sigma 0), lam_lin 10; task i = seed i
  sigma=0; lam_lin=10; lam_F=0; lam_P=0; SEED=$i; EXTRA="--model mlp --lr 1e-2"
  name="mlp_fd_L10_seed${SEED}"
elif [ "${SWEEP:-base}" = mlp ]; then           # SWEEP=mlp: flat-film-exact MLP, lr 1e-2; tasks 0-3 = (s0.25,L0) (s0.25,L1) (s0.25,L10) (s0.5,L10)
  MS=(0.25 0.25 0.25 0.5); ML=(0 1 10 10)
  sigma=${MS[$i]}; lam_lin=${ML[$i]}; lam_F=0; lam_P=0; EXTRA="--model mlp --lr 1e-2"
  name="mlp_s${sigma}_L${lam_lin}_seed${SEED}"
elif [ "${SWEEP:-base}" = power ]; then          # SWEEP=power: sigma {0.5, 0.25} x lam_P {10, 100}, lam_lin 10, lam_F 0 (tasks 0-3)
  lam_lin=10; lam_F=0; lam_P=${LP[$((i % 2))]}; sigma=${SG[$((i / 2))]}
  name="v1_s${sigma}_L${lam_lin}_F${lam_F}_P${lam_P}_seed${SEED}"
else
  lam_lin=${LL[$((i % 2))]}; lam_F=${LF[$(((i / 2) % 2))]}; sigma=${SG[$((i / 4))]}; lam_P=0
  name="v1_s${sigma}_L${lam_lin}_F${lam_F}_seed${SEED}"
fi
echo "task $i: $name"
$THINFILM_ENV/bin/python -I $THINFILM_ROOT/ml/structured_closure/train.py --name "$name" --device cuda \
  --sigma "$sigma" --lam_lin "$lam_lin" --lam_F "$lam_F" --lam_P "$lam_P" --seed "$SEED" --epochs 100 --val_every 10 --lin_cases os $EXTRA
