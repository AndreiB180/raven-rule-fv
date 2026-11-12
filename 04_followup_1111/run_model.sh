#!/bin/bash
# server B: steps of the 11/11 follow-up for one model, in the given order, on the card in CUDA_VISIBLE_DEVICES.
#   gpu_run.sh 4 ./run_model.sh Qwen2.5-3B selfcheck ea ec
# Old models (3B / 7B / 14B / Llama): frozen vectors in results/02_rpm_rule_fv/<model>/{v1_K2,v2_prog_succ} (uploaded .pt).
# New models (0.5B / 1.5B / Mistral): first-stage steps write to results/04_followup_1111/<model>/ with the arguments
# of run_family.sh (script defaults, --K 2 --min_acc 0.3, exact CIE).
set -e
NAME=${1:?model}; shift
BASE=/data/cogreason
M=$BASE/models/$NAME
R2=$BASE/results/02_rpm_rule_fv/$NAME
R4=$BASE/results/04_followup_1111/$NAME
PY=$BASE/.venv/bin/python
C2=$BASE/code/02_rpm_rule_fv
C4=$BASE/code/04_followup_1111
: "${CUDA_VISIBLE_DEVICES:?run through gpu_run.sh}"
mkdir -p $R4
[ -d $R2/v1_K2 ] || R2=$R4            # new model: its own first-stage run
ANT=""
[ "$NAME" = Qwen2.5-3B ] && ANT="--antonym_fv $BASE/code/01_antonym_FV/seed42/fv_k10.pt"
for s in "$@"; do
  echo "$(date '+%F %T') [$NAME] step $s on GPU $CUDA_VISIBLE_DEVICES"
  case $s in
    selfcheck)   # frozen vectors + this environment reproduce the srvA held-out re-test item by item?
      cd $C2; rm -rf $R4/selfcheck_stats_eval
      $PY stats_eval.py --model $M --v1 $R2/v1_K2 --v2 $R2/v2_prog_succ --out $R4/selfcheck_stats_eval $ANT
      $PY $C4/selfcheck_compare.py $R2/ref_stats_eval/items.csv.gz $R4/selfcheck_stats_eval/items.csv.gz | tee $R4/selfcheck_stats_eval/compare.txt ;;
    ea)  cd $C4; rm -rf $R4/EA_ablate; $PY ea_ablate.py --model $M --v1 $R2/v1_K2 --v2 $R2/v2_prog_succ --out $R4/EA_ablate $EA_ARGS ;;
    ebbeh) cd $C4; rm -rf $R4/EB_behavior; $PY eb_missing.py --phase beh --model $M --v1 $R2/v1_K2 --out $R4/EB_behavior ;;
    eb)  cd $C4; rm -rf $R4/EB_missing; $PY eb_missing.py --model $M --v1 $R2/v1_K2 --out $R4/EB_missing --fmt ${EB_FMT:?} --K ${EB_K:?} $EB_ARGS ;;
    ec)  cd $C4; rm -rf $R4/EC_transplant_plus; $PY ec_transplant_plus.py --model $M --v1 $R2/v1_K2 --v2 $R2/v2_prog_succ --t2 $R2/ref_v2_transplant --out $R4/EC_transplant_plus $EC_ARGS ;;
    ed)  cd $C4; $PY ed_dump.py --model $M --v1 $R2/v1_K2 --v2 $R2/v2_prog_succ --eb $R4/EB_missing --out $R4/ED_geometry ;;
    beh) cd $C2; $PY behavior.py --model $M --out $R4/behavior ;;
    tok) cd $C4; $PY tok_digits.py $M | tee $R4/tok_check.txt ;;
    v1)  cd $C2; $PY rule_fv.py --model $M --out $R4/v1_K2 --K 2 --min_acc 0.3; $PY plot_rules.py $R4/v1_K2 || true ;;
    v2)  cd $C2; $PY prog_succ.py --model $M --out $R4/v2_prog_succ --v1 $R4/v1_K2 ;;
    eval) cd $C2; $PY stats_eval.py --model $M --v1 $R4/v1_K2 --v2 $R4/v2_prog_succ --out $R4/stats_eval ;;
    tr)  cd $C2; $PY transplant2.py --model $M --out $R4/v2_transplant --v1 $R4/v1_K2 --v2 $R4/v2_prog_succ; $PY plot_transplant.py $R4/v2_transplant || true ;;
    pos) cd $C2; $PY position_patch.py --model $M --out $R4/v2_position_patch; $PY plot_v2.py $R4/v2_prog_succ $R4/v2_position_patch || true ;;
    voe) cd $C2; $PY rule_voe.py --model $M --t2 $R4/v2_transplant; $PY rule_voe.py --model $M --t2 $R4/v2_transplant --swap_alpha 2 --tag _a2 ;;
    ksweep) cd $C2; $PY k_sweep.py --model $M --v1 $R4/v1_K2 --out $R4/k_sweep ;;
    egcheck)  # E-G self-check: unchanged format, one task, to compare with the 03 run on srvA
      cd $C4/attr_fmt; rm -rf $R4/EG_selfcheck_named
      $PY attr_fv.py --model $M --out $R4/EG_selfcheck_named --cie exact --fmt named --K 2 --alphas 1 --tasks dist3@size --n_multi_test 0 ;;
    egtok)  # tokenisation check of all five formats; the new-format runs refuse to start if theirs fails
      cd $C4/attr_fmt; $PY tok_check.py $M > $R4/EG_tok_check.txt 2>&1; cat $R4/EG_tok_check.txt
      grep -E "format (named_sf|pos|pos_cs): [0-9]+ prompts checked, 0 fail" $R4/EG_tok_check.txt | wc -l | grep -qx 3 || { echo "tok_check failed for a new format"; exit 5; }
      grep -q "all single tokens" $R4/EG_tok_check.txt || { echo "shape words are not single tokens"; exit 5; } ;;
    egB) cd $C4/attr_fmt; rm -rf $R4/EG_named_sf
      $PY attr_fv.py --model $M --out $R4/EG_named_sf --cie exact --fmt named_sf --K 2 --alphas 1 ;;
    egA) cd $C4/attr_fmt; rm -rf $R4/EG_pos
      $PY attr_fv.py --model $M --out $R4/EG_pos --cie exact --fmt pos --K 2 --swap_fmt pos_cs --alphas 1 ;;
    egmain)  # R8: the 03 main command for 3B, same batch composition as the srvA run
      cd $C4/attr_fmt; rm -rf $R4/R8_named_main
      $PY attr_fv.py --model $M --out $R4/R8_named_main --cie exact --also_atp --fmt named --K 2 --swap_fmt named_cs --alphas 1,2,3 ;;
    r14) cd $C4; rm -rf $R4/R14_eb_layers; $PY r14_eb_layers.py --model $M --v1 $R2/v1_K2 --eb $R4/EB_missing --out $R4/R14_eb_layers $R_ARGS ;;
    r2)  cd $C4; rm -rf $R4/R2_ablate_variants; $PY r2_ablate_variants.py --model $M --v1 $R2/v1_K2 --v2 $R2/v2_prog_succ --ea $R4/EA_ablate --out $R4/R2_ablate_variants $R_ARGS ;;
    r3)  cd $C4; rm -rf $R4/R3_overshoot; T2=$R2/ref_v2_transplant; [ -d $T2 ] || T2=$R4/v2_transplant
         $PY r3_overshoot.py --model $M --v1 $R2/v1_K2 --v2 $R2/v2_prog_succ --t2 $T2 --out $R4/R3_overshoot $R_ARGS ;;
    r5)  cd $C4; rm -rf $R4/R5_transplant_ablate; $PY r5_transplant_ablate.py --model $M --v1 $R2/v1_K2 --v2 $R2/v2_prog_succ --t2 $R2/ref_v2_transplant --out $R4/R5_transplant_ablate $R_ARGS ;;
    r9)  cd $C4; rm -rf $R4/R9_firstcol; $PY r9_firstcol.py --model $M --v1 $R2/v1_K2 --eb $R4/EB_missing --out $R4/R9_firstcol $R_ARGS ;;
    *) echo "unknown step $s"; exit 1 ;;
  esac
done
echo "$(date '+%F %T') [$NAME] ALL_DONE $*"
