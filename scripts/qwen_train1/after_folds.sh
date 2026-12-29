#!/bin/sh
# qwen_train1: after the 3 OOF folds, (1) GPU gate, (2) C1 TUNE predictions (inputs only), (3) freeze-tune (hashes +
# OOF provenance; reads NO truth). The TUNE truth and evaluate are NOT run here (review_qwen MUST items).
R=/e/priced-in-pc/priced-in-ddata; D=$R/runs/distill_data; M=$D/v1_17b_soft_realised; PY=/e/priced-in-pc/priced-in/.venv/Scripts/python.exe
cd $R || exit 9
until tr -d '\000' < runs/qwen_train1/run_oof.log 2>/dev/null | grep -q -E "all folds done|STOP"; do sleep 60; done
if ! tr -d '\000' < runs/qwen_train1/run_oof.log | grep -q "all folds done"; then echo "folds did not finish"; exit 3; fi
for k in 0 1 2; do [ -s ${M}_oof$k/oof_fold$k.jsonl ] || { echo "oof_fold$k missing"; exit 4; }; done
t0=$(date +%s)
until sh /e/priced-in-pc/qwen_train1_notes/gpu_gate.sh | tee -a runs/qwen_train1/gate.log | grep -q PASS; do
  [ $(( $(date +%s) - t0 )) -ge 21600 ] && { echo "gate not passed in 6 h"; exit 2; }; sleep 900; done
nvidia-smi --query-gpu=memory.free --format=csv,noheader > runs/qwen_train1/vram_before_predict.txt
CUDA_VISIBLE_DEVICES=0 HF_HOME='E:\priced-in-pc\hf-cache' HF_HUB_OFFLINE=1 PYTHONUTF8=1 PYTHONPATH='E:\priced-in-pc\priced-in-ddata\src' \
 $PY -B scripts/distill/train.py predict --model Qwen/Qwen3-1.7B --data 'E:\priced-in-pc\priced-in-ddata\runs\distill_data\dataset.jsonl' \
 --out 'E:\priced-in-pc\priced-in-ddata\runs\distill_data\v1_17b_soft_realised' --target-mode soft --target-source realised_t7 \
 --seed 0 --lora-r 16 --lr 1e-4 --head-lr 1e-3 --epochs 2 --micro-batch 1 --grad-accum 16 --warmup-steps 10 --save-every 50 \
 --max-prompt-tokens 4096 --adapter 'E:\priced-in-pc\priced-in-ddata\runs\distill_data\v1_17b_soft_realised\final' \
 --split tune --pred-out 'E:\priced-in-pc\priced-in-ddata\runs\qwen_train1\c1_tune_pred.jsonl' > runs/qwen_train1/predict_tune.log 2>&1 || { echo "predict failed"; exit 5; }
CUDA_VISIBLE_DEVICES=-1 PYTHONUTF8=1 PYTHONPATH='E:\priced-in-pc\priced-in-ddata\src' $PY -B scripts/distill/train.py freeze-tune \
 --data runs/distill_data/dataset.jsonl --tune-data runs/distill_data/dataset.jsonl --contexts-tune runs/distill_data/contexts_tune.json \
 --main-manifest $M/run_manifest.json --tune-pred runs/qwen_train1/c1_tune_pred.jsonl \
 --oof ${M}_oof0/oof_fold0.jsonl ${M}_oof1/oof_fold1.jsonl ${M}_oof2/oof_fold2.jsonl \
 --freeze eval/qwen_train1/c1_tune_inputs_freeze.json > runs/qwen_train1/freeze_tune.log 2>&1 || { echo "freeze failed"; exit 6; }
echo "AFTER_FOLDS DONE $(date)"
