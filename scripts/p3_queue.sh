#!/bin/bash
# Phase 3 queue: every step is resumable; the runner exits (code 3) every CHUNK items so a fresh process
# returns fragmented MPS memory (24 GB machine; each reload costs minutes under swap, so CHUNK defaults to 100).
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
LOG=results/phase3/queue.log
QWEN="--set model.name=Qwen/Qwen2.5-7B-Instruct --set model.path=~/fieldmind-build/hf/Qwen2.5-7B-Instruct"
LLAMA="--set model.name=meta-llama/Llama-3.1-8B-Instruct --set model.path=~/fieldmind-build/hf/Meta-Llama-3.1-8B-Instruct"
SARVAM="--set model.name=sarvamai/sarvam-1 --set model.path=null --set model.chat=false"
WIN="snapkv_k7@w32@0.2,snapkv_k7@wq@0.2,snapkv_k7@wscaled@0.2,chunkkv_c10@w32@0.2,chunkkv_c10@wq@0.2,chunkkv_c10@wscaled@0.2,random@w32@0.2"

step() {   # name, analyze-dir, analyze-args, runner args...
  name=$1; adir=$2; aargs=$3; shift 3
  echo "[$(date +%T)] START $name" | tee -a $LOG
  for i in $(seq 1 400); do
    "$@" --max-new-items ${CHUNK:-100} --slow-exit ${SLOW:-120} >> results/phase3/$name.log 2>&1
    rc=$?
    [ $rc -eq 0 ] && { echo "[$(date +%T)] DONE $name" | tee -a $LOG; break; }
    [ $rc -ne 3 ] && { echo "[$(date +%T)] FAILED $name rc=$rc" | tee -a $LOG; tail -5 results/phase3/$name.log >> $LOG; return; }
  done
  $PY src/p3_analyze.py $adir $aargs > $adir/analyze.log 2>&1 && echo "[$(date +%T)] ANALYZED $name" | tee -a $LOG \
    || echo "[$(date +%T)] ANALYZE FAILED $name" | tee -a $LOG
}

step B results/phase3/B_matched/Qwen2.5-7B-Instruct "" \
  $PY src/p3_run.py $QWEN --set data.items=matched --set output.dir=results/phase3/B_matched \
  --set "eviction.grid=[snapkv_k7@w32@0.2,chunkkv_c10@w32@0.2,random@w32@0.2,snapkv_k7@wq@0.2,chunkkv_c10@wq@0.2]"

step CD results/phase3/CD_window/Qwen2.5-7B-Instruct "" \
  $PY src/p3_run.py $QWEN --set data.items=file --set output.dir=results/phase3/CD_window \
  --set "eviction.grid=[$WIN,snapkv_k7@w32@0.1,snapkv_k7@wq@0.1,chunkkv_c10@w32@0.1,chunkkv_c10@wq@0.1]" \
  --set "eviction.recall_only=[snapkv_kscaled@w32@0.2,chunkkv_cscaled@w32@0.2]"

step E_llama results/phase3/E_matched/Llama-3.1-8B-Instruct "" \
  $PY src/p3_run.py $LLAMA --set data.items=matched --set output.dir=results/phase3/E_matched --set "eviction.grid=[$WIN]"

step E_sarvam results/phase3/E_matched/sarvam-1 "" \
  $PY src/p3_run.py $SARVAM --set data.items=matched --set output.dir=results/phase3/E_matched --set "eviction.grid=[$WIN]"

step F results/phase3/F_entity/Qwen2.5-7B-Instruct "--metric em" \
  $PY src/p3_run.py $QWEN --set data.items=file --set "data.tasks=[entity]" --set output.dir=results/phase3/F_entity \
  --set "eviction.grid=[$WIN]"

# G: Malayalam added to the Phase 2 confirm run itself (same runner, items and conditions)
echo "[$(date +%T)] START G" | tee -a $LOG
for i in $(seq 1 100); do
  $PY src/p2_run.py --config config_fasttrack.yaml $QWEN --set output.dir=results/fasttrack_confirm \
    --set eviction.budget_on=passages --set "eviction.budgets=[0.20]" --set data.n_items=300 \
    --langs mal_Mlym --max-new-items ${CHUNK:-100} >> results/phase3/G.log 2>&1
  rc=$?
  [ $rc -eq 0 ] && { echo "[$(date +%T)] DONE G" | tee -a $LOG; break; }
  [ $rc -ne 3 ] && { echo "[$(date +%T)] FAILED G rc=$rc" | tee -a $LOG; break; }
done
echo "[$(date +%T)] QUEUE FINISHED" | tee -a $LOG
