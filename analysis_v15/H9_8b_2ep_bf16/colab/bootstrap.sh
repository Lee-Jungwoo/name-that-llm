#!/bin/bash
# v15-H9: 새 VM에 입력을 올리고 체인(vm_chain.py)을 시작합니다. v15-R9b colab/bootstrap.sh를 복사해 고쳤습니다.
# - 실행 사본을 여기서 만듭니다(make_h9_run.py: analysis_v15/H3_qwen8b_l24/train_h3.py -> $S/run/train_h9_run.py).
# - 올리는 입력(모두 읽기만): 대회 train·test·sample_submission, analysis_v4/oof_v4.npz·analysis_v10/oof_v10.npz(fold·ids·y),
#   Open Pool 고정판 data/open-pool/ntl_open_pool.parquet(md5 10d1c13b…, 115MB). 베이스 Qwen/Qwen3-8B-Base는 VM이 Hugging Face로 받습니다(vm_get_base.py).
# - 이어 하기(RESTORE=1, 기본): out/v15/H9/에 받아 둔 탐침 결과·곡선·gpu json·고른 것·Stage 1 체크포인트·가중치·fold 어댑터·조각을 VM의 /content/out/H9/로 되돌려 놓음.
# - out/v15/H3/, data/에는 아무것도 쓰지 않습니다.
# 사용: REPO=<저장소> S=<작업 폴더(out/v15/H9/work)> VM_START=<GPU를 잡은 유닉스 시각> STOP_H=<= 3.7> H9_GPU_USED_H=<앞 VM들의 합> [H9_STOP_AFTER_EP1=1] bootstrap.sh [nolaunch]
set -o pipefail
T=$(cd $(dirname $0) && pwd); R=$REPO; C=~/.local/bin/colab; SES=${SES:-ntl-v15h9}; D=$R/out/v15/H9
[ -n "$R" ] && [ -n "$S" ] && [ -n "$VM_START" ] && [ -n "$H9_GPU_USED_H" ] || { echo "사용: REPO=.. S=.. VM_START=.. STOP_H=.. H9_GPU_USED_H=.. bootstrap.sh [nolaunch]"; exit 1; }
cd /tmp
q() { grep -v "version\|update\|silence\|^$"; }
up() { for t in 1 2 3; do $C upload -s $SES "$1" "$2" 2>&1 | grep -q Uploaded && { echo -n "1 "; return 0; }; sleep 2; done; echo -n "FAIL($1) "; return 1; }
up_big() { # <local file> <remote path>: 40MB 조각으로 올리고 VM에서 이어 붙인 뒤 md5 비교
  rm -rf $S/parts; mkdir -p $S/parts; (cd $S/parts && split -b 40M -d "$1" up.part.)
  for f in $S/parts/up.part.*; do up $f /content/up/$(basename $f) >/dev/null; done
  vm=$(echo "import subprocess; print('MD5', subprocess.run('mkdir -p \$(dirname $2) && cat /content/up/up.part.* > $2 && rm /content/up/up.part.* && md5sum $2', shell=True, capture_output=True, text=True).stdout)" | timeout 150 $C exec -s $SES --timeout 140 2>&1 | grep MD5 | awk '{print $2}')
  loc=$(md5sum "$1" | cut -c1-32); rm -rf $S/parts
  if [ "$vm" = "$loc" ]; then echo "ok $(basename $1) $loc"; else echo "MD5 MISMATCH $(basename $1): vm=$vm local=$loc"; return 1; fi
}
P=$R/data/open-pool/ntl_open_pool.parquet
[ "$(md5sum $P | cut -c1-32)" = 10d1c13b5a9f9a8c3c2cf64a1d4508b8 ] || { echo "Open Pool md5가 다릅니다"; exit 1; }
mkdir -p $S/run $D
$R/.venv/bin/python $T/../make_h9_run.py $R/analysis_v15/H3_qwen8b_l24/train_h3.py $S/run/train_h9_run.py || exit 1
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -12
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/data/name-that-llm/$f; done
up $R/analysis_v4/oof_v4.npz /content/h9/analysis_v4/oof_v4.npz; up $R/analysis_v10/oof_v10.npz /content/h9/analysis_v10/oof_v10.npz
up $S/run/train_h9_run.py /content/h9/analysis_v15/H9_8b_2ep_bf16/train_h9_run.py
for f in vm_daemon.py vm_chain.py vm_get_base.py; do up $T/$f /content/run/$f; done; echo
echo -n "pool: "; up_big $P /content/h9/data/open-pool/ntl_open_pool.parquet || exit 1
if [ "${RESTORE:-1}" = 1 ]; then
  for f in probe.json ntl_lora_v15h9_stage1_val.jsonl h9_gpu.json h9_stage1_choice.json h9_ep1_val.json \
           ntl_lora_v15h9_stage1_ckpt.pt ntl_lora_v15h9_stage1.pt ntl_lora_v15h9_stage1_ep1.pt \
           ntl_lora_v15h9_fold{0,1,2,3,4}_s42.pt ntl_lora_v15h9_oof_fold{0,1,2,3,4}_s42.npz; do
    [ -s $D/$f ] || continue
    echo -n "resume $f: "; up_big $D/$f /content/out/H9/$f || exit 1
  done
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$1" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env STOP_H=${STOP_H:-3.7} --env H9_GPU_USED_H=$H9_GPU_USED_H \
  --env H9_STOP_AFTER_EP1=${H9_STOP_AFTER_EP1:-0} --env H9_FOLD_MIN=${H9_FOLD_MIN:-30} --timeout 180 2>&1 | q | tail -2
echo "VM_START $VM_START ($(date -d @$VM_START "+%F %T")), STOP_H ${STOP_H:-3.7}, H9_GPU_USED_H $H9_GPU_USED_H, H9_STOP_AFTER_EP1 ${H9_STOP_AFTER_EP1:-0}"; date
