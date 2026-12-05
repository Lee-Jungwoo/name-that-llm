#!/bin/bash
# v15-R9b: 새 VM에 입력을 올리고 체인(vm_chain.py)을 시작합니다. v15-R3 colab/bootstrap.sh를 복사해 고쳤습니다.
# - 실행 사본을 여기서 만듭니다(make_r9b_run.py: analysis_v15/H3_qwen8b_l24/train_h3.py -> $S/run/train_r9b_run.py).
# - 올리는 입력(모두 읽기만): 대회 train·test·sample_submission, analysis_v4/oof_v4.npz·analysis_v10/oof_v10.npz(fold·ids·y),
#   H3m Stage 1 가중치(out/v15/H3/run_main/ntl_lora_v15h3_stage1.pt, md5 9087ff0e8b1426e67f1b6b1ba90b0a82), 탐침 결과(probe.json, md5 6f79b94b…),
#   Stage 1 곡선(ntl_lora_v15h3_stage1_val.jsonl) -> /content/out/R9b/. 베이스 Qwen/Qwen3-8B-Base는 VM이 Hugging Face로 받습니다(vm_get_base.py).
# - 이어 하기(RESTORE=1, 기본): out/v15/R9b/에 받아 둔 fold 가중치(.pt)와 그 조각(.npz)을 VM의 /content/out/R9b/로 되돌려 놓음(끝난 fold는 다시 학습하지 않음).
# - out/v15/H3/, data/에는 아무것도 쓰지 않습니다.
# 사용: REPO=<저장소> S=<작업 폴더(out/v15/R9b/work)> VM_START=<GPU를 잡은 유닉스 시각> [STOP_H=3.7] [R9B_FOLD_MIN=50] bootstrap.sh <CHAIN> [nolaunch]
#   CHAIN: REF,SEEDS (VM 1), SEEDS (이어 하기)
set -o pipefail
T=$(cd $(dirname $0) && pwd); R=$REPO; C=~/.local/bin/colab; SES=${SES:-ntl-v15r9b}; CHAIN=$1; D=$R/out/v15/R9b; H=$R/out/v15/H3/run_main
[ -n "$CHAIN" ] && [ -n "$R" ] && [ -n "$S" ] || { echo "사용: REPO=.. S=.. VM_START=.. bootstrap.sh <CHAIN> [nolaunch]"; exit 1; }
VM_START=${VM_START:-$(date +%s)}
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
[ "$(md5sum $H/ntl_lora_v15h3_stage1.pt | cut -c1-32)" = 9087ff0e8b1426e67f1b6b1ba90b0a82 ] || { echo "H3m Stage 1 가중치 md5가 다릅니다"; exit 1; }
[ "$(md5sum $H/probe.json | cut -c1-32)" = 6f79b94b4a0335446f67f5d786d7ab51 ] || { echo "H3m probe.json md5가 다릅니다"; exit 1; }
mkdir -p $S/run $D
$R/.venv/bin/python $T/../make_r9b_run.py $R/analysis_v15/H3_qwen8b_l24/train_h3.py $S/run/train_r9b_run.py || exit 1
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -12
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/data/name-that-llm/$f; done
up $R/analysis_v4/oof_v4.npz /content/r9b/analysis_v4/oof_v4.npz; up $R/analysis_v10/oof_v10.npz /content/r9b/analysis_v10/oof_v10.npz
up $S/run/train_r9b_run.py /content/r9b/analysis_v15/R9b_h3m_seed3/train_r9b_run.py
for f in vm_daemon.py vm_chain.py vm_get_base.py; do up $T/$f /content/run/$f; done; echo
for f in ntl_lora_v15h3_stage1.pt probe.json ntl_lora_v15h3_stage1_val.jsonl; do echo -n "H3m $f: "; up_big $H/$f /content/out/R9b/$f || exit 1; done
if [ "${RESTORE:-1}" = 1 ]; then
  for s in 2042 3042 4042; do for k in 0 1 2 3 4; do
    w=$D/ntl_lora_v15h3_fold${k}_s$s.pt; p=$D/ntl_lora_v15h3_oof_fold${k}_s$s.npz
    [ -s $w ] || continue
    echo -n "resume $(basename $w): "; up_big $w /content/out/R9b/$(basename $w) || exit 1
    if [ -s $p ] && $R/.venv/bin/python -c "import numpy as np, sys; z = np.load(sys.argv[1]); assert int(z['seed']) == $s and int(z['fold']) == $k and 'test' in z.files" $p 2>/dev/null; then
      echo -n "resume $(basename $p): "; up_big $p /content/out/R9b/$(basename $p) || exit 1
    fi
  done; done
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$2" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env CHAIN=$CHAIN --env STOP_H=${STOP_H:-3.7} --env R9B_FOLD_MIN=${R9B_FOLD_MIN:-50} --timeout 180 2>&1 | q | tail -2
echo "VM_START $VM_START ($(date -d @$VM_START "+%F %T")), CHAIN $CHAIN, STOP_H ${STOP_H:-3.7}, R9B_FOLD_MIN ${R9B_FOLD_MIN:-50}"; date
