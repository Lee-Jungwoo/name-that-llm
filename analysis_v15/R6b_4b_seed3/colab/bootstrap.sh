#!/bin/bash
# v15-R6b: 새 VM에 입력을 올리고 체인(vm_chain.py)을 시작합니다. v15-R6 colab/bootstrap.sh를 복사해 고쳤습니다(입력이 v9 Stage 1 하나, 탐침 결과 없음).
# - 실행 사본을 여기서 만듭니다(make_r6b_run.py, 학습 노트북 name_that_llm_v12_H4.ipynb -> $S/run/v15r6b_<군>.ipynb, 두 군 모두).
# - 올리는 입력(모두 읽기만): 대회 train·test·sample_submission, v12-H4가 쓴 Stage 1 가중치(out/v9/ntl_lora_v9_stage1.pt,
#   md5 8dc7e64718c355674cf5af37126e1fa7) -> /content/data/r6b/. Open Pool은 올리지 않습니다(Stage 1을 하지 않음).
#   베이스 Qwen/Qwen3-4B-Base는 VM에서 Hugging Face로 받습니다(실행 사본 첫 셀, revision 고정, sha256 확인).
# - 이어 하기(RESTORE=1, 기본): out/v15/R6b/에 받아 둔 S45 fold 가중치를 VM의 /content/out/R6b/로 되돌려 놓음.
# - out/v9/, out/v12/, data/에는 아무것도 쓰지 않습니다.
# 사용: REPO=<저장소> S=<작업 폴더(out/v15/R6b/work)> VM_START=<GPU를 잡은 유닉스 시각> bootstrap.sh <CHAIN> [nolaunch]
#   CHAIN: REF43,S45 (VM 1), S45 (이어 하기)
set -o pipefail
T=$(cd $(dirname $0) && pwd); R=$REPO; C=~/.local/bin/colab; SES=${SES:-ntl-v15r6b}; CHAIN=$1; D=$R/out/v15/R6b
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
S1=$R/out/v9/ntl_lora_v9_stage1.pt
[ "$(md5sum $S1 | cut -c1-32)" = 8dc7e64718c355674cf5af37126e1fa7 ] || { echo "v9 Stage 1 가중치 md5가 다릅니다: $S1"; exit 1; }
mkdir -p $S/run $D
for g in REF43 S45; do
  $R/.venv/bin/python $T/../make_r6b_run.py $R/name_that_llm_v12_H4.ipynb $S/run/v15r6b_$g.ipynb $g > /dev/null || exit 1
done
md5sum $S/run/v15r6b_REF43.ipynb $S/run/v15r6b_S45.ipynb
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -10
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/data/name-that-llm/$f; done
up $T/vm_daemon.py /content/run/vm_daemon.py; up $T/vm_chain.py /content/run/vm_chain.py
for g in $(echo $CHAIN | tr ',' ' '); do up $S/run/v15r6b_$g.ipynb /content/run/v15r6b_$g.ipynb; done; echo
echo -n "v9 stage1: "; up_big $S1 /content/data/r6b/ntl_lora_v9_stage1.pt || exit 1
if [ "${RESTORE:-1}" = 1 ]; then
  for k in 0 1 2 3 4; do f=$D/ntl_lora_v15r6b_s45_fold$k.pt
    [ -s $f ] && { echo -n "resume $(basename $f): "; up_big $f /content/out/R6b/$(basename $f) || exit 1; }
  done
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$2" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env CHAIN=$CHAIN --env STOP_H=${STOP_H:-2.9} --timeout 180 2>&1 | q | tail -2
echo "VM_START $VM_START ($(date -d @$VM_START '+%F %T')), CHAIN $CHAIN, STOP_H ${STOP_H:-2.9}"; date
