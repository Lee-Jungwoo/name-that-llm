#!/bin/bash
# v15-R10: 새 VM에 입력을 올리고 체인(vm_chain.py)을 시작합니다. v15-R3 colab/bootstrap.sh를 복사해 고쳤습니다(체크포인트 되돌리기는 v14-H48 방식).
# - 실행 사본을 여기서 만듭니다(make_r10_run.py, 학습 노트북 name_that_llm_v12_H6.ipynb -> $S/run/v15r10_<군>.ipynb, 두 군 모두).
# - 올리는 입력(모두 읽기만): 대회 train·test·sample_submission, Open Pool 고정판(data/open-pool/ntl_open_pool.parquet, md5 10d1c13b5a9f9a8c3c2cf64a1d4508b8)
#   -> /content/data/open-pool/, v12-H6 탐침 결과(out/v12/H6/stage1/probe.json, md5 5139f6ab6583592ec85252278bc67b74) -> /content/data/r10/.
#   베이스 Qwen/Qwen3-Embedding-8B는 VM에서 Hugging Face로 받습니다(실행 사본 첫 셀, revision 고정, sha256 확인).
# - 이어 하기(RESTORE=1, 기본): out/v15/R10/에 받아 둔 Stage 1 가중치(없으면 체크포인트), 검증 점 jsonl, fold 0 가중치를 VM의 /content/out/R10/로 되돌려 놓음.
#   앞 VM의 로그(S1.log, S2.log, vmlogs/chain.log 등)는 out/v15/R10/vmlogs/<이름>_vm<N>.log로 옮겨 둡니다(새 VM의 로그가 덮어쓰지 않게).
# - out/v12/, data/에는 아무것도 쓰지 않습니다.
# 사용: REPO=<저장소> S=<작업 폴더(out/v15/R10/work)> VM_START=<GPU를 잡은 유닉스 시각> [STOP_H=3.7] bootstrap.sh <CHAIN> [nolaunch]
#   CHAIN: S1,S2 (VM 1, VM 2 모두), S2 (Stage 1이 끝났고 S2만 남았을 때)
set -o pipefail
T=$(cd $(dirname $0) && pwd); R=$REPO; C=~/.local/bin/colab; SES=${SES:-ntl-v15r10}; CHAIN=$1; D=$R/out/v15/R10; TAG=v15r10_qemb8b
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
POOL=$R/data/open-pool/ntl_open_pool.parquet
PJ=$R/out/v12/H6/stage1/probe.json
[ "$(md5sum $POOL | cut -c1-32)" = 10d1c13b5a9f9a8c3c2cf64a1d4508b8 ] || { echo "Open Pool md5가 다릅니다: $POOL"; exit 1; }
[ "$(md5sum $PJ | cut -c1-32)" = 5139f6ab6583592ec85252278bc67b74 ] || { echo "v12-H6 probe.json md5가 다릅니다: $PJ"; exit 1; }
mkdir -p $S/run $D/vmlogs
for g in S1 S2; do
  $R/.venv/bin/python $T/../make_r10_run.py $R/name_that_llm_v12_H6.ipynb $S/run/v15r10_$g.ipynb $g > /dev/null || exit 1
done
md5sum $S/run/v15r10_S1.ipynb $S/run/v15r10_S2.ipynb
# 앞 VM의 로그를 옮겨 둠 (VM 1에서는 옮길 것이 없음)
n=$(( $(ls $D/vmlogs/chain_vm*.log 2>/dev/null | wc -l) + 1 ))
if [ -s $D/vmlogs/chain.log ]; then
  for f in S1.log S2.log v15r10_S1_executed.ipynb v15r10_S2_executed.ipynb; do [ -s $D/$f ] && mv $D/$f $D/vmlogs/${f%.*}_vm$n.${f##*.}; done
  for f in chain.log gpu.log daemon.log; do [ -s $D/vmlogs/$f ] && mv $D/vmlogs/$f $D/vmlogs/${f%.log}_vm$n.log; done
  echo "앞 VM의 로그를 $D/vmlogs/*_vm$n.* 로 옮김"
fi
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -10
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/data/name-that-llm/$f; done
up $T/vm_daemon.py /content/run/vm_daemon.py; up $T/vm_chain.py /content/run/vm_chain.py
for g in S1 S2; do up $S/run/v15r10_$g.ipynb /content/run/v15r10_$g.ipynb; done; echo
echo -n "v12-H6 probe: "; up_big $PJ /content/data/r10/probe.json || exit 1
echo -n "open pool: "; up_big $POOL /content/data/open-pool/ntl_open_pool.parquet || exit 1
if [ "${RESTORE:-1}" = 1 ]; then
  if [ -s $D/ntl_lora_${TAG}_stage1.pt ]; then fs=$D/ntl_lora_${TAG}_stage1.pt; else fs=$D/ntl_lora_${TAG}_stage1_ckpt.pt; fi
  [ -s $fs ] && [ $(basename $fs) = ntl_lora_${TAG}_stage1_ckpt.pt ] && \
    $R/out/v11/H4/smoke/venv/bin/python -c "import torch; c = torch.load('$fs', map_location='cpu', weights_only=False); print('체크포인트', c['step'], '/', c['n_steps'], '스텝, epoch', c['epoch'], 'bi', c['bi'], 'loss', round(c['running'], 4))" 2>/dev/null
  for f in $fs $D/ntl_lora_${TAG}_fold0.pt; do [ -s $f ] && { echo -n "resume $(basename $f): "; up_big $f /content/out/R10/$(basename $f) || exit 1; }; done
  f=$D/ntl_lora_${TAG}_stage1_val.jsonl; [ -s $f ] && { echo -n "resume $(basename $f) ($(wc -l < $f)줄): "; up $f /content/out/R10/$(basename $f); echo; }
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$2" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env CHAIN=$CHAIN --env STOP_H=${STOP_H:-3.7} --timeout 180 2>&1 | q | tail -2
echo "VM_START $VM_START ($(date -d @$VM_START '+%F %T')), CHAIN $CHAIN, STOP_H ${STOP_H:-3.7}"; date
