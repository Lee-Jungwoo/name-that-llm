#!/bin/bash
# v14-H48: 새 VM에 입력을 올리고 체인(vm_chain.py)을 시작합니다. v14-H12 colab/bootstrap.sh를 복사해 고쳤습니다.
# - 실행 사본을 여기서 만듭니다(make_lora_run.py, 학습 노트북 name_that_llm_v14_H48.ipynb -> $S/run/v14h48_<단계>_<군>.ipynb, 4군 모두).
# - 올리는 입력: 대회 train·test·sample_submission, analysis_v4/oof_v4.npz, v9 Stage 1 가중치(out/v9/ntl_lora_v9_stage1.pt, 읽기만,
#   md5 8dc7e64718c355674cf5af37126e1fa7), v9 풀(data/open-pool/ntl_open_pool.parquet, 읽기만, md5 10d1c13b5a9f9a8c3c2cf64a1d4508b8).
#   STAGE=p1이면 P0 Stage 1b 가중치(out/v14/H48/p0/ntl_lora_v14h48_stage1b.pt)를 /content/data/h48/에 올림.
# - 이어 하기(RESTORE=1, 기본): out/v14/H48/<단계>/에 받아 둔 Stage 1b 가중치(없으면 체크포인트), 군별 fold·full .pt, curve_stage1b.csv,
#   loss_stage1b.csv를 VM의 /content/out/H48/로 되돌려 놓음.
# - out/v9/, data/에는 아무것도 쓰지 않습니다.
# 사용: REPO=<저장소> S=<작업 폴더(예 out/v14/H48/work)> VM_START=<GPU를 잡은 유닉스 시각> [STAGE=p0|p1] bootstrap.sh <CHAIN> [nolaunch]
#   CHAIN 예: H48_42,H48_43,C0_42,C0_43 (VM 1·2), C0_42,C0_43 (남은 군만)
set -o pipefail
T=$(cd $(dirname $0) && pwd); R=$REPO; C=~/.local/bin/colab; SES=${SES:-ntl-v14h48}; CHAIN=$1; STAGE=${STAGE:-p0}; D=$R/out/v14/H48/$STAGE
[ -n "$CHAIN" ] && [ -n "$R" ] && [ -n "$S" ] || { echo "사용: REPO=.. S=.. VM_START=.. [STAGE=p0|p1] bootstrap.sh <CHAIN> [nolaunch]"; exit 1; }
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
POOL=$R/data/open-pool/ntl_open_pool.parquet
[ "$(md5sum $S1 | cut -c1-32)" = 8dc7e64718c355674cf5af37126e1fa7 ] || { echo "v9 Stage 1 가중치 md5가 다릅니다: $S1"; exit 1; }
[ "$(md5sum $POOL | cut -c1-32)" = 10d1c13b5a9f9a8c3c2cf64a1d4508b8 ] || { echo "v9 풀 md5가 다릅니다: $POOL"; exit 1; }
mkdir -p $S/run $D
groups=$(echo $CHAIN | tr ',' ' ')
for g in H48_42 H48_43 C0_42 C0_43; do
  $R/.venv/bin/python $T/make_lora_run.py $R/name_that_llm_v14_H48.ipynb $S/run/v14h48_${STAGE}_$g.ipynb $g $STAGE > /dev/null || exit 1
done
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -8
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/data/name-that-llm/$f; done
up $R/analysis_v4/oof_v4.npz /content/run/oof_v4.npz; up $T/vm_daemon.py /content/run/vm_daemon.py; up $T/vm_chain.py /content/run/vm_chain.py
for g in $groups; do up $S/run/v14h48_${STAGE}_$g.ipynb /content/run/v14h48_${STAGE}_$g.ipynb; done; echo
echo -n "v9 stage1: "; up_big $S1 /content/data/lora_v9/ntl_lora_v9_stage1.pt || exit 1
echo -n "v9 pool: "; up_big $POOL /content/data/open-pool/ntl_open_pool.parquet || exit 1
if [ $STAGE = p1 ]; then
  h=$R/out/v14/H48/p0/ntl_lora_v14h48_stage1b.pt
  [ -s $h ] || { echo "P1에 필요한 P0 Stage 1b 가중치가 없습니다: $h"; exit 1; }
  echo -n "P0 stage1b -> h48: "; up_big $h /content/data/h48/ntl_lora_v14h48_stage1b.pt || exit 1
fi
if [ "${RESTORE:-1}" = 1 ]; then
  if [ -s $D/ntl_lora_v14h48_stage1b.pt ]; then fs=$D/ntl_lora_v14h48_stage1b.pt; else fs=$D/ntl_lora_v14h48_stage1b_ckpt.pt; fi
  [ -s $fs ] && [ $(basename $fs) = ntl_lora_v14h48_stage1b_ckpt.pt ] && \
    $R/out/v11/H4/smoke/venv/bin/python -c "import torch; c = torch.load('$fs', map_location='cpu', weights_only=False); print('체크포인트', c['step'], '/', c['n_steps'], '스텝, epoch', c['epoch'], 'bi', c['bi'], 'loss', round(c['running'], 4))" 2>/dev/null
  for t in v14h48_42 v14h48_43 v14h48c0_42 v14h48c0_43; do for k in fold0 fold1 fold2 fold3 fold4 full; do fs="$fs $D/ntl_lora_${t}_$k.pt"; done; done
  for f in $fs; do [ -s $f ] && { echo -n "resume $(basename $f): "; up_big $f /content/out/H48/$(basename $f) || exit 1; }; done
  for f in curve_stage1b.csv loss_stage1b.csv; do [ -s $D/$f ] && { echo -n "resume $f: "; up $D/$f /content/out/H48/$f; echo; }; done
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$2" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env CHAIN=$CHAIN --env STAGE=$STAGE --timeout 180 2>&1 | q | tail -2
echo "VM_START $VM_START ($(date -d @$VM_START '+%F %T')), CHAIN $CHAIN, STAGE $STAGE"; date
