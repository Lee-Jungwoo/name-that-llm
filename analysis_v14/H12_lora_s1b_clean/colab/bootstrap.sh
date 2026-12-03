#!/bin/bash
# v14-H12: 새 VM에 입력을 올리고 체인(vm_chain.py)을 시작합니다. analysis_v12/H4_lora_seed_avg/colab/bootstrap.sh를 복사해 고쳤습니다.
# 바뀐 점:
# - 실행 사본을 여기서 만듭니다(make_lora_run.py, 학습 노트북 name_that_llm_v14_H12.ipynb -> $S/run/v14h12_<군>.ipynb).
# - 올리는 입력: 대회 train·test·sample_submission, analysis_v4/oof_v4.npz, v9 Stage 1 가중치(out/v9/ntl_lora_v9_stage1.pt, 읽기만,
#   md5 8dc7e64718c355674cf5af37126e1fa7), 체인의 군이 쓰는 Stage 1b 표본(out/v14/H12/stage1b/H12_train.parquet, C0_train.parquet; manifest md5 확인).
#   H12r가 체인에 있으면 H12 Stage 1b 가중치(out/v14/H12/H12/ntl_lora_v14h12_stage1b.pt)를 /content/data/h12r/ntl_lora_v14h12r_stage1b.pt로 올림.
#   Open Pool은 올리지 않습니다.
# - 이어 하기(RESTORE=1, 기본): out/v14/H12/<군>/에 받아 둔 stage1b·stage1b_ckpt·fold·full .pt와 curve_stage1b.csv를 VM의 /content/out/<군>/로 되돌려 놓음.
#   Stage 1b 가중치가 있으면 체크포인트는 올리지 않음.
# - out/v9/에는 아무것도 쓰지 않습니다.
# 사용: REPO=<저장소> S=<작업 폴더(예 out/v14/H12/work)> VM_START=<GPU를 잡은 유닉스 시각> bootstrap.sh <CHAIN: H12 | C0,H12r | H12r> [nolaunch]
set -o pipefail
T=$(cd $(dirname $0) && pwd); R=$REPO; C=~/.local/bin/colab; SES=${SES:-ntl-v14h12}; CHAIN=$1; D=$R/out/v14/H12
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
mkdir -p $S/run
groups=$(echo $CHAIN | tr ',' ' ')
for g in $groups; do
  $R/.venv/bin/python $T/make_lora_run.py $R/name_that_llm_v14_H12.ipynb $S/run/v14h12_$g.ipynb $g || exit 1
done
# Stage 1b 표본 md5 (manifest와 같아야 함)
need=""; for g in $groups; do case $g in H12|H12r) need="$need H12_train.parquet";; C0) need="$need C0_train.parquet";; esac; done
need=$(echo $need | tr ' ' '\n' | sort -u)
for f in $need; do
  want=$($R/.venv/bin/python -c "import json; print(json.load(open('$D/stage1b/manifest.json'))['files']['$f'])")
  [ "$(md5sum $D/stage1b/$f | cut -c1-32)" = "$want" ] || { echo "Stage 1b 표본 md5가 manifest와 다릅니다: $f"; exit 1; }
done
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -8
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/data/name-that-llm/$f; done
up $R/analysis_v4/oof_v4.npz /content/run/oof_v4.npz; up $T/vm_daemon.py /content/run/vm_daemon.py; up $T/vm_chain.py /content/run/vm_chain.py
for g in $groups; do up $S/run/v14h12_$g.ipynb /content/run/v14h12_$g.ipynb; done; echo
echo -n "v9 stage1: "; up_big $S1 /content/data/lora_v9/ntl_lora_v9_stage1.pt || exit 1
for f in $need; do echo -n "stage1b $f: "; up_big $D/stage1b/$f /content/data/stage1b/$f || exit 1; done
if echo " $groups " | grep -q " H12r "; then
  h=$D/H12/ntl_lora_v14h12_stage1b.pt
  [ -s $h ] || { echo "H12r에 필요한 H12 Stage 1b 가중치가 없습니다: $h"; exit 1; }
  echo -n "H12 stage1b -> h12r: "; up_big $h /content/data/h12r/ntl_lora_v14h12r_stage1b.pt || exit 1
fi
if [ "${RESTORE:-1}" = 1 ]; then
  for g in $groups; do
    case $g in H12) t=v14h12;; C0) t=v14h12c0;; H12r) t=v14h12r;; esac
    ks="fold0 fold1 fold2 fold3 fold4 full"; [ $g = H12r ] || { [ -s $D/$g/ntl_lora_${t}_stage1b.pt ] && ks="stage1b $ks" || ks="stage1b_ckpt $ks"; }
    for k in $ks; do
      f=$D/$g/ntl_lora_${t}_$k.pt
      [ -s $f ] && { echo -n "resume $g $k: "; up_big $f /content/out/$g/$(basename $f) || exit 1; }
    done
    [ -s $D/$g/curve_stage1b.csv ] && { echo -n "resume $g curve: "; up $D/$g/curve_stage1b.csv /content/out/$g/curve_stage1b.csv; echo; }
  done
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$2" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env CHAIN=$CHAIN --timeout 180 2>&1 | q | tail -2
echo "VM_START $VM_START ($(date -d @$VM_START '+%F %T')), CHAIN $CHAIN"; date
