#!/bin/bash
# v12-H4 (Colab 대안 경로, S2가 Colab으로 옮기라고 할 때만 씀): 새 VM에 입력을 올리고 LoRA Stage 2 실행(s43 -> s44)을 시작합니다.
# analysis_v9/colab/bootstrap.sh를 복사해 고쳤습니다. 바뀐 점:
# - Open Pool은 올리지 않습니다(Stage 1을 하지 않음).
# - Stage 1 가중치 out/v9/ntl_lora_v9_stage1.pt(읽기만, md5 8dc7e64718c355674cf5af37126e1fa7)를 VM 입력 폴더 /content/data/lora_v9/에 올립니다.
# - 이어 하기: out/v12/H4/s<seed>/에 받아 둔 fold·full 파일이 있으면 VM의 /content/out/s<seed>/로 되돌려 놓습니다(RESTORE=0이면 안 함).
# 사용: REPO=<저장소> S=<작업 폴더> bootstrap.sh <실행 사본 이름(S/run/<이름>.ipynb)> [nolaunch]
T=$(cd $(dirname $0) && pwd); R=$REPO; C=~/.local/bin/colab; SES=${SES:-ntl-v12h4}; NB=$1; D=$R/out/v12/H4
cd /tmp
q() { grep -v "version\|update\|silence\|^$"; }
up() { for t in 1 2 3; do $C upload -s $SES "$1" "$2" 2>&1 | grep -q Uploaded && { echo -n "1 "; return 0; }; sleep 2; done; echo -n "FAIL($1) "; return 1; }
up_big() { # <local file> <remote path>: 40MB 조각으로 올리고 VM에서 이어 붙인 뒤 md5 비교
  rm -rf $S/parts; mkdir -p $S/parts; (cd $S/parts && split -b 40M -d "$1" up.part.)
  for f in $S/parts/up.part.*; do up $f /content/up/$(basename $f) >/dev/null; done
  vm=$(echo "import subprocess; print('MD5', subprocess.run('cat /content/up/up.part.* > $2 && rm /content/up/up.part.* && md5sum $2', shell=True, capture_output=True, text=True).stdout)" | timeout 150 $C exec -s $SES --timeout 140 2>&1 | grep MD5 | awk '{print $2}')
  loc=$(md5sum "$1" | cut -c1-32); rm -rf $S/parts
  if [ "$vm" = "$loc" ]; then echo "ok $(basename $1) $loc"; else echo "MD5 MISMATCH $(basename $1): vm=$vm local=$loc"; return 1; fi
}
S1=$R/out/v9/ntl_lora_v9_stage1.pt
[ "$(md5sum $S1 | cut -c1-32)" = 8dc7e64718c355674cf5af37126e1fa7 ] || { echo "Stage 1 가중치 md5가 다릅니다: $S1"; exit 1; }
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -8
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/data/name-that-llm/$f; done
up $R/analysis_v4/oof_v4.npz /content/run/oof_v4.npz; up $S/run/$NB.ipynb /content/run/$NB.ipynb; up $T/vm_daemon.py /content/run/vm_daemon.py; echo
echo -n "stage1: "; up_big $S1 /content/data/lora_v9/ntl_lora_v9_stage1.pt || exit 1
if [ "${RESTORE:-1}" = 1 ]; then
  for sd in 43 44; do for k in fold0 fold1 fold2 fold3 fold4 full; do
    f=$D/s$sd/ntl_lora_v12h4_s${sd}_$k.pt
    [ -s $f ] && { echo -n "resume s$sd $k: "; up_big $f /content/out/s$sd/$(basename $f) || exit 1; }
  done; done
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$2" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env RUN_NB=$NB --env RUN_LOG=v12h4.log --timeout 180 2>&1 | q | tail -2
date
