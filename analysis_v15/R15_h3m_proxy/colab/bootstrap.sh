#!/bin/bash
# 재는 일 v15-R15: 새 VM에 입력을 올리고 체인(vm_chain.py)을 시작합니다. v15-R9b colab/bootstrap.sh를 복사해 고쳤습니다(학습 대신 추론).
# - 올리는 것(모두 읽기만): out/v15/R15/inputs/의 r15_inputs.parquet·r15_pc_ref.npz(make_inputs.py가 만듦),
#   H3m 어댑터 10개(out/v15/H3/run_main/ntl_lora_v15h3_fold{k}_s42.pt, out/v15/H3/s1042/ntl_lora_v15h3_fold{k}_s1042.pt; md5는 adapters_md5.json과 VM 값 비교),
#   analysis_v15/H3_qwen8b_l24/train_h3.py(원문, r15_infer.py가 정의를 꺼내 씀), r15_infer.py, vm_*.py. 베이스는 VM이 Hugging Face로 받습니다(vm_get_base.py).
# - 이어 하기(RESTORE=1, 기본): out/v15/R15/에 받아 둔 r15_s*_f*.npz·r15_plan.json을 VM의 /content/out/R15/로 되돌려 놓음(끝난 fold 모델은 다시 하지 않음).
# - out/v15/H3/, data/에는 아무것도 쓰지 않습니다.
# 사용: REPO=<저장소> S=<작업 폴더(out/v15/R15/work)> VM_START=<GPU를 잡은 유닉스 시각> [STOP_H=2.9] bootstrap.sh [nolaunch]
set -o pipefail
T=$(cd $(dirname $0) && pwd); R=$REPO; C=~/.local/bin/colab; SES=${SES:-ntl-v15r15}; D=$R/out/v15/R15; I=$D/inputs
[ -n "$R" ] && [ -n "$S" ] || { echo "사용: REPO=.. S=.. VM_START=.. bootstrap.sh [nolaunch]"; exit 1; }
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
[ -s $I/r15_inputs.parquet ] && [ -s $I/r15_pc_ref.npz ] && [ -s $I/adapters_md5.json ] || { echo "입력이 없습니다: make_inputs.py를 먼저"; exit 1; }
mkdir -p $S/run $S/logs $D
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -12
for f in vm_daemon.py vm_chain.py vm_get_base.py; do up $T/$f /content/run/$f; done; echo
echo -n "train_h3.py: "; up_big $R/analysis_v15/H3_qwen8b_l24/train_h3.py /content/r15/train_h3.py || exit 1
echo -n "r15_infer.py: "; up_big $T/../r15_infer.py /content/r15/r15_infer.py || exit 1
for f in r15_inputs.parquet r15_pc_ref.npz; do echo -n "$f: "; up_big $I/$f /content/r15/in/$f || exit 1; done
for s in 42 1042; do for k in 0 1 2 3 4; do
  n=ntl_lora_v15h3_fold${k}_s$s.pt; p=$R/$($R/.venv/bin/python -c "import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]['path'])" $I/adapters_md5.json $n)
  want=$($R/.venv/bin/python -c "import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]['md5'])" $I/adapters_md5.json $n)
  [ "$(md5sum $p | cut -c1-32)" = "$want" ] || { echo "어댑터 md5가 기록과 다릅니다: $p"; exit 1; }
  echo -n "$n: "; up_big $p /content/r15/in/$n || exit 1
done; done
if [ "${RESTORE:-1}" = 1 ]; then
  for f in $D/r15_plan.json $D/r15_s*_f*.npz; do
    [ -s "$f" ] || continue
    echo -n "resume $(basename $f): "; up_big $f /content/out/R15/$(basename $f) || exit 1
  done
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$1" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env STOP_H=${STOP_H:-2.9} --timeout 180 2>&1 | q | tail -2
echo "VM_START $VM_START ($(date -d @$VM_START '+%F %T')), STOP_H ${STOP_H:-2.9}"; date
