#!/bin/bash
# 새 VM에 입력(과 이어 할 파일)을 올리고 vm_chain.py(H11 -> 시간이 남으면 C0b)를 시작합니다 (v11-H11, H4 bootstrap.sh에서 고침).
# 사용: REPO=<저장소> VM_START=<VM을 잡은 유닉스 시각> [S=<작업 폴더>] [RUN_C0=0] [RESTORE=0] bootstrap.sh [nolaunch]
#   S 기본값 $REPO/out/v11/H11/work. 실행 사본은 S/run/v11h11_deb.ipynb, S/run/v11h11c0_deb.ipynb (make_deb_run.py로 만든 것).
# Open Pool은 서버의 고정판(md5 10d1c13b…, 준비 셀이 md5를 확인함)을, 시작 가중치는 out/v10/ntl_deb_v10_stage1.pt(md5 5bd3cb4c…, 읽기만)를
# /content/data/deb-init/에, 공개 행은 out/v11/H11/ntl_h11_aug_stage2.csv를 /content/data/deb-aug/에 올립니다.
# out/v11/H11에 받아 둔 전체 학습 모델, fold OOF 부분 파일, 곡선과 out/v11/H11/c0의 C0b 부분 파일·곡선이 있으면
# /content/out으로 되돌려 놓습니다(RESTORE=0이면 안 함). out/v10, out/v11/H4에는 쓰지 않습니다.
T=$(cd $(dirname $0) && pwd); R=$REPO; SES=${SES:-ntl-v11h11}; D=$R/out/v11/H11; S=${S:-$D/work}
[ -n "$VM_START" ] || { echo "VM_START(VM을 잡은 유닉스 시각)가 필요합니다"; exit 1; }
INIT=$R/out/v10/ntl_deb_v10_stage1.pt; INIT_MD5=5bd3cb4c0fcaeeb13d4a0e556e40e2a9
AUG=$D/ntl_h11_aug_stage2.csv
[ "$(md5sum $INIT | cut -c1-32)" = $INIT_MD5 ] || { echo "시작 가중치 md5가 다릅니다: $INIT"; exit 1; }
[ -s $AUG ] || { echo "공개 행 파일이 없습니다: $AUG"; exit 1; }
[ "$(wc -l < $AUG)" -gt 2400 ] || { echo "공개 행 파일 줄 수가 이상합니다: $AUG"; exit 1; }
for nb in v11h11_deb v11h11c0_deb; do [ -s $S/run/$nb.ipynb ] || { echo "실행 사본이 없습니다: $S/run/$nb.ipynb"; exit 1; }; done
mkdir -p $D/c0
# 앞 VM에서 받은 로그는 지우지 않고 시각을 붙여 따로 남깁니다(fetcher가 새 VM의 같은 이름 로그로 덮기 전에).
for f in v11h11.log v11h11c0.log chain.log gpu.log daemon.log; do [ -s $D/$f ] && cp $D/$f $D/${f%.log}.$(date +%s).prevvm.log; done
source $T/up.sh
cd /tmp
q() { grep -v "version\|update\|silence\|^$"; }
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -8
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/data/name-that-llm/$f; done
up $R/analysis_v4/oof_v4.npz /content/run/oof_v4.npz
for nb in v11h11_deb v11h11c0_deb; do up $S/run/$nb.ipynb /content/run/$nb.ipynb; done
up $T/vm_daemon.py /content/run/vm_daemon.py; up $T/vm_chain.py /content/run/vm_chain.py; echo
echo -n "pool: "; up_big $R/data/open-pool/ntl_open_pool.parquet /content/data/open-pool/ntl_open_pool.parquet || exit 1
echo -n "init: "; up_big $INIT /content/data/deb-init/ntl_deb_v10_stage1.pt || exit 1
echo -n "aug: "; up_big $AUG /content/data/deb-aug/ntl_h11_aug_stage2.csv || exit 1
if [ "${RESTORE:-1}" = 1 ]; then
  [ -s $D/ntl_deb_v11h11_full.pt ] && { echo -n "resume full: "; up_big $D/ntl_deb_v11h11_full.pt /content/out/ntl_deb_v11h11_full.pt || exit 1; }
  for f in ntl_deb_v11h11_oof_partial.npz deb_curve_v11h11.csv; do [ -s $D/$f ] && { echo -n "resume $f: "; up $D/$f /content/out/$f; echo; }; done
  for f in ntl_deb_v11h11c0_oof_partial.npz deb_curve_v11h11c0.csv; do [ -s $D/c0/$f ] && { echo -n "resume c0 $f: "; up $D/c0/$f /content/out/$f; echo; }; done
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$1" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env RUN_C0=${RUN_C0:-1} --timeout 180 2>&1 | q | tail -2
date
