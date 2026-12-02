#!/bin/bash
# 새 VM에 입력(과 이어 할 파일)을 올리고 vm_chain.py를 시작합니다. (v14-H4: analysis_v12/H9_clean_pool_s1b/colab/bootstrap.sh에서 고침)
# 사용: REPO=<저장소> VM_START=<VM을 잡은 유닉스 시각> MODE=p0|main [S=<작업 폴더>] [RUN_H4S=0] [RESTORE=0] bootstrap.sh [nolaunch]
#   세션 이름 기본값: MODE=p0 -> ntl-v14h4p0, main -> ntl-v14h4. S 기본값 $REPO/out/v14/H4/work_<MODE>.
#   실행 사본: $REPO/out/v14/H4/run/p0.ipynb (p0), main.ipynb·main_s.ipynb (main). (colab/make_deb_run.py all로 만든 것)
# 올리는 입력: 대회 파일, analysis_v4/oof_v4.npz(fold), Open Pool 11/18 고정판(md5 10d1c13b…, 준비 셀이 확인). 시작 가중치는 없습니다
# (ModernBERT-large(약 1.6GB)는 VM의 준비 셀이 huggingface에서 받음). MODE=main이고 RESTORE=1(기본)이면 out/v14/H4에 받아 둔 Stage 1 가중치(없으면 체크포인트),
# probe.json, fold·전체 가중치, OOF 부분 파일, 곡선과 out/v14/H4/h4s의 H4s 부분 파일·곡선을 /content/out으로 되돌려 놓습니다.
# out/v14/H4 밖에는 쓰지 않습니다.
T=$(cd $(dirname $0) && pwd); R=$REPO; MODE=${MODE:-p0}; D=$R/out/v14/H4
case $MODE in p0) SES=${SES:-ntl-v14h4p0}; NBS="p0";; main) SES=${SES:-ntl-v14h4}; NBS="main main_s";; *) echo "MODE는 p0 또는 main"; exit 1;; esac
S=${S:-$D/work_$MODE}; mkdir -p $S
[ -n "$VM_START" ] || { echo "VM_START(VM을 잡은 유닉스 시각)가 필요합니다"; exit 1; }
for nb in $NBS; do [ -s $D/run/$nb.ipynb ] || { echo "실행 사본이 없습니다: $D/run/$nb.ipynb"; exit 1; }; done
POOL=$R/data/open-pool/ntl_open_pool.parquet
[ "$(md5sum $POOL | cut -c1-32)" = 10d1c13b5a9f9a8c3c2cf64a1d4508b8 ] || { echo "Open Pool md5가 고정판과 다릅니다: $POOL"; exit 1; }
O=$D; [ $MODE = p0 ] && O=$D/p0; mkdir -p $O $D/h4s
# 앞 VM에서 받은 로그는 지우지 않고 시각을 붙여 따로 남깁니다(fetcher가 새 VM의 같은 이름 로그로 덮기 전에).
for f in p0.log h4.log h4s.log chain.log gpu.log daemon.log; do [ -s $O/$f ] && cp $O/$f $O/${f%.log}.$(date +%s).prevvm.log; done
export SES S
source $T/up.sh
cd /tmp
q() { grep -v "version\|update\|silence\|^$"; }
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -8
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/data/name-that-llm/$f; done
up $R/analysis_v4/oof_v4.npz /content/run/oof_v4.npz
for nb in $NBS; do up $D/run/$nb.ipynb /content/run/$nb.ipynb; done
up $T/vm_daemon.py /content/run/vm_daemon.py; up $T/vm_chain.py /content/run/vm_chain.py; echo
echo -n "pool: "; up_big $POOL /content/data/open-pool/ntl_open_pool.parquet || exit 1
if [ $MODE = main ] && [ "${RESTORE:-1}" = 1 ]; then
  P=$D/ntl_mbert_v14h4
  if [ -s ${P}_stage1.pt ]; then echo -n "resume stage1: "; up_big ${P}_stage1.pt /content/out/ntl_mbert_v14h4_stage1.pt || exit 1
  elif [ -s ${P}_stage1_ckpt.pt ]; then echo -n "resume stage1 ckpt: "; up_big ${P}_stage1_ckpt.pt /content/out/ntl_mbert_v14h4_stage1_ckpt.pt || exit 1; fi
  for f in ntl_mbert_v14h4_full.pt ntl_mbert_v14h4_fold0.pt ntl_mbert_v14h4_fold1.pt ntl_mbert_v14h4_fold2.pt ntl_mbert_v14h4_fold3.pt ntl_mbert_v14h4_fold4.pt; do
    [ -s $D/$f ] && { echo -n "resume $f: "; up_big $D/$f /content/out/$f || exit 1; }; done
  for f in probe.json ntl_mbert_v14h4_oof_partial.npz mbert_curve_v14h4.csv; do [ -s $D/$f ] && { echo -n "resume $f: "; up $D/$f /content/out/$f; echo; }; done
  for f in ntl_mbert_v14h4s_oof_partial.npz mbert_curve_v14h4s.csv; do [ -s $D/h4s/$f ] && { echo -n "resume h4s $f: "; up $D/h4s/$f /content/out/$f; echo; }; done
fi
echo "import subprocess; subprocess.Popen('cd /content/run && MODE=$MODE nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$1" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env MODE=$MODE --env RUN_H4S=${RUN_H4S:-1} --timeout 180 2>&1 | q | tail -2
date
