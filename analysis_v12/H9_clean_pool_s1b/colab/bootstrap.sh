#!/bin/bash
# 새 VM에 입력(과 이어 할 파일)을 올리고 vm_chain.py(H9 -> 남은 VM 수명 ≥ 45분이면 H9r)를 시작합니다.
# (v12-H9: analysis_v11/H4_deb_stage1_ep2/colab/bootstrap.sh에서 고침)
# 사용: REPO=<저장소> VM_START=<VM을 잡은 유닉스 시각> [S=<작업 폴더>] [RUN_H9R=0] [RESTORE=0] bootstrap.sh [nolaunch]
#   S 기본값 $REPO/out/v12/H9/work. 실행 사본은 S/run/v12h9_deb.ipynb, S/run/v12h9r_deb.ipynb (make_deb_run.py로 만든 것).
# 올리는 입력: Open Pool 11/18 고정판(md5 10d1c13b…, 준비 셀이 확인. n-gram 등 다른 곳이 읽음), 시작 가중치 out/v10/ntl_deb_v10_stage1.pt
# (md5 5bd3cb4c…, 읽기만) -> /content/data/deb-init/, H9 Stage 1b 풀 out/v12/H9/ntl_pool_v12h9.parquet(md5는 pool_manifest.json)
# -> /content/data/deb-pool/. out/v12/H9에 받아 둔 H9 Stage 1b 가중치(없으면 체크포인트), 전체 학습 모델, fold OOF 부분 파일,
# 곡선과 out/v12/H9/h9r의 H9r 부분 파일·곡선이 있으면 /content/out으로 되돌려 놓습니다(RESTORE=0이면 안 함). out/v10·out/v11에는 쓰지 않습니다.
T=$(cd $(dirname $0) && pwd); R=$REPO; SES=${SES:-ntl-v12h9}; D=$R/out/v12/H9; S=${S:-$D/work}
[ -n "$VM_START" ] || { echo "VM_START(VM을 잡은 유닉스 시각)가 필요합니다"; exit 1; }
INIT=$R/out/v10/ntl_deb_v10_stage1.pt; INIT_MD5=5bd3cb4c0fcaeeb13d4a0e556e40e2a9
POOL9=$D/ntl_pool_v12h9.parquet; POOL9_MD5=$(python3 -c "import json; print(json.load(open('$D/pool_manifest.json'))['md5'])")
[ "$(md5sum $INIT | cut -c1-32)" = $INIT_MD5 ] || { echo "시작 가중치 md5가 다릅니다: $INIT"; exit 1; }
[ "$(md5sum $POOL9 | cut -c1-32)" = "$POOL9_MD5" ] || { echo "H9 풀 md5가 매니페스트($POOL9_MD5)와 다릅니다: $POOL9"; exit 1; }
for nb in v12h9_deb v12h9r_deb; do [ -s $S/run/$nb.ipynb ] || { echo "실행 사본이 없습니다: $S/run/$nb.ipynb"; exit 1; }; done
mkdir -p $D/h9r
# 앞 VM에서 받은 로그는 지우지 않고 시각을 붙여 따로 남깁니다(fetcher가 새 VM의 같은 이름 로그로 덮기 전에).
for f in v12h9.log v12h9r.log chain.log gpu.log daemon.log; do [ -s $D/$f ] && cp $D/$f $D/${f%.log}.$(date +%s).prevvm.log; done
source $T/up.sh
cd /tmp
q() { grep -v "version\|update\|silence\|^$"; }
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -8
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/data/name-that-llm/$f; done
up $R/analysis_v4/oof_v4.npz /content/run/oof_v4.npz
for nb in v12h9_deb v12h9r_deb; do up $S/run/$nb.ipynb /content/run/$nb.ipynb; done
up $T/vm_daemon.py /content/run/vm_daemon.py; up $T/vm_chain.py /content/run/vm_chain.py; echo
echo -n "pool: "; up_big $R/data/open-pool/ntl_open_pool.parquet /content/data/open-pool/ntl_open_pool.parquet || exit 1
echo -n "h9 pool: "; up_big $POOL9 /content/data/deb-pool/ntl_pool_v12h9.parquet || exit 1
echo -n "init: "; up_big $INIT /content/data/deb-init/ntl_deb_v10_stage1.pt || exit 1
if [ "${RESTORE:-1}" = 1 ]; then
  if [ -s $D/ntl_deb_v12h9_stage1.pt ]; then echo -n "resume stage1b: "; up_big $D/ntl_deb_v12h9_stage1.pt /content/out/ntl_deb_v12h9_stage1.pt || exit 1
  elif [ -s $D/ntl_deb_v12h9_stage1_ckpt.pt ]; then echo -n "resume stage1b ckpt: "; up_big $D/ntl_deb_v12h9_stage1_ckpt.pt /content/out/ntl_deb_v12h9_stage1_ckpt.pt || exit 1; fi
  [ -s $D/ntl_deb_v12h9_full.pt ] && { echo -n "resume full: "; up_big $D/ntl_deb_v12h9_full.pt /content/out/ntl_deb_v12h9_full.pt || exit 1; }
  for f in ntl_deb_v12h9_oof_partial.npz deb_curve_v12h9.csv; do [ -s $D/$f ] && { echo -n "resume $f: "; up $D/$f /content/out/$f; echo; }; done
  for f in ntl_deb_v12h9r_oof_partial.npz deb_curve_v12h9r.csv; do [ -s $D/h9r/$f ] && { echo -n "resume h9r $f: "; up $D/h9r/$f /content/out/$f; echo; }; done
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$1" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env RUN_H9R=${RUN_H9R:-1} --timeout 180 2>&1 | q | tail -2
date
