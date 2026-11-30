#!/bin/bash
# 새 VM에 입력(과 이어 할 파일)을 올리고 vm_chain.py(H5 실행 사본 하나: fold마다 C0 -> p_ref -> H5, 그다음 전체)를 시작합니다.
# (v12-H5, analysis_v12/H2_gpt_head/colab/bootstrap.sh에서 고침)
# 사용: REPO=<저장소> VM_START=<VM을 잡은 유닉스 시각> [S=<작업 폴더>] [RESTORE=0] bootstrap.sh [nolaunch]
#   S 기본값 $REPO/out/v12/H5/work. 실행 사본은 S/run/v12h5_deb.ipynb (make_deb_run.py로 만든 것).
# Open Pool은 서버의 고정판(md5 10d1c13b…, 준비 셀이 md5를 확인함. H5는 학습에 쓰지 않지만 준비 셀이 확인하므로 올림)을,
# 시작 가중치는 out/v11/H4/ntl_deb_v11h4_stage1.pt(H4 Stage 1b, md5 7e8c71a2…, 읽기만)를 /content/data/deb-init/에 올립니다.
# out/v12/H5에 받아 둔 부분 파일(C0 OOF, p_ref, H5 OOF), 완성 OOF, C0 test 로짓, H5 전체 모델, 곡선이 있으면 /content/out으로
# 되돌려 놓습니다(RESTORE=0이면 안 함). H5 fold 가중치는 서버로 받지 않으므로 되돌리지 않습니다. out/v11에는 쓰지 않습니다.
T=$(cd $(dirname $0) && pwd); R=$REPO; SES=${SES:-ntl-v12h5}; D=$R/out/v12/H5; S=${S:-$D/work}
[ -n "$VM_START" ] || { echo "VM_START(VM을 잡은 유닉스 시각)가 필요합니다"; exit 1; }
INIT=$R/out/v11/H4/ntl_deb_v11h4_stage1.pt; INIT_MD5=7e8c71a25a23d3d0ec04957bab563d6c
[ "$(md5sum $INIT | cut -c1-32)" = $INIT_MD5 ] || { echo "시작 가중치 md5가 다릅니다: $INIT"; exit 1; }
NB=v12h5_deb
[ -s $S/run/$NB.ipynb ] || { echo "실행 사본이 없습니다: $S/run/$NB.ipynb"; exit 1; }
mkdir -p $D
# 앞 VM에서 받은 로그는 지우지 않고 시각을 붙여 따로 남깁니다(fetcher가 새 VM의 같은 이름 로그로 덮기 전에).
for f in v12h5.log chain.log gpu.log daemon.log; do [ -s $D/$f ] && cp $D/$f $D/${f%.log}.$(date +%s).prevvm.log; done
source $T/up.sh
cd /tmp
q() { grep -v "version\|update\|silence\|^$"; }
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -8
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/data/name-that-llm/$f; done
up $R/analysis_v4/oof_v4.npz /content/run/oof_v4.npz
up $S/run/$NB.ipynb /content/run/$NB.ipynb
up $T/vm_daemon.py /content/run/vm_daemon.py; up $T/vm_chain.py /content/run/vm_chain.py; echo
echo -n "pool: "; up_big $R/data/open-pool/ntl_open_pool.parquet /content/data/open-pool/ntl_open_pool.parquet || exit 1
echo -n "init: "; up_big $INIT /content/data/deb-init/ntl_deb_v11h4_stage1.pt || exit 1
if [ "${RESTORE:-1}" = 1 ]; then
  [ -s $D/ntl_deb_v12h5_full.pt ] && { echo -n "resume full: "; up_big $D/ntl_deb_v12h5_full.pt /content/out/ntl_deb_v12h5_full.pt || exit 1; }
  for f in ntl_deb_v12h5c0_oof_partial.npz ntl_deb_v12h5_pref.npz ntl_deb_v12h5_oof_partial.npz ntl_deb_v12h5c0_oof.npz ntl_deb_v12h5_oof.npz \
           ntl_deb_v12h5c0_test.npy deb_curve_v12h5.csv; do
    [ -s $D/$f ] && { echo -n "resume $f: "; up $D/$f /content/out/$f; echo; }
  done
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$1" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --timeout 180 2>&1 | q | tail -2
date
