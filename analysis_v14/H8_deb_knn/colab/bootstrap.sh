#!/bin/bash
# 새 VM에 입력(과 이어 할 풀 조각)을 올리고 vm_chain.py를 시작합니다. (v14-H8: analysis_v14/H4_modernbert/colab/bootstrap.sh에서 고침,
# Stage 1b 가중치 올리기는 analysis_v11/H4_deb_stage1_ep2/colab/bootstrap.sh의 시작 가중치 방식)
# 사용: REPO=<저장소> VM_START=<VM을 잡은 유닉스 시각> [S=<작업 폴더>] [RESTORE=0] bootstrap.sh [nolaunch]
#   세션 이름 기본값 ntl-v14h8. S 기본값 $REPO/out/v14/H8/work. 실행 사본: $REPO/out/v14/H8/run/emb.ipynb (colab/make_deb_run.py all로 만든 것)
# 올리는 입력: 대회 파일, analysis_v4/oof_v4.npz(fold), Open Pool 11/18 고정판(md5 10d1c13b…), v11 데이터셋의 ntl_deb_base(config·토크나이저),
# Stage 1b 가중치 out/v11/H4/ntl_deb_v11h4_stage1.pt(md5 7e8c71a2…, 읽기만) -> /content/data/deb-init/.
# RESTORE=1(기본)이면 out/v14/H8/emb에 받아 둔 풀 조각(part_XX.npz, part_XX.partial.npz)을 /content/out으로 되돌려 놓습니다.
# out/v14/H8 밖에는 쓰지 않습니다.
T=$(cd $(dirname $0) && pwd); R=${REPO:?REPO가 필요합니다}; D=$R/out/v14/H8; O=$D/emb
SES=${SES:-ntl-v14h8}; S=${S:-$D/work}; mkdir -p $S $O
[ -n "$VM_START" ] || { echo "VM_START(VM을 잡은 유닉스 시각)가 필요합니다"; exit 1; }
[ -s $D/run/emb.ipynb ] || { echo "실행 사본이 없습니다: $D/run/emb.ipynb"; exit 1; }
POOL=$R/data/open-pool/ntl_open_pool.parquet
[ "$(md5sum $POOL | cut -c1-32)" = 10d1c13b5a9f9a8c3c2cf64a1d4508b8 ] || { echo "Open Pool md5가 고정판과 다릅니다: $POOL"; exit 1; }
W=$R/out/v11/H4/ntl_deb_v11h4_stage1.pt
[ "$(md5sum $W | cut -c1-32)" = 7e8c71a25a23d3d0ec04957bab563d6c ] || { echo "Stage 1b 가중치 md5가 다릅니다: $W"; exit 1; }
B=$R/out/v11/H4/kaggle_ds/ntl_deb_base
for f in config.json tokenizer.json tokenizer_config.json; do [ -s $B/$f ] || { echo "없음: $B/$f"; exit 1; }; done
# 앞 VM에서 받은 로그는 지우지 않고 시각을 붙여 따로 남깁니다(fetcher가 새 VM의 같은 이름 로그로 덮기 전에).
for f in emb.log chain.log gpu.log daemon.log; do [ -s $O/$f ] && cp $O/$f $O/${f%.log}.$(date +%s).prevvm.log; done
export SES S
source $T/up.sh
cd /tmp
q() { grep -v "version\|update\|silence\|^$"; }
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -8
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/data/name-that-llm/$f; done
for f in config.json tokenizer.json tokenizer_config.json; do up $B/$f /content/data/ntl_deb_base/$f; done
up $R/analysis_v4/oof_v4.npz /content/run/oof_v4.npz
up $D/run/emb.ipynb /content/run/emb.ipynb
up $T/vm_daemon.py /content/run/vm_daemon.py; up $T/vm_chain.py /content/run/vm_chain.py; echo
echo -n "pool: "; up_big $POOL /content/data/open-pool/ntl_open_pool.parquet || exit 1
echo -n "stage1b: "; up_big $W /content/data/deb-init/ntl_deb_v11h4_stage1.pt || exit 1
if [ "${RESTORE:-1}" = 1 ]; then
  for f in $(ls $O 2>/dev/null | grep -E '^part_[0-9]{2}(\.partial)?\.npz$'); do echo -n "resume $f: "; up_big $O/$f /content/out/$f || exit 1; done
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$1" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --timeout 180 2>&1 | q | tail -2
date
