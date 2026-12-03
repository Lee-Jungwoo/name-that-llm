#!/bin/bash
# 새 VM에 입력을 올리고 vm_chain.py를 시작합니다. (v14-H37: analysis_v14/H22_pair_xenc/colab/bootstrap.sh에서 고침)
# 사용: REPO=<저장소> VM_START=<VM을 잡은 유닉스 시각> MODE=p0|main [STOP_H=2.75] [ARGS="<군 ...> --folds 1,2"] [S=<작업 폴더>] bootstrap.sh [nolaunch]
#   세션 이름 기본값 ntl-v14h37 (SES로 바꿈). S 기본값 $REPO/out/v14/H37/work_<MODE>.
# 올리는 것(모두 읽기만): 대회 파일 3개, analysis_v4/oof_v4.npz(fold), out/v11/H4/ntl_deb_v11h4_oof.npz(ids·y·fold 대조),
#   v11 데이터셋의 ntl_deb_base(config·토크나이저), Stage 1b 가중치 out/v11/H4/ntl_deb_v11h4_stage1.pt(md5 7e8c71a2…) -> /content/data/deb-init/,
#   코드 analysis_v14/H37_xp_supcon/h37_gpu.py, 노트북 셀 JSON(name_that_llm_v11_H4.ipynb에서 h37_gpu.py cells로 만든 것). Open Pool은 올리지 않습니다.
# out/v14/H37 밖에는 쓰지 않습니다.
T=$(cd $(dirname $0) && pwd); R=${REPO:?REPO가 필요합니다}; MODE=${MODE:-p0}; D=$R/out/v14/H37; SES=${SES:-ntl-v14h37}
case $MODE in p0|main) ;; *) echo "MODE는 p0 또는 main"; exit 1;; esac
O=$D/$MODE; S=${S:-$D/work_$MODE}; mkdir -p $S $O $D/run
[ -n "$VM_START" ] || { echo "VM_START(VM을 잡은 유닉스 시각)가 필요합니다"; exit 1; }
W=$R/out/v11/H4/ntl_deb_v11h4_stage1.pt
[ "$(md5sum $W | cut -c1-32)" = 7e8c71a25a23d3d0ec04957bab563d6c ] || { echo "Stage 1b 가중치 md5가 다릅니다: $W"; exit 1; }
B=$R/out/v11/H4/kaggle_ds/ntl_deb_base
for f in config.json tokenizer.json tokenizer_config.json; do [ -s $B/$f ] || { echo "없음: $B/$f"; exit 1; }; done
for f in $R/analysis_v4/oof_v4.npz $R/out/v11/H4/ntl_deb_v11h4_oof.npz $T/../h37_gpu.py; do [ -s $f ] || { echo "없음: $f"; exit 1; }; done
$R/.venv/bin/python -I $T/../h37_gpu.py cells $D/run/h37_cells.json || { echo "셀 JSON을 만들지 못함"; exit 1; }
# 앞 VM에서 받은 로그는 지우지 않고 시각을 붙여 따로 남깁니다(fetcher가 새 VM의 같은 이름 로그로 덮기 전에).
for f in h37_gpu.log chain.log gpu.log daemon.log; do [ -s $O/$f ] && cp $O/$f $O/${f%.*}.$(date +%s).prevvm.${f##*.}; done
export SES S
source $T/up.sh
cd /tmp
q() { grep -v "version\|update\|silence\|^$"; }
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -8
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/data/name-that-llm/$f; done
for f in config.json tokenizer.json tokenizer_config.json; do up $B/$f /content/data/ntl_deb_base/$f; done
up $R/analysis_v4/oof_v4.npz /content/run/oof_v4.npz
up $R/out/v11/H4/ntl_deb_v11h4_oof.npz /content/run/ntl_deb_v11h4_oof.npz
up $D/run/h37_cells.json /content/run/h37_cells.json
up $T/../h37_gpu.py /content/run/h37_gpu.py
up $T/vm_daemon.py /content/run/vm_daemon.py; up $T/vm_chain.py /content/run/vm_chain.py; echo
echo -n "stage1b: "; up_big $W /content/data/deb-init/ntl_deb_v11h4_stage1.pt || exit 1
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
ARGS_ENC=$(echo "${ARGS:-}" | sed 's/ /,,/g')
[ "$1" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env MODE=$MODE --env STOP_H=${STOP_H:-2.75} ${ARGS_ENC:+--env ARGS=$ARGS_ENC} --timeout 180 2>&1 | q | tail -2
date
