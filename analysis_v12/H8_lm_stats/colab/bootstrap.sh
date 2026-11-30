#!/bin/bash
# 새 VM에 입력을 올리고 vm_run.py(lm_tokens.py 한 번: HF Qwen/Qwen3-4B-Base를 VM에서 받아 fp16으로 train 2,699개)를 시작합니다.
# (v12-H8, analysis_v12/H5_pair_rank/colab/bootstrap.sh에서 고침: 노트북·풀·시작 가중치 없음)
# 사용: REPO=<저장소> VM_START=<VM을 잡은 유닉스 시각> [S=<작업 폴더>] bootstrap.sh [nolaunch]
#   S 기본값 $REPO/out/v12/H8/work. 올리는 것: data/name-that-llm/train.csv, analysis_v12/H8_lm_stats/lm_tokens.py, vm_run.py, vm_daemon.py.
# out/v12/H8 밖에는 쓰지 않습니다.
T=$(cd $(dirname $0) && pwd); R=$REPO; SES=${SES:-ntl-v12h8}; D=$R/out/v12/H8; S=${S:-$D/work}
[ -n "$VM_START" ] || { echo "VM_START(VM을 잡은 유닉스 시각)가 필요합니다"; exit 1; }
mkdir -p $D $S/run $S/logs
# 앞 VM에서 받은 로그는 지우지 않고 시각을 붙여 따로 남깁니다(fetcher가 새 VM의 같은 이름 로그로 덮기 전에).
for f in colab_lm_tokens.log chain.log gpu.log; do [ -s $D/$f ] && cp $D/$f $D/${f%.log}.$(date +%s).prevvm.log; done
source $T/up.sh
cd /tmp
q() { grep -v "version\|update\|silence\|^$"; }
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -10
up $R/data/name-that-llm/train.csv /content/data/name-that-llm/train.csv
up $R/analysis_v12/H8_lm_stats/lm_tokens.py /content/run/lm_tokens.py
up $T/vm_daemon.py /content/run/vm_daemon.py; up $T/vm_run.py /content/run/vm_run.py; echo
echo "import subprocess; print('MD5', subprocess.run('md5sum /content/data/name-that-llm/train.csv /content/run/lm_tokens.py', shell=True, capture_output=True, text=True).stdout)" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -3
echo "local: $(md5sum $R/data/name-that-llm/train.csv $R/analysis_v12/H8_lm_stats/lm_tokens.py | cut -c1-32 | tr '\n' ' ')"
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$1" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --timeout 180 2>&1 | q | tail -2
date
