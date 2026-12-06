#!/bin/bash
# 실험 v16-H4(v15-H11 도구 복사, seed 1042): 새 VM에 입력을 올리고 체인(vm_chain.py)을 시작합니다. H8b colab_h8b/bootstrap.sh 복사(MODE main만, 산출 out/v16/H4, 세션 ntl-v16h4).
# - 실행 사본은 여기서 다시 만들어(H8 폴더의 make_h6c_run.py -> make_h8_run.py -> make_h8b_run.py, H11 폴더의 make_h11_run.py, 이 폴더의 make_h4_run.py)
#   저장소의 analysis_v16/H4_14b_l27_s1042/train_h4_run.py와 같은지 봅니다.
# - VM에 저장소 모양 폴더 /content/repo를 만들고 올리는 입력(모두 읽기만): 대회 train·test·sample_submission, Open Pool 고정판(md5 10d1c13b…),
#   analysis_v4/oof_v4.npz, analysis_v10/oof_v10.npz. 베이스는 VM이 Hugging Face에서 받습니다(vm_get_base.py). T3 행 md5(H3m)는 코드 안 값과 비교.
# - 이어 하기(RESTORE=1, 기본): out/v16/H4/run_main/의 Stage 1 가중치(없으면 체크포인트), probe.json, 곡선 jsonl, fold 가중치·조각,
#   out/v16/H4/h4_gpu_main.json을 VM의 같은 자리로. VM 1에는 아무것도 없으므로 처음부터 시작합니다.
#   앞 VM의 로그는 out/v16/H4/vmlogs/<이름>_vm<N>.log로 옮겨 둡니다(새 VM의 로그가 덮어쓰지 않게).
# - NTL_CFG(환경 변수, JSON)가 있으면 /content/run/ntl_cfg.json으로 올려 학습에 넘깁니다. H8 기본은 비움({}). stage1_frac은 첫 VM 탐침이 probe.json에 정합니다.
# 사용: REPO=<저장소> S=<작업 폴더(out/v16/H4/work)> VM_START=<GPU를 잡은 유닉스 시각> [STOP_H=3.7] [NTL_CFG='{...}'] bootstrap.sh main [nolaunch]
set -o pipefail
T=$(cd $(dirname $0) && pwd); R=$REPO; C=~/.local/bin/colab; SES=${SES:-ntl-v16h4}; MODE=$1; D=$R/out/v16/H4; TAG=v16h4
[ "$MODE" = main ] || { echo "사용: REPO=.. S=.. VM_START=.. bootstrap.sh main [nolaunch]"; exit 1; }
[ -n "$R" ] && [ -n "$S" ] || { echo "REPO, S가 필요합니다"; exit 1; }
VM_START=${VM_START:-$(date +%s)}
cd /tmp
q() { grep -v "version\|update\|silence\|^$"; }
up() { for t in 1 2 3; do $C upload -s $SES "$1" "$2" 2>&1 | grep -q Uploaded && { echo -n "1 "; return 0; }; sleep 2; done; echo -n "FAIL($1) "; return 1; }
up_big() { # <local file> <remote path>: 40MB 조각으로 올리고 VM에서 이어 붙인 뒤 md5 비교
  rm -rf $S/parts; mkdir -p $S/parts; (cd $S/parts && split -b 40M -d "$1" up.part.)
  for f in $S/parts/up.part.*; do up $f /content/up/$(basename $f) >/dev/null || { echo "FAIL upload part $f"; return 1; }; done
  vm=$(echo "import subprocess; print('MD5', subprocess.run('mkdir -p \$(dirname $2) && cat /content/up/up.part.* > $2 && rm /content/up/up.part.* && md5sum $2', shell=True, capture_output=True, text=True).stdout)" | timeout 150 $C exec -s $SES --timeout 140 2>&1 | grep MD5 | awk '{print $2}')
  loc=$(md5sum "$1" | cut -c1-32); rm -rf $S/parts
  if [ "$vm" = "$loc" ]; then echo "ok $(basename $1) $loc"; else echo "MD5 MISMATCH $(basename $1): vm=$vm local=$loc"; return 1; fi
}
POOL=$R/data/open-pool/ntl_open_pool.parquet
[ "$(md5sum $POOL | cut -c1-32)" = 10d1c13b5a9f9a8c3c2cf64a1d4508b8 ] || { echo "Open Pool md5가 다릅니다: $POOL"; exit 1; }
mkdir -p $S/run $D/vmlogs $D/run_$MODE
H8D=$R/analysis_v15/H8_14b_bf16   # H8·H8b 도구(읽기만)
$R/.venv/bin/python $H8D/make_h6c_run.py $H8D/pc_h6/train_h6.py $S/run/train_h6c_run.py || exit 1
$R/.venv/bin/python $H8D/make_h8_run.py $S/run/train_h6c_run.py $S/run/train_h8_run.py || exit 1
$R/.venv/bin/python $H8D/make_h8b_run.py $S/run/train_h8_run.py $S/run/train_h8b_run.py || exit 1
$R/.venv/bin/python $R/analysis_v15/H11_14b_lr1e4_50/make_h11_run.py $S/run/train_h8b_run.py $S/run/train_h11_run.py || exit 1   # v16-H4: H11 사본(읽기만)
$R/.venv/bin/python $T/../make_h4_run.py $S/run/train_h11_run.py $S/run/train_h4_run.py || exit 1
cmp -s $S/run/train_h4_run.py $T/../train_h4_run.py || { echo "저장소의 train_h4_run.py와 지금 만든 사본이 다릅니다"; exit 1; }
md5sum $S/run/train_h4_run.py
python3 -c "import json, os, sys; json.dump(json.loads(os.environ.get('NTL_CFG') or '{}'), open(sys.argv[1], 'w'))" $S/run/ntl_cfg.json || { echo "NTL_CFG가 JSON이 아닙니다"; exit 1; }
echo "NTL_CFG: $(cat $S/run/ntl_cfg.json)"
# 앞 VM의 로그를 옮겨 둠 (VM 1에서는 옮길 것이 없음)
n=$(( $(ls $D/vmlogs/chain_vm*.log 2>/dev/null | wc -l) + 1 ))
if [ -s $D/vmlogs/chain.log ]; then
  [ -s $D/$MODE.log ] && mv $D/$MODE.log $D/vmlogs/${MODE}_vm$n.log
  for f in chain.log gpu.log daemon.log base.log; do [ -s $D/vmlogs/$f ] && mv $D/vmlogs/$f $D/vmlogs/${f%.log}_vm$n.log; done
  echo "앞 VM의 로그를 $D/vmlogs/*_vm$n.* 로 옮김"
fi
timeout 300 $C exec -s $SES -f $T/vm_setup.py --timeout 280 2>&1 | q | head -12
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/repo/data/name-that-llm/$f; done
up $R/analysis_v4/oof_v4.npz /content/repo/analysis_v4/oof_v4.npz; up $R/analysis_v10/oof_v10.npz /content/repo/analysis_v10/oof_v10.npz
up $S/run/train_h4_run.py /content/repo/analysis_v16/H4_14b_l27_s1042/train_h4_run.py; up $S/run/ntl_cfg.json /content/run/ntl_cfg.json
for f in vm_daemon.py vm_chain.py vm_get_base.py; do up $T/$f /content/run/$f; done; echo
echo -n "open pool: "; up_big $POOL /content/repo/data/open-pool/ntl_open_pool.parquet || exit 1
if [ "${RESTORE:-1}" = 1 ]; then
  W=$D/run_$MODE; V=/content/repo/out/v16/H4/run_$MODE
  if [ -s $W/ntl_lora_${TAG}_stage1.pt ]; then fs=$W/ntl_lora_${TAG}_stage1.pt; else fs=$W/ntl_lora_${TAG}_stage1_ckpt.pt; fi
  [ -s $fs ] && [ $(basename $fs) = ntl_lora_${TAG}_stage1_ckpt.pt ] && \
    $R/out/v11/H4/smoke/venv/bin/python -c "import torch; c = torch.load('$fs', map_location='cpu', weights_only=False); print('체크포인트', c['step'], '/', c['n_steps'], '스텝, epoch', c['epoch'], 'bi', c['bi'], 'loss', round(c['running'], 4), 'train_sec', round(c['train_sec']), 'batch', c['batch_size'], 'x', c['grad_accum'])" 2>/dev/null
  for f in $fs $W/ntl_lora_${TAG}_fold*_s1042.pt; do [ -s $f ] && { echo -n "resume $(basename $f): "; up_big $f $V/$(basename $f) || exit 1; }; done
  for f in $W/probe.json $W/ntl_lora_${TAG}_stage1_val.jsonl $W/ntl_lora_${TAG}_stage1only_fold0.npz $W/ntl_lora_${TAG}_oof_fold*_s1042.npz $D/h4_gpu_$MODE.json; do
    [ -s $f ] || continue
    if [ $f = $D/h4_gpu_$MODE.json ]; then dst=/content/repo/out/v16/H4/$(basename $f); else dst=$V/$(basename $f); fi
    echo -n "resume $(basename $f) ($(md5sum < $f | cut -c1-8)): "; up $f $dst; echo
  done
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
echo "import subprocess; print(subprocess.run('find /content/repo -type f | sort | xargs ls -l | cut -c24-', shell=True, capture_output=True, text=True).stdout[-3000:])" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -25
[ "$2" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env MODE=$MODE --env STOP_H=${STOP_H:-3.7} --timeout 180 2>&1 | q | tail -2
echo "VM_START $VM_START ($(date -d @$VM_START '+%F %T')), MODE $MODE, STOP_H ${STOP_H:-3.7}"; date
