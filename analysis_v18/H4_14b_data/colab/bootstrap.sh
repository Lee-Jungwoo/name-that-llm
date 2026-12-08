#!/bin/bash
# v18-H4 Colab 이어 하기 (v18-H9 colab/bootstrap.sh 복사, MODE main만, 산출 out/v18/H4, 세션 ntl-v18h4): 새 VM에 입력을 올리고 체인(vm_chain.py)을 시작합니다.
# - 실행 사본은 여기서 다시 만들어(make_h4v18c_run.py <- train_h4v18.py md5 20360d93…) 저장소의 analysis_v18/H4_14b_data/train_h4v18c_run.py와 같은지 봅니다.
# - VM에 저장소 모양 폴더 /content/repo를 만들고 올리는 입력(모두 읽기만): 대회 train·test·sample_submission, analysis_v4/oof_v4.npz, analysis_v10/oof_v10.npz,
#   풀 D out/v18/H4/h4v18_stage1_pool.parquet(md5 a489cd39…, Stage 1 가중치가 아직 없을 때만), 대리 행 파일 2개(T3 본문 겹침 0 확인, 설계 3.3절).
#   베이스는 VM이 Hugging Face에서 받습니다(vm_get_base.py, 공식 원본 revision 0b0bd373).
# - 이어 하기: out/v18/H4/run_main/의 Stage 1 가중치(없으면 체크포인트), probe.json(PC 첫 실행 것, 다시 재지 않음), 곡선 jsonl, Stage-1만 로짓, fold 가중치·조각,
#   out/v18/H4/h4v18_gpu_main.json을 VM의 같은 자리로. VM 1에는 PC 체크포인트(10,802/17,185스텝, md5 32d74760…)가 올라갑니다.
# - 첫 실행에서 PC 파일(체크포인트·곡선·gpu json)을 out/v18/H4/pc_backup/에 한 번 복사해 둡니다(fetcher가 VM 판으로 덮어쓰므로).
# - 앞 VM의 로그는 out/v18/H4/vmlogs/<이름>_vm<N>.log로 옮겨 둡니다(새 VM의 로그가 덮어쓰지 않게).
# - NTL_CFG는 쓰지 않습니다(늘 {}).
# 사용: REPO=<저장소> S=<작업 폴더(out/v18/H4/work)> VM_START=<GPU를 잡은 유닉스 시각> [STOP_H=2.0] [SES=ntl-v18h4] bootstrap.sh main [nolaunch]
set -o pipefail
T=$(cd $(dirname $0) && pwd); R=$REPO; C=~/.local/bin/colab; SES=${SES:-ntl-v18h4}; MODE=$1; D=$R/out/v18/H4; TAG=v18h4
[ "$MODE" = main ] || { echo "사용: REPO=.. S=.. VM_START=.. bootstrap.sh main [nolaunch]"; exit 1; }
[ -n "$R" ] && [ -n "$S" ] || { echo "REPO, S가 필요합니다"; exit 1; }
[ -z "$NTL_CFG" ] || [ "$NTL_CFG" = "{}" ] || { echo "v18-H4 이어 하기는 NTL_CFG를 쓰지 않습니다(probe.json 그대로)"; exit 1; }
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
POOL=$D/h4v18_stage1_pool.parquet
W=$D/run_$MODE; V=/content/repo/out/v18/H4/run_$MODE
mkdir -p $S/run $D/vmlogs $W
$R/.venv/bin/python $T/../make_h4v18c_run.py $T/../train_h4v18.py $S/run/train_h4v18c_run.py || exit 1
cmp -s $S/run/train_h4v18c_run.py $T/../train_h4v18c_run.py || { echo "저장소의 train_h4v18c_run.py와 지금 만든 사본이 다릅니다"; exit 1; }
md5sum $S/run/train_h4v18c_run.py
# PC 파일 한 번 복사 (지우지 않음, 판정 입력 뒤 체크포인트와 함께 정리)
if [ ! -d $D/pc_backup ]; then
  [ "$(md5sum < $W/ntl_lora_${TAG}_stage1_ckpt.pt | cut -c1-32)" = 32d747608853b335ec9f31fbd4cebd27 ] || { echo "PC 체크포인트 md5가 다릅니다(첫 VM 전)"; exit 1; }
  mkdir -p $D/pc_backup && cp -p $W/ntl_lora_${TAG}_stage1_ckpt.pt $W/ntl_lora_${TAG}_stage1_val.jsonl $W/probe.json $D/h4v18_gpu_main.json $D/pc_backup/ && echo "PC 파일 복사: $D/pc_backup/ $(ls $D/pc_backup | tr '\n' ' ')"
fi
[ "$(md5sum < $W/probe.json | cut -c1-32)" = 10c5f26fabff072a598990e1b4f363e5 ] || { echo "probe.json md5가 PC 것(10c5f26f…)과 다릅니다"; exit 1; }
# 앞 VM의 로그를 옮겨 둠 (VM 1에서는 옮길 것이 없음)
n=$(( $(ls $D/vmlogs/chain_vm*.log 2>/dev/null | wc -l) + 1 ))
if [ -s $D/vmlogs/chain.log ]; then
  [ -s $D/$MODE.log ] && mv $D/$MODE.log $D/vmlogs/${MODE}_vm$n.log
  for f in chain.log gpu.log daemon.log base.log; do [ -s $D/vmlogs/$f ] && mv $D/vmlogs/$f $D/vmlogs/${f%.log}_vm$n.log; done
  echo "앞 VM의 로그를 $D/vmlogs/*_vm$n.* 로 옮김"
fi
timeout 300 $C exec -s $SES -f $T/vm_setup.py --timeout 280 2>&1 | q | head -14
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/repo/data/name-that-llm/$f; done
up $R/analysis_v4/oof_v4.npz /content/repo/analysis_v4/oof_v4.npz; up $R/analysis_v10/oof_v10.npz /content/repo/analysis_v10/oof_v10.npz
up $R/out/v14/H41/proxy/h41_proxy.parquet /content/repo/out/v14/H41/proxy/h41_proxy.parquet; up $R/out/v15/R7/proxy/r7_proxy.parquet /content/repo/out/v15/R7/proxy/r7_proxy.parquet
up $S/run/train_h4v18c_run.py /content/repo/analysis_v18/H4_14b_data/train_h4v18c_run.py
for f in vm_daemon.py vm_chain.py vm_get_base.py; do up $T/$f /content/run/$f; done; echo
if [ -s $W/ntl_lora_${TAG}_stage1.pt ]; then fs=$W/ntl_lora_${TAG}_stage1.pt; else
  fs=$W/ntl_lora_${TAG}_stage1_ckpt.pt
  [ "$(md5sum < $POOL | cut -c1-32)" = a489cd3999c571696dd9f0e0e7344757 ] || { echo "풀 D md5가 다릅니다: $POOL"; exit 1; }
  echo -n "풀 D: "; up_big $POOL /content/repo/out/v18/H4/h4v18_stage1_pool.parquet || exit 1
  $R/out/venv_torch/venv/bin/python -c "import torch; c = torch.load('$fs', map_location='cpu', weights_only=False); print('체크포인트', c['step'], '/', c['n_steps'], '스텝, epoch', c['epoch'], 'bi', c['bi'], 'loss', round(c['running'], 4), 'train_sec', round(c['train_sec']), 'batch', c['batch_size'], 'x', c['grad_accum'], 'frac', c['frac'])" 2>/dev/null
fi
for f in $fs $W/ntl_lora_${TAG}_fold*_s42.pt; do [ -s $f ] && { echo -n "resume $(basename $f): "; up_big $f $V/$(basename $f) || exit 1; }; done
for f in $W/probe.json $W/ntl_lora_${TAG}_stage1_val.jsonl $W/ntl_lora_${TAG}_stage1only_fold0.npz $W/ntl_lora_${TAG}_oof_fold*_s42.npz $D/h4v18_gpu_$MODE.json; do
  [ -s $f ] || continue
  if [ $f = $D/h4v18_gpu_$MODE.json ]; then dst=/content/repo/out/v18/H4/$(basename $f); else dst=$V/$(basename $f); fi
  echo -n "resume $(basename $f) ($(md5sum < $f | cut -c1-8)): "; up $f $dst; echo
done
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
echo "import subprocess; print(subprocess.run('find /content/repo -type f | sort | xargs ls -l | cut -c24-', shell=True, capture_output=True, text=True).stdout[-3000:])" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -25
[ "$2" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env MODE=$MODE --env STOP_H=${STOP_H:-2.0} --timeout 180 2>&1 | q | tail -2
echo "VM_START $VM_START ($(date -d @$VM_START '+%F %T')), MODE $MODE, STOP_H ${STOP_H:-2.0}"; date
