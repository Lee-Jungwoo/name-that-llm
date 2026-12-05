#!/bin/bash
# 새 VM에 입력(과 이어 할 파일)을 올리고 vm_chain.py를 시작합니다. (v15-R13: analysis_v15/R8_xenc_clean/colab/bootstrap.sh를 복사해 저장 위치 out/v15/R13·세션 이름·실행 사본·가중치 이름(seed 42, 2 epoch)만 고침. R13: STOP_H 기본 3.7, 학습 전 점수는 R8 것을 올림, 이어 하기 파일·곡선을 되돌림. 대리 목록은 R8이 만든 out/v15/R8/inputs/를 읽기만 함)
# 사용: REPO=<저장소> VM_START=<VM을 잡은 유닉스 시각> [MODE=clean|px] [STOP_H=…] [S=<작업 폴더>] [RESTORE=1] bootstrap.sh [nolaunch]
#   MODE=clean(기본): 학습 실행. 세션 ntl-v15r13, STOP_H 기본 3.7. 실행 사본 $REPO/out/v15/R13/run/clean_ep2.ipynb (colab/make_deb_run.py all로 만든 것).
#   MODE=px         : 추론만(둘째 실행). 세션 ntl-v15r13p, STOP_H 기본 0.6. 학습을 마친 가중치 out/v15/R13/weights/xenc_clean_ep2_seed42.pt를 올려 대리 순서쌍만 순전파(vm_px.py).
# 올리는 입력(모두 읽기만): 대회 파일, v11 데이터셋의 ntl_deb_base(config·토크나이저), 실행 사본, 대리 6,295행 sha1 목록·본문·순서쌍 목록(out/v15/R8/inputs/r8_*.parquet)
#   MODE=clean은 더해서: analysis_v4/oof_v4.npz(fold), analysis_v10/oof_v10.npz(T1), Stage 1b 가중치 out/v11/H4/ntl_deb_v11h4_stage1.pt(md5 7e8c71a2…),
#     짝 파일 4개 + 3자 짝 파일 data/aug_pairs/matched_v14/, out/v14/H22/inputs/glm53_low_texts_pool.parquet, out/v14/H22/s2/needed_pairs.parquet. Open Pool은 올리지 않습니다.
#   MODE=clean: 학습 전 점수 npz는 늘 올립니다(서버에 R13 것이 없으면 R8 것, md5 34e1e28d…).
#   MODE=clean RESTORE=1(기본)이고 서버에 학습을 마친 가중치가 있으면 /content/out으로 되돌려 놓습니다(학습을 건너뜀).
#     학습 끝 가중치가 없고 epoch 1 끝 이어 하기 파일 out/v15/R13/weights/xenc_clean_ep2resume_seed42.pt가 있으면 그것과 곡선을 올려 epoch 2부터 학습합니다.
# out/v15/R13 밖에는 쓰지 않습니다. out/v15/R8/inputs(대리 목록), out/v14/H22(입력 2개), out/v11/H4, data/는 읽기만 합니다.
T=$(cd $(dirname $0) && pwd); R=${REPO:?REPO가 필요합니다}; MODE=${MODE:-clean}; D=$R/out/v15/R13; H=$R/out/v14/H22; I=$R/out/v15/R8/inputs
case $MODE in clean) SES=${SES:-ntl-v15r13}; STOP_H=${STOP_H:-3.7};; px) SES=${SES:-ntl-v15r13p}; STOP_H=${STOP_H:-0.6};; *) echo "MODE는 clean 또는 px"; exit 1;; esac
O=$D/$MODE; S=${S:-$D/work_$MODE}; mkdir -p $S $O $D/weights
[ -n "$VM_START" ] || { echo "VM_START(VM을 잡은 유닉스 시각)가 필요합니다"; exit 1; }
[ -s $D/run/clean_ep2.ipynb ] || { echo "실행 사본이 없습니다: $D/run/clean_ep2.ipynb"; exit 1; }
B=$R/out/v11/H4/kaggle_ds/ntl_deb_base
for f in config.json tokenizer.json tokenizer_config.json; do [ -s $B/$f ] || { echo "없음: $B/$f"; exit 1; }; done
for f in r8_cand_sha1.parquet r8_px_texts.parquet; do [ -s $I/$f ] || { echo "없음: $I/$f"; exit 1; }; done
PX=$(ls $I/r8_px_*.parquet | grep -v r8_px_texts.parquet); [ -n "$PX" ] || { echo "순서쌍 목록 r8_px_<이름>.parquet이 없습니다: $I"; exit 1; }
WX=$D/weights/xenc_clean_ep2_seed42.pt
if [ $MODE = clean ]; then
  W=$R/out/v11/H4/ntl_deb_v11h4_stage1.pt
  [ "$(md5sum $W | cut -c1-32)" = 7e8c71a25a23d3d0ec04957bab563d6c ] || { echo "Stage 1b 가중치 md5가 다릅니다: $W"; exit 1; }
  PF="pair_gemini37_38_matched_clean.parquet pair_glm53_flash_matched_clean.parquet pair_fable_glm53_matched_clean.parquet pair_fable_glm53flash_matched_clean.parquet triples_fable_glm53_flash_v14.parquet"
  for f in $PF; do [ -s $R/data/aug_pairs/matched_v14/$f ] || { echo "없음: 짝 파일 $f"; exit 1; }; done
  LOW=$H/inputs/glm53_low_texts_pool.parquet; NP=$H/s2/needed_pairs.parquet
  for f in $LOW $NP $R/analysis_v4/oof_v4.npz $R/analysis_v10/oof_v10.npz; do [ -s $f ] || { echo "없음: $f"; exit 1; }; done
else
  [ -s $WX ] || { echo "학습을 마친 가중치가 없습니다: $WX"; exit 1; }
fi
# 앞 VM에서 받은 로그는 지우지 않고 시각을 붙여 따로 남깁니다(fetcher가 새 VM의 같은 이름 로그로 덮기 전에).
for f in $MODE.log chain.log gpu.log daemon.log times_clean_ep2.json; do [ -s $O/$f ] && cp $O/$f $O/${f%.*}.$(date +%s).prevvm.${f##*.}; done
export SES S
source $T/up.sh
cd /tmp
q() { grep -v "version\|update\|silence\|^$"; }
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -8
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/data/name-that-llm/$f; done
for f in config.json tokenizer.json tokenizer_config.json; do up $B/$f /content/data/ntl_deb_base/$f; done
up $I/r8_cand_sha1.parquet /content/data/h22/r8_cand_sha1.parquet
up $I/r8_px_texts.parquet /content/data/h22/r8_px_texts.parquet
for f in $PX; do up $f /content/data/h22/$(basename $f); echo -n "($(basename $f)) "; done
up $D/run/clean_ep2.ipynb /content/run/clean_ep2.ipynb
up $T/vm_daemon.py /content/run/vm_daemon.py; up $T/vm_chain.py /content/run/vm_chain.py; up $T/vm_px.py /content/run/vm_px.py; echo
if [ $MODE = clean ]; then
  up $R/analysis_v4/oof_v4.npz /content/run/oof_v4.npz
  up $R/analysis_v10/oof_v10.npz /content/data/h22/oof_v10.npz
  up $NP /content/data/h22/needed_pairs.parquet
  up $LOW /content/data/aug_pairs/glm53_low_texts_pool.parquet; echo
  for f in $PF; do echo -n "pairs $f: "; up_big $R/data/aug_pairs/matched_v14/$f /content/data/aug_pairs/$f || exit 1; done
  echo -n "stage1b: "; up_big $W /content/data/deb-init/ntl_deb_v11h4_stage1.pt || exit 1
  # v15-R13: 학습 전 점수는 seed·epoch와 무관(R8·R11 npz md5 같음 34e1e28d…) -> 서버에 R13 것이 없으면 R8 것을 올려 학습 전 추론(약 8분)을 건너뜀
  S1H=$O/h22_s1h_clean_ep2.npz; [ -s $S1H ] || S1H=$R/out/v15/R8/clean/h22_s1h_clean.npz
  [ "$(md5sum $S1H | cut -c1-32)" = 34e1e28d6288fdf08ad746e2b2470936 ] || { echo "학습 전 점수 md5가 다릅니다: $S1H"; exit 1; }
  echo -n "s1h ($(basename $S1H)): "; up $S1H /content/out/h22_s1h_clean_ep2.npz; echo
  if [ "${RESTORE:-1}" = 1 ]; then
    [ -s $WX ] && { echo -n "resume weights(학습 끝): "; up_big $WX /content/out/xenc_clean_ep2_seed42.pt || exit 1; }
    WR=$D/weights/xenc_clean_ep2resume_seed42.pt
    if [ ! -s $WX ] && [ -s $WR ]; then  # v15-R13: epoch 1 끝 이어 하기 파일(약 5.2GB)과 곡선을 되돌려 epoch 2부터
      echo "import os; open('/content/run/RESTORED_RESUME', 'w').write('1'); print('marker')" | (cd /tmp && timeout 60 $C exec -s $SES --timeout 40 2>&1) | grep -c marker
      echo -n "resume ckpt(epoch 1 끝): "; up_big $WR /content/out/xenc_clean_ep2resume_seed42.pt || exit 1
      [ -s $O/curve_clean_ep2.csv ] && { echo -n "curve: "; up $O/curve_clean_ep2.csv /content/out/curve_clean_ep2.csv; echo; }
    fi
  fi
else
  # 추론만: 가중치는 입력 폴더에 둡니다(/content/out에 두면 vm_daemon이 조각 스냅샷을 만들어 fetcher가 다시 받음)
  echo -n "xenc weights: "; up_big $WX /content/data/r8w/xenc_clean_ep2_seed42.pt || exit 1
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$1" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env MODE=$MODE --env STOP_H=$STOP_H --timeout 180 2>&1 | q | tail -2
date
