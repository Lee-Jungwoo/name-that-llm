#!/bin/bash
# 새 VM에 입력(과 이어 할 파일)을 올리고 vm_chain.py를 시작합니다. (v15-R14: R11 사본에서 이름만 다시 고침. 원 설명: analysis_v15/R8_xenc_clean/colab/bootstrap.sh를 복사해 저장 위치 out/v15/R14·세션 이름·실행 사본·가중치 이름만 고침. 대리 목록은 R8이 만든 out/v15/R8/inputs/를 읽기만 함)
# 사용: REPO=<저장소> VM_START=<VM을 잡은 유닉스 시각> [MODE=clean|px] [STOP_H=…] [S=<작업 폴더>] [RESTORE=1] bootstrap.sh [nolaunch]
#   MODE=clean(기본): 학습 실행. 세션 ntl-v15r14, STOP_H 기본 3.7. 실행 사본 $REPO/out/v15/R14/run/pairs7.ipynb (colab/make_deb_run.py all로 만든 것).
#   MODE=px         : 추론만(둘째 실행). 세션 ntl-v15r14p, STOP_H 기본 0.6. 학습을 마친 가중치 out/v15/R14/weights/xenc_pairs7_seed42.pt를 올려 대리 순서쌍만 순전파(vm_px.py).
# 올리는 입력(모두 읽기만; v15-R14: + 새 쌍 짝 파일 3개·needed_pairs_r14·대리 새 순서쌍 목록 out/v15/R14/inputs/): 대회 파일, v11 데이터셋의 ntl_deb_base(config·토크나이저), 실행 사본, 대리 6,295행 sha1 목록·본문·순서쌍 목록(out/v15/R8/inputs/r8_*.parquet)
#   MODE=clean은 더해서: analysis_v4/oof_v4.npz(fold), analysis_v10/oof_v10.npz(T1), Stage 1b 가중치 out/v11/H4/ntl_deb_v11h4_stage1.pt(md5 7e8c71a2…),
#     짝 파일 4개 + 3자 짝 파일 data/aug_pairs/matched_v14/, out/v14/H22/inputs/glm53_low_texts_pool.parquet, out/v14/H22/s2/needed_pairs.parquet. Open Pool은 올리지 않습니다.
#   MODE=clean RESTORE=1(기본)이고 서버에 학습을 마친 가중치·학습 전 점수가 있으면 /content/out으로 되돌려 놓습니다(학습·학습 전 추론을 건너뜀).
# out/v15/R14 밖에는 쓰지 않습니다. out/v15/R8/inputs(대리 목록), out/v14/H22(입력 2개), out/v11/H4, data/는 읽기만 합니다.
T=$(cd $(dirname $0) && pwd); R=${REPO:?REPO가 필요합니다}; MODE=${MODE:-clean}; D=$R/out/v15/R14; H=$R/out/v14/H22; I=$R/out/v15/R8/inputs; I14=$R/out/v15/R14/inputs
case $MODE in clean) SES=${SES:-ntl-v15r14}; STOP_H=${STOP_H:-3.7};; px) SES=${SES:-ntl-v15r14p}; STOP_H=${STOP_H:-0.6};; *) echo "MODE는 clean 또는 px"; exit 1;; esac
O=$D/$MODE; S=${S:-$D/work_$MODE}; mkdir -p $S $O $D/weights
[ -n "$VM_START" ] || { echo "VM_START(VM을 잡은 유닉스 시각)가 필요합니다"; exit 1; }
[ -s $D/run/pairs7.ipynb ] || { echo "실행 사본이 없습니다: $D/run/pairs7.ipynb"; exit 1; }
B=$R/out/v11/H4/kaggle_ds/ntl_deb_base
for f in config.json tokenizer.json tokenizer_config.json; do [ -s $B/$f ] || { echo "없음: $B/$f"; exit 1; }; done
for f in r8_cand_sha1.parquet r8_px_texts.parquet; do [ -s $I/$f ] || { echo "없음: $I/$f"; exit 1; }; done
PX="$(ls $I/r8_px_*.parquet | grep -v r8_px_texts.parquet) $I14/r8_px_r14new.parquet"; [ -n "$PX" ] || { echo "순서쌍 목록 r8_px_<이름>.parquet이 없습니다: $I"; exit 1; }
WX=$D/weights/xenc_pairs7_seed42.pt
if [ $MODE = clean ]; then
  W=$R/out/v11/H4/ntl_deb_v11h4_stage1.pt
  [ "$(md5sum $W | cut -c1-32)" = 7e8c71a25a23d3d0ec04957bab563d6c ] || { echo "Stage 1b 가중치 md5가 다릅니다: $W"; exit 1; }
  PF="pair_gemini37_38_matched_clean.parquet pair_glm53_flash_matched_clean.parquet pair_fable_glm53_matched_clean.parquet pair_fable_glm53flash_matched_clean.parquet triples_fable_glm53_flash_v14.parquet"
  for f in $PF; do [ -s $R/data/aug_pairs/matched_v14/$f ] || { echo "없음: 짝 파일 $f"; exit 1; }; done
  PF14="r14_pair_lusol.parquet r14_pair_g55k3.parquet r14_pair_solte.parquet"   # v15-R14: 새 쌍 짝 파일 (prep_r14.py)
  for f in $PF14; do [ -s $I14/$f ] || { echo "없음: 새 쌍 짝 파일 $f"; exit 1; }; done
  LOW=$H/inputs/glm53_low_texts_pool.parquet; NP=$I14/needed_pairs_r14.parquet
  for f in $LOW $NP $R/analysis_v4/oof_v4.npz $R/analysis_v10/oof_v10.npz; do [ -s $f ] || { echo "없음: $f"; exit 1; }; done
else
  [ -s $WX ] || { echo "학습을 마친 가중치가 없습니다: $WX"; exit 1; }
fi
# 앞 VM에서 받은 로그는 지우지 않고 시각을 붙여 따로 남깁니다(fetcher가 새 VM의 같은 이름 로그로 덮기 전에).
for f in $MODE.log chain.log gpu.log daemon.log times_pairs7.json; do [ -s $O/$f ] && cp $O/$f $O/${f%.*}.$(date +%s).prevvm.${f##*.}; done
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
up $D/run/pairs7.ipynb /content/run/pairs7.ipynb
up $T/vm_daemon.py /content/run/vm_daemon.py; up $T/vm_chain.py /content/run/vm_chain.py; up $T/vm_px.py /content/run/vm_px.py; echo
if [ $MODE = clean ]; then
  up $R/analysis_v4/oof_v4.npz /content/run/oof_v4.npz
  up $R/analysis_v10/oof_v10.npz /content/data/h22/oof_v10.npz
  up $NP /content/data/h22/needed_pairs_r14.parquet
  up $LOW /content/data/aug_pairs/glm53_low_texts_pool.parquet; echo
  for f in $PF; do echo -n "pairs $f: "; up_big $R/data/aug_pairs/matched_v14/$f /content/data/aug_pairs/$f || exit 1; done
  for f in $PF14; do echo -n "pairs $f: "; up_big $I14/$f /content/data/aug_pairs/$f || exit 1; done
  echo -n "stage1b: "; up_big $W /content/data/deb-init/ntl_deb_v11h4_stage1.pt || exit 1
  if [ "${RESTORE:-1}" = 1 ]; then
    [ -s $WX ] && { echo -n "resume weights: "; up_big $WX /content/out/xenc_pairs7_seed42.pt || exit 1; }
    [ -s $O/h22_s1h_pairs7.npz ] && { echo -n "resume s1h: "; up $O/h22_s1h_pairs7.npz /content/out/h22_s1h_pairs7.npz; echo; }
  fi
else
  # 추론만: 가중치는 입력 폴더에 둡니다(/content/out에 두면 vm_daemon이 조각 스냅샷을 만들어 fetcher가 다시 받음)
  echo -n "xenc weights: "; up_big $WX /content/data/r8w/xenc_pairs7_seed42.pt || exit 1
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$1" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env MODE=$MODE --env STOP_H=$STOP_H --timeout 180 2>&1 | q | tail -2
date
