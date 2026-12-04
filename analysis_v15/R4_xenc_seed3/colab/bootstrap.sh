#!/bin/bash
# 새 VM에 입력(과 이어 할 파일)을 올리고 vm_chain.py를 시작합니다. (v15-R4: analysis_v14/H22_pair_xenc/colab/bootstrap.sh를 복사해 저장 위치·세션 이름·seed만 고침)
# 사용: REPO=<저장소> VM_START=<VM을 잡은 유닉스 시각> [MODE=s242|s342] [STOP_H=3.7] [S=<작업 폴더>] [RESTORE=1] bootstrap.sh [nolaunch]
#   세션 이름 기본값: MODE=s242 -> ntl-v15r4, s342 -> ntl-v15r4b (R3의 ntl-v15r3과 다름). S 기본값 $REPO/out/v15/R4/work_<MODE>.
#   실행 사본: $REPO/out/v15/R4/run/<MODE>.ipynb (colab/make_deb_run.py all로 만든 것).
# 올리는 입력(모두 읽기만): 대회 파일, analysis_v4/oof_v4.npz(fold), analysis_v10/oof_v10.npz(T1 ids·y), v11 데이터셋의 ntl_deb_base(config·토크나이저),
#   Stage 1b 가중치 out/v11/H4/ntl_deb_v11h4_stage1.pt(md5 7e8c71a2…) -> /content/data/deb-init/,
#   짝 파일 4개 + 3자 짝 파일 data/aug_pairs/matched_v14/, 풀의 glm-5.3 low 텍스트 out/v14/H22/inputs/glm53_low_texts_pool.parquet -> /content/data/aug_pairs/,
#   순서쌍 목록 out/v14/H22/s2/needed_pairs.parquet -> /content/data/h22/. Open Pool은 올리지 않습니다.
# RESTORE=1(기본)이면 out/v15/R4/weights/xenc_seed<seed>.pt(학습을 마친 가중치)와 out/v15/R4/<MODE>/h22_s1h_<MODE>.npz(학습 전 점수)를
#   /content/out으로 되돌려 놓습니다(학습·학습 전 추론을 건너뜀).
# out/v15/R4 밖에는 쓰지 않습니다. out/v14/H22(입력 2개), out/v11/H4, data/는 읽기만 합니다.
T=$(cd $(dirname $0) && pwd); R=${REPO:?REPO가 필요합니다}; MODE=${MODE:-s242}; D=$R/out/v15/R4; H=$R/out/v14/H22
case $MODE in s242) SES=${SES:-ntl-v15r4};; s342) SES=${SES:-ntl-v15r4b};; *) echo "MODE는 s242 또는 s342"; exit 1;; esac
SEED=${MODE#s}
O=$D/$MODE; S=${S:-$D/work_$MODE}; mkdir -p $S $O $D/weights
[ -n "$VM_START" ] || { echo "VM_START(VM을 잡은 유닉스 시각)가 필요합니다"; exit 1; }
[ -s $D/run/$MODE.ipynb ] || { echo "실행 사본이 없습니다: $D/run/$MODE.ipynb"; exit 1; }
W=$R/out/v11/H4/ntl_deb_v11h4_stage1.pt
[ "$(md5sum $W | cut -c1-32)" = 7e8c71a25a23d3d0ec04957bab563d6c ] || { echo "Stage 1b 가중치 md5가 다릅니다: $W"; exit 1; }
B=$R/out/v11/H4/kaggle_ds/ntl_deb_base
for f in config.json tokenizer.json tokenizer_config.json; do [ -s $B/$f ] || { echo "없음: $B/$f"; exit 1; }; done
PF="pair_gemini37_38_matched_clean.parquet pair_glm53_flash_matched_clean.parquet pair_fable_glm53_matched_clean.parquet pair_fable_glm53flash_matched_clean.parquet triples_fable_glm53_flash_v14.parquet"
for f in $PF; do [ -s $R/data/aug_pairs/matched_v14/$f ] || { echo "없음: 짝 파일 $f"; exit 1; }; done
LOW=$H/inputs/glm53_low_texts_pool.parquet; NP=$H/s2/needed_pairs.parquet
for f in $LOW $NP $R/analysis_v4/oof_v4.npz $R/analysis_v10/oof_v10.npz; do [ -s $f ] || { echo "없음: $f"; exit 1; }; done
# 앞 VM에서 받은 로그는 지우지 않고 시각을 붙여 따로 남깁니다(fetcher가 새 VM의 같은 이름 로그로 덮기 전에).
for f in $MODE.log chain.log gpu.log daemon.log times_$MODE.json; do [ -s $O/$f ] && cp $O/$f $O/${f%.*}.$(date +%s).prevvm.${f##*.}; done
export SES S
source $T/up.sh
cd /tmp
q() { grep -v "version\|update\|silence\|^$"; }
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -8
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/data/name-that-llm/$f; done
for f in config.json tokenizer.json tokenizer_config.json; do up $B/$f /content/data/ntl_deb_base/$f; done
up $R/analysis_v4/oof_v4.npz /content/run/oof_v4.npz
up $R/analysis_v10/oof_v10.npz /content/data/h22/oof_v10.npz
up $NP /content/data/h22/needed_pairs.parquet
up $LOW /content/data/aug_pairs/glm53_low_texts_pool.parquet
up $D/run/$MODE.ipynb /content/run/$MODE.ipynb
up $T/vm_daemon.py /content/run/vm_daemon.py; up $T/vm_chain.py /content/run/vm_chain.py; echo
for f in $PF; do echo -n "pairs $f: "; up_big $R/data/aug_pairs/matched_v14/$f /content/data/aug_pairs/$f || exit 1; done
echo -n "stage1b: "; up_big $W /content/data/deb-init/ntl_deb_v11h4_stage1.pt || exit 1
if [ "${RESTORE:-1}" = 1 ]; then
  [ -s $D/weights/xenc_seed$SEED.pt ] && { echo -n "resume weights: "; up_big $D/weights/xenc_seed$SEED.pt /content/out/xenc_seed$SEED.pt || exit 1; }
  [ -s $O/h22_s1h_$MODE.npz ] && { echo -n "resume s1h: "; up $O/h22_s1h_$MODE.npz /content/out/h22_s1h_$MODE.npz; echo; }
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$1" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env MODE=$MODE --env STOP_H=${STOP_H:-3.7} --timeout 180 2>&1 | q | tail -2
date
