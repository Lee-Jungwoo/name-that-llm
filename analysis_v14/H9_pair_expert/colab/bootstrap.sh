#!/bin/bash
# 새 VM에 입력(과 이어 할 파일)을 올리고 vm_chain.py를 시작합니다. (v14-H9: analysis_v14/H8_deb_knn/colab/bootstrap.sh에서 고침)
# 사용: REPO=<저장소> VM_START=<VM을 잡은 유닉스 시각> MODE=p0|main [STOP_H=2.8] [S=<작업 폴더>] [RESTORE=0] bootstrap.sh [nolaunch]
#   세션 이름 기본값: MODE=p0 -> ntl-v14h9p0, main -> ntl-v14h9. S 기본값 $REPO/out/v14/H9/work_<MODE>.
#   실행 사본: $REPO/out/v14/H9/run/<MODE>.ipynb (colab/make_deb_run.py all로 만든 것). 쌍: p0 = gem, main = glm,fg53,fgfl.
# 올리는 입력(모두 읽기만): 대회 파일, analysis_v4/oof_v4.npz(fold), v11 데이터셋의 ntl_deb_base(config·토크나이저),
#   Stage 1b 가중치 out/v11/H4/ntl_deb_v11h4_stage1.pt(md5 7e8c71a2…) -> /content/data/deb-init/, 그 MODE 쌍의 짝 파일 data/aug_pairs/matched_v14/ -> /content/data/aug_pairs/.
#   Open Pool은 올리지 않습니다.
# RESTORE=1(기본)이면 out/v14/H9/<MODE>에 받아 둔 끝난 쌍 OOF·부분 파일·곡선과, 끝나지 않은 쌍의 E1·전체 가중치(out/v14/H9/weights)를 /content/out으로 되돌려 놓습니다.
# out/v14/H9 밖에는 쓰지 않습니다.
T=$(cd $(dirname $0) && pwd); R=${REPO:?REPO가 필요합니다}; MODE=${MODE:-p0}; D=$R/out/v14/H9
case $MODE in p0) SES=${SES:-ntl-v14h9p0}; PAIRS="gem";; main) SES=${SES:-ntl-v14h9}; PAIRS="glm fg53 fgfl";; *) echo "MODE는 p0 또는 main"; exit 1;; esac
O=$D/$MODE; S=${S:-$D/work_$MODE}; mkdir -p $S $O $D/weights
[ -n "$VM_START" ] || { echo "VM_START(VM을 잡은 유닉스 시각)가 필요합니다"; exit 1; }
[ -s $D/run/$MODE.ipynb ] || { echo "실행 사본이 없습니다: $D/run/$MODE.ipynb"; exit 1; }
W=$R/out/v11/H4/ntl_deb_v11h4_stage1.pt
[ "$(md5sum $W | cut -c1-32)" = 7e8c71a25a23d3d0ec04957bab563d6c ] || { echo "Stage 1b 가중치 md5가 다릅니다: $W"; exit 1; }
B=$R/out/v11/H4/kaggle_ds/ntl_deb_base
for f in config.json tokenizer.json tokenizer_config.json; do [ -s $B/$f ] || { echo "없음: $B/$f"; exit 1; }; done
pfile() { case $1 in gem) echo pair_gemini37_38_matched_clean.parquet;; glm) echo pair_glm53_flash_matched_clean.parquet;;
  fg53) echo pair_fable_glm53_matched_clean.parquet;; fgfl) echo pair_fable_glm53flash_matched_clean.parquet;; esac; }
for p in $PAIRS; do [ -s $R/data/aug_pairs/matched_v14/$(pfile $p) ] || { echo "없음: 짝 파일 $(pfile $p)"; exit 1; }; done
# 앞 VM에서 받은 로그는 지우지 않고 시각을 붙여 따로 남깁니다(fetcher가 새 VM의 같은 이름 로그로 덮기 전에).
for f in $MODE.log chain.log gpu.log daemon.log times.json; do [ -s $O/$f ] && cp $O/$f $O/${f%.*}.$(date +%s).prevvm.${f##*.}; done
export SES S
source $T/up.sh
cd /tmp
q() { grep -v "version\|update\|silence\|^$"; }
timeout 100 $C exec -s $SES -f $T/vm_setup.py --timeout 90 2>&1 | q | head -8
for f in train.csv test.csv sample_submission.parquet; do up $R/data/name-that-llm/$f /content/data/name-that-llm/$f; done
for f in config.json tokenizer.json tokenizer_config.json; do up $B/$f /content/data/ntl_deb_base/$f; done
up $R/analysis_v4/oof_v4.npz /content/run/oof_v4.npz
up $D/run/$MODE.ipynb /content/run/$MODE.ipynb
up $T/vm_daemon.py /content/run/vm_daemon.py; up $T/vm_chain.py /content/run/vm_chain.py; echo
for p in $PAIRS; do echo -n "pairs $p: "; up_big $R/data/aug_pairs/matched_v14/$(pfile $p) /content/data/aug_pairs/$(pfile $p) || exit 1; done
echo -n "stage1b: "; up_big $W /content/data/deb-init/ntl_deb_v11h4_stage1.pt || exit 1
if [ "${RESTORE:-1}" = 1 ]; then
  for p in $PAIRS; do
    if [ -s $O/ntl_pairexp_v14h9_${p}_oof.npz ]; then echo -n "resume $p oof: "; up $O/ntl_pairexp_v14h9_${p}_oof.npz /content/out/ntl_pairexp_v14h9_${p}_oof.npz; echo; continue; fi
    if [ -s $D/weights/pairexp_${p}_e1.pt ]; then
      echo -n "resume $p e1: "; up_big $D/weights/pairexp_${p}_e1.pt /content/out/pairexp_${p}_e1.pt || exit 1
      [ -s $D/weights/pairexp_${p}_full.pt ] && { echo -n "resume $p full: "; up_big $D/weights/pairexp_${p}_full.pt /content/out/pairexp_${p}_full.pt || exit 1; }
      for f in h9_${p}_partial.npz curve_${p}.csv; do [ -s $O/$f ] && { echo -n "resume $f: "; up $O/$f /content/out/$f; echo; }; done
    fi
  done
fi
echo "import subprocess; subprocess.Popen('cd /content/run && nohup python vm_daemon.py > /content/out/daemon.log 2>&1 &', shell=True, start_new_session=True); print('daemon started')" | timeout 60 $C exec -s $SES --timeout 40 2>&1 | q | tail -1
[ "$1" = nolaunch ] || timeout 200 $C exec -s $SES -f $T/vm_launch.py --env VM_START=$VM_START --env MODE=$MODE --env STOP_H=${STOP_H:-2.8} --timeout 180 2>&1 | q | tail -2
date
