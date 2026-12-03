#!/bin/bash
# VM의 결과를 계속 받아 둡니다 (v14-H37: analysis_v14/H22_pair_xenc/colab/fetcher.sh에서 고침; 큰 가중치가 없어 조각 받기를 뺌).
# 받는 곳: out/v14/H37/<MODE>/ (p0 | main). 밖은 건드리지 않음.
# 받는 것: h37_gpu.log, chain.log, gpu.log, daemon.log, h37_fold0.npz, h37_train.json, deb_curve_v14h37.csv, h37_steps_v14h37.csv,
#          h37_<군>_f<k>.npz/json, h37_stage1b_f<k>.npz (모두 수 MB 이하)
# 사용: REPO=<저장소> MODE=p0|main [S=<작업 폴더>] fetcher.sh   (S/STOP_FETCH 파일이 생기면 끝남. S 기본값 $REPO/out/v14/H37/work_<MODE>)
C=~/.local/bin/colab; MODE=${MODE:-p0}; D=${REPO:?REPO가 필요합니다}/out/v14/H37; SES=${SES:-ntl-v14h37}
case $MODE in p0|main) ;; *) echo "MODE는 p0 또는 main"; exit 1;; esac
O=$D/$MODE; S=${S:-$D/work_$MODE}
mkdir -p $O $O/.tmp $S; cd /tmp
dl() { timeout 150 $C download -s $SES "$1" "$2.dl" >/dev/null 2>&1 && [ -s "$2.dl" ] && mv "$2.dl" "$2"; }
SMALL="h37_gpu.log chain.log gpu.log daemon.log"
while :; do
  [ -f $S/STOP_FETCH ] && exit 0
  for f in $SMALL; do dl /content/out/$f $O/$f; done
  for f in $(timeout 60 $C ls -s $SES /content/out 2>/dev/null | awk '{print $1}' | grep -E "^(h37_fold0\.npz|h37_train\.json|deb_curve_v14h37\.csv|h37_steps_v14h37\.csv|h37_[A-Za-z0-9]+_[0-9]+_f[0-9]\.(npz|json)|h37_stage1b_f[0-9]\.npz)$"); do
    dl /content/out/$f $O/$f
  done
  # 받은 시각과 md5를 남깁니다(바뀔 때만)
  for f in $(ls $O | grep -E '\.(npz|csv|json)$'); do
    f=$O/$f; m=$(md5sum $f | cut -c1-32); k=$O/.tmp/$(basename $f).md5
    [ "$(cat $k 2>/dev/null)" = "$m" ] || { echo $m > $k; echo "[$(date +%H:%M:%S)] got $(basename $f) ($(stat -c %s $f) bytes, md5 $m)" >> $O/fetch.log; }
  done
  sleep 25
done
