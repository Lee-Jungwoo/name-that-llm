#!/bin/bash
# VM의 결과를 계속 받아 둡니다(v15-R13: analysis_v15/R8_xenc_clean/colab/fetcher.sh를 복사해 저장 위치·세션 이름·파일 이름만 고침). 받는 곳: out/v15/R13/<MODE>/, 가중치는 out/v15/R13/weights/
# (밖은 건드리지 않음) v15-R13: 1 epoch 끝 표(_e1, r8_pxs_e1_*)와 가중치 둘(1 epoch 끝 fp16 xenc_clean_ep2e1_seed42.pt, 이어 하기 xenc_clean_ep2resume_seed42.pt 약 5.2GB)도 받음
# - 로그·json·csv·점수 parquet·부분 파일·실행된 노트북은 그대로 받습니다(작음).
# - 교차 인코더 가중치 xenc_clean_ep2_seed42.pt(약 0.87GB)는 vm_daemon.py가 /content/dl에 만든 40MB 조각 스냅샷을 받아 md5 확인 후 이어 붙입니다.
# 사용: REPO=<저장소> [MODE=clean|px] [S=<작업 폴더>] fetcher.sh   (S/STOP_FETCH 파일이 생기면 끝남. S 기본값 $REPO/out/v15/R13/work_<MODE>)
C=~/.local/bin/colab; MODE=${MODE:-clean}; D=${REPO:?REPO가 필요합니다}/out/v15/R13
case $MODE in clean) SES=${SES:-ntl-v15r13};; px) SES=${SES:-ntl-v15r13p};; *) echo "MODE는 clean 또는 px"; exit 1;; esac
O=$D/$MODE; WD=$D/weights; S=${S:-$D/work_$MODE}
mkdir -p $O $O/.tmp $WD $S; cd /tmp
dl() { timeout 150 $C download -s $SES "$1" "$2.dl" >/dev/null 2>&1 && [ -s "$2.dl" ] && mv "$2.dl" "$2"; }
SMALL="$MODE.log chain.log gpu.log daemon.log"; [ $MODE = clean ] && SMALL="$SMALL clean_ep2_executed.ipynb"
while :; do
  [ -f $S/STOP_FETCH ] && exit 0
  for f in $SMALL; do dl /content/out/$f $O/$f; done
  for f in $(timeout 60 $C ls -s $SES /content/out 2>/dev/null | awk '{print $1}' | grep -E "^(xenc_scores_clean_ep2(_e1)?\.parquet|val_scores_clean_ep2(_e1)?\.parquet|curve_clean_ep2\.csv|times_clean_ep2\.json|times_px\.json|h22_s1h_clean_ep2\.npz|r8_pxs_[A-Za-z0-9_]+\.parquet)$"); do
    dl /content/out/$f $O/$f
  done
  # (v15-R13: GNU split -d의 조각 이름은 part.00 ~ part.89 다음 part.9000 ~ part.9099로 길어짐(S4 보고, VM 1 이어 하기 파일 125조각). 그 이름을 그대로 만듦)
  for snap in $(timeout 60 $C ls -s $SES /content/dl 2>/dev/null | awk '{print $1}' | grep "^xenc_.*seed.*\.pt\.[0-9]*/\?$" | tr -d '/'); do
    name=${snap%.*}
    [ -f $O/.tmp/$snap.fetched ] && continue
    timeout 60 $C ls -s $SES /content/dl/$snap 2>/dev/null | grep -q "^DONE" || continue
    T=${O:?}/.tmp/${snap:?}; mkdir -p $T
    dl /content/dl/$snap/nparts $T/nparts && dl /content/dl/$snap/md5 $T/md5 || continue
    ok=1; for i in $(seq 0 $(( $(cat $T/nparts) - 1 ))); do p=$( [ $i -lt 90 ] && printf "part.%02d" $i || printf "part.9%03d" $(( i - 90 )) ); [ -s $T/$p ] || dl /content/dl/$snap/$p $T/$p || { ok=0; break; }; done
    [ $ok = 1 ] || { rm -rf -- "${T:?}"; continue; }
    cat $T/part.* > $O/.tmp/$name.assembled
    if [ "$(md5sum $O/.tmp/$name.assembled | cut -d' ' -f1)" = "$(cat $T/md5)" ]; then
      mv $O/.tmp/$name.assembled $WD/$name; touch $O/.tmp/$snap.fetched
      echo "[$(date +%H:%M:%S)] fetched $snap -> weights/$name ($(stat -c %s $WD/$name) bytes, md5 $(cat $T/md5))" >> $O/fetch.log
    else echo "[$(date +%H:%M:%S)] md5 mismatch $snap" >> $O/fetch.log; rm -f -- "$O/.tmp/$name.assembled"; fi
    rm -rf -- "${T:?}"
  done
  # 작은 결과도 받은 시각과 md5를 남깁니다(바뀔 때만)
  for f in $(ls $O | grep -E '\.(npz|csv|json|parquet)$'); do
    f=$O/$f; m=$(md5sum $f | cut -c1-32); k=$O/.tmp/$(basename $f).md5
    [ "$(cat $k 2>/dev/null)" = "$m" ] || { echo $m > $k; echo "[$(date +%H:%M:%S)] got $(basename $f) ($(stat -c %s $f) bytes, md5 $m)" >> $O/fetch.log; }
  done
  sleep 25
done
