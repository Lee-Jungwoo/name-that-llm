#!/bin/bash
# VM의 결과를 계속 받아 둡니다: 로그·npz·json·csv는 그대로, .pt는 /content/dl의 조각 스냅샷을 받아 md5 확인 후 이어 붙입니다.
# Stage 1 체크포인트는 최근 두 개(…_ckpt.pt, …_ckpt.prev.pt)를 남깁니다. (v14-H2: v12-H9 fetcher.sh에서 저장 위치와 파일 이름만 바꿈)
# 받는 곳: MODE=p0 -> out/v14/H2/p0/. MODE=main -> H2와 공통 로그 out/v14/H2/, H2s의 OOF·곡선 out/v14/H2/h2s/. out/v14/H2 밖은 건드리지 않습니다.
# 사용: REPO=<저장소> MODE=p0|main [S=<작업 폴더>] fetcher.sh   (S/STOP_FETCH 파일이 생기면 끝남. S 기본값 $REPO/out/v14/H2/work_<MODE>)
C=~/.local/bin/colab; MODE=${MODE:-p0}; D=$REPO/out/v14/H2; S=${S:-$D/work_$MODE}
case $MODE in p0) SES=${SES:-ntl-v14h2p0}; O=$D/p0;; main) SES=${SES:-ntl-v14h2}; O=$D;; *) echo "MODE는 p0 또는 main"; exit 1;; esac
mkdir -p $O $O/.tmp $D/h2s $S; cd /tmp
dl() { timeout 150 $C download -s $SES "$1" "$2.dl" >/dev/null 2>&1 && [ -s "$2.dl" ] && mv "$2.dl" "$2"; }
if [ $MODE = p0 ]; then
  SMALL="p0.log chain.log gpu.log daemon.log probe.json canine_curve_v14h2p0.csv ntl_canine_v14h2p0_oof_fold0.npz ntl_canine_v14h2p0_times.json p0_executed.ipynb"
  SMALL_S=""; NPZ="ntl_canine_v14h2p0_oof_fold0.npz"
else
  SMALL="h2.log h2s.log chain.log gpu.log daemon.log probe.json canine_curve_v14h2.csv ntl_canine_v14h2_oof_partial.npz ntl_canine_v14h2_oof.npz ntl_canine_v14h2_times.json main_executed.ipynb main_s_executed.ipynb"
  SMALL_S="canine_curve_v14h2s.csv ntl_canine_v14h2s_oof_partial.npz ntl_canine_v14h2s_oof.npz ntl_canine_v14h2s_times.json"
  NPZ="ntl_canine_v14h2_oof_partial.npz ntl_canine_v14h2_oof.npz h2s/ntl_canine_v14h2s_oof_partial.npz h2s/ntl_canine_v14h2s_oof.npz"
fi
while :; do
  [ -f $S/STOP_FETCH ] && exit 0
  for f in $SMALL; do dl /content/out/$f $O/$f; done
  for f in $SMALL_S; do dl /content/out/$f $D/h2s/$f; done
  for snap in $(timeout 60 $C ls -s $SES /content/dl 2>/dev/null | grep "\.pt\.[0-9]*/\?$" | tr -d '/'); do
    name=${snap%.*}
    [ -f $O/.tmp/$snap.fetched ] && continue
    timeout 60 $C ls -s $SES /content/dl/$snap 2>/dev/null | grep -q "^DONE" || continue
    T=$O/.tmp/$snap; mkdir -p $T
    dl /content/dl/$snap/nparts $T/nparts && dl /content/dl/$snap/md5 $T/md5 || continue
    ok=1; for i in $(seq 0 $(( $(cat $T/nparts) - 1 ))); do p=$(printf "part.%02d" $i); [ -s $T/$p ] || dl /content/dl/$snap/$p $T/$p || { ok=0; break; }; done
    [ $ok = 1 ] || { rm -rf $T; continue; }
    cat $T/part.* > $O/.tmp/$name.assembled
    if [ "$(md5sum $O/.tmp/$name.assembled | cut -d' ' -f1)" = "$(cat $T/md5)" ]; then
      case $name in *_ckpt.pt) [ -s $O/$name ] && mv $O/$name $O/${name%.pt}.prev.pt;; esac
      mv $O/.tmp/$name.assembled $O/$name; touch $O/.tmp/$snap.fetched
      echo "[$(date +%H:%M:%S)] fetched $snap ($(stat -c %s $O/$name) bytes, md5 $(cat $T/md5))" >> $O/fetch.log
    else echo "[$(date +%H:%M:%S)] md5 mismatch $snap" >> $O/fetch.log; fi
    rm -rf $T
  done
  # 작은 결과(npz)도 받은 시각과 md5를 남깁니다(필수 점검용, 바뀔 때만)
  for f in $NPZ; do
    f=$O/$f; [ -s $f ] || continue; m=$(md5sum $f | cut -c1-32); k=$O/.tmp/$(basename $f).md5
    [ "$(cat $k 2>/dev/null)" = "$m" ] || { echo $m > $k; echo "[$(date +%H:%M:%S)] got ${f#$O/} ($(stat -c %s $f) bytes, md5 $m)" >> $O/fetch.log; }
  done
  sleep 25
done
