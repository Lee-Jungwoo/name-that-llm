#!/bin/bash
# VM의 결과를 계속 받아 둡니다: 로그와 npz는 그대로, .pt는 /content/dl의 조각 스냅샷을 받아 md5 확인 후 이어 붙입니다.
# Stage 1b 체크포인트는 최근 두 개(…_ckpt.pt, …_ckpt.prev.pt)를 남깁니다. (v12-H9: v11-H4 fetcher.sh에서 저장 위치와 파일 이름만 바꾸고,
# 작은 결과(npz)의 받은 시각·md5 기록을 v12-H5 fetcher.sh처럼 더함)
# 받는 곳: H9와 공통 로그 -> out/v12/H9/, H9r의 OOF·곡선 -> out/v12/H9/h9r/. out/v10·out/v11은 건드리지 않습니다.
# 사용: REPO=<저장소> [S=<작업 폴더>] fetcher.sh   (S/run/STOP_FETCH 파일이 생기면 끝남. S 기본값 $REPO/out/v12/H9/work)
C=~/.local/bin/colab; SES=${SES:-ntl-v12h9}; D=$REPO/out/v12/H9; S=${S:-$D/work}; mkdir -p $D $D/.tmp $D/h9r; cd /tmp
dl() { timeout 150 $C download -s $SES "$1" "$2.dl" >/dev/null 2>&1 && [ -s "$2.dl" ] && mv "$2.dl" "$2"; }
while :; do
  [ -f $S/run/STOP_FETCH ] && exit 0
  for f in v12h9.log v12h9r.log chain.log gpu.log daemon.log deb_curve_v12h9.csv ntl_deb_v12h9_oof_partial.npz ntl_deb_v12h9_oof.npz \
           v12h9_deb_executed.ipynb v12h9r_deb_executed.ipynb; do dl /content/out/$f $D/$f; done
  for f in deb_curve_v12h9r.csv ntl_deb_v12h9r_oof_partial.npz ntl_deb_v12h9r_oof.npz; do dl /content/out/$f $D/h9r/$f; done
  for snap in $(timeout 60 $C ls -s $SES /content/dl 2>/dev/null | grep "\.pt\.[0-9]*/\?$" | tr -d '/'); do
    name=${snap%.*}
    [ -f $D/.tmp/$snap.fetched ] && continue
    timeout 60 $C ls -s $SES /content/dl/$snap 2>/dev/null | grep -q "^DONE" || continue
    T=$D/.tmp/$snap; mkdir -p $T
    dl /content/dl/$snap/nparts $T/nparts && dl /content/dl/$snap/md5 $T/md5 || continue
    ok=1; for i in $(seq 0 $(( $(cat $T/nparts) - 1 ))); do p=$(printf "part.%02d" $i); [ -s $T/$p ] || dl /content/dl/$snap/$p $T/$p || { ok=0; break; }; done
    [ $ok = 1 ] || { rm -rf $T; continue; }
    cat $T/part.* > $D/.tmp/$name.assembled
    if [ "$(md5sum $D/.tmp/$name.assembled | cut -d' ' -f1)" = "$(cat $T/md5)" ]; then
      case $name in *_ckpt.pt) [ -s $D/$name ] && mv $D/$name $D/${name%.pt}.prev.pt;; esac
      mv $D/.tmp/$name.assembled $D/$name; touch $D/.tmp/$snap.fetched
      echo "[$(date +%H:%M:%S)] fetched $snap ($(stat -c %s $D/$name) bytes, md5 $(cat $T/md5))" >> $D/fetch.log
    else echo "[$(date +%H:%M:%S)] md5 mismatch $snap" >> $D/fetch.log; fi
    rm -rf $T
  done
  # 작은 결과(npz)도 받은 시각과 md5를 남깁니다(필수 점검용, 바뀔 때만)
  for f in ntl_deb_v12h9_oof_partial.npz ntl_deb_v12h9_oof.npz h9r/ntl_deb_v12h9r_oof_partial.npz h9r/ntl_deb_v12h9r_oof.npz; do
    f=$D/$f; [ -s $f ] || continue; m=$(md5sum $f | cut -c1-32); k=$D/.tmp/$(basename $f).md5
    [ "$(cat $k 2>/dev/null)" = "$m" ] || { echo $m > $k; echo "[$(date +%H:%M:%S)] got ${f#$D/} ($(stat -c %s $f) bytes, md5 $m)" >> $D/fetch.log; }
  done
  sleep 25
done
