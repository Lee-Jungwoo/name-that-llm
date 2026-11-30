#!/bin/bash
# VM의 결과를 계속 받아 둡니다: 로그·npz·npy는 그대로, .pt(H5 전체 모델만)는 /content/dl의 조각 스냅샷을 받아 md5 확인 후 이어 붙입니다.
# (v12-H5: analysis_v12/H2_gpt_head/colab/fetcher.sh에서 저장 위치와 파일 이름만 바꿈. H5 fold 가중치는 받지 않음, S1 지시)
# 받는 곳: out/v12/H5/. out/v11·out/v12/H2는 건드리지 않습니다.
# 사용: REPO=<저장소> [S=<작업 폴더>] fetcher.sh   (S/run/STOP_FETCH 파일이 생기면 끝남. S 기본값 $REPO/out/v12/H5/work)
C=~/.local/bin/colab; SES=${SES:-ntl-v12h5}; D=$REPO/out/v12/H5; S=${S:-$D/work}; mkdir -p $D $D/.tmp; cd /tmp
dl() { timeout 150 $C download -s $SES "$1" "$2.dl" >/dev/null 2>&1 && [ -s "$2.dl" ] && mv "$2.dl" "$2"; }
SMALL="v12h5.log chain.log gpu.log daemon.log deb_curve_v12h5.csv ntl_deb_v12h5c0_oof_partial.npz ntl_deb_v12h5_pref.npz
       ntl_deb_v12h5_oof_partial.npz ntl_deb_v12h5c0_oof.npz ntl_deb_v12h5_oof.npz ntl_deb_v12h5c0_test.npy ntl_deb_v12h5_test.npy
       v12h5_deb_executed.ipynb"
while :; do
  [ -f $S/run/STOP_FETCH ] && exit 0
  for f in $SMALL; do dl /content/out/$f $D/$f; done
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
      mv $D/.tmp/$name.assembled $D/$name; touch $D/.tmp/$snap.fetched
      echo "[$(date +%H:%M:%S)] fetched $snap ($(stat -c %s $D/$name) bytes, md5 $(cat $T/md5))" >> $D/fetch.log
    else echo "[$(date +%H:%M:%S)] md5 mismatch $snap" >> $D/fetch.log; fi
    rm -rf $T
  done
  # 작은 결과(npz·npy)도 받은 시각과 md5를 남깁니다(필수 점검용, 바뀔 때만)
  for f in ntl_deb_v12h5c0_oof_partial.npz ntl_deb_v12h5_pref.npz ntl_deb_v12h5_oof_partial.npz ntl_deb_v12h5c0_oof.npz ntl_deb_v12h5_oof.npz \
           ntl_deb_v12h5c0_test.npy ntl_deb_v12h5_test.npy; do
    f=$D/$f; [ -s $f ] || continue; m=$(md5sum $f | cut -c1-32); k=$D/.tmp/$(basename $f).md5
    [ "$(cat $k 2>/dev/null)" = "$m" ] || { echo $m > $k; echo "[$(date +%H:%M:%S)] got ${f#$D/} ($(stat -c %s $f) bytes, md5 $m)" >> $D/fetch.log; }
  done
  sleep 25
done
