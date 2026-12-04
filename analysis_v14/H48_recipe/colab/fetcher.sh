#!/bin/bash
# v14-H48: VM의 결과를 계속 받아 둡니다. v14-H12 colab/fetcher.sh 복사본(경로만 바꿈).
# 로그·npz·곡선·손실 기록·실행된 노트북은 그대로, .pt는 /content/dl의 조각 스냅샷("H48__ntl_lora_...pt.<mtime>")을 받아 md5 확인 후
# $D(= out/v14/H48/<단계>)에 이어 붙입니다. out/v9에는 아무것도 쓰지 않습니다.
# 사용: REPO=<저장소> S=<작업 폴더> STAGE=<p0|p1> fetcher.sh   (S/run/STOP_FETCH 파일이 생기면 끝남)
C=~/.local/bin/colab; SES=${SES:-ntl-v14h48}; STAGE=${STAGE:-p0}; D=$REPO/out/v14/H48/$STAGE; mkdir -p $D/.tmp $D/vmlogs; cd /tmp
dl() { timeout 100 $C download -s $SES "$1" "$2.dl" >/dev/null 2>&1 && [ -s "$2.dl" ] && mv "$2.dl" "$2"; }
sfx=""; [ $STAGE = p1 ] && sfx=_p1
while :; do
  [ -f $S/run/STOP_FETCH ] && exit 0
  for f in chain.log gpu.log daemon.log; do dl /content/out/$f $D/vmlogs/$f; done
  for g in H48_42 H48_43 C0_42 C0_43; do
    case $g in H48_42) t=v14h48_42;; H48_43) t=v14h48_43;; C0_42) t=v14h48c0_42;; C0_43) t=v14h48c0_43;; esac
    dl /content/out/$g$sfx.log $D/$g$sfx.log
    dl /content/out/v14h48_${STAGE}_${g}_executed.ipynb $D/v14h48_${STAGE}_${g}_executed.ipynb
    dl /content/out/H48/ntl_lora_${t}_oof.npz $D/ntl_lora_${t}_oof.npz
    if [ "$STAGE" = p1 ]; then for k in 1 2 3 4; do dl /content/out/H48/ntl_lora_${t}_test_fold$k.npy $D/ntl_lora_${t}_test_fold$k.npy; done; fi  # v15 개정(design 11장 3)
  done
  dl /content/out/H48/curve_stage1b.csv $D/curve_stage1b.csv
  dl /content/out/H48/loss_stage1b.csv $D/loss_stage1b.csv
  for snap in $(timeout 60 $C ls -s $SES /content/dl 2>/dev/null | grep "\.pt\.[0-9]*/\?$" | tr -d '/'); do
    flat=${snap%.*}; name=${flat#H48__}
    [ -f $D/.tmp/$snap.fetched ] && continue
    timeout 60 $C ls -s $SES /content/dl/$snap 2>/dev/null | grep -q "^DONE" || continue
    T=$D/.tmp/$snap; mkdir -p $T
    dl /content/dl/$snap/nparts $T/nparts && dl /content/dl/$snap/md5 $T/md5 || continue
    ok=1; for i in $(seq 0 $(( $(cat $T/nparts) - 1 ))); do p=$(printf "part.%02d" $i); [ -s $T/$p ] || dl /content/dl/$snap/$p $T/$p || { ok=0; break; }; done
    [ $ok = 1 ] || { rm -rf $T; continue; }
    cat $T/part.* > $D/.tmp/$flat.assembled
    if [ "$(md5sum $D/.tmp/$flat.assembled | cut -d' ' -f1)" = "$(cat $T/md5)" ]; then
      mv $D/.tmp/$flat.assembled $D/$name; touch $D/.tmp/$snap.fetched
      echo "[$(date +%H:%M:%S)] fetched $snap -> $name ($(stat -c %s $D/$name) bytes)" >> $D/fetch.log
    else echo "[$(date +%H:%M:%S)] md5 mismatch $snap" >> $D/fetch.log; fi
    rm -rf $T
  done
  sleep 25
done
