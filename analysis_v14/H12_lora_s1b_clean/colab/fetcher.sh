#!/bin/bash
# v14-H12: VM의 결과를 계속 받아 둡니다. analysis_v12/H4_lora_seed_avg/colab/fetcher.sh 복사본(경로만 바꿈).
# 로그·npz·곡선·실행된 노트북은 그대로, .pt는 /content/dl의 조각 스냅샷("H12__ntl_lora_...pt.<mtime>")을 받아 md5 확인 후
# out/v14/H12/<군>/에 이어 붙입니다. out/v9에는 아무것도 쓰지 않습니다.
# 사용: REPO=<저장소> S=<작업 폴더> fetcher.sh   (S/run/STOP_FETCH 파일이 생기면 끝남)
C=~/.local/bin/colab; SES=${SES:-ntl-v14h12}; D=$REPO/out/v14/H12; mkdir -p $D/H12 $D/C0 $D/H12r $D/.tmp $D/vmlogs; cd /tmp
dl() { timeout 100 $C download -s $SES "$1" "$2.dl" >/dev/null 2>&1 && [ -s "$2.dl" ] && mv "$2.dl" "$2"; }
while :; do
  [ -f $S/run/STOP_FETCH ] && exit 0
  for f in chain.log gpu.log daemon.log; do dl /content/out/$f $D/vmlogs/$f; done
  for g in H12 C0 H12r; do
    case $g in H12) t=v14h12;; C0) t=v14h12c0;; H12r) t=v14h12r;; esac
    dl /content/out/$g.log $D/$g/$g.log
    dl /content/out/v14h12_${g}_executed.ipynb $D/$g/v14h12_${g}_executed.ipynb
    dl /content/out/$g/ntl_lora_${t}_oof.npz $D/$g/ntl_lora_${t}_oof.npz
    dl /content/out/$g/curve_stage1b.csv $D/$g/curve_stage1b.csv
  done
  for snap in $(timeout 60 $C ls -s $SES /content/dl 2>/dev/null | grep "\.pt\.[0-9]*/\?$" | tr -d '/'); do
    flat=${snap%.*}; name=${flat/__//}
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
