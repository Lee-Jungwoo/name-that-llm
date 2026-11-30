#!/bin/bash
# v12-H4 (Colab 대안 경로): VM의 결과를 계속 받아 둡니다. analysis_v9/colab/fetcher.sh 복사본.
# 로그·npz·실행된 노트북은 그대로, .pt는 /content/dl의 조각 스냅샷("s43__ntl_lora_...pt.<mtime>")을 받아 md5 확인 후
# out/v12/H4/s<seed>/에 이어 붙입니다. out/v9에는 아무것도 쓰지 않습니다.
# 사용: REPO=<저장소> S=<작업 폴더> fetcher.sh   (S/run/STOP_FETCH 파일이 생기면 끝남)
C=~/.local/bin/colab; SES=${SES:-ntl-v12h4}; D=$REPO/out/v12/H4; mkdir -p $D/s43 $D/s44 $D/.tmp; cd /tmp
dl() { timeout 100 $C download -s $SES "$1" "$2.dl" >/dev/null 2>&1 && [ -s "$2.dl" ] && mv "$2.dl" "$2"; }
while :; do
  [ -f $S/run/STOP_FETCH ] && exit 0
  for f in v12h4.log gpu.log v12h4_lora_executed.ipynb; do dl /content/out/$f $D/$f; done
  for sd in 43 44; do dl /content/out/s$sd/ntl_lora_v12h4_s${sd}_oof.npz $D/s$sd/ntl_lora_v12h4_s${sd}_oof.npz; done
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
