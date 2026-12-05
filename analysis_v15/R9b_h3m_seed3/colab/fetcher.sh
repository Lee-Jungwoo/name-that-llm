#!/bin/bash
# v15-R9b: VM의 결과를 계속 받아 둡니다. v15-R3 colab/fetcher.sh 복사본(경로·파일 이름만 바꿈, 조각 이름은 R13 고침판: part.00~89 다음 part.9000~).
# 로그·npz·json은 그대로, .pt는 /content/dl의 조각 스냅샷("R9b__ntl_lora_...pt.<mtime>")을 받아 md5 확인 후 $D(= out/v15/R9b)에 이어 붙입니다.
# out/v15/H3/에는 아무것도 쓰지 않습니다.
# 사용: REPO=<저장소> S=<작업 폴더> fetcher.sh   (S/run/STOP_FETCH 파일이 생기면 끝남)
C=~/.local/bin/colab; SES=${SES:-ntl-v15r9b}; D=$REPO/out/v15/R9b; mkdir -p $D/.tmp $D/vmlogs; cd /tmp
dl() { timeout 100 $C download -s $SES "$1" "$2.dl" >/dev/null 2>&1 && [ -s "$2.dl" ] && mv "$2.dl" "$2"; }
while :; do
  [ -f $S/run/STOP_FETCH ] && exit 0
  for f in chain.log gpu.log daemon.log base.log; do dl /content/out/$f $D/vmlogs/$f; done
  dl /content/out/SEEDS.log $D/SEEDS.log
  dl /content/out/R9b/r9b_gpu.json $D/r9b_gpu.json
  for s in 2042 3042 4042; do
    dl /content/out/R9b/ntl_lora_v15r9b_s${s}_oof.npz $D/ntl_lora_v15r9b_s${s}_oof.npz
    for k in 0 1 2 3 4; do f=ntl_lora_v15h3_oof_fold${k}_s${s}.npz; [ -s $D/$f ] || dl /content/out/R9b/$f $D/$f; done
  done
  for snap in $(timeout 60 $C ls -s $SES /content/dl 2>/dev/null | grep "\.pt\.[0-9]*/\?$" | tr -d '/'); do
    flat=${snap%.*}; name=${flat#R9b__}
    [ -f $D/.tmp/$snap.fetched ] && continue
    timeout 60 $C ls -s $SES /content/dl/$snap 2>/dev/null | grep -q "^DONE" || continue
    W=$D/.tmp/$snap; mkdir -p $W
    dl /content/dl/$snap/nparts $W/nparts && dl /content/dl/$snap/md5 $W/md5 || continue
    ok=1; for i in $(seq 0 $(( $(cat $W/nparts) - 1 ))); do p=$( [ $i -lt 90 ] && printf "part.%02d" $i || printf "part.9%03d" $(( i - 90 )) ); [ -s $W/$p ] || dl /content/dl/$snap/$p $W/$p || { ok=0; break; }; done
    [ $ok = 1 ] || { rm -rf $W; continue; }
    cat $W/part.* > $D/.tmp/$flat.assembled
    if [ "$(md5sum $D/.tmp/$flat.assembled | cut -d' ' -f1)" = "$(cat $W/md5)" ]; then
      mv $D/.tmp/$flat.assembled $D/$name; touch $D/.tmp/$snap.fetched
      echo "[$(date +%H:%M:%S)] fetched $snap -> $name ($(stat -c %s $D/$name) bytes)" >> $D/fetch.log
    else echo "[$(date +%H:%M:%S)] md5 mismatch $snap" >> $D/fetch.log; fi
    rm -rf $W
  done
  sleep 25
done
