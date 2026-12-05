#!/bin/bash
# v15-R10: VM의 결과를 계속 받아 둡니다. v15-R3 colab/fetcher.sh 복사본(경로·파일 이름만 바꿈).
# 로그·npz·jsonl·실행된 노트북은 그대로, .pt는 /content/dl의 조각 스냅샷("R10__ntl_lora_...pt.<mtime>")을 받아 md5 확인 후 $D(= out/v15/R10)에 이어 붙입니다.
# Stage 1 체크포인트(30분마다 + 멈출 때)가 이어 하기 단위입니다. out/v12/, data/에는 아무것도 쓰지 않습니다.
# 사용: REPO=<저장소> S=<작업 폴더> fetcher.sh   (S/run/STOP_FETCH 파일이 생기면 끝남)
C=~/.local/bin/colab; SES=${SES:-ntl-v15r10}; D=$REPO/out/v15/R10; T=v15r10_qemb8b; mkdir -p $D/.tmp $D/vmlogs; cd /tmp
dl() { timeout 100 $C download -s $SES "$1" "$2.dl" >/dev/null 2>&1 && [ -s "$2.dl" ] && mv "$2.dl" "$2"; }
while :; do
  [ -f $S/run/STOP_FETCH ] && exit 0
  for f in chain.log gpu.log daemon.log; do dl /content/out/$f $D/vmlogs/$f; done
  for g in S1 S2; do
    dl /content/out/$g.log $D/$g.log
    dl /content/out/v15r10_${g}_executed.ipynb $D/v15r10_${g}_executed.ipynb
  done
  dl /content/out/R10/ntl_lora_${T}_stage1_val.jsonl $D/ntl_lora_${T}_stage1_val.jsonl
  dl /content/out/R10/ntl_lora_${T}_oof_fold0.npz $D/ntl_lora_${T}_oof_fold0.npz
  for snap in $(timeout 60 $C ls -s $SES /content/dl 2>/dev/null | grep "\.pt\.[0-9]*/\?$" | tr -d '/'); do
    flat=${snap%.*}; name=${flat#R10__}
    [ -f $D/.tmp/$snap.fetched ] && continue
    timeout 60 $C ls -s $SES /content/dl/$snap 2>/dev/null | grep -q "^DONE" || continue
    W=$D/.tmp/$snap; mkdir -p $W
    dl /content/dl/$snap/nparts $W/nparts && dl /content/dl/$snap/md5 $W/md5 || continue
    ok=1; for i in $(seq 0 $(( $(cat $W/nparts) - 1 ))); do p=$(printf "part.%02d" $i); [ -s $W/$p ] || dl /content/dl/$snap/$p $W/$p || { ok=0; break; }; done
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
