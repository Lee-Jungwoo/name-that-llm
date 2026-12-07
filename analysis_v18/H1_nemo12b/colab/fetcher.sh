#!/bin/bash
# v18-H1: VM의 결과를 계속 받아 둡니다. v15-H9 colab/fetcher.sh 복사본(경로·파일 이름만 바꿈, 조각 이름은 R13 고침판: part.00~89 다음 part.9000~).
# 로그는 VM마다 따로(vmlogs/<VM_START>/, V18H1_<VM_START>.log; 앞 VM 로그를 덮어쓰지 않음), json·jsonl·npz는 그대로,
# .pt는 /content/dl의 조각 스냅샷("V18H1__ntl_lora_...pt.<mtime>")을 받아 md5 확인 후 $D(= out/v18/H1)에 이어 붙입니다.
# 사용: REPO=<저장소> S=<작업 폴더> VM_START=<이 VM의 값> fetcher.sh   (S/run/STOP_FETCH 파일이 생기면 끝남)
C=~/.local/bin/colab; SES=${SES:-ntl-v18h1}; D=$REPO/out/v18/H1; [ -n "$VM_START" ] || { echo "VM_START가 필요합니다"; exit 1; }
V=$D/vmlogs/$VM_START; mkdir -p $D/.tmp $V; cd /tmp
dl() { timeout 100 $C download -s $SES "$1" "$2.dl" >/dev/null 2>&1 && [ -s "$2.dl" ] && mv "$2.dl" "$2"; }
while :; do
  [ -f $S/run/STOP_FETCH ] && exit 0
  for f in chain.log gpu.log daemon.log base.log; do dl /content/out/$f $V/$f; done
  dl /content/out/V18H1.log $D/V18H1_$VM_START.log
  for f in v18h1_gpu.json probe.json ntl_lora_v18h1_stage1_val.jsonl v18h1_stage1_choice.json ntl_lora_v18h1_oof.npz v18h1_fp16_check.npz; do
    dl /content/out/V18H1/$f $D/$f
  done
  for k in 0 1 2 3 4; do f=ntl_lora_v18h1_oof_fold${k}_s42.npz; [ -s $D/$f ] || dl /content/out/V18H1/$f $D/$f; done
  for snap in $(timeout 60 $C ls -s $SES /content/dl 2>/dev/null | grep "\.pt\.[0-9]*/\?$" | tr -d '/'); do
    flat=${snap%.*}; name=${flat#V18H1__}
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
