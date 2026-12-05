#!/bin/bash
# 재는 일 v15-R15: VM의 결과를 계속 받아 둡니다. v15-R9b colab/fetcher.sh 복사본에서 .pt 조각 받기를 뺌(산출 npz는 0.5MB 안팎이라 그대로 받음).
# 로그·json은 매번 새로, fold 모델 파일 r15_s{seed}_f{k}.npz는 서버에 없을 때만 받습니다(VM이 다 쓴 뒤 이름을 바꾸므로 반쯤 쓴 파일은 없음).
# out/v15/H3/에는 아무것도 쓰지 않습니다.
# 사용: REPO=<저장소> S=<작업 폴더> fetcher.sh   (S/run/STOP_FETCH 파일이 생기면 끝남)
C=~/.local/bin/colab; SES=${SES:-ntl-v15r15}; D=$REPO/out/v15/R15; mkdir -p $D/vmlogs; cd /tmp
dl() { timeout 100 $C download -s $SES "$1" "$2.dl" >/dev/null 2>&1 && [ -s "$2.dl" ] && mv "$2.dl" "$2"; }
while :; do
  [ -f $S/run/STOP_FETCH ] && exit 0
  for f in chain.log gpu.log daemon.log base.log; do dl /content/out/$f $D/vmlogs/$f; done
  dl /content/out/R15.log $D/R15.log
  for f in r15_plan.json r15_run.json; do dl /content/out/R15/$f $D/$f; done
  for s in 42 1042; do for k in 0 1 2 3 4; do
    f=r15_s${s}_f${k}.npz
    if [ ! -s $D/$f ] && dl /content/out/R15/$f $D/$f; then echo "[$(date +%H:%M:%S)] fetched $f ($(stat -c %s $D/$f) bytes)" >> $D/fetch.log; fi
  done; done
  sleep 25
done
