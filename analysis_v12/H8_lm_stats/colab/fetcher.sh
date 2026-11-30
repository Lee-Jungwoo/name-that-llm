#!/bin/bash
# VM의 결과를 계속 받아 둡니다(v12-H8, analysis_v12/H5_pair_rank/colab/fetcher.sh에서 고침: .pt 조각 받기 없음, 작은 파일만).
# 받는 곳: out/v12/H8/. colab_lm_tokens.log는 analysis_v12/H8_lm_stats/logs/colab_lm_tokens.log에도 복사합니다.
# 사용: REPO=<저장소> [S=<작업 폴더>] fetcher.sh   (S/run/STOP_FETCH 파일이 생기면 끝남. S 기본값 $REPO/out/v12/H8/work)
C=~/.local/bin/colab; SES=${SES:-ntl-v12h8}; D=$REPO/out/v12/H8; S=${S:-$D/work}; mkdir -p $D $D/.tmp $S/run; cd /tmp
LOGCOPY=$REPO/analysis_v12/H8_lm_stats/logs/colab_lm_tokens.log
dl() { timeout 150 $C download -s $SES "$1" "$2.dl" >/dev/null 2>&1 && [ -s "$2.dl" ] && mv "$2.dl" "$2"; }
SMALL="colab_lm_tokens.log chain.log gpu.log daemon.log lm_tokens_train.npz"
while :; do
  [ -f $S/run/STOP_FETCH ] && exit 0
  for f in $SMALL; do dl /content/out/$f $D/$f; done
  [ -s $D/colab_lm_tokens.log ] && cp $D/colab_lm_tokens.log $LOGCOPY
  # 결과 npz는 받은 시각과 md5를 남깁니다(바뀔 때만)
  f=$D/lm_tokens_train.npz
  if [ -s $f ]; then m=$(md5sum $f | cut -c1-32); k=$D/.tmp/lm_tokens_train.npz.md5
    [ "$(cat $k 2>/dev/null)" = "$m" ] || { echo $m > $k; echo "[$(date +%H:%M:%S)] got lm_tokens_train.npz ($(stat -c %s $f) bytes, md5 $m)" >> $D/fetch.log; }
  fi
  sleep 25
done
