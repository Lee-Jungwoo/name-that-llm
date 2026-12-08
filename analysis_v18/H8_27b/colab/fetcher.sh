#!/bin/bash
# v18-H8: make_colab.py가 H11 colab/fetcher.sh에서 만듦(경로·이름만 바꿈).
# 실험 v15-H8 (H6c 판 복사): VM의 결과를 계속 받아 둡니다(v15-R10 colab/fetcher.sh 틀, 조각 이름은 90조각 버그를 고친 R13 판 규칙).
# 받는 곳 $D = out/v18/H8/ (밖은 건드리지 않음):
#   로그 chain·gpu·daemon·base.log -> vmlogs/, <MODE>.log -> $D/<MODE>.log
#   run_<MODE>/의 작은 파일(probe.json, 곡선 jsonl, rows·Stage-1만·fold 조각 npz) -> $D/run_<MODE>/, 산출 h8x_gpu_main.json, h8_fp16_check.npz, oof.npz -> $D/
#   .pt(Stage 1 체크포인트·가중치, fold 가중치)는 vm_daemon.py가 /content/dl에 만든 40MB 조각 스냅샷 "<run_dir>__<이름>.<mtime>"을 받아 md5 확인 후 $D/<run_dir>/<이름>.
# 사용: REPO=<저장소> MODE=main S=<작업 폴더> fetcher.sh   (S/run/STOP_FETCH 파일이 생기면 끝남)
C=~/.local/bin/colab; SES=${SES:-ntl-v18h8}; D=${REPO:?REPO가 필요합니다}/out/v18/H8; MODE=${MODE:?MODE가 필요합니다}; S=${S:?S가 필요합니다}
V=/content/repo/out/v18/H8; mkdir -p $D/.tmp $D/vmlogs $D/run_$MODE; cd /tmp
dl() { timeout 150 $C download -s $SES "$1" "$2.dl" >/dev/null 2>&1 && [ -s "$2.dl" ] && mv "$2.dl" "$2"; }
while :; do
  [ -f $S/run/STOP_FETCH ] && exit 0
  for f in chain.log gpu.log daemon.log base.log; do dl /content/out/$f $D/vmlogs/$f; done
  dl /content/out/$MODE.log $D/$MODE.log
  for f in $(timeout 60 $C ls -s $SES $V/run_$MODE 2>/dev/null | awk '{print $1}' | grep -E "^(probe\.json|ntl_lora_v18h8_(stage1_val\.jsonl|stage1_rows\.npz|stage1only_fold0\.npz|oof_fold[0-4]_s42\.npz))$"); do
    dl $V/run_$MODE/$f $D/run_$MODE/$f
  done
  for f in $(timeout 60 $C ls -s $SES $V 2>/dev/null | awk '{print $1}' | grep -E "^(h8x_gpu_main\.json|h8_fp16_check\.npz|oof\.npz)$"); do
    dl $V/$f $D/$f
  done
  for snap in $(timeout 60 $C ls -s $SES /content/dl 2>/dev/null | awk '{print $1}' | grep "^run_main__ntl_lora_v18h8_.*\.pt\.[0-9]*/\?$" | tr -d '/'); do
    flat=${snap%.*}; rd=${flat%%__*}; name=${flat#*__}
    [ -f $D/.tmp/$snap.fetched ] && continue
    timeout 60 $C ls -s $SES /content/dl/$snap 2>/dev/null | grep -q "^DONE" || continue
    W=$D/.tmp/$snap; mkdir -p $W
    dl /content/dl/$snap/nparts $W/nparts && dl /content/dl/$snap/md5 $W/md5 || continue
    ok=1; for i in $(seq 0 $(( $(cat $W/nparts) - 1 ))); do p=$( [ $i -lt 90 ] && printf "part.%02d" $i || printf "part.9%03d" $(( i - 90 )) ); [ -s $W/$p ] || dl /content/dl/$snap/$p $W/$p || { ok=0; break; }; done
    [ $ok = 1 ] || { rm -rf -- "${W:?}"; continue; }
    cat $W/part.* > $D/.tmp/$flat.assembled
    if [ "$(md5sum $D/.tmp/$flat.assembled | cut -d' ' -f1)" = "$(cat $W/md5)" ]; then
      mkdir -p $D/$rd; mv $D/.tmp/$flat.assembled $D/$rd/$name; touch $D/.tmp/$snap.fetched
      echo "[$(date '+%F %T')] fetched $snap -> $rd/$name ($(stat -c %s $D/$rd/$name) bytes, md5 $(cat $W/md5))" >> $D/fetch.log
    else echo "[$(date '+%F %T')] md5 mismatch $snap" >> $D/fetch.log; rm -f -- "$D/.tmp/$flat.assembled"; fi
    rm -rf -- "${W:?}"
  done
  # 작은 결과도 받은 시각과 md5를 남깁니다(바뀔 때만)
  for f in $(ls $D/*.json $D/*.npz $D/run_$MODE/*.json $D/run_$MODE/*.jsonl $D/run_$MODE/*.npz 2>/dev/null); do
    m=$(md5sum $f | cut -c1-32); k=$D/.tmp/$(echo ${f#$D/} | tr / _).md5
    [ "$(cat $k 2>/dev/null)" = "$m" ] || { echo $m > $k; echo "[$(date '+%F %T')] got ${f#$D/} ($(stat -c %s $f) bytes, md5 $m)" >> $D/fetch.log; }
  done
  sleep 25
done
