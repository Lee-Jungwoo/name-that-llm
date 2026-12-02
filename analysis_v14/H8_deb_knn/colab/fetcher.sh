#!/bin/bash
# VM의 결과를 계속 받아 둡니다(v14-H8: analysis_v14/H4_modernbert/colab/fetcher.sh에서 고침). 받는 곳: out/v14/H8/emb/ (밖은 건드리지 않음)
# - 로그·json·작은 npy/npz는 그대로 받습니다(100MB 아래).
# - 풀 조각 part_XX.npz(약 42MB)는 처음 보일 때 한 번, part_XX.partial.npz(멈춘 조각)는 보일 때마다 받습니다(새 VM에서 이어 하기용).
# - pool_emb.npy(약 473MB)는 vm_daemon.py가 /content/dl에 만든 40MB 조각 스냅샷을 받아 md5 확인 후 이어 붙입니다.
# 사용: REPO=<저장소> [S=<작업 폴더>] fetcher.sh   (S/STOP_FETCH 파일이 생기면 끝남. S 기본값 $REPO/out/v14/H8/work)
C=~/.local/bin/colab; SES=${SES:-ntl-v14h8}; D=${REPO:?REPO가 필요합니다}/out/v14/H8; O=$D/emb; S=${S:-$D/work}
mkdir -p $O $O/.tmp $S; cd /tmp
dl() { timeout 150 $C download -s $SES "$1" "$2.dl" >/dev/null 2>&1 && [ -s "$2.dl" ] && mv "$2.dl" "$2"; }
SMALL="emb.log chain.log gpu.log daemon.log emb_executed.ipynb emb_times.json pool_logits.npy pool_meta.npz train_emb.npy train_logits.npy train_ids.npy"
NPZ="pool_logits.npy pool_meta.npz train_emb.npy train_logits.npy train_ids.npy emb_times.json"
while :; do
  [ -f $S/STOP_FETCH ] && exit 0
  for f in $SMALL; do dl /content/out/$f $O/$f; done
  for f in $(timeout 60 $C ls -s $SES /content/out 2>/dev/null | awk '{print $1}' | grep -E '^part_[0-9]{2}(\.partial)?\.npz$'); do
    case $f in
      *.partial.npz) dl /content/out/$f $O/$f;;
      *) [ -s $O/$f ] || { dl /content/out/$f $O/$f && echo "[$(date +%H:%M:%S)] got $f ($(stat -c %s $O/$f) bytes, md5 $(md5sum $O/$f | cut -c1-32))" >> $O/fetch.log; };;
    esac
  done
  # 끝난 조각을 받으면 같은 번호의 partial(서버 사본, 이 fetcher가 받은 것)은 지웁니다(새 VM에 올리지 않게)
  for f in $(ls ${O:?} | grep -E '^part_[0-9]{2}\.npz$'); do [ -f ${O:?}/${f%.npz}.partial.npz ] && rm -f -- "${O:?}/${f%.npz}.partial.npz"; done
  for snap in $(timeout 60 $C ls -s $SES /content/dl 2>/dev/null | awk '{print $1}' | grep "\.npy\.[0-9]*/\?$" | tr -d '/'); do
    name=${snap%.*}
    [ -f $O/.tmp/$snap.fetched ] && continue
    timeout 60 $C ls -s $SES /content/dl/$snap 2>/dev/null | grep -q "^DONE" || continue
    T=${O:?}/.tmp/${snap:?}; mkdir -p $T
    dl /content/dl/$snap/nparts $T/nparts && dl /content/dl/$snap/md5 $T/md5 || continue
    ok=1; for i in $(seq 0 $(( $(cat $T/nparts) - 1 ))); do p=$(printf "part.%02d" $i); [ -s $T/$p ] || dl /content/dl/$snap/$p $T/$p || { ok=0; break; }; done
    [ $ok = 1 ] || { rm -rf -- "${T:?}"; continue; }
    cat $T/part.* > $O/.tmp/$name.assembled
    if [ "$(md5sum $O/.tmp/$name.assembled | cut -d' ' -f1)" = "$(cat $T/md5)" ]; then
      mv $O/.tmp/$name.assembled $O/$name; touch $O/.tmp/$snap.fetched
      echo "[$(date +%H:%M:%S)] fetched $snap ($(stat -c %s $O/$name) bytes, md5 $(cat $T/md5))" >> $O/fetch.log
    else echo "[$(date +%H:%M:%S)] md5 mismatch $snap" >> $O/fetch.log; fi
    rm -rf -- "${T:?}"
  done
  # 작은 결과도 받은 시각과 md5를 남깁니다(바뀔 때만)
  for f in $NPZ; do
    f=$O/$f; [ -s $f ] || continue; m=$(md5sum $f | cut -c1-32); k=$O/.tmp/$(basename $f).md5
    [ "$(cat $k 2>/dev/null)" = "$m" ] || { echo $m > $k; echo "[$(date +%H:%M:%S)] got $(basename $f) ($(stat -c %s $f) bytes, md5 $m)" >> $O/fetch.log; }
  done
  sleep 25
done
