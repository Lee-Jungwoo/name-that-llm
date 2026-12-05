#!/bin/bash
# 서버 -> VM 업로드 함수 (bootstrap.sh와 수동 작업에서 source). 큰 파일은 40MB 조각 + VM에서 md5 비교.
# (v15-R13: R8 것에서 세션 이름 기본값만 바꿈) 사용: SES=ntl-v15r13 S=<작업 폴더> source up.sh; up <local> <remote>; up_big <local> <remote>
C=~/.local/bin/colab; SES=${SES:-ntl-v15r13}
up() { for t in 1 2 3; do (cd /tmp && $C upload -s $SES "$1" "$2" 2>&1) | grep -q Uploaded && { echo -n "1 "; return 0; }; sleep 2; done; echo -n "FAIL($1) "; return 1; }
up_big() {
  rm -rf $S/parts; mkdir -p $S/parts; (cd $S/parts && split -b 40M -d "$1" up.part.)
  for f in $S/parts/up.part.*; do up $f /content/up/$(basename $f) >/dev/null || return 1; done
  local tx=$(( 190 + $(stat -c %s "$1") / 16000000 ))  # v15-R13 VM 2: 이어 하기 파일 5.2GB는 VM에서 잇기·md5에 190초를 넘을 수 있어 크기에 맞춰 늘림(0.87GB 244초, 5.2GB 515초)
  vm=$(echo "import subprocess; print('MD5', subprocess.run('mkdir -p \$(dirname $2) && cat /content/up/up.part.* > $2 && rm /content/up/up.part.* && md5sum $2', shell=True, capture_output=True, text=True).stdout)" | (cd /tmp && timeout $(( tx + 10 )) $C exec -s $SES --timeout $tx 2>&1) | grep MD5 | awk '{print $2}')
  loc=$(md5sum "$1" | cut -c1-32); rm -rf $S/parts
  if [ "$vm" = "$loc" ]; then echo "ok $(basename $1) $loc"; else echo "MD5 MISMATCH $(basename $1): vm=$vm local=$loc"; return 1; fi
}
vmexec() { (cd /tmp && timeout ${2:-120} $C exec -s $SES --timeout $(( ${2:-120} - 10 )) 2>&1) <<< "$1" | grep -v "version\|update\|silence\|^$"; }
