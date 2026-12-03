#!/usr/bin/env bash
# 서버 ↔ 사용자 PC(WSL) 사이 파일·보고를 S1이 직접 옮기는 도구 (오케스트레이터 손 중계를 대신함).
# ssh는 서버 → PC 한 방향만 됩니다. 그래서 PC의 보고도 서버가 당겨 옵니다.
# 기존 파일을 지우지 않습니다(rsync --delete 없음). 받는 쪽에 같은 이름의 다른 파일이 있으면 덮어쓰지 않고 멈춥니다
# (덮어쓰기는 사용자 승인 사항). 꼭 덮어써야 하면 FORCE=1.
#
#   wsl_sync.sh gpu                      PC GPU 사용률·메모리 한 줄
#   wsl_sync.sh push <경로>...           저장소 기준 경로를 PC 같은 경로로 넣음 (스펙, OOF, 가중치)
#   wsl_sync.sh pull <경로>...           PC의 같은 경로를 서버로 가져옴 (예: out/v15/H3/), md5 표를 찍음
#   wsl_sync.sh poll                     PC 보고함(out/orchestration/wsl/outbox/)의 새 파일을 가져와 이름을 찍음
#   wsl_sync.sh wait <glob> [분]         보고함에 <glob> 파일이 올 때까지 2분마다 poll (기본 최대 1440분)
#                                        S1이 백그라운드 명령으로 걸어 두면 판정이 오는 즉시 깨어납니다
#   DRY=1 을 앞에 붙이면 rsync -n (아무것도 옮기지 않고 무엇이 옮겨질지만 봄)
set -euo pipefail
HOST="${WSL_HOST:-linux@6p-wsl}"
RROOT="${WSL_ROOT:-/home/linux/jw/name-that-llm}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15)
RS=(rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=15")
[ "${DRY:-0}" = 1 ] && RS+=(-n -v)
[ "${FORCE:-0}" = 1 ] || RS+=(--ignore-existing)
OUTBOX="out/orchestration/wsl/outbox"
cd "$ROOT"

# --ignore-existing으로 건너뛴 파일 가운데 내용이 다른 것이 있으면 알립니다 (조용히 옛 파일을 쓰는 일을 막음)
differ() { # $1 = 보내는 쪽, $2 = 받는 쪽 (rsync 형식)
  local d
  d="$(rsync -a -n -c --itemize-changes -e "ssh -o BatchMode=yes -o ConnectTimeout=15" "$1" "$2" | grep -E '^[<>]f[^+]' || true)"
  if [ -n "$d" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "!! 받는 쪽에 내용이 다른 같은 이름 파일이 있어 건너뜀 (덮어쓰려면 사용자 승인 뒤 FORCE=1):"; echo "$d" | head -20; return 3
  fi
}

case "${1:-}" in
  gpu)
    "${SSH[@]}" "$HOST" "/usr/lib/wsl/lib/nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader" ;;
  push)
    shift; rc=0
    for p in "$@"; do
      [ -e "$p" ] || { echo "없음: $p"; exit 2; }
      [ "${DRY:-0}" = 1 ] || "${SSH[@]}" "$HOST" "mkdir -p '$RROOT/$(dirname "$p")'"
      src="$p"; [ -d "$p" ] && src="${p%/}/"
      dst="$HOST:$RROOT/${p%/}"; [ -d "$p" ] && dst="$dst/"
      "${RS[@]}" "$src" "$dst"
      differ "$src" "$dst" || rc=3
      echo "push $p"
    done; exit $rc ;;
  pull)
    shift; rc=0
    for p in "$@"; do
      mkdir -p "$(dirname "${p%/}")"
      src="$HOST:$RROOT/${p%/}"; dst="${p%/}"
      if "${SSH[@]}" "$HOST" "test -d '$RROOT/${p%/}'"; then src="$src/"; dst="$dst/"; mkdir -p "$dst"; fi
      "${RS[@]}" "$src" "$dst"
      differ "$src" "$dst" || rc=3
      echo "pull $p"
      [ "${DRY:-0}" = 1 ] || find "${p%/}" -type f -newermt "-10 minutes" -size +1k 2>/dev/null | head -50 | xargs -r md5sum
    done; exit $rc ;;
  poll)
    mkdir -p "$OUTBOX"
    "${SSH[@]}" "$HOST" "test -d '$RROOT/$OUTBOX'" || { echo "(PC에 보고함 없음: $OUTBOX)"; exit 0; }
    before="$(ls "$OUTBOX" 2>/dev/null | sort)"
    "${RS[@]}" "$HOST:$RROOT/$OUTBOX/" "$OUTBOX/" >/dev/null
    comm -13 <(echo "$before") <(ls "$OUTBOX" | sort) | sed "s|^|새 보고: $OUTBOX/|" ;;
  wait)
    pat="${2:?glob 필요 (예: 'H3_verdict*')}"; max="${3:-1440}"; t=0
    while [ "$t" -lt "$max" ]; do
      "$0" poll >/dev/null 2>&1 || true
      # shellcheck disable=SC2086
      if compgen -G "$OUTBOX/$pat" >/dev/null; then ls -1 $OUTBOX/$pat; exit 0; fi
      sleep 120; t=$((t + 2))
    done
    echo "시간 초과: $pat ($max분)"; exit 4 ;;
  *) sed -n 2,15p "$0"; exit 2 ;;
esac
