#!/usr/bin/env bash
# 08_hard_pairs.md 5.5절 실험: n-gram 분기의 풀 표본에서 claude-fable-5 · glm-5.3 · glm-5.3-flash만 출처 균형 표본으로 바꿔
# 기준선(n5000_bal = v8 n-gram)과 OOF를 비교합니다. CPU만 씁니다. 서버(저장소 루트)에서 실행합니다.
#
#   nohup bash analysis_hard_pairs/run_source_balance.sh > analysis_hard_pairs/logs/ngram_source_balance.log 2>&1 &
#
# 단계: 풀 확인 → (없으면) 기준선 prepare/fit → prepare 5000src → fit n5000src_bal → 평가
# 예상 시간: prepare 약 10분, fit 약 22분(서버 4코어 기준, 실험 8의 n5000_bal 21.3분). 최대 메모리 약 6.5GB.
# 결과: out/pool/ngram_oof_n5000src_bal.npz(git 제외), analysis_hard_pairs/logs/ngram_source_balance_eval.log
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
POOL=data/open-pool/ntl_open_pool.parquet
WANT=10d1c13b5a9f9a8c3c2cf64a1d4508b8  # v8~v10 커널이 쓴 11/18 고정판(231,036행)

stamp() { echo "### $(date '+%F %T') $*"; }

stamp "시작 (commit $(git rev-parse --short HEAD))"
# 노트북은 NTL_INPUT(기본 data/) 아래에서 ntl_open_pool.parquet을 하나만 찾아야 합니다
mapfile -t hits < <(find data -name ntl_open_pool.parquet)
[ "${#hits[@]}" -eq 1 ] && [ "${hits[0]}" = "$POOL" ] || { stamp "data/ 아래 풀 파일이 하나가 아님: ${hits[*]}"; exit 1; }
got=$(md5sum "$POOL" | cut -d' ' -f1)
[ "$got" = "$WANT" ] || { stamp "풀 md5가 고정판과 다름: $got (기대 $WANT)"; exit 1; }
stamp "풀 확인: $POOL md5 $got"

if [ ! -f out/pool/ngram_oof_n5000_bal.npz ]; then
  stamp "기준선 OOF가 없어 새로 만듦"
  $PY -I -W ignore analysis_pool/pool_oof.py prepare 5000
  $PY -I -W ignore analysis_pool/pool_oof.py fit n5000_bal
else
  stamp "기준선 OOF 있음: out/pool/ngram_oof_n5000_bal.npz (실험 8, OOF BA 0.5012)"
fi

stamp "prepare 5000src"
$PY -I -W ignore analysis_pool/pool_oof.py prepare 5000src
stamp "fit n5000src_bal"
$PY -I -W ignore analysis_pool/pool_oof.py fit n5000src_bal
stamp "평가"
$PY -I -W ignore analysis_hard_pairs/ngram_source_balance_eval.py | tee analysis_hard_pairs/logs/ngram_source_balance_eval.log
stamp "끝"
