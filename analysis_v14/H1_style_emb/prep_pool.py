"""실험 14-H1 풀 표본 (design.md 3.1, 재현 점검 R8). .venv로 실행합니다.

analysis_corpus/common.py의 load_pool()(라벨 18개, train과 정규화 텍스트가 같은 지문 제외) → sample_pool(pool, 2000, seed=0)
(match_weight 비례, 노트북과 같은 논리). 풀 id를 얻으려고 load_pool에 열 "id"만 더하고, 뽑는 논리는 그대로입니다.
저장 out/v14/H1/pool_sample.parquet: 풀 id, model, y(h1lib LABELS 번호), text, text_sha1 (이 순서로 임베딩).
R8: 라벨마다 2,000행, train과 정규화 텍스트가 같은 행 0개, 다시 뽑아 같음(같은 열로 한 번 + 기본 열로 한 번).

사용: .venv/bin/python -I -W ignore analysis_v14/H1_style_emb/prep_pool.py
"""
import hashlib
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
from common import LABELS as C_LABELS, load_pool, load_train, norm, sample_pool  # noqa: E402
from h1lib import LABELS  # noqa: E402

N_PER, SEED = 2000, 0
OUT = ROOT / "out/v14/H1/pool_sample.parquet"
DONE, FAIL = "### H1 표본 끝", "### H1 표본 실패"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    t0 = time.time()
    assert list(C_LABELS) == LABELS, "common.LABELS와 h1lib.LABELS 순서가 다릅니다."
    log(f"== 풀 표본 (design 3.1): load_pool(id 열 추가) → sample_pool(pool, {N_PER}, seed={SEED})")
    pool = load_pool(columns=("id", "text", "model", "match_weight"))
    log(f"  load_pool: {len(pool)}행, 라벨 {pool.model.nunique()}개 | 풀 id 중복 {int(pool.id.duplicated().sum())}개 "
        f"({time.time() - t0:.1f}초)")
    cnt = pool.model.value_counts()
    pos = pool.groupby("model").match_weight.apply(lambda s: int((s.fillna(0) > 0).sum()))
    log("  라벨별 풀 행 수 / match_weight > 0 행 수: " + ", ".join(f"{l} {cnt[l]}/{pos[l]}" for l in LABELS))
    S = sample_pool(pool, N_PER, seed=SEED)

    # R8
    per = S.model.value_counts()
    ok_n = len(S) == N_PER * len(LABELS) and all(per.get(l, 0) == N_PER for l in LABELS)
    log(f"  R8-1 라벨마다 {N_PER}행: 전체 {len(S)}행, 라벨별 최소 {per.min()} 최대 {per.max()} -> {tf(ok_n)}")
    tn = set(load_train().text.map(norm))
    ov = int(S.text.map(norm).isin(tn).sum())
    log(f"  R8-2 train과 정규화 텍스트가 같은 행 {ov}개 (기준 0) -> {tf(ov == 0)}")
    S2 = sample_pool(load_pool(columns=("id", "text", "model", "match_weight")), N_PER, seed=SEED)
    same2 = (S2.id.values == S.id.values).all() and (S2.text.values == S.text.values).all()
    S3 = sample_pool(load_pool(), N_PER, seed=SEED)
    same3 = len(S3) == len(S) and (S3.text.values == S.text.values).all() and (S3.model.values == S.model.values).all()
    log(f"  R8-3 다시 뽑아 같음: 같은 열(id 포함) {tf(same2)}, 기본 열(text, model, match_weight) {tf(same3)}")
    dup = int(S.id.duplicated().sum())
    log(f"  표본 안 풀 id 중복 {dup}개")
    ok = ok_n and ov == 0 and same2 and same3 and dup == 0

    out = pd.DataFrame(dict(id=S.id.astype(str).values, model=S.model.values, y=S.model.map(LABELS.index).astype(np.int64).values,
                            text=S.text.astype(str).values))
    out["text_sha1"] = out.text.map(lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest())
    if not ok:
        log(f"{FAIL}: R8 어긋남")
        sys.exit(2)
    if OUT.exists():
        old = pd.read_parquet(OUT)
        same_old = len(old) == len(out) and (old.id.values == out.id.values).all() and (old.text_sha1.values == out.text_sha1.values).all()
        log(f"  이미 있는 {OUT.relative_to(ROOT)}와 같음 {tf(same_old)} (다르면 덮어쓰지 않고 실패)")
        if not same_old:
            log(f"{FAIL}: 기존 표본과 다름")
            sys.exit(2)
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(OUT, index=False)
    nw = out.text.str.split().str.len()
    log(f"  저장 {OUT.relative_to(ROOT)}: {len(out)}행, 열 {list(out.columns)} | 공백 단어 수 중앙값 {nw.median():.0f}, "
        f"최대 {nw.max()} | 문자 수 최대 {out.text.str.len().max()}")
    log(f"  첫 3행: {out[['id', 'model', 'text_sha1']].head(3).to_dict('records')}")
    log(f"{DONE} ({time.time() - t0:.1f}초)")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
