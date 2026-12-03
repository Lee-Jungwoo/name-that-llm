"""실험 14-H21 데이터 (design.md 2.1 풀 묶음·분할, 2.2 지문 피처 s 35개, 재현 점검 R2). .venv로 실행합니다.

- 풀: analysis_corpus/common.py load_pool(columns=("id", "text", "model", "prompt_canon", "match_weight")) (import만).
- 묶음: prompt_canon이 같은 행, 서로 다른 라벨 3개 이상. (묶음, 라벨) 칸마다 지문 하나: rng = default_rng(0),
  묶음을 prompt_canon 순(파이썬 문자열 정렬), 라벨을 LABELS 순으로 돌며 그 칸의 행(풀 id 순 정렬) 중 하나를 rng.integers(n)로 균등 추출.
- 분할: crc32(prompt_canon) % 5 == 0 → VAL_P, 나머지 TRAIN_P. crc32 % 2 → 반 A(0)·반 B(1).
- s 35개: 문체 27개(common.stylo_feats, STYLO_NAMES 순서, 0 이상 assert 뒤 log1p) + 구조 8개(설계 2.2).
  표준화 값 = TRAIN_P 칸의 평균·표준편차(ddof 0, 0이면 1).
저장: out/v14/H21/data/pool_set.parquet, out/v14/H21/data/feat_s.npz.

사용: .venv/bin/python -I -W ignore analysis_v14/H21_set_model/h21_data.py
"""
import hashlib
import math
import re
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
from common import LABELS as C_LABELS, STYLO_NAMES, load_pool, load_train, norm, stylo_feats  # noqa: E402
from h1lib import LABELS  # noqa: E402

OUTD = ROOT / "out/v14/H21/data"
POOL_PQ = ROOT / "data/open-pool/ntl_open_pool.parquet"
DONE, FAIL = "### H21 데이터 끝", "### H21 데이터 실패"
EXPECT = dict(n_pool=231036, n_bundles=17401, n_cells=149548, n_val=3406)
STRUCT_NAMES = ["log1p_lines", "log1p_paras", "bullet_ratio", "numbered_ratio", "log1p_headings", "log1p_bold",
                "log1p_words_per_line", "colon_end_ratio"]
WORD_RE = re.compile(r"[A-Za-z’']+")
BULLET_RE = re.compile(r"^\s*[-*•]\s")
NUM_RE = re.compile(r"^\s*\d+[.)]\s")
HEAD_RE = re.compile(r"^#{1,6}\s")
COLON_RE = re.compile(r":\s*$")
T0 = time.time()


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def struct_feats(text):
    """설계 2.2 구조 8개. 줄 = text.split("\\n")에서 공백만인 줄을 뺀 것."""
    lines = [l for l in text.split("\n") if l.strip()]
    nl = len(lines)
    paras = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    ratio = lambda rx, fn: (sum(1 for l in lines if fn(rx, l)) / nl) if nl else 0.0  # noqa: E731
    wpl = float(np.mean([len(WORD_RE.findall(l)) for l in lines])) if nl else 0.0
    return [math.log1p(nl), math.log1p(len(paras)), ratio(BULLET_RE, re.match), ratio(NUM_RE, re.match),
            math.log1p(sum(1 for l in lines if HEAD_RE.match(l))), math.log1p(text.count("**") // 2),
            math.log1p(wpl), ratio(COLON_RE, re.search)]


def s_raw(texts):
    """s 35개(표준화 전): 문체 27개 log1p + 구조 8개."""
    sty = np.array([stylo_feats(t) for t in texts], dtype=np.float64)
    assert sty.shape[1] == 27 == len(STYLO_NAMES)
    assert (sty >= 0).all(), f"문체 피처에 음수 {int((sty < 0).sum())}개"
    st = np.array([struct_feats(t) for t in texts], dtype=np.float64)
    return np.hstack([np.log1p(sty), st])


def build_set(pool):
    """설계 2.1 풀 묶음 (결정적). 반환: 칸 DataFrame (묶음 prompt_canon 순, 라벨 LABELS 순)."""
    nlab = pool.groupby("prompt_canon").model.nunique()
    keep = sorted(nlab.index[nlab >= 3].tolist())
    sub = pool[pool.prompt_canon.isin(set(keep))]
    groups = {k: g for k, g in sub.groupby(["prompt_canon", "model"], sort=False)}
    rng = np.random.default_rng(0)
    recs = []
    for pc in keep:
        for lab in LABELS:
            g = groups.get((pc, lab))
            if g is None:
                continue
            g = g.sort_values("id")
            r = g.iloc[int(rng.integers(len(g)))]
            recs.append((r.id, lab, LABELS.index(lab), pc))
    df = pd.DataFrame(recs, columns=["id", "model", "y", "prompt_canon"])
    crc = df.prompt_canon.map(lambda s: zlib.crc32(s.encode()))
    df["split"] = np.where(crc % 5 == 0, "VAL_P", "TRAIN_P")
    df["half"] = np.where(crc % 2 == 0, "A", "B")
    txt = pool.set_index("id").loc[df.id, "text"].values
    df["text_sha1"] = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in txt]
    df["y"] = df.y.astype(np.int64)
    return df, len(keep), txt


def main():
    assert list(C_LABELS) == LABELS
    log(f"== 1. 풀 읽기 (load_pool, id·prompt_canon 열 추가) {el()}")
    pool = load_pool(columns=("id", "text", "model", "prompt_canon", "match_weight"))
    raw = pd.read_parquet(POOL_PQ, columns=["id", "text", "model", "flag_near_train_prompt", "flag_train_prompt_regen"])
    raw18 = raw[raw.model.isin(LABELS)]
    tn = set(load_train().text.map(norm))
    n_excl = len(raw18) - len(pool)
    ov = int(pool.text.map(norm).isin(tn).sum())
    fl = raw.set_index("id").loc[pool.id, ["flag_near_train_prompt", "flag_train_prompt_regen"]]
    f1, f2 = int(fl.flag_near_train_prompt.sum()), int(fl.flag_train_prompt_regen.sum())
    log(f"  load_pool {len(pool)}행 (기대 {EXPECT['n_pool']}), 라벨 18개 원본 {len(raw18)}행 → train 정규화 텍스트 같은 행 제외 {n_excl}행 | "
        f"풀 id 중복 {int(pool.id.duplicated().sum())} | prompt_canon 결측 {int(pool.prompt_canon.isna().sum())}")
    log(f"  R2-a 플래그 flag_near_train_prompt True {f1}행, flag_train_prompt_regen True {f2}행 (기준 0) | "
        f"R2-b train과 정규화 텍스트가 같은 행 {ov}행 (기준 0)")

    log(f"\n== 2. 풀 묶음 (서로 다른 라벨 3개 이상, 칸마다 하나) {el()}")
    df, nb, txt = build_set(pool)
    nval = df[df.split == "VAL_P"].prompt_canon.nunique()
    log(f"  묶음 {nb} (기대 {EXPECT['n_bundles']}), 칸 {len(df)} (기대 {EXPECT['n_cells']}), VAL_P 묶음 {nval} (기대 {EXPECT['n_val']}) "
        f"/ 칸 {int((df.split == 'VAL_P').sum())} | TRAIN_P 묶음 {df[df.split == 'TRAIN_P'].prompt_canon.nunique()} / 칸 "
        f"{int((df.split == 'TRAIN_P').sum())}")
    log(f"  반 A 묶음 {df[df.half == 'A'].prompt_canon.nunique()} / 칸 {int((df.half == 'A').sum())} | 반 B 묶음 "
        f"{df[df.half == 'B'].prompt_canon.nunique()} / 칸 {int((df.half == 'B').sum())}")
    cnt = df.model.value_counts()
    log("  라벨별 칸 수: " + ", ".join(f"{l} {cnt.get(l, 0)}" for l in LABELS)
        + f" | 최소 {cnt.idxmin()} {cnt.min()}, 최대 {cnt.idxmax()} {cnt.max()}")
    bs = df.groupby("prompt_canon").size()
    log(f"  묶음 크기(라벨 수) 분포: " + ", ".join(f"{k}:{v}" for k, v in bs.value_counts().sort_index().items()))
    df2, nb2, _ = build_set(load_pool(columns=("id", "text", "model", "prompt_canon", "match_weight")))
    same = nb2 == nb and df2.equals(df)
    log(f"  R2-c 다시 만들어 같음 {tf(same)}")
    ok = (f1 == 0 and f2 == 0 and ov == 0 and len(pool) == EXPECT["n_pool"] and nb == EXPECT["n_bundles"]
          and len(df) == EXPECT["n_cells"] and nval == EXPECT["n_val"] and same)
    OUTD.mkdir(parents=True, exist_ok=True)
    pq = OUTD / "pool_set.parquet"
    if pq.exists():
        old = pd.read_parquet(pq)
        same_old = old.equals(df)
        log(f"  이미 있는 {pq.relative_to(ROOT)}와 같음 {tf(same_old)} (다르면 덮어쓰지 않고 실패)")
        ok &= same_old
    log(f"  R2 (플래그 0, train 겹침 0, 묶음·칸·VAL_P 수, 다시 만들어 같음) -> {'맞음' if ok else '틀림'}")
    if not ok:
        log(f"{FAIL}: 재현 점검 R2 어긋남")
        sys.exit(2)
    if not pq.exists():
        df.to_parquet(pq, index=False)
    log(f"  저장 {pq.relative_to(ROOT)}: {len(df)}행, 열 {list(df.columns)}")

    log(f"\n== 3. 지문 피처 s 35개 (문체 27 log1p + 구조 8) {el()}")
    S_pool = s_raw(txt)
    log(f"  풀 칸 {S_pool.shape} {el()}")
    D = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    ids = np.asarray(D["ids"]).astype(str)
    train = load_train().set_index("id").loc[ids].reset_index()
    assert (train.model.map(LABELS.index).values == D["y"]).all()
    S_train = s_raw(train.text.tolist())
    test = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
    test["text"] = test.text.fillna("").astype(str)
    S_test = s_raw(test.text.tolist())
    tr = (df.split == "TRAIN_P").values
    mu = S_pool[tr].mean(0)
    sd = S_pool[tr].std(0)
    # 상수 피처는 부동소수 반올림으로 표준편차가 0이 아니라 1e-12 정도로 나옵니다(예: log1p(1) 11만 개의 평균).
    # 설계의 "표준편차 0"을 상대 허용 1e-9(평균 절댓값 기준)로 봅니다. 그래야 z가 0이 됩니다.
    zero = sd <= 1e-9 * np.maximum(1.0, np.abs(mu))
    n0 = int(zero.sum())
    sd = np.where(zero, 1.0, sd)
    log(f"  표준편차 0(허용 1e-9)인 피처: {[n for n, z_ in zip([*STYLO_NAMES, *STRUCT_NAMES], zero) if z_]}")
    names = [f"sty_{n}" for n in STYLO_NAMES] + [f"st_{n}" for n in STRUCT_NAMES]
    z = lambda S: (S - mu) / sd  # noqa: E731
    fin = all(np.isfinite(a).all() for a in (S_pool, S_train, S_test))
    nl = lambda ts: float(np.mean(["\n" in t for t in ts]))  # noqa: E731
    log(f"  train {S_train.shape} (oof_v10 ids 순서), test {S_test.shape} | 표준편차 0인 피처 {n0}개 | 모두 유한 {tf(fin)} | "
        f"줄바꿈이 있는 지문 비율: 풀 칸 {nl(txt):.4f}, train {nl(train.text.tolist()):.4f}, test {nl(test.text.tolist()):.4f}")
    zp, zt = z(S_pool), z(S_train)
    log(f"  상수 피처의 z 최대 절댓값: 풀 {float(np.abs(zp[:, zero]).max()) if n0 else 0:.3g}, train {float(np.abs(zt[:, zero]).max()) if n0 else 0:.3g}")
    log("  피처별 TRAIN_P 평균 / 표준편차 / train z 평균: ")
    for i, n in enumerate(names):
        log(f"    {n:28s} {mu[i]:9.4f} {sd[i]:9.4f} {z(S_train)[:, i].mean():+.3f}")
    if not fin:
        log(f"{FAIL}: s 피처에 유한하지 않은 값")
        sys.exit(2)
    np.savez_compressed(OUTD / "feat_s.npz", names=np.array(names), pool_ids=df.id.values.astype(str), S_pool=S_pool,
                        train_ids=ids, S_train=S_train, test_ids=test.id.values.astype(str), S_test=S_test, mu=mu, sd=sd,
                        Z_pool=z(S_pool), Z_train=z(S_train), Z_test=z(S_test))
    log(f"  저장 {(OUTD / 'feat_s.npz').relative_to(ROOT)}")
    log(f"{DONE} {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
