"""실험 14-H21 풀 교차 n-gram 점수 f (design.md 2.3, 재현 점검 R3). .venv로 실행합니다.

v11 n-gram 분기의 정의를 노트북 name_that_llm_v11.ipynb에서 그대로 읽어 exec합니다(복사본 없음):
- 셀 8의 `CFG = dict(...)` 문장(svc_c 0.1, stylo_alpha 0.2, ngram_pool_balance True),
- 셀 16의 앞부분(FUNCTION_WORDS ~ MultiViewVectorizer 정의, `ng_pool = sample_pool(` 직전까지):
  VIEWS 4개 TF-IDF, 문체 27개 stylo_raw, stylo_block, with_stylo, MultiViewVectorizer.
fit은 노트북 fit_svc와 같은 순서입니다(with_stylo → vstack → float64 → LinearSVC(C=CFG["svc_c"]).fit(sample_weight)).
다른 점은 설계 2.3대로 train 행을 넣지 않는 것 하나입니다. 그래서
- 풀 행 가중치 = 노트북 셀 16의 식 (행 수 / 있는 라벨 수) / (그 라벨 행 수) (ngram_pool_balance), 반 안에서 계산,
- 문체 블록 표준화 값 = 노트북은 fold의 train 행으로 구하지만 여기는 train 행이 없으므로 그 모델의 학습 행(반)으로 구합니다
  (설계에 적히지 않은 부분, R3 '학습 행 ∩ train = ∅'을 지키는 쪽으로 정함).
모델 A = 반 A 칸만(어휘도 반 A로 fit), 모델 B = 반 B 칸만. 반 B 칸 ← 모델 A, 반 A 칸 ← 모델 B, train 2,699행·test ← 모델 A.
T_ng = h1lib best_t(풀 전체 교차 점수, y), f = lsm(점수, T_ng).
저장: out/v14/H21/data/feat_f.npz.

사용: .venv/bin/python -I -W ignore analysis_v14/H21_set_model/h21_ngram.py
"""
import ast
import gc
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
from common import load_pool, load_train, norm  # noqa: E402
from h1lib import LABELS, bas, best_t, lsm  # noqa: E402

DATA = ROOT / "out/v14/H21/data"
DONE, FAIL = "### H21 n-gram 끝", "### H21 n-gram 실패"
K = len(LABELS)
T0 = time.time()


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def rss_gb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM"):
                return int(line.split()[1]) / 2**20
    return float("nan")


# ---------------------------------------------------------------- 노트북 n-gram 정의 그대로 읽기
_nb = json.load(open(ROOT / "name_that_llm_v11.ipynb", encoding="utf-8"))
_cells = ["".join(c["source"]) for c in _nb["cells"] if c["cell_type"] == "code"]
_setup = next(c for c in _cells if c.startswith("import gc, glob"))
_ngc = next(c for c in _cells if c.startswith("FUNCTION_WORDS"))
NS = dict(np=np, re=re, sparse=sparse, TfidfVectorizer=TfidfVectorizer, pool=None)
_cfg = next(n for n in ast.parse(_setup).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "CFG")
exec(compile(ast.Module(body=[_cfg], type_ignores=[]), "<v11 cell CFG>", "exec"), NS)
_cut = _ngc.index("ng_pool = sample_pool(")
exec(compile(_ngc[:_cut], "<v11 n-gram cell>", "exec"), NS)
CFG, VIEWS, MultiViewVectorizer = NS["CFG"], NS["VIEWS"], NS["MultiViewVectorizer"]
stylo_raw, with_stylo = NS["stylo_raw"], NS["with_stylo"]


def balance_w(yy):
    """노트북 셀 16의 풀 행 가중치 식 (ngram_pool_balance True)."""
    cnt = np.bincount(yy, minlength=K)
    return (len(yy) / (cnt > 0).sum() / np.maximum(cnt, 1))[yy]


def fit_half(texts, yy, S):
    vec = MultiViewVectorizer()
    X = vec.fit_transform(texts)
    stats = (S.mean(0), S.std(0) + 1e-6)
    X_fit = with_stylo(X, S, stats).astype(np.float64)
    del X
    gc.collect()
    w = balance_w(yy)
    t1 = time.time()
    model = LinearSVC(C=CFG["svc_c"])
    model.fit(X_fit, yy, sample_weight=w)
    model.stylo_stats = stats
    info = dict(n=len(yy), n_feat=X_fit.shape[1], fit_s=time.time() - t1, w_min=float(w.min()), w_max=float(w.max()),
                w_mean=float(w.mean()), n_iter=int(np.max(model.n_iter_)))
    del X_fit
    gc.collect()
    return vec, model, info


def score(vec, model, texts, S):
    return model.decision_function(with_stylo(vec.transform(texts), S, model.stylo_stats)).astype(np.float64)


def main():
    log(f"== 0. 입력 {el()}")
    log(f"  v11 노트북 CFG: svc_c {CFG['svc_c']}, stylo_alpha {CFG['stylo_alpha']}, ngram_pool_balance {CFG['ngram_pool_balance']} | "
        f"VIEWS " + ", ".join(f"{n}({o.get('analyzer')}, {o.get('ngram_range')}, max {o.get('max_features')}, ×{w})" for n, _, o, w in VIEWS))
    assert CFG["ngram_pool_balance"] is True
    ps = pd.read_parquet(DATA / "pool_set.parquet")
    pool = load_pool(columns=("id", "text", "model", "prompt_canon", "match_weight")).set_index("id")
    txt = pool.loc[ps.id, "text"].astype(str).values
    import hashlib
    assert all(hashlib.sha1(t.encode("utf-8")).hexdigest() == h for t, h in zip(txt, ps.text_sha1.values)), "pool_set text_sha1 불일치"
    del pool
    y = ps.y.values.astype(np.int64)
    A, B = (ps.half == "A").values, (ps.half == "B").values
    D = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    ids = np.asarray(D["ids"]).astype(str)
    yt = D["y"]
    train = load_train().set_index("id").loc[ids].reset_index()
    assert (train.model.map(LABELS.index).values == yt).all()
    test = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
    test["text"] = test.text.fillna("").astype(str)
    log(f"  풀 칸 {len(ps)} (반 A {int(A.sum())}, 반 B {int(B.sum())}) | train {len(train)} | test {len(test)} {el()}")

    # R3
    log(f"\n== 1. 재현 점검 R3 (학습·어휘 fit 행의 분리) {el()}")
    pid = ps.id.values.astype(str)
    tids = set(train.id.astype(str))
    ok3 = True
    for nm, fit_m, other_m in (("모델 A", A, B), ("모델 B", B, A)):
        fit_ids = set(pid[fit_m])
        n1, n2 = len(fit_ids & set(pid[other_m])), len(fit_ids & tids)
        ok3 &= n1 == 0 and n2 == 0
        log(f"  {nm}: 학습(=어휘 fit) 풀 id {len(fit_ids)}개 ∩ 반대 반 id {n1}개, ∩ train id {n2}개 (기준 0, 0)")
    pc = ps.prompt_canon.values
    nbx = len(set(pc[A]) & set(pc[B]))
    tn = set(train.text.map(norm))
    ntr = int(pd.Series(txt).map(norm).isin(tn).sum())
    sha_a, sha_b = set(ps.text_sha1[A]), set(ps.text_sha1[B])
    log(f"  참고: 두 반에 함께 있는 묶음(prompt_canon) {nbx}개 | 풀 칸 중 train과 정규화 텍스트가 같은 칸 {ntr}개 | "
        f"두 반에 같은 텍스트(sha1) {len(sha_a & sha_b)}개")
    log(f"  R3 -> {'맞음' if ok3 and nbx == 0 else '틀림'}")
    if not (ok3 and nbx == 0):
        log(f"{FAIL}: 재현 점검 R3 어긋남")
        sys.exit(2)

    log(f"\n== 2. 문체 27개 (노트북 stylo_raw) {el()}")
    S = stylo_raw(txt)
    S_tr, S_te = stylo_raw(train.text), stylo_raw(test.text)
    log(f"  풀 {S.shape}, train {S_tr.shape}, test {S_te.shape} {el()}")

    score_pool = np.zeros((len(ps), K))
    out = {}
    for nm, fit_m, pred_m in (("A", A, B), ("B", B, A)):
        log(f"\n== 3{nm}. 모델 {nm}: 반 {nm} 칸으로 어휘 fit + LinearSVC {el()}")
        vec, model, info = fit_half(list(txt[fit_m]), y[fit_m], S[fit_m])
        log(f"  학습 행 {info['n']}, 특성 {info['n_feat']}, fit {info['fit_s'] / 60:.1f}분, liblinear 반복 최대 {info['n_iter']} | "
            f"풀 가중치 최소 {info['w_min']:.4f} / 최대 {info['w_max']:.4f} / 평균 {info['w_mean']:.4f} | 최대 RSS {rss_gb():.1f}GB {el()}")
        score_pool[pred_m] = score(vec, model, list(txt[pred_m]), S[pred_m])
        out[f"train_{nm}"] = score(vec, model, train.text.tolist(), S_tr)
        if nm == "A":
            out["test_A"] = score(vec, model, test.text.tolist(), S_te)
        log(f"  반 {'B' if nm == 'A' else 'A'} 칸 교차 점수 BA {bas(y[pred_m], score_pool[pred_m].argmax(1)):.4f} | "
            f"train 점수 BA {bas(yt, out[f'train_{nm}'].argmax(1)):.4f} {el()}")
        del vec, model
        gc.collect()

    log(f"\n== 4. 온도와 기록 {el()}")
    T_ng = best_t(score_pool, y)
    f_pool, f_train, f_test = lsm(score_pool, T_ng), lsm(out["train_A"], T_ng), lsm(out["test_A"], T_ng)
    nll = -f_pool[np.arange(len(y)), y].mean()
    log(f"  T_ng = best_t(풀 전체 교차 점수, y) {T_ng} | 풀 교차 NLL {nll:.4f} (균등 {np.log(K):.4f})")
    ng8 = D["ng_logits"]
    log(f"  풀 교차 BA 전체 {bas(y, score_pool.argmax(1)):.4f} | TRAIN_P {bas(y[ps.split.values == 'TRAIN_P'], score_pool[ps.split.values == 'TRAIN_P'].argmax(1)):.4f} | "
        f"VAL_P {bas(y[ps.split.values == 'VAL_P'], score_pool[ps.split.values == 'VAL_P'].argmax(1)):.4f}")
    log(f"  train BA: 모델 A {bas(yt, out['train_A'].argmax(1)):.4f}, 모델 B(참고) {bas(yt, out['train_B'].argmax(1)):.4f} | "
        f"v8 n-gram OOF(oof_v10 ng_logits) BA {bas(yt, ng8.argmax(1)):.4f}")
    agree = float((out["train_A"].argmax(1) == ng8.argmax(1)).mean())
    log(f"  train에서 f argmax(모델 A)와 v8 n-gram argmax 일치율 {agree:.4f} | 모델 A·B train argmax 일치율 "
        f"{float((out['train_A'].argmax(1) == out['train_B'].argmax(1)).mean()):.4f}")
    rec = lambda yy, p, k: float((p[yy == k] == k).mean())  # noqa: E731
    log("  라벨별 recall (풀 교차 / train 모델 A): " + ", ".join(
        f"{l} {rec(y, score_pool.argmax(1), k):.3f}/{rec(yt, out['train_A'].argmax(1), k):.3f}" for k, l in enumerate(LABELS)))
    fin = all(np.isfinite(a).all() for a in (f_pool, f_train, f_test))
    log(f"  모두 유한 {tf(fin)}")
    if not fin:
        log(f"{FAIL}: 유한하지 않은 값")
        sys.exit(2)
    np.savez_compressed(DATA / "feat_f.npz", pool_ids=pid, y_pool=y, half=ps.half.values.astype(str), score_pool=score_pool,
                        train_ids=ids, score_train_A=out["train_A"], score_train_B=out["train_B"],
                        test_ids=test.id.values.astype(str), score_test_A=out["test_A"], T_ng=np.array(T_ng),
                        f_pool=f_pool, f_train=f_train, f_test=f_test)
    log(f"  저장 {(DATA / 'feat_f.npz').relative_to(ROOT)} | 최대 RSS {rss_gb():.1f}GB")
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
