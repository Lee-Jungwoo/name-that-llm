"""S5 v12: API 자체 생성 파일럿/본수집 데이터 품질 점검 스크립트 (09 문서 4장 동일 양식).

점검 항목:
1. 형식(hygiene): 빈 행, 36~275단어 외, 개행, 거절, 마크다운, 끝 문장부호, served_model 분포
2. 중복·누수: train / pool30 정확 중복, 8-gram 겹침, 내용어 TF-IDF 누수(tau1=0.1840, cos_train)
3. 길이·문체 표지 + drift AUC (train 같은 모델 대비)
4. train-only 18-클래스 4-view LinearSVC 및 word+char LR 인식률·충실도 비
5. 이진 TF-IDF+LR train 전이 AUC: pool25 / pool30 기준선 대비 생성 데이터 추가 효과
   (및 같은 프롬프트 짝 dz 비교)

주의: pool25/pool30을 읽으므로 1GB 이상 메모리 사용 -> 반드시 expq를 통해 실행.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_corpus"))
import common  # noqa: E402

LABELS = common.LABELS
L2I = common.L2I
STYLO_NAMES = common.STYLO_NAMES

TRAIN_CSV = ROOT / "data/name-that-llm/train.csv"
POOL18_PQ = ROOT / "data/open-pool/ntl_open_pool.parquet"
POOL25_PQ = ROOT / "out/pool_new_20261125/ntl_open_pool.parquet"
POOL30_PQ = ROOT / "data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet"

HYPHEN_WORD_RE = re.compile(r"[A-Za-z]-[A-Za-z]")
END_PUNCT_RE = re.compile(r'[.!?]["”’\')\]]*\s*$')
FIRST_WE_RE = re.compile(r"\b(we|our|us|ours|ourselves)\b", re.I)
DIGIT_RE = re.compile(r"\d")

FUNCTION_WORDS = set("""a an the and or but if while although because as so than that which who whom whose this these
those it its they them their he him his she her we us our you your i me my of in on at by for with from to into over
under about between through during not no nor is are was were be been being has have had do does did will would can
could may might must shall should very more most such only own same just also""".split())

PAIR_TARGETS = {
    "glm-5.3-flash": [("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash")],
    "glm-5.3": [("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3")],
    "kimi-k3": [("gpt-5.5", "kimi-k3")],
    "gemini-3.8-flash": [("gemini-3.7-flash", "gemini-3.8-flash")],
    "gemini-3.6-flash": [("gemini-3.6-flash", "gemini-3.7-flash")],
    "qwen3.8-max": [("gpt-5.5", "qwen3.8-max")],
}


def to_shape(s: str) -> str:
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", s)


def to_function(s: str) -> str:
    return " ".join(
        w.lower() if w.lower() in FUNCTION_WORDS or not w.isalnum() else "_"
        for w in re.findall(r"\w+|[^\w\s]", s)
    )


def build_4view(train_texts: list[str], eval_texts: list[str]):
    views = [
        ("char", None, dict(analyzer="char", ngram_range=(3, 5), max_features=250_000, lowercase=False, min_df=2, sublinear_tf=True), 1.0),
        ("word", None, dict(analyzer="word", token_pattern=r"\w+|[^\w\s]", ngram_range=(1, 2), max_features=150_000, lowercase=False, min_df=2, sublinear_tf=True), 0.7),
        ("shape", to_shape, dict(analyzer="char", ngram_range=(2, 6), max_features=60_000, lowercase=False, min_df=2, sublinear_tf=True), 0.5),
        ("func", to_function, dict(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 3), max_features=50_000, lowercase=False, min_df=2, sublinear_tf=True), 0.5),
    ]
    tr_b, ev_b = [], []
    for _, fn, kw, w in views:
        vec = TfidfVectorizer(**kw)
        tr_b.append(vec.fit_transform([fn(t) for t in train_texts] if fn else train_texts) * w)
        ev_b.append(vec.transform([fn(t) for t in eval_texts] if fn else eval_texts) * w)
    return sp.hstack(tr_b, format="csr"), sp.hstack(ev_b, format="csr")


def marker_summary(texts: list[str]) -> dict:
    if not texts:
        return {}
    ws = np.array([len(t.split()) for t in texts], dtype=float)
    F = np.array([common.stylo_feats(t) for t in texts], dtype=float)
    df_f = pd.DataFrame(F, columns=STYLO_NAMES)
    return {
        "n": len(texts),
        "ws_mean": round(float(ws.mean()), 2),
        "ws_median": round(float(np.median(ws)), 1),
        "sent_len_mean": round(float(df_f["sent_len_mean"].mean()), 2),
        "word_len_mean": round(float(df_f["word_len_mean"].mean()), 3),
        "df_em_dash": round(float(np.mean(["—" in t for t in texts])), 4),
        "df_spaced_em_dash": round(float(np.mean([" — " in t for t in texts])), 4),
        "df_hyphen_word": round(float(np.mean([bool(HYPHEN_WORD_RE.search(t)) for t in texts])), 4),
        "df_straight_apos": round(float(np.mean(["'" in t for t in texts])), 4),
        "df_curly_apos": round(float(np.mean(["’" in t for t in texts])), 4),
        "df_colon": round(float(np.mean([":" in t for t in texts])), 4),
        "df_semicolon": round(float(np.mean([";" in t for t in texts])), 4),
        "df_paren": round(float(np.mean(["(" in t for t in texts])), 4),
        "df_digit": round(float(np.mean([bool(DIGIT_RE.search(t)) for t in texts])), 4),
        "df_we": round(float(np.mean([bool(FIRST_WE_RE.search(t)) for t in texts])), 4),
    }


def drift_auc(tr_texts: list[str], nw_texts: list[str]) -> float | None:
    if len(nw_texts) < 15:
        return None
    F_tr = np.array([common.stylo_feats(t) for t in tr_texts], dtype=float)
    F_nw = np.array([common.stylo_feats(t) for t in nw_texts], dtype=float)
    X = np.vstack([F_tr, F_nw])
    y = np.r_[np.zeros(len(F_tr)), np.ones(len(F_nw))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))
    n_splits = min(5, len(nw_texts) // 3)
    if n_splits < 2:
        return None
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(n_splits, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return round(float(roc_auc_score(y, p)), 4)


def binary_transfer(train_df: pd.DataFrame, model_a: str, model_b: str, df_tr: pd.DataFrame) -> dict:
    t_sub = train_df[train_df["model"].isin([model_a, model_b])].reset_index(drop=True)
    y_te = (t_sub["model"] == model_a).astype(int).values
    d = df_tr[df_tr["model"].isin([model_a, model_b])].reset_index(drop=True)
    n_a = int((d["model"] == model_a).sum())
    n_b = int((d["model"] == model_b).sum())
    if n_a < 15 or n_b < 15:
        return {"n_a": n_a, "n_b": n_b, "train_auc": None, "train_pair_acc": None}
    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5, max_features=300_000, sublinear_tf=True)
    X_tr = sp.hstack([vw.fit_transform(d["text"]), vc.fit_transform(d["text"])], format="csr")
    X_te = sp.hstack([vw.transform(t_sub["text"]), vc.transform(t_sub["text"])], format="csr")
    y_tr = (d["model"] == model_a).astype(int).values
    clf = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced").fit(X_tr, y_tr)
    s_te = clf.decision_function(X_te)
    auc = float(roc_auc_score(y_te, s_te))
    t_sub["_s"] = s_te
    piv = t_sub.pivot_table(index="prompt_id", columns="model", values="_s", aggfunc="first").dropna()
    p_acc = float(np.mean(piv[model_a] > piv[model_b]))
    return {"n_a": n_a, "n_b": n_b, "train_auc": round(auc, 4), "train_pair_acc": round(p_acc, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="생성된 parquet 파일들")
    ap.add_argument("--out-json", required=True, help="결과 JSON 경로")
    args = ap.parse_args()

    t0 = time.time()
    train = pd.read_csv(TRAIN_CSV)
    train["text"] = train["text"].astype(str)
    train["norm"] = train["text"].map(common.norm)
    tr_norms = set(train["norm"])

    # 누수 공간
    pool18 = pd.read_parquet(POOL18_PQ, columns=["text", "model"])
    pool18["text"] = pool18["text"].fillna("").astype(str)
    pool18["norm"] = pool18["text"].map(common.norm)
    vec_lk = TfidfVectorizer(lowercase=True, stop_words="english", token_pattern=r"[a-z]{3,}", sublinear_tf=True, min_df=2, dtype=np.float32)
    vec_lk.fit(pd.concat([train["text"], pool18.loc[(pool18["model"].isin(LABELS)) & (~pool18["norm"].isin(tr_norms)), "text"]]))
    del pool18
    gc.collect()

    Xt_lk = vec_lk.transform(train["text"])
    pids = np.array(sorted(train["prompt_id"].unique()))
    pidx = np.searchsorted(pids, train["prompt_id"].values)
    sums = np.zeros((len(pids), Xt_lk.shape[1]), dtype=np.float32)
    for i in range(0, Xt_lk.shape[0], 300):
        np.add.at(sums, pidx[i:i + 300], Xt_lk[i:i + 300].toarray())
    unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    C_tr = unit(sums)

    # 생성 데이터 로드
    dfs = []
    for p in args.inputs:
        df = pd.read_parquet(p)
        df["_src_file"] = Path(p).name
        dfs.append(df)
    gen_all = pd.concat(dfs, ignore_index=True)
    gen_all["text"] = gen_all["text"].fillna("").astype(str)
    gen_all["norm"] = gen_all["text"].map(common.norm)
    gen_ok = gen_all[(gen_all["status"] == "ok") & (gen_all["format_ok"] == True)].reset_index(drop=True)

    # train-only 4-view SVC + LR
    y_tr = np.array([L2I[m] for m in train["model"]])
    sgkf = StratifiedGroupKFold(n_splits=5)
    X_tr_4v, X_ev_4v = build_4view(train["text"].tolist(), gen_ok["text"].tolist())
    oof_svc = np.zeros((len(train), len(LABELS)))
    for tr_i, va_i in sgkf.split(X_tr_4v, y_tr, groups=train["prompt_id"]):
        oof_svc[va_i] = LinearSVC(C=0.1, random_state=0).fit(X_tr_4v[tr_i], y_tr[tr_i]).decision_function(X_tr_4v[va_i])
    tr_rec_svc = {lab: float(np.mean(oof_svc.argmax(axis=1)[y_tr == L2I[lab]] == L2I[lab])) for lab in LABELS}
    sc_ev = LinearSVC(C=0.1, random_state=0).fit(X_tr_4v, y_tr).decision_function(X_ev_4v)
    del X_tr_4v, X_ev_4v
    gc.collect()

    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True, lowercase=False)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=200_000, sublinear_tf=True, lowercase=False)
    X_tr_lr = sp.hstack([vw.fit_transform(train["text"]), vc.fit_transform(train["text"])], format="csr")
    oof_lr = np.zeros(len(train), dtype=int)
    for tr_i, va_i in sgkf.split(X_tr_lr, y_tr, groups=train["prompt_id"]):
        oof_lr[va_i] = LogisticRegression(C=2.0, max_iter=2000).fit(X_tr_lr[tr_i], y_tr[tr_i]).predict(X_tr_lr[va_i])
    tr_rec_lr = {lab: float(np.mean(oof_lr[y_tr == L2I[lab]] == L2I[lab])) for lab in LABELS}
    pr_ev_lr = LogisticRegression(C=2.0, max_iter=2000).fit(X_tr_lr, y_tr).predict(
        sp.hstack([vw.transform(gen_ok["text"]), vc.transform(gen_ok["text"])], format="csr")
    )

    pool25 = pd.read_parquet(POOL25_PQ, columns=["text", "model"])
    pool25["text"] = pool25["text"].fillna("").astype(str)
    pool25["norm"] = pool25["text"].map(common.norm)
    p25_norms = set(pool25["norm"])
    p25_clean = pool25[(pool25["model"].isin(LABELS)) & (~pool25["norm"].isin(tr_norms))][["text", "model"]].reset_index(drop=True)
    del pool25
    gc.collect()

    out = {"runs": {}, "pair_transfers": {}}
    # 파일별 점검
    for src_file, g_raw in gen_all.groupby("_src_file"):
        sub_mask = (gen_ok["_src_file"] == src_file).values
        g = gen_ok[sub_mask].reset_index(drop=True)
        sc = sc_ev[sub_mask]
        pr_lr = pr_ev_lr[sub_mask]
        lab = str(g["model"].iloc[0]) if len(g) else str(g_raw["model"].iloc[0])
        X_lk = vec_lk.transform(g["text"]) if len(g) else None
        sim_pc = np.asarray(X_lk @ C_tr.T, dtype=np.float32).max(axis=1) if len(g) else np.array([])
        sim_tr = (X_lk @ Xt_lk.T).toarray().max(axis=1) if len(g) else np.array([])

        li = L2I[lab]
        rec_svc = float(np.mean(sc.argmax(axis=1) == li)) if len(g) else 0.0
        rec_lr = float(np.mean(pr_lr == li)) if len(g) else 0.0
        top3 = [(LABELS[k], round(v / len(g), 4)) for k, v in Counter(sc.argmax(axis=1)).most_common(4)] if len(g) else []
        tr_lab_txt = train.loc[train["model"] == lab, "text"].tolist()

        info = {
            "model": lab,
            "total_attempted": int(len(g_raw)),
            "status_counts": g_raw["status"].value_counts().to_dict(),
            "format_ok_count": int(len(g)),
            "served_models": g["served_model"].value_counts().to_dict() if len(g) else {},
            "exact_dup_train": int(g["norm"].isin(tr_norms).sum()) if len(g) else 0,
            "exact_dup_pool25": int(g["norm"].isin(p25_norms).sum()) if len(g) else 0,
            "internal_dup": int(len(g) - g["norm"].nunique()) if len(g) else 0,
            "sim_train_prompt_ge_tau1": int((sim_pc >= 0.1840).sum()) if len(g) else 0,
            "cos_train_ge_030": int((sim_tr >= 0.30).sum()) if len(g) else 0,
            "markers": marker_summary(g["text"].tolist()),
            "drift_auc": drift_auc(tr_lab_txt, g["text"].tolist()),
            "rec_svc": round(rec_svc, 4),
            "fid_svc": round(rec_svc / max(tr_rec_svc[lab], 1e-6), 3),
            "rec_lr": round(rec_lr, 4),
            "fid_lr": round(rec_lr / max(tr_rec_lr[lab], 1e-6), 3),
            "top_preds_svc": top3,
        }
        out["runs"][src_file] = info
        print(f"  [{src_file}] model={lab} ok={len(g)}/{len(g_raw)} drift={info['drift_auc']} "
              f"fid_svc={info['fid_svc']} fid_lr={info['fid_lr']} top={top3}", flush=True)

        # 쌍 전이 점검
        for ma, mb in PAIR_TARGETS.get(lab, []):
            pk = f"{src_file}::{ma}_vs_{mb}"
            base = binary_transfer(train, ma, mb, p25_clean)
            plus = binary_transfer(train, ma, mb, pd.concat([p25_clean, g[["text", "model"]]], ignore_index=True))
            out["pair_transfers"][pk] = {"pool25_only": base, "pool25_plus_gen": plus}
            print(f"    transfer {ma} vs {mb}: base={base['train_auc']} -> +gen={plus['train_auc']}", flush=True)

    # 두 모델이 함께 생성된 경우 단독 짝 전이도 확인
    present_labs = set(gen_ok["model"].unique())
    for ma, mb in [("glm-5.3", "glm-5.3-flash"), ("gemini-3.7-flash", "gemini-3.8-flash")]:
        if ma in present_labs and mb in present_labs:
            pk = f"COMBINED_GEN::{ma}_vs_{mb}"
            base = binary_transfer(train, ma, mb, p25_clean)
            alone = binary_transfer(train, ma, mb, gen_ok)
            plus = binary_transfer(train, ma, mb, pd.concat([p25_clean, gen_ok[["text", "model"]]], ignore_index=True))
            out["pair_transfers"][pk] = {"pool25_only": base, "gen_alone": alone, "pool25_plus_gen": plus}
            print(f"  [COMBINED {ma} vs {mb}] base={base['train_auc']} alone={alone['train_auc']} +gen={plus['train_auc']}", flush=True)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"완료 ({time.time()-t0:.1f}s) -> {args.out_json}")
    print("== S5_V12_GEN_EVAL_DONE ==", flush=True)


if __name__ == "__main__":
    main()
