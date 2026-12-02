"""실험 14-H10 쌍 n-gram 이진 전문가 (design.md 3.1·3.2절, 4.1·4.2절, 5.3절 R7). CPU만.

하위 명령
  data <쌍>                     U(판정군)·H10s·EM 행 만들기, R7 데이터 점검 -> out/v14/H10/data/<쌍>_{U,EM}.parquet, out/v14/H10/data_<쌍>.json
  fit <쌍> [--variants U,S,EM]  어휘 fit(그 변형의 행만) -> fold 5개 LR (+ U는 full) -> OOF z
                                -> out/v14/H10/parts/<쌍>_<변형>.npz, 다 모이면 out/v14/H10/ntl_pairng_v14h10_<쌍>_oof.npz
                                   (키 z = U, zs = H10s, gem만 z_em, ids, y, fold, pair), experts/<쌍>_full.joblib
  selftest                      R7(네 쌍 진짜 데이터 행 수), U를 쌍당 2,000행으로 줄여 경로 한 번(out/v14/H10/selftest/),
                                같은 fold를 두 번 fit해 z가 같은지(결정성), fold k 학습 행에 fold k 지문 0,
                                gem 진짜 U로 어휘 fit + fold 0 LR 한 번(시간·메모리 실측, --no-probe면 건너뜀)

전문가 (설계 3.2절, 실험 전 고정):
  피처 = name_that_llm_v11.ipynb n-gram 셀의 FUNCTION_WORDS·to_shape·to_function·VIEWS·MultiViewVectorizer를 노트북에서 꺼내
         exec (문자열이 노트북 셀과 같음. md5를 로그에 적음). 문체 블록 없음. 어휘는 그 변형의 U 행만으로 쌍마다 한 번 fit.
  분류기 = LogisticRegression(C=4.0, solver="lbfgs", max_iter=3000), a = 양성, z = decision_function.
  행 가중치 = 풀 행 1, train 행 12 -> 라벨 a·b 가중치 합이 각각 전체 합의 ½이 되게 라벨별로 다시 맞춤.
  fold k 전문가 = 변형 행 + train 중 정답이 쌍 안이고 fold ≠ k인 지문. full = 변형 행 + 정답이 쌍 안인 train 지문 전부(U만).
데이터 (설계 3.1절): 11/30 판 풀 두 라벨, train 정규화 중복 제외, LOW_FID_BY_MODEL 출처 제외, leak_ok, glm-5.3 low 제외
  ∪ S5 짝 파일 행(glm-5.3 low 제외), 정규화 텍스트(analysis_corpus/common.py norm) 중복 제거(풀 행 먼저).
  H10s = U의 프롬프트(prompt_canon, 빈 값은 행마다 따로, np.unique 순서) 80%를 np.random.default_rng(1)로 뽑은 행.
  EM = 짝 파일 행만(정규화 텍스트 중복 제거).
지문 원문은 출력하지 않습니다. 끝 표시 "### H10 <단계> 끝", 실패 표시 "### H10 실패".

사용: .venv/bin/python -I -W ignore analysis_v14/H10_pair_ngram/h10_expert.py data gem
      .venv/bin/python -I -W ignore analysis_v14/H10_pair_ngram/h10_expert.py fit gem --variants U,S,EM
      .venv/bin/python -I -W ignore analysis_v14/H10_pair_ngram/h10_expert.py selftest
"""
import argparse
import ast
import hashlib
import json
import os
import re
import resource
import sys
import time
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "analysis_corpus"))
from h10lib import L, LABELS, OUT, PAIRS  # noqa: E402
from common import norm  # noqa: E402  (analysis_corpus/common.py)

FAIL = "### H10 실패"
P30 = ROOT / "data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet"
MATCHED = ROOT / "data/aug_pairs/matched_v14"
TRAIN_CSV = ROOT / "data/name-that-llm/train.csv"
V11_NB = ROOT / "name_that_llm_v11.ipynb"
BUILD_SRC = ROOT / "analysis_v14/AUG_pairs/build_matched_pairs_v14.py"
FILES = {"gem": "pair_gemini37_38_matched_clean.parquet", "glm": "pair_glm53_flash_matched_clean.parquet",
         "fg53": "pair_fable_glm53_matched_clean.parquet", "fgfl": "pair_fable_glm53flash_matched_clean.parquet"}
# S5 build_matched_pairs_v14.py의 LOW_FID_BY_MODEL (복사. 원본과 같은지 ast로 확인해 로그에 적음)
LOW_FID_BY_MODEL = {
    "gemini-3.7-flash": {"prvsiyan/prvsiyans-extended-name-that-llm-dataset"},
    "gemini-3.8-flash": {"adurey/ntl-proxy-gen-20261031", "bingli283/ntl-gen-pilot-v1", "kilupy/ntl-18-model-corpus"},
    "glm-5.3": {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"},
    "glm-5.3-flash": {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"},
    "claude-fable-5": {"bingli283/ntl-gen-pilot-v1"},
    "gpt-5.5": {"kilupy/ntl-18-model-corpus"},
    "kimi-k3": {"kilupy/ntl-18-model-corpus"},
}
# 설계 3.1절 표 (R7): U 행, a, b, 그중 짝 파일 행
EXPECT = {"gem": (32114, 7148, 24966, 12332), "glm": (20791, 9328, 11463, 12883),
          "fg53": (21109, 11781, 9328, 7907), "fgfl": (23244, 11781, 11463, 9134)}
C_LR, MAX_ITER, W_TRAIN, S_FRAC, S_SEED = 4.0, 3000, 12.0, 0.8, 1   # 설계 3.2절
VARIANTS = {"U": "z", "S": "zs", "EM": "z_em"}  # 변형 -> OOF npz 키
T0 = time.time()


def log(*a):
    print(*a, flush=True)


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def rss_gb():
    """(현재 RSS, 이 프로세스 최대 RSS) GB."""
    cur = hwm = float("nan")
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                cur = int(line.split()[1]) / 1024 ** 2
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return round(cur, 3), round(max(hwm, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2), 3)


def md5(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def atomic_save(path, fn):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp" + path.suffix)
    fn(tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------- 노트북 n-gram 피처 (v11 셀에서 꺼냄)
def notebook_features():
    nb = json.loads(V11_NB.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    cand = [c for c in cells if c.startswith("FUNCTION_WORDS")]
    assert len(cand) == 1, "v11 노트북에 n-gram 셀(FUNCTION_WORDS로 시작)이 하나여야 합니다."
    cell = cand[0]
    head = cell[:cell.index("# v5: 문체 피처")]            # FUNCTION_WORDS, to_shape, to_function, VIEWS
    i = cell.index("class MultiViewVectorizer")
    cls = cell[i:cell.index("\n\nng_pool = sample_pool", i)]  # MultiViewVectorizer
    G = dict(re=re, np=np, sparse=sparse, TfidfVectorizer=TfidfVectorizer, __name__="h10_v11_ngram_cell")
    exec(compile(head + "\n\n" + cls, "name_that_llm_v11.ipynb n-gram 셀", "exec"), G)
    assert [v[0] for v in G["VIEWS"]] == ["char", "word", "shape", "func"]
    info = (f"v11 노트북 n-gram 셀 {len(cell):,}자 md5 {md5(cell)} | 꺼낸 부분: VIEWS 앞 {len(head):,}자 md5 {md5(head)}, "
            f"MultiViewVectorizer {len(cls):,}자 md5 {md5(cls)} (노트북 셀의 부분 문자열 그대로 exec, 같음 {head in cell and cls in cell}) | "
            "VIEWS " + ", ".join(f"{n} {o.get('ngram_range')} {o.get('max_features'):,} ×{w}" for n, _, o, w in G["VIEWS"]))
    return G, info


def check_low_fid():
    tree = ast.parse(BUILD_SRC.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "LOW_FID_BY_MODEL" for t in node.targets):
            src = ast.literal_eval(node.value)
            return src == LOW_FID_BY_MODEL
    return False


# ---------------------------------------------------------------- train
def load_train():
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    ids, y, fold = v10["ids"].astype(str), v4["y"], v4["fold"]
    assert (v10["y"] == y).all() and list(v4["labels"]) == LABELS
    tr = pd.read_csv(TRAIN_CSV)
    tr["id"] = tr["id"].astype(str)
    tr = tr.set_index("id").loc[ids].reset_index()
    assert (tr.model.map(L).values == y).all(), "train.csv 라벨이 oof_v4 y와 다릅니다."
    return tr, ids, y, fold


# ---------------------------------------------------------------- data
def build_data(name, tr_norm, out_dir, write=True):
    a, b = PAIRS[name]
    cols = ["text", "model", "prompt_canon", "source_dataset", "gen_reasoning", "max_sim_train_prompt", "max_cos_train",
            "flag_near_train_prompt", "flag_train_prompt_regen"]
    p = pq.read_table(P30, columns=cols, filters=[("model", "in", [a, b])]).to_pandas()
    p["text"] = p["text"].fillna("").astype(str)
    p["norm"] = p.text.map(norm)
    info = dict(pair=name, a=a, b=b, pool_rows={m: int((p.model == m).sum()) for m in (a, b)})
    p = p[~p.norm.isin(tr_norm)]
    info["after_train_dup"] = {m: int((p.model == m).sum()) for m in (a, b)}
    bad = np.zeros(len(p), bool)
    for m, s in LOW_FID_BY_MODEL.items():
        bad |= ((p.model == m) & p.source_dataset.isin(s)).values
    leak_ok = ((p.max_sim_train_prompt.fillna(0.0) < 0.1840) & (p.max_cos_train.fillna(0.0) < 0.30)
               & ~p.flag_near_train_prompt.fillna(False).astype(bool) & ~p.flag_train_prompt_regen.fillna(False).astype(bool)).values
    low = ((p.model == "glm-5.3") & (p.gen_reasoning == "low")).values
    info["removed"] = dict(low_fid=int(bad.sum()), leak=int((~leak_ok).sum()), glm53_low=int(low.sum()))
    pc = p[~bad & leak_ok & ~low]
    info["pool_clean"] = {m: int((pc.model == m).sum()) for m in (a, b)}
    info["pool_clean_prompts"] = {m: int(pc[pc.model == m].prompt_canon.nunique()) for m in (a, b)}

    mf = pd.read_parquet(MATCHED / FILES[name])
    mf["text"] = mf["text"].fillna("").astype(str)
    n_file = len(mf)
    if "gen_reasoning" in mf.columns:
        mf = mf[~((mf.model == "glm-5.3") & (mf.gen_reasoning == "low"))]
    mf = mf.reset_index(drop=True)
    mf["norm"] = mf.text.map(norm)
    ext = ~mf.norm.isin(set(pc.norm))
    info["pair_file"] = dict(file=FILES[name], rows_file=n_file, rows_after_low=len(mf), low_removed=n_file - len(mf),
                             not_in_clean_pool=int(ext.sum()), not_in_pool_sources={k: int(v) for k, v in mf.source_dataset[ext].value_counts().items()},
                             train_dup=int(mf.norm.isin(tr_norm).sum()))
    keep = ["text", "model", "prompt_canon", "source_dataset", "norm"]
    U = pd.concat([pc[keep].assign(origin="pool"), mf.loc[ext, keep].assign(origin="pair_only")], ignore_index=True)
    U = U.drop_duplicates("norm").reset_index(drop=True)
    U["in_pair_file"] = U.norm.isin(set(mf.norm))
    # H10s: 프롬프트 80% (빈 값은 행마다 따로)
    pcn = U.prompt_canon.fillna("").astype(str)
    key = np.where(pcn.str.strip() != "", pcn.values, np.array([f"__row{i}" for i in range(len(U))]))
    uniq = np.unique(key)
    pick = np.random.default_rng(S_SEED).choice(len(uniq), int(round(S_FRAC * len(uniq))), replace=False)
    U["in_S"] = np.isin(key, uniq[pick])
    EM = mf[keep].drop_duplicates("norm").reset_index(drop=True)

    colajia = int(U.source_dataset.fillna("").str.contains("colajia", case=False).sum())
    tdup = int(U.norm.isin(tr_norm).sum())
    labs_ok = bool(U.model.isin([a, b]).all())
    got = (len(U), int((U.model == a).sum()), int((U.model == b).sum()), int(U.in_pair_file.sum()))
    r7 = got == EXPECT[name] and colajia == 0 and tdup == 0 and labs_ok
    info.update(U_rows=got[0], U_by_label={a: got[1], b: got[2]}, U_pair_file_rows=got[3], expect=list(EXPECT[name]),
                U_by_origin={k: int(v) for k, v in U.origin.value_counts().items()},
                U_by_source={m: {k: int(v) for k, v in U[U.model == m].source_dataset.value_counts().items()} for m in (a, b)},
                colajia=colajia, train_norm_dup=tdup, labels_ok=labs_ok, R7_data=bool(r7),
                S_rows=int(U.in_S.sum()), S_by_label={m: int((U.in_S & (U.model == m)).sum()) for m in (a, b)},
                S_prompts=f"{len(pick)}/{len(uniq)}", EM_rows=len(EM), EM_by_label={m: int((EM.model == m).sum()) for m in (a, b)})
    log(f"  [{name}] {a} · {b}: 풀 {info['pool_rows']} -> train 중복 뒤 {info['after_train_dup']} -> 제외(저충실도 {info['removed']['low_fid']}, "
        f"누수 {info['removed']['leak']}, glm-5.3 low {info['removed']['glm53_low']}) -> 정제 풀 {info['pool_clean']} (프롬프트 {info['pool_clean_prompts']})")
    log(f"      짝 파일 {FILES[name]}: {n_file:,}행 -> glm-5.3 low 제외 뒤 {len(mf):,}행 (뺀 {n_file - len(mf):,}) | 정제 풀 밖 {int(ext.sum()):,}행 "
        f"{info['pair_file']['not_in_pool_sources']} | 짝 파일 train 중복 {info['pair_file']['train_dup']}")
    log(f"      U {got[0]:,}행 ({a} {got[1]:,} / {b} {got[2]:,}), 그중 짝 파일 행 {got[3]:,} | 기대 {EXPECT[name]} | colajia {colajia} | "
        f"train 정규화 중복 {tdup} | 라벨 두 개뿐 {labs_ok} -> R7(데이터) {'맞음' if r7 else '틀림'}")
    log(f"      H10s {info['S_rows']:,}행 {info['S_by_label']} (프롬프트 {info['S_prompts']}, rng {S_SEED}) | EM {len(EM):,}행 {info['EM_by_label']}")
    if write:
        atomic_save(out_dir / "data" / f"{name}_U.parquet", lambda t: U.to_parquet(t, index=False))
        atomic_save(out_dir / "data" / f"{name}_EM.parquet", lambda t: EM.to_parquet(t, index=False))
        atomic_save(out_dir / f"data_{name}.json", lambda t: Path(t).write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8"))
    return U, EM, info


def variant_rows(U, EM, var):
    if var == "U":
        return U
    if var == "S":
        return U[U.in_S].reset_index(drop=True)
    if var == "EM":
        return EM
    raise ValueError(var)


# ---------------------------------------------------------------- fit
def fit_lr(Xu, yu, Xt, yt):
    X = sparse.vstack([Xu, Xt]).tocsr().astype(np.float64)
    yy = np.concatenate([yu, yt]).astype(int)
    w = np.concatenate([np.ones(len(yu)), np.full(len(yt), W_TRAIN)])
    tot = w.sum()
    for lab in (0, 1):
        m = yy == lab
        w[m] *= (tot / 2) / w[m].sum()
    lr = LogisticRegression(C=C_LR, solver="lbfgs", max_iter=MAX_ITER)
    lr.fit(X, yy, sample_weight=w)
    del X
    return lr, dict(rows=int(len(yy)), pool_rows=int(len(yu)), train_rows=int(len(yt)), n_iter=int(lr.n_iter_[0]),
                    w_sum_by_label=[round(float(w[yy == 0].sum()), 3), round(float(w[yy == 1].sum()), 3)])


def strip_vec(V):
    for v, _, _ in V.parts:
        if hasattr(v, "stop_words_"):
            del v.stop_words_   # 잘린 어휘 목록(큼). transform에 안 씀
    return V


def fit_variant(F, name, var, rows, train_text, y, fold, ids, out_dir, full, rec, check_twice=False):
    """한 변형: 어휘 fit(rows만) -> fold 5개 (+ full) LR -> OOF z. rec에 시간·메모리를 적습니다."""
    a, b = PAIRS[name]
    ia, ib = L[a], L[b]
    t = time.time()
    V = F["MultiViewVectorizer"]()
    Xu = V.fit_transform(rows.text.tolist())
    strip_vec(V)
    Xt = V.transform(train_text)
    rec["vec_sec"] = round(time.time() - t, 1)
    rec["n_features"] = int(Xu.shape[1])
    rec["Xu_nnz"] = int(Xu.nnz)
    rec["rss_after_vec_gb"], rec["maxrss_after_vec_gb"] = rss_gb()
    yu = (rows.model.values == a).astype(int)
    inpair = np.isin(y, [ia, ib])
    yt = (y == ia).astype(int)
    log(f"    [{name} {var}] 어휘 fit {len(rows):,}행 ({a} {int(yu.sum()):,} / {b} {int((1 - yu).sum()):,}) -> 피처 {Xu.shape[1]:,}, nnz {Xu.nnz:,} | "
        f"{rec['vec_sec']}초 | RSS {rec['rss_after_vec_gb']}GB (최대 {rec['maxrss_after_vec_gb']}GB) {el()}")
    z = np.full(len(y), np.nan)
    rec["folds"] = []
    lrs = {}
    for k in range(5):
        tr_idx = np.where(inpair & (fold != k))[0]
        n_leak = int((fold[tr_idx] == k).sum()) + int(np.isin(ids[tr_idx], ids[fold == k]).sum())
        assert n_leak == 0, f"fold {k} 학습 행에 fold {k} 지문 {n_leak}개"
        t = time.time()
        lr, info = fit_lr(Xu, yu, Xt[tr_idx], yt[tr_idx])
        te = fold == k
        z[te] = lr.decision_function(Xt[te])
        info.update(fold=k, sec=round(time.time() - t, 1), fold_k_rows_in_fit=n_leak, converged=bool(info["n_iter"] < MAX_ITER))
        info["rss_gb"], info["maxrss_gb"] = rss_gb()
        rec["folds"].append(info)
        lrs[k] = lr
        log(f"    [{name} {var}] fold {k}: 학습 {info['rows']:,}행 (풀 {info['pool_rows']:,} + train {info['train_rows']}), fold {k} 지문 {n_leak}개, "
            f"라벨별 가중치 합 {info['w_sum_by_label']}, 반복 {info['n_iter']} (수렴 {info['converged']}), {info['sec']}초, "
            f"RSS {info['rss_gb']}GB (최대 {info['maxrss_gb']}GB) {el()}")
    assert np.isfinite(z).all()
    if check_twice:
        k = 0
        tr_idx = np.where(inpair & (fold != k))[0]
        V2 = F["MultiViewVectorizer"]()
        Xu2 = V2.fit_transform(rows.text.tolist())
        strip_vec(V2)
        Xt2 = V2.transform(train_text)
        lr2, _ = fit_lr(Xu2, yu, Xt2[tr_idx], yt[tr_idx])
        z2 = lr2.decision_function(Xt2[fold == k])
        same = bool(np.array_equal(z2, z[fold == k]))
        rec["determinism_fold0"] = dict(same=same, max_abs_diff=float(np.abs(z2 - z[fold == k]).max()),
                                        vocab_same=all(p1[0].vocabulary_ == p2[0].vocabulary_ for p1, p2 in zip(V.parts, V2.parts)))
        log(f"    [{name} {var}] 결정성: fold 0을 어휘 fit부터 다시 해 z가 같음 {same} (최대 절대 차이 {rec['determinism_fold0']['max_abs_diff']:.3g}), "
            f"어휘 같음 {rec['determinism_fold0']['vocab_same']}")
    if full:
        t = time.time()
        lr, info = fit_lr(Xu, yu, Xt[inpair], yt[inpair])
        info["sec"] = round(time.time() - t, 1)
        info["rss_gb"], info["maxrss_gb"] = rss_gb()
        rec["full"] = info
        views = [(nm, v, w) for (nm, _, _, w), (v, _, _) in zip(F["VIEWS"], V.parts)]
        obj = dict(pair=name, a=a, b=b, views=views, lr=lr, note="views = (VIEWS 이름, TfidfVectorizer, 가중치). 변환 함수는 v11 노트북 VIEWS의 같은 이름",
                   z_full_train=lr.decision_function(Xt))
        atomic_save(out_dir / "experts" / f"{name}_full.joblib", lambda t_: joblib.dump(obj, t_))
        log(f"    [{name} {var}] full: 학습 {info['rows']:,}행 (train {info['train_rows']}), 반복 {info['n_iter']}, {info['sec']}초 -> experts/{name}_full.joblib {el()}")
    ya = y == ia
    from sklearn.metrics import roc_auc_score
    rec["pair_auc_300"] = round(float(roc_auc_score(ya[inpair], z[inpair])), 4)
    rec["fold_pair_auc"] = [round(float(roc_auc_score(ya[inpair & (fold == k)], z[inpair & (fold == k)])), 4) for k in range(5)]
    log(f"    [{name} {var}] OOF z 쌍 AUC(정답 쌍 안 {int(inpair.sum())}행) {rec['pair_auc_300']} | fold별 {rec['fold_pair_auc']}")
    return z


def times_update(path, name, var, rec):
    path = Path(path)
    T = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    T.setdefault("pairs", {}).setdefault(name, {})[var] = rec
    import sklearn
    T["env"] = dict(sklearn=sklearn.__version__, numpy=np.__version__, python=sys.version.split()[0], omp=os.environ.get("OMP_NUM_THREADS"))
    atomic_save(path, lambda t: Path(t).write_text(json.dumps(T, ensure_ascii=False, indent=1), encoding="utf-8"))


def assemble(name, ids, y, fold, out_dir):
    """parts가 다 있으면 최종 OOF npz (z, zs, gem은 z_em)."""
    need = ["U", "S"] + (["EM"] if name == "gem" else [])
    parts = {v: out_dir / "parts" / f"{name}_{v}.npz" for v in need}
    if not all(p.exists() for p in parts.values()):
        log(f"  [{name}] 최종 OOF 미작성: 없는 변형 {[v for v, p in parts.items() if not p.exists()]}")
        return None
    arr = {}
    for v, p in parts.items():
        f = np.load(p)
        assert (f["ids"].astype(str) == ids).all() and (f["y"] == y).all() and (f["fold"] == fold).all()
        arr[VARIANTS[v]] = f["z"]
    dst = out_dir / f"ntl_pairng_v14h10_{name}_oof.npz"
    atomic_save(dst, lambda t: np.savez(t, ids=ids, y=y, fold=fold, pair=np.array(PAIRS[name]), **arr))
    log(f"  [{name}] 최종 OOF -> {dst.relative_to(ROOT)} (키 {sorted(arr)})")
    return dst


def cmd_fit(name, variants, out_dir, sets=None, check_twice=False, F=None):
    """sets: selftest용 {변형: 행 DataFrame}. 없으면 out_dir/data의 U·EM parquet에서 만듭니다."""
    tr, ids, y, fold = load_train()
    if F is None:
        F, finfo = notebook_features()
        log(f"  피처: {finfo}")
    if sets is None:
        U = pd.read_parquet(out_dir / "data" / f"{name}_U.parquet")
        EM = pd.read_parquet(out_dir / "data" / f"{name}_EM.parquet")
        sets = {v: variant_rows(U, EM, v) for v in variants}
    for var in variants:
        part = out_dir / "parts" / f"{name}_{var}.npz"
        if part.exists() and not check_twice:
            f = np.load(part)
            if np.isfinite(f["z"]).all() and (f["ids"].astype(str) == ids).all():
                log(f"  [{name} {var}] {part.relative_to(ROOT)} 이미 있음 (이어 하기, 건너뜀)")
                continue
        rows = sets[var]
        rec = dict(rows=len(rows), start=time.strftime("%F %T"))
        t = time.time()
        z = fit_variant(F, name, var, rows, tr.text.astype(str).tolist(), y, fold, ids, out_dir, full=(var == "U"), rec=rec,
                        check_twice=check_twice)
        rec["total_sec"] = round(time.time() - t, 1)
        rec["rss_end_gb"], rec["maxrss_gb"] = rss_gb()
        atomic_save(part, lambda t_: np.savez(t_, z=z, ids=ids, y=y, fold=fold, pair=np.array(PAIRS[name]), variant=var))
        times_update(out_dir / "times.json", name, var, rec)
        log(f"  [{name} {var}] 끝: {rec['total_sec']}초, 최대 RSS {rec['maxrss_gb']}GB -> {part.relative_to(ROOT)} {el()}")
    return assemble(name, ids, y, fold, out_dir)


# ---------------------------------------------------------------- selftest
def cmd_selftest(probe):
    st = OUT / "selftest"
    ok = {}
    tr, ids, y, fold = load_train()
    tr_norm = set(tr.text.astype(str).map(norm))
    ok["low_fid_same"] = check_low_fid()
    log(f"== 1. LOW_FID_BY_MODEL = {BUILD_SRC.relative_to(ROOT)} 값과 같음 {ok['low_fid_same']} | train {len(tr)}행, ids 순서 = oof_v10 {el()}")
    F, finfo = notebook_features()
    log(f"  피처: {finfo}")
    log(f"\n== 2. R7 데이터 (네 쌍, 진짜 풀·짝 파일, 설계 3.1절 표) {el()}")
    data = {}
    for name in PAIRS:
        U, EM, info = build_data(name, tr_norm, st, write=False)
        data[name] = (U, EM)
        ok[f"R7_data_{name}"] = info["R7_data"]
    log(f"\n== 3. 줄인 경로 (U 쌍당 2,000행, rng 0; gem은 H10s·EM도 2,000행) -> {st.relative_to(ROOT)} {el()}")
    for name in PAIRS:
        U, EM = data[name]
        rng = np.random.default_rng(0)
        Us = U.iloc[np.sort(rng.choice(len(U), 2000, replace=False))].reset_index(drop=True)
        S_ = U[U.in_S]
        Ss = S_.iloc[np.sort(rng.choice(len(S_), 2000, replace=False))].reset_index(drop=True)
        EMs = EM.iloc[np.sort(rng.choice(len(EM), 2000, replace=False))].reset_index(drop=True)
        for p in (st / "parts").glob(f"{name}_*.npz"):
            p.unlink()   # selftest가 만든 이전 파일만 지움
        var = ["U", "S", "EM"] if name == "gem" else ["U"]
        dst = cmd_fit(name, var, st, sets=dict(U=Us, S=Ss, EM=EMs), check_twice=(name == "gem"), F=F)
        if name == "gem":
            ok["assemble_gem"] = dst is not None and set(np.load(dst).files) >= {"z", "zs", "z_em", "ids", "y", "fold", "pair"}
            T = json.loads((st / "times.json").read_text(encoding="utf-8"))
            ok["determinism"] = T["pairs"]["gem"]["U"]["determinism_fold0"]["same"] and T["pairs"]["gem"]["U"]["determinism_fold0"]["vocab_same"]
            ok["fold_exclusion"] = all(f["fold_k_rows_in_fit"] == 0 for v in T["pairs"]["gem"].values() for f in v["folds"])
            ok["joblib_gem"] = (st / "experts/gem_full.joblib").exists()
            ok["converged"] = all(f["converged"] for v in T["pairs"]["gem"].values() for f in v["folds"])
            obj = joblib.load(st / "experts/gem_full.joblib")
            V = F["MultiViewVectorizer"]()
            V.parts = [(v, dict((n, fn) for n, fn, _, _ in F["VIEWS"])[nm], w) for nm, v, w in obj["views"]]
            zt = obj["lr"].decision_function(V.transform(tr.text.astype(str).tolist()))
            ok["joblib_reload"] = bool(np.allclose(zt, obj["z_full_train"], atol=1e-9))
            log(f"  gem full joblib 다시 읽어 train z 재계산 = 저장 값 {ok['joblib_reload']} (커널 경로 점검)")
    if probe:
        log(f"\n== 4. 실측: gem 진짜 U {len(data['gem'][0]):,}행 어휘 fit + fold 0 LR 한 번 (P0 est_mem_gb·시간 추정용) {el()}")
        U = data["gem"][0]
        a, b = PAIRS["gem"]
        t = time.time()
        V = F["MultiViewVectorizer"]()
        Xu = V.fit_transform(U.text.tolist())
        strip_vec(V)
        Xt = V.transform(tr.text.astype(str).tolist())
        vs = time.time() - t
        r1 = rss_gb()
        inpair = np.isin(y, [L[a], L[b]])
        tr_idx = np.where(inpair & (fold != 0))[0]
        t = time.time()
        lr, info = fit_lr(Xu, (U.model.values == a).astype(int), Xt[tr_idx], (y[tr_idx] == L[a]).astype(int))
        ls = time.time() - t
        r2 = rss_gb()
        probe_rec = dict(rows=len(U), vec_sec=round(vs, 1), lr_sec=round(ls, 1), n_iter=info["n_iter"], n_features=int(Xu.shape[1]), nnz=int(Xu.nnz),
                         rss_after_vec_gb=r1[0], maxrss_after_vec_gb=r1[1], rss_after_lr_gb=r2[0], maxrss_gb=r2[1])
        times_update(st / "times.json", "probe_gem_full_U", "U_fold0", probe_rec)
        est_min = (vs * 3 + ls * 16) / 60   # U·H10s·EM 어휘 3번(H10s·EM은 더 작음) + LR 16번 (추정)
        log(f"  어휘 fit + train transform {vs:.0f}초 (피처 {Xu.shape[1]:,}, nnz {Xu.nnz:,}) | RSS {r1[0]}GB (최대 {r1[1]}GB) | "
            f"LR fold 0 {ls:.0f}초, 반복 {info['n_iter']} | 최대 RSS {r2[1]}GB")
        log(f"  P0 추정 (추정): 시간 약 {est_min:.0f}분 이하 (어휘 3번 + LR 16번), 최대 메모리 약 {r2[1]:.1f}GB")
    log(f"\n== 판정 (selftest) {el()}")
    for k, v in ok.items():
        log(f"  {k}: {'맞음' if v else '틀림'}")
    if not all(ok.values()):
        log(f"{FAIL}: selftest 어긋남 {[k for k, v in ok.items() if not v]}")
        sys.exit(2)
    log(f"### H10 selftest 끝 {el()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "fit", "selftest"])
    ap.add_argument("pair", nargs="?", choices=list(PAIRS))
    ap.add_argument("--variants", default="U,S")
    ap.add_argument("--no-probe", action="store_true")
    args = ap.parse_args()
    log(f"### {time.strftime('%F %T')} H10 {args.cmd} {args.pair or ''} 시작 (pid {os.getpid()}, OMP {os.environ.get('OMP_NUM_THREADS')})")
    if args.cmd == "selftest":
        cmd_selftest(not args.no_probe)
        return
    assert args.pair, "쌍 이름이 필요합니다 (gem, glm, fg53, fgfl)."
    if args.cmd == "data":
        tr, ids, y, fold = load_train()
        log(f"  LOW_FID_BY_MODEL = {BUILD_SRC.relative_to(ROOT)} 값과 같음 {check_low_fid()}")
        _, _, info = build_data(args.pair, set(tr.text.astype(str).map(norm)), OUT)
        log(f"  -> out/v14/H10/data_{args.pair}.json, data/{args.pair}_U.parquet, data/{args.pair}_EM.parquet | 최대 RSS {rss_gb()[1]}GB")
        if not (info["R7_data"] and check_low_fid()):
            log(f"{FAIL}: R7 데이터 점검 어긋남 ({args.pair})")
            sys.exit(2)
    else:
        var = [v.strip() for v in args.variants.split(",") if v.strip()]
        assert all(v in VARIANTS for v in var) and ("EM" not in var or args.pair == "gem")
        dst = cmd_fit(args.pair, var, OUT)
        log(f"  최대 RSS {rss_gb()[1]}GB")
        if dst is None and set(var) >= ({"U", "S"} | ({"EM"} if args.pair == "gem" else set())):
            log(f"{FAIL}: 최종 OOF를 만들지 못함")
            sys.exit(2)
    log(f"### H10 {args.cmd} {args.pair} 끝 {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
