"""실험 14-H18: 품사·의존 관계 n-gram 분기의 표본·특징·fit (design.md 3.2 ~ 3.7절, 5장, 6.3절 R6·R8). 공유 .venv로 실행합니다. CPU만.

태깅은 tag.py(venv_spacy)가 하고, 이 스크립트는 그 입력 텍스트 파일을 만들고(sample) 태그를 읽어 벡터화·fit합니다.
analysis_v14/H5_para_mil/h5_mil.py·H11_ystsuji_pool/h11_pool.py(setup_input, 노트북 셀로 표본 다시 뽑기)를 복사해 만들었습니다.
analysis_pool/pool_oof.py(run_notebook·PeakMemory·require_memory), analysis_v11/H3_pool1125/h3_pool.py(check_aligned),
analysis_corpus/common.py(nb_cell), analysis_v12/H1_blend_w/h1lib.py(load_base·bas)는 import만 하고 고치지 않습니다.

하위 명령 (저장소 루트에서, 하위 명령마다 따로 프로세스):
  sample    노트북 설정·데이터 셀 + n-gram 셀의 표본 뽑기(sample_pool(5000, seed=0))로 v8 본 표본 88,107행을 다시 뽑음 (R8:
            행 수, 라벨 순서 = out/pool/cache_n5000/y_pool.npy, 문체 40행 = 캐시, prompt_canon 열을 더해 읽어도 같은 행·순서,
            FUNCTION_WORDS = tag.py) -> P0a 부분 표본(라벨마다 표본 순서 앞 1,000행) -> tags/in_train·in_pool_p0a·in_pool_rest.jsonl.gz,
            sample.npz (y_pool, prompt_canon, p0a 마스크, 지문 sha1)
  selftest  작은 경로: tags/train + tags/selftest_pool(라벨당 50행) 태그로 어휘 fit -> fold 0 fit -> TP fit (R6 누수 점검, 결정성 두 번)
  p0a       부분 표본 18,000행 태그로 어휘 fit -> fold 0 fit -> P0-1a (out/v14/H18/p0a.json) + 참고 NG1k (같은 18,000행, v8 노트북 피처 + 문체 블록)
  p0b       88,107행 태그로 어휘 fit -> fold 5개 fit (OOF) -> TP fit (3.7) -> 뷰 하나씩 뺀 fold 0 fit 4개 -> ntl_syntax_v14h18_oof.npz
  main_s    H18s: prompt_canon 80%(default_rng(1), 빈 값은 행마다 따로) 행만으로 어휘 fit부터 fold 5개 -> 같은 npz에 oof_s 추가
끝 표시 "### H18 <하위 명령> 끝", 실패 표시 "### H18 실패". 대회 지문 원문은 출력하지 않습니다.
"""
import argparse, gc, gzip, hashlib, json, os, sys, time, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis_pool"))
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT / "analysis_v11" / "H3_pool1125"))
sys.path.insert(0, str(ROOT / "analysis_v12" / "H1_blend_w"))
sys.path.insert(0, str(HERE))
import numpy as np
import scipy.sparse as sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

import pool_oof  # noqa: E402  (고치지 않음)
import h3_pool  # noqa: E402  (check_aligned만, 고치지 않음)
from common import LABELS, L2I  # noqa: E402  (analysis_corpus/common.py)
from h1lib import bas, load_base  # noqa: E402
import tag as TAGMOD  # noqa: E402  (FUNCTION_WORDS 비교만; spaCy는 import하지 않음)

OUT = ROOT / "out" / "v14" / "H18"
TAGS = OUT / "tags"
SAMPLE = OUT / "sample.npz"
PCANON = OUT / "sample_prompt_canon.parquet"
OOF_FILE = OUT / "ntl_syntax_v14h18_oof.npz"
P0A_FILE = OUT / "p0a.json"
FIT_JSON = OUT / "fit_info.json"
IN = {"train": TAGS / "in_train.jsonl.gz", "p0a": TAGS / "in_pool_p0a.jsonl.gz", "rest": TAGS / "in_pool_rest.jsonl.gz",
      "st": TAGS / "in_pool_selftest.jsonl.gz"}
TG = {"train": TAGS / "train.jsonl.gz", "p0a": TAGS / "pool_p0a.jsonl.gz", "rest": TAGS / "pool_rest.jsonl.gz",
      "st": TAGS / "pool_selftest.jsonl.gz"}
K = len(LABELS)
N = 5000
R0_ROWS = 88_107
P0A_PER = 1000
ST_PER = 50
TRAIN_W = 12.0
D3_W = 4.0
SVC_C = 0.1
S_FRAC, S_SEED = 0.8, 1
POOL_SRC = ROOT / "data" / "open-pool" / "ntl_open_pool.parquet"
POOL_MD5 = "10d1c13b5a9f9a8c3c2cf64a1d4508b8"  # 11/18 판 (v8과 같은 파일)
C0_CACHE = ROOT / "out" / "pool" / "cache_n5000"  # v8 표본 캐시 (R8, 읽기만)
D3_PATH = ROOT / "out" / "v11" / "H8" / "ngram_oof_D3.npz"
OLD_PICK = 'ng_pool = sample_pool(CFG["ngram_pool_per_label"])'
OLD_COLS = 'columns=["text", "model", "match_weight"]'
# 설계 3.3절 (실험 전 고정): 뷰, n-gram 범위, max_features, 무게
VIEW_SPEC = [("tag", (1, 4), 200_000, 1.0), ("frame", (1, 4), 200_000, 1.0), ("dep", (1, 3), 100_000, 0.7), ("arc", (1, 2), 100_000, 0.7)]
FAIL = "### H18 실패"


def say(*a):
    print(*a, flush=True)


def rel(p):
    p = Path(p)
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def rss_gb():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM"):
            return int(line.split()[1]) / 2**20
    return float("nan")


def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float))
    os.replace(tmp, path)


def update_fit_info(stage, d):
    m = json.loads(FIT_JSON.read_text()) if FIT_JSON.exists() else {}
    m[stage] = d
    atomic_json(FIT_JSON, m)


# ------------------------------------------------------------------ 표본 (설계 3.2절, R8)
def setup_input():
    """h5_mil.setup_input 복사: out/v14/H18/input_1118/ (대회 데이터·11/18 판 풀 심볼릭 링크)을 만들고 NTL_INPUT을 그 폴더로 둡니다.
    data/ 아래에는 풀 파일이 둘(data/aug_pairs/open_pool_20261130/ 포함)이라 노트북 find_optional이 다른 판을 집지 않게 합니다."""
    import glob
    inp = OUT / "input_1118"
    (inp / "open-pool").mkdir(parents=True, exist_ok=True)
    for link, target in ((inp / "name-that-llm", ROOT / "data" / "name-that-llm"), (inp / "open-pool" / "ntl_open_pool.parquet", POOL_SRC)):
        if link.is_symlink():
            assert Path(os.readlink(link)) == target, f"{link}가 {os.readlink(link)}를 가리킴 (기대 {target})"
        else:
            assert not link.exists(), f"{link}가 링크가 아닌 파일로 있음"
            link.symlink_to(target)
    hits = sorted(glob.glob(str(inp / "**/ntl_open_pool.parquet"), recursive=True))
    assert len(hits) == 1, f"{inp} 아래 풀 파일이 하나가 아님: {hits}"
    got = md5(hits[0])
    assert got == POOL_MD5, f"{hits[0]} md5 {got} (기대 {POOL_MD5})"
    os.environ["NTL_INPUT"] = str(inp)
    say(f"입력 폴더 {rel(inp)}: 풀 파일 1개 -> {rel(Path(hits[0]).resolve())}, md5 {got} 일치")


def sample_cell(extra_line=""):
    """n-gram 셀의 표본 뽑기까지(벡터화 앞에서 자름). 시드 0 (v8과 같음)."""
    src = pool_oof.nb_cell("FUNCTION_WORDS").split("weight_grid = ")[0]
    assert src.count(OLD_PICK) == 1
    src = src.replace(OLD_PICK, 'ng_pool = sample_pool(CFG["ngram_pool_per_label"], seed=0)' + extra_line)
    return src[:src.index("vectorizer = MultiViewVectorizer()")]


def draw(with_canon):
    data = pool_oof.nb_cell("COMP = locate_competition_dir()")
    if with_canon:
        assert data.count(OLD_COLS) == 1
        data = data.replace(OLD_COLS, 'columns=["text", "model", "match_weight", "prompt_canon"]')
    G = pool_oof.run_notebook([pool_oof.nb_cell("import gc, glob"), data, sample_cell()], {"ngram_pool_per_label": N})
    return G


def sha1(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def write_jsonl(path, keys, texts):
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for k, t in zip(keys, texts):
            f.write(json.dumps({"k": k, "t": t}, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def cmd_sample():
    t0 = time.time()
    TAGS.mkdir(parents=True, exist_ok=True)
    setup_input()
    G1 = draw(True)
    ng = G1["ng_pool"]
    train = G1["train"]
    assert G1["LABELS"] == LABELS
    ok = {}
    yp = ng.model.map(L2I).values.astype(np.int64)
    counts = np.bincount(yp, minlength=K)
    ok["rows"] = len(ng) == R0_ROWS
    ok["labels"] = bool(np.array_equal(yp, np.load(C0_CACHE / "y_pool.npy")))
    say(f"R8 표본 {len(ng):,}행 (기대 {R0_ROWS:,}) -> {'맞음' if ok['rows'] else '틀림'} | 라벨 순서 = {rel(C0_CACHE)}/y_pool.npy -> "
        f"{'맞음' if ok['labels'] else '틀림'} | 라벨별 {counts.tolist()}")
    ok["stylo40"] = h3_pool.check_aligned(ng, C0_CACHE, "R8 (문체 40행, prompt_canon 열을 더해 읽은 표본) 대 v8 캐시")
    G0 = draw(False)
    ng0 = G0["ng_pool"]
    ok["canon_rows"] = bool(len(ng0) == len(ng) and (ng0.text.values == ng.text.values).all() and (ng0.model.values == ng.model.values).all())
    say(f"R8 prompt_canon 행 대응: 노트북 데이터 셀 그대로 뽑은 표본과 prompt_canon 열을 더해 뽑은 표본이 같은 행·같은 순서 -> "
        f"{'맞음' if ok['canon_rows'] else '틀림'}")
    del G0, ng0
    ok["fw"] = set(G1["FUNCTION_WORDS"]) == TAGMOD.FUNCTION_WORDS
    say(f"FUNCTION_WORDS (노트북 n-gram 셀) = tag.py FW ({len(TAGMOD.FUNCTION_WORDS)}개) -> {'맞음' if ok['fw'] else '틀림'}")
    D = load_base()
    ok["train_ids"] = bool((train.id.astype(str).values == D["ids"].astype(str)).all() and (G1["y"] == D["y"]).all())
    say(f"train {len(train):,}행: id·라벨 순서 = analysis_v10/oof_v10.npz ids·y -> {'맞음' if ok['train_ids'] else '틀림'}")
    p0a = np.zeros(len(ng), bool)
    st = np.zeros(len(ng), bool)
    for k in range(K):
        idx = np.where(yp == k)[0]
        p0a[idx[:P0A_PER]] = True
        st[idx[:ST_PER]] = True
    ok["p0a"] = bool(np.bincount(yp[p0a], minlength=K).tolist() == [P0A_PER] * K)
    say(f"R8 P0a 부분 표본: 라벨마다 표본 순서 앞 {P0A_PER:,}행 -> {int(p0a.sum()):,}행, 라벨별 모두 {P0A_PER} -> {'맞음' if ok['p0a'] else '틀림'} | "
        f"나머지 {int((~p0a).sum()):,}행 | selftest 부분 표본 라벨당 {ST_PER}행 (P0a 안)")
    pc = ng.prompt_canon.fillna("").astype(str).values
    say(f"  prompt_canon: 빈 값 {int(sum(1 for x in pc if not x.strip())):,}행, 서로 다른 값 {len(set(pc)):,}개")
    texts = ng.text.astype(str).values
    keys = np.array([f"p{i}" for i in range(len(ng))])
    allok = all(ok.values())
    if not allok:
        say(f"{FAIL}: R8 어긋남 {ok}")
        sys.exit(2)
    write_jsonl(IN["train"], [f"t{i}" for i in range(len(train))], train.text.astype(str).values)
    write_jsonl(IN["p0a"], keys[p0a], texts[p0a])
    write_jsonl(IN["rest"], keys[~p0a], texts[~p0a])
    write_jsonl(IN["st"], keys[st], texts[st])
    np.savez(SAMPLE, y_pool=yp, p0a=p0a, st=st, sha1=np.array([sha1(t) for t in texts]), train_ids=train.id.astype(str).values)
    import pandas as pd
    pd.DataFrame({"prompt_canon": pc}).to_parquet(PCANON, index=False)
    say(f"입력 파일: {', '.join(str(rel(p)) for p in IN.values())} | {rel(SAMPLE)} | R8 {ok} | {(time.time() - t0) / 60:.1f}분, 최대 RSS {rss_gb():.2f}GB")
    say("### H18 sample 끝")


# ------------------------------------------------------------------ 태그 읽기·벡터화 (설계 3.3절)
def read_tags(path):
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            out[j["k"]] = j
    return out


def load_views(parts, keys):
    """parts: 태그 파일 경로 목록, keys: 원하는 행 키 순서. 돌려주는 값: {뷰: [문자열]}, 토큰 수, 문장 수."""
    R = {}
    for p in parts:
        R.update(read_tags(p))
    missing = [k for k in keys if k not in R]
    assert not missing, f"태그 없는 행 {len(missing)}개 (예: {missing[:3]})"
    V = {v: [R[k][v] for k in keys] for v, *_ in VIEW_SPEC}
    nt = np.array([R[k]["nt"] for k in keys])
    ns = np.array([R[k]["ns"] for k in keys])
    return V, nt, ns


def vectorize(Vp, Vt, views=None):
    """뷰마다 TfidfVectorizer(풀로만 fit) × 무게, 가로로 붙임 (v8 MultiViewVectorizer와 같은 방식). 돌려주는 값: Xp, Xt (float32 CSR), 정보."""
    t0 = time.time()
    xp, xt, info = [], [], {}
    for name, ng, mf, w in VIEW_SPEC:
        if views is not None and name not in views:
            continue
        v = TfidfVectorizer(analyzer="word", token_pattern=r"\S+", lowercase=False, sublinear_tf=True, min_df=2, dtype=np.float32,
                            ngram_range=ng, max_features=mf)
        a = v.fit_transform(Vp[name]) * w
        b = v.transform(Vt[name]) * w
        xp.append(a.tocsr())
        xt.append(b.tocsr())
        info[name] = dict(n_features=int(a.shape[1]), nnz_pool=int(a.nnz), nnz_train=int(b.nnz))
        say(f"  뷰 {name}: n-gram {ng}, max_features {mf:,}, 무게 {w} -> 특징 {a.shape[1]:,}, 풀 nnz {a.nnz / 1e6:.1f}M (행당 {a.nnz / a.shape[0]:.0f}), "
            f"train nnz {b.nnz / 1e6:.2f}M | {time.time() - t0:.0f}초, 최대 RSS {rss_gb():.2f}GB")
        del v
        gc.collect()
    Xp = sparse.hstack(xp, format="csr", dtype=np.float32)
    Xt = sparse.hstack(xt, format="csr", dtype=np.float32)
    bounds = np.cumsum([0] + [info[n]["n_features"] for n, *_ in VIEW_SPEC if n in info])
    info["_total"] = dict(n_features=int(Xp.shape[1]), nnz_pool=int(Xp.nnz), nnz_train=int(Xt.nnz), sec=round(time.time() - t0, 1),
                          bounds=bounds.tolist(), views=[n for n, *_ in VIEW_SPEC if n in info])
    say(f"  합계 특징 {Xp.shape[1]:,}, 풀 nnz {Xp.nnz / 1e6:.1f}M, train nnz {Xt.nnz / 1e6:.2f}M | 벡터화 {time.time() - t0:.0f}초")
    return Xp, Xt, info


def pool_weights(yp):
    """v8 라벨 균형식: (풀 행 수 / 18) / (그 라벨 풀 행 수). 라벨당 1,000행이면 모두 1.0."""
    counts = np.bincount(yp, minlength=K)
    return (len(yp) / K / np.maximum(counts, 1))[yp]


def fit_one(Xt, Xp, y, yp, w_pool, a, tag, extra=None, cols=None):
    """train 행 a(가중치 12) + 풀(w_pool) [+ extra = (train 행 번호, 라벨, 가중치)]로 LinearSVC(C 0.1, random_state 0) fit."""
    t1 = time.time()
    blocks, ys, ws = [Xt[a], Xp], [y[a], yp], [np.full(len(a), TRAIN_W), w_pool]
    if extra is not None:
        ei, ey, ew = extra
        blocks.append(Xt[ei]); ys.append(ey); ws.append(np.full(len(ei), ew))
    X = sparse.vstack(blocks, format="csr", dtype=np.float64)
    if cols is not None:
        X = X[:, cols]
    model = LinearSVC(C=SVC_C, random_state=0)
    model.fit(X, np.concatenate(ys), sample_weight=np.concatenate(ws))
    nnz = X.nnz
    del X, blocks
    gc.collect()
    st = dict(min=round((time.time() - t1) / 60, 2), n_iter=int(np.max(model.n_iter_)), rows=int(sum(len(v) for v in ys)), nnz=int(nnz),
              maxrss_gb=round(rss_gb(), 2))
    say(f"  [{tag}] fit {st['min']}분, liblinear 반복 수 {st['n_iter']}, 학습 행 {st['rows']:,}, nnz {nnz / 1e6:.1f}M, 지금까지 최대 RSS {st['maxrss_gb']}GB")
    return model, st


def leak_check(a, b, fold, pid, extra_rows=None, k=None):
    """R6: fold k 학습 train 행에 fold k 지문 0개(extra_rows 제외), 프롬프트 겹침 0개."""
    a = np.asarray(a)
    bad = int((fold[a] == k).sum()) if k is not None else 0
    pov = len(set(pid[a]) & set(pid[b]))
    ok = bad == 0 and pov == 0
    if extra_rows is not None:
        out_sel = int(np.isin(np.asarray(extra_rows), b, invert=True).sum())
        ok &= out_sel == 0
        return ok, dict(fold_rows=bad, prompt_overlap=pov, extra_outside_fold=out_sel, extra=len(extra_rows))
    return ok, dict(fold_rows=bad, prompt_overlap=pov)


def tp_extra(D):
    """설계 3.7절: v11-H8 D3 sel 행 중 fold 0 행 (정답 라벨, 가중치 4)."""
    d3 = np.load(D3_PATH, allow_pickle=True)
    sel, selfold, pl = d3["sel"], d3["sel_fold"], d3["pl_label"]
    assert (pl == D["y"][sel]).all() and (D["fold"][sel] == selfold).all()
    s0 = np.sort(sel[selfold == 0])
    return s0, D["y"][s0]


def run_folds(Xt, Xp, yp, D, tag, folds=range(5)):
    y, fold, pid = D["y"], D["fold"], D["pid"]
    w_pool = pool_weights(yp)
    oof = np.zeros((len(y), K))
    stats, r6 = [], True
    for k in folds:
        a, b = D["folds"][k]
        okk, lk = leak_check(a, b, fold, pid, k=k)
        r6 &= okk
        m, st = fit_one(Xt, Xp, y, yp, w_pool, a, f"{tag} fold {k}")
        oof[b] = m.decision_function(Xt[b])
        st.update(fold=k, ba=round(float(bas(y[b], oof[b].argmax(1))), 4), R6=lk)
        stats.append(st)
        say(f"    fold {k}: 검증 BA {st['ba']:.4f} | R6 fold {k} 지문 {lk['fold_rows']}개, 프롬프트 겹침 {lk['prompt_overlap']}개 -> {'맞음' if okk else '틀림'}")
        del m
        gc.collect()
    return oof, stats, r6


def train_views(D):
    keys = [f"t{i}" for i in range(len(D["y"]))]
    Vt, nt, ns = load_views([TG["train"]], keys)
    return Vt, nt, ns


def label_stats(yv, nt, ns):
    return {LABELS[k]: (round(float(nt[yv == k].mean()), 1), round(float(ns[yv == k].mean()), 2)) for k in range(K) if (yv == k).any()}


# ------------------------------------------------------------------ selftest (작은 경로)
def cmd_selftest():
    t0 = time.time()
    D = load_base()
    S = np.load(SAMPLE)
    yp_all = S["y_pool"]
    idx = np.where(S["st"])[0]
    Vp, ntp, nsp = load_views([TG["st"]], [f"p{i}" for i in idx])
    Vt, ntt, nst = train_views(D)
    yp = yp_all[idx]
    say(f"selftest 작은 경로: 풀 {len(idx):,}행(라벨당 {ST_PER}) + train {len(D['y']):,}행 | train 토큰 평균 {ntt.mean():.1f}, 문장 평균 {nst.mean():.2f}")
    Xp, Xt, info = vectorize(Vp, Vt)
    y, fold, pid = D["y"], D["fold"], D["pid"]
    a, b = D["folds"][0]
    ok = {}
    okk, lk = leak_check(a, b, fold, pid, k=0)
    w = pool_weights(yp)
    ok["w_ones"] = bool(np.allclose(w, 1.0))
    m1, _ = fit_one(Xt, Xp, y, yp, w, a, "selftest fold 0 (1)")
    m2, _ = fit_one(Xt, Xp, y, yp, w, a, "selftest fold 0 (2)")
    d1, d2 = m1.decision_function(Xt[b]), m2.decision_function(Xt[b])
    ok["det"] = float(np.abs(d1 - d2).max()) == 0.0
    say(f"  결정성: 같은 fold 0 fit 두 번 점수 최대 절대 차이 {np.abs(d1 - d2).max():.3g} (기대 0) -> {'맞음' if ok['det'] else '틀림'} | "
        f"fold 0 단독 BA {bas(y[b], d1.argmax(1)):.4f} (작은 풀, 참고)")
    s0, ys0 = tp_extra(D)
    ok6, lk6 = leak_check(a, b, fold, pid, extra_rows=s0, k=0)
    trows = np.concatenate([a, s0])
    out_f0 = int(np.isin(trows[fold[trows] == 0], s0, invert=True).sum())
    ok["R6"] = okk and ok6 and out_f0 == 0 and len(s0) == 167
    mt, _ = fit_one(Xt, Xp, y, yp, w, a, "selftest TP fit", extra=(s0, ys0, D3_W))
    dt = mt.decision_function(Xt[b])
    say(f"  R6 fold 0 학습 train 행 중 fold 0 지문 {lk['fold_rows']}개, 프롬프트 겹침 {lk['prompt_overlap']}개 | TP fit: fold 0 sel 행 {len(s0)}개 (기대 167), "
        f"sel 밖 fold 0 행 {out_f0}개 (기대 0), sel 행이 fold 0 밖 {lk6['extra_outside_fold']}개 -> {'맞음' if ok['R6'] else '틀림'} | "
        f"TP fit 단독 fold 0 BA {bas(y[b], dt.argmax(1)):.4f}")
    cols = np.ones(Xp.shape[1], bool)
    bd = info["_total"]["bounds"]
    cols[bd[0]:bd[1]] = False
    md, _ = fit_one(Xt, Xp, y, yp, w, a, "selftest 뷰 tag 뺌", cols=np.where(cols)[0])
    say(f"  뷰 tag 뺀 fold 0 fit 경로: 단독 BA {bas(y[b], md.decision_function(Xt[b][:, np.where(cols)[0]]).argmax(1)):.4f} (작은 풀, 참고)")
    update_fit_info("selftest", dict(ok=ok, info=info, sec=round(time.time() - t0, 1), maxrss_gb=round(rss_gb(), 2)))
    say(f"== fit selftest 판정: {ok} -> {'모두 맞음' if all(ok.values()) else '어긋남'} | {(time.time() - t0) / 60:.1f}분, 최대 RSS {rss_gb():.2f}GB")
    if not all(ok.values()):
        say(f"{FAIL}: selftest 어긋남")
        sys.exit(2)
    say("### H18 selftest 끝")


# ------------------------------------------------------------------ P0a (설계 5.1·5.3절)
def ng1k(D, p0a_mask):
    """참고 NG1k: 같은 18,000행으로 v8 노트북 n-gram 셀(4뷰 + 문체 블록, 어휘는 이 18,000행으로 fit) -> fold 0 fit."""
    t0 = time.time()
    setup_input()
    cell = pool_oof.nb_cell("FUNCTION_WORDS").split("weight_grid = ")[0]
    assert cell.count(OLD_PICK) == 1
    cell = cell.replace(OLD_PICK, OLD_PICK.replace(")", ", seed=0)") + "\nng_pool = ng_pool[P0A_MASK].reset_index(drop=True)")
    G = pool_oof.run_notebook([pool_oof.nb_cell("import gc, glob"), pool_oof.nb_cell("COMP = locate_competition_dir()"), cell],
                              {"ngram_pool_per_label": N}, {"P0A_MASK": p0a_mask})
    assert len(G["ng_pool"]) == int(p0a_mask.sum()) and (G["y"] == D["y"]).all()
    a, b = D["folds"][0]
    np.random.seed(0)
    m = G["fit_svc"](a, TRAIN_W)
    s = G["svc_scores"](m, G["X_train"][b], G["S_train"][b])
    ba = float(bas(D["y"][b], s.argmax(1)))
    r = dict(ba=ba, n_features=int(G["X_pool"].shape[1]), nnz_pool=int(G["X_pool"].nnz), n_iter=int(np.max(m.n_iter_)),
             min=round((time.time() - t0) / 60, 2))
    say(f"  NG1k (v8 노트북 4뷰 + 문체 27개, 같은 {int(p0a_mask.sum()):,}행, 어휘도 이 행으로, fold 0): 단독 BA {ba:.4f} | 특징 {r['n_features']:,}, "
        f"풀 nnz {r['nnz_pool'] / 1e6:.1f}M, liblinear 반복 수 {r['n_iter']}, {r['min']}분")
    return r


def cmd_p0a():
    t0 = time.time()
    D = load_base()
    S = np.load(SAMPLE)
    idx = np.where(S["p0a"])[0]
    yp = S["y_pool"][idx]
    Vp, ntp, nsp = load_views([TG["p0a"]], [f"p{i}" for i in idx])
    Vt, ntt, nst = train_views(D)
    say(f"P0a: 부분 표본 {len(idx):,}행 + train {len(D['y']):,}행 | 풀 토큰 평균 {ntp.mean():.1f}, 문장 평균 {nsp.mean():.2f} | "
        f"train 토큰 평균 {ntt.mean():.1f}, 문장 평균 {nst.mean():.2f}")
    Xp, Xt, info = vectorize(Vp, Vt)
    del Vp, Vt
    gc.collect()
    oof, stats, r6 = run_folds(Xt, Xp, yp, D, "P0a", folds=[0])
    b = D["folds"][0][1]
    p01a = float(bas(D["y"][b], oof[b].argmax(1)))
    say(f"  P0-1a 부분 표본 H18 fold 0 단독 BA {p01a:.4f} (기준 ≥ 0.45) -> {'참' if p01a >= 0.45 - 1e-12 else '거짓'}")
    del Xp, Xt
    gc.collect()
    ng = ng1k(D, S["p0a"])
    res = dict(P01a=p01a, ok=bool(p01a >= 0.45 - 1e-12), NG1k=ng["ba"], NG1k_info=ng, features=info, fold0=stats[0], R6=bool(r6),
               train_tokens=float(ntt.mean()), train_sents=float(nst.mean()), pool_label_tok_sent=label_stats(yp, ntp, nsp),
               rows_pool=int(len(idx)), maxrss_gb=round(rss_gb(), 2), min=round((time.time() - t0) / 60, 2))
    atomic_json(P0A_FILE, res)
    np.savez(OUT / "p0a_fold0.npz", oof_f0=oof, ids=D["ids"], y=D["y"], fold=D["fold"])
    update_fit_info("p0a", {k: v for k, v in res.items()})
    say(f"== 판정 입력 P0a (design 5.3절, 실행 전 고정. 판정은 S2)")
    say(f"  P0-1a 부분 표본(라벨당 1,000) H18 fold 0 단독 BA {p01a:.4f} (기준 ≥ 0.45) -> {'참' if res['ok'] else '거짓'} | 참고 NG1k fold 0 BA {ng['ba']:.4f} | "
        f"R6 {'맞음' if r6 else '틀림'} | fold 0 fit {stats[0]['min']}분, 최대 RSS {rss_gb():.2f}GB | {rel(P0A_FILE)}")
    if not r6:
        say(f"{FAIL}: R6 어긋남")
        sys.exit(2)
    say(f"### H18 p0a 끝 [{(time.time() - t0) / 60:.1f}분]")


# ------------------------------------------------------------------ P0b (설계 5.1절)
def save_oof(**kw):
    cur = dict(np.load(OOF_FILE)) if OOF_FILE.exists() else {}
    cur.update(kw)
    tmp = OOF_FILE.with_name(OOF_FILE.stem + ".tmp.npz")
    np.savez(tmp, **cur)
    os.replace(tmp, OOF_FILE)


def full_views(D, rows=None):
    S = np.load(SAMPLE)
    yp = S["y_pool"]
    idx = np.arange(len(yp)) if rows is None else np.where(rows)[0]
    Vp, ntp, nsp = load_views([TG["p0a"], TG["rest"]], [f"p{i}" for i in idx])
    Vt, ntt, nst = train_views(D)
    return S, idx, yp[idx], Vp, Vt, (ntp, nsp, ntt, nst)


def cmd_p0b(skip_drop=False):
    t0 = time.time()
    D = load_base()
    y, fold = D["y"], D["fold"]
    S, idx, yp, Vp, Vt, (ntp, nsp, ntt, nst) = full_views(D)
    assert len(idx) == R0_ROWS
    say(f"P0b: 본 표본 {len(idx):,}행 + train {len(y):,}행 | 풀 토큰 평균 {ntp.mean():.1f}, 문장 평균 {nsp.mean():.2f}")
    say("  라벨별 (평균 토큰, 평균 문장) 풀: " + ", ".join(f"{k} {v}" for k, v in label_stats(yp, ntp, nsp).items()))
    say("  라벨별 (평균 토큰, 평균 문장) train: " + ", ".join(f"{k} {v}" for k, v in label_stats(y, ntt, nst).items()))
    Xp, Xt, info = vectorize(Vp, Vt)
    del Vp, Vt
    gc.collect()
    oof, stats, r6 = run_folds(Xt, Xp, yp, D, "H18")
    ba = float(bas(y, oof.argmax(1)))
    say(f"  H18 OOF 단독 BA {ba:.4f} | fold별 " + " / ".join(f"{s['ba']:.4f}" for s in stats))
    save_oof(oof=oof, ids=D["ids"], y=y, fold=fold)
    # TP fit (3.7)
    a, b = D["folds"][0]
    s0, ys0 = tp_extra(D)
    ok6, lk6 = leak_check(a, b, fold, D["pid"], extra_rows=s0, k=0)
    trows = np.concatenate([a, s0])
    out_f0 = int(np.isin(trows[fold[trows] == 0], s0, invert=True).sum())
    r6tp = ok6 and out_f0 == 0 and len(s0) == 167
    mt, st_tp = fit_one(Xt, Xp, y, yp, pool_weights(yp), a, "TP fit (fold 0 + D3 sel 167행, 가중치 4)", extra=(s0, ys0, D3_W))
    tpo = oof.copy()
    tpo[b] = mt.decision_function(Xt[b])
    del mt
    gc.collect()
    say(f"  R6 TP fit: fold 0 sel 행 {len(s0)}개 (기대 167), 학습 행 중 sel 밖 fold 0 행 {out_f0}개 (기대 0), 프롬프트 겹침(sel 제외) "
        f"{lk6['prompt_overlap']} -> {'맞음' if r6tp else '틀림'} | TP fit 단독 fold 0 BA {bas(y[b], tpo[b].argmax(1)):.4f}")
    save_oof(oof_tp_f0=tpo)
    # 뷰 하나씩 뺀 fold 0 (설계 8장, 참고)
    drop = {}
    if not skip_drop:
        bd = info["_total"]["bounds"]
        for j, (name, *_) in enumerate(VIEW_SPEC):
            cols = np.ones(Xp.shape[1], bool)
            cols[bd[j]:bd[j + 1]] = False
            ci = np.where(cols)[0]
            m, st = fit_one(Xt, Xp, y, yp, pool_weights(yp), a, f"fold 0, 뷰 {name} 뺌", cols=ci)
            dd = m.decision_function(Xt[b][:, ci])
            drop[name] = dict(ba=float(bas(y[b], dd.argmax(1))), **st)
            say(f"    뷰 {name} 뺀 fold 0 단독 BA {drop[name]['ba']:.4f} (전부 {stats[0]['ba']:.4f})")
            del m
            gc.collect()
    d = dict(features=info, folds=stats, oof_ba=ba, R6=bool(r6), R6_tp=bool(r6tp), tp_fit=st_tp, view_drop=drop,
             pool_label_tok_sent=label_stats(yp, ntp, nsp), train_label_tok_sent=label_stats(y, ntt, nst),
             maxrss_gb=round(rss_gb(), 2), min=round((time.time() - t0) / 60, 2))
    update_fit_info("p0b", d)
    say(f"  P0b fit 합계 {(time.time() - t0) / 60:.1f}분, 최대 RSS {rss_gb():.2f}GB | {rel(OOF_FILE)} (oof, oof_tp_f0, ids, y, fold)")
    if not (r6 and r6tp):
        say(f"{FAIL}: R6 어긋남")
        sys.exit(2)
    say(f"### H18 p0b 끝 [{(time.time() - t0) / 60:.1f}분]")


# ------------------------------------------------------------------ H18s (설계 3.6절)
def s_subset(pc):
    """prompt_canon(빈 값은 행마다 따로) 80%를 default_rng(1)로 뽑은 행 마스크 (본 표본 전체에서 한 번, H10s와 같은 방식)."""
    pcn = np.asarray(pc, dtype=object)
    nonempty = np.array([x.strip() != "" for x in pcn])
    key = np.where(nonempty, pcn, np.array([f"__row{i}" for i in range(len(pcn))], dtype=object))
    uniq = np.unique(key)
    pick = np.random.default_rng(S_SEED).choice(len(uniq), int(round(S_FRAC * len(uniq))), replace=False)
    return np.isin(key, uniq[pick]), len(uniq), len(pick)


def cmd_main_s():
    t0 = time.time()
    D = load_base()
    import pandas as pd
    S = np.load(SAMPLE)
    pc = pd.read_parquet(PCANON).prompt_canon.fillna("").astype(str).values
    assert len(pc) == len(S["y_pool"]) == R0_ROWS
    m, nu, npk = s_subset(pc)
    _, idx, yp, Vp, Vt, (ntp, nsp, ntt, nst) = full_views(D, rows=m)
    cnt = np.bincount(yp, minlength=K)
    say(f"H18s: prompt_canon 키 {nu:,}개 중 {npk:,}개 (default_rng({S_SEED}), {S_FRAC:.0%}) -> 표본 {len(idx):,}행 / {R0_ROWS:,} "
        f"({len(idx) / R0_ROWS:.3f}) | 라벨별 {cnt.tolist()} | 가중치는 남은 행 수로 다시 (v8 균형식)")
    Xp, Xt, info = vectorize(Vp, Vt)
    del Vp, Vt
    gc.collect()
    oof, stats, r6 = run_folds(Xt, Xp, yp, D, "H18s")
    ba = float(bas(D["y"], oof.argmax(1)))
    say(f"  H18s OOF 단독 BA {ba:.4f} | fold별 " + " / ".join(f"{s['ba']:.4f}" for s in stats))
    save_oof(oof_s=oof)
    update_fit_info("main_s", dict(features=info, folds=stats, oof_ba=ba, R6=bool(r6), rows=int(len(idx)), keys=nu, picked=npk,
                                   counts=cnt.tolist(), maxrss_gb=round(rss_gb(), 2), min=round((time.time() - t0) / 60, 2)))
    if not r6:
        say(f"{FAIL}: R6 어긋남")
        sys.exit(2)
    say(f"### H18 main_s 끝 [{(time.time() - t0) / 60:.1f}분]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "selftest", "p0a", "p0b", "main_s"])
    ap.add_argument("--skip_drop", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"### {time.strftime('%F %T')} h18_fit {a.cmd} 시작 (pid {os.getpid()})")
    if a.cmd == "p0b":
        cmd_p0b(a.skip_drop)
    else:
        {"sample": cmd_sample, "selftest": cmd_selftest, "p0a": cmd_p0a, "main_s": cmd_main_s}[a.cmd]()


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
