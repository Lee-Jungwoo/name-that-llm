"""실험 11-H9: gemini-3.7 · 3.8 공개 짝 데이터를 n-gram 풀 표본에 더하기 (design.md 2~4장). CPU만 씁니다.

analysis_pool/pool_oof.py와 analysis_v11/H3_pool1125/h3_pool.py는 고치지 않고 import해서 씁니다.
  - pool_oof.OUT을 out/v11_H9/<군>/으로 바꿉니다(캐시 out/v11_H9/<군>/cache_n5000/, OOF out/v11_H9/<군>/ngram_oof_n5000_bal.npz).
  - 입력 폴더: out/v11_H9/input_1118/ (대회 데이터 폴더와 11/18 판 풀 파일의 심볼릭 링크, md5 확인). 노트북 셀이 NTL_INPUT 아래에서
    ntl_open_pool.parquet을 glob으로 찾기 때문입니다.
  - prepare: n-gram 셀의 `ng_pool = sample_pool(CFG["ngram_pool_per_label"])` 한 줄만
    `ng_pool = pd.concat([sample_pool(CFG["ngram_pool_per_label"], seed=<s>), AUG_ROWS], ignore_index=True)`로 바꿉니다.
    AUG_ROWS(text, model, match_weight=1.0)는 run_notebook의 extra로 넣습니다. 나머지는 pool_oof.prepare와 같습니다.
  - fit: pool_oof.fit의 n5000_bal 경로를 옮겨 쓰고 w_pool 한 줄만 설계 3장 3번 식 (R0 / 18 / counts)[y_pool]으로 바꿉니다.
    fold 순서와 notebook_defs() 호출 순서는 그대로라 전역 난수 상태(LinearSVC)가 같습니다.

군: A0 = 시드 0 더할 행 없음 (기존 out/pool, 읽기만), A1 = 시드 1 더할 행 없음 (기존 out/v11_H3/A1, 읽기만),
    B0 = 시드 0 + 더할 행, B1 = 시드 1 + 더할 행.

사용법 (저장소 루트에서, 하위 명령마다 따로 프로세스):
  python -I -W ignore analysis_v11/H9_aug_gemini/h9_pool.py filter       설계 2장 필터 → out/v11_H9/aug_rows.parquet (expq만)
  python -I -W ignore analysis_v11/H9_aug_gemini/h9_pool.py check        설계 4.1절 1·2번 (벡터화 없음)
  python -I -W ignore analysis_v11/H9_aug_gemini/h9_pool.py repro        설계 4.1절 3번: A0 캐시로 fold 0만 새 fit 코드 (expq만)
  python -I -W ignore analysis_v11/H9_aug_gemini/h9_pool.py prepare B0   (B0 | B1, expq만)
  python -I -W ignore analysis_v11/H9_aug_gemini/h9_pool.py fit B0       (B0 | B1, expq만)
환경 변수 H9_AUG: 더할 행 파일 경로를 바꿉니다(동작 점검용. 기본 out/v11_H9/aug_rows.parquet).

대회 지문 원문은 출력하지 않습니다.
"""
import gc, hashlib, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis_pool"))
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT / "analysis_v11" / "H3_pool1125"))
import numpy as np
import pandas as pd
import scipy.sparse as sparse

import pool_oof  # noqa: E402  (analysis_pool/pool_oof.py, 고치지 않음)
import h3_pool  # noqa: E402  (analysis_v11/H3_pool1125/h3_pool.py, 고치지 않음: leak_space, check_aligned)
from common import LABELS, L2I, norm, sample_pool  # noqa: E402

OUT = ROOT / "out" / "v11_H9"
INPUT = OUT / "input_1118"
AUG = Path(os.environ.get("H9_AUG", OUT / "aug_rows.parquet")).resolve()
N = 5000
K = len(LABELS)
POOL_SRC = ROOT / "data" / "open-pool" / "ntl_open_pool.parquet"
POOL_MD5, POOL_ROWS = "10d1c13b5a9f9a8c3c2cf64a1d4508b8", 231_036
C0NN1E = ROOT / "data/aug_pairs/c0nn1e_gemini_37_38/generations.csv"
MARKBARNEY = ROOT / "data/aug_pairs/markbarney_five_models_1k/passages.csv"
TRAIN_CSV = ROOT / "data" / "name-that-llm" / "train.csv"
GROUPS = {"A0": (0, False), "A1": (1, False), "B0": (0, True), "B1": (1, True)}
CACHES = {"A0": ROOT / "out/pool/cache_n5000", "A1": ROOT / "out/v11_H3/A1/cache_n5000",
          "B0": OUT / "B0" / "cache_n5000", "B1": OUT / "B1" / "cache_n5000"}
A0_OOF = ROOT / "out" / "pool" / "ngram_oof_n5000_bal.npz"
R0_EXPECT = 88_107
OLD_PICK = 'ng_pool = sample_pool(CFG["ngram_pool_per_label"])'
G37, G38 = "gemini-3.7-flash", "gemini-3.8-flash"
TAU1 = 0.1840          # 설계 2장: 상수로 고정
COS_MAX = 0.30         # markbarney 지문 누수 기준
WORDS = (36, 275)
EXPECT = {("c0nn1e", G37): (3581, 3659), ("c0nn1e", G38): (3836, 3914), ("markbarney", G37): (600, 851)}
FAIL = "### H9 실패"
START_WAIT_MIN, FOLD_WAIT_MIN = 120, 30


def say(*a):
    print(*a, flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_input():
    """out/v11_H9/input_1118/을 만들고(심볼릭 링크) NTL_INPUT을 그 폴더로 둡니다. 풀 파일이 하나이고 md5가 맞는지 확인합니다."""
    import glob
    (INPUT / "open-pool").mkdir(parents=True, exist_ok=True)
    for link, target in ((INPUT / "name-that-llm", ROOT / "data" / "name-that-llm"), (INPUT / "open-pool" / "ntl_open_pool.parquet", POOL_SRC)):
        if link.is_symlink():
            assert Path(os.readlink(link)) == target, f"{link}가 {os.readlink(link)}를 가리킴 (기대 {target})"
        else:
            assert not link.exists(), f"{link}가 링크가 아닌 파일로 있음"
            link.symlink_to(target)
    hits = sorted(glob.glob(str(INPUT / "**/ntl_open_pool.parquet"), recursive=True))
    if len(hits) != 1:
        sys.exit(f"멈춤: {INPUT} 아래 풀 파일이 하나가 아님: {hits}")
    got = md5(hits[0])
    if got != POOL_MD5:
        sys.exit(f"멈춤: {hits[0]} md5 {got} (기대 {POOL_MD5})")
    os.environ["NTL_INPUT"] = str(INPUT)
    say(f"입력 폴더 {INPUT.relative_to(ROOT)}: 풀 파일 1개 -> {Path(hits[0]).resolve().relative_to(ROOT)}, md5 {got} 일치")


def load_aug():
    aug = pd.read_parquet(AUG)
    assert set(aug.model) <= {G37, G38}
    rows = aug[["text", "model"]].copy()
    rows["match_weight"] = 1.0
    return aug, rows.reset_index(drop=True)


def empty_aug():
    return pd.DataFrame({"text": pd.Series([], dtype=object), "model": pd.Series([], dtype=object),
                         "match_weight": pd.Series([], dtype=float)})


def ngram_cell(seed):
    """n-gram 셀(weight_grid 앞까지)에서 표본 추출 한 줄만 바꿉니다."""
    src = pool_oof.nb_cell("FUNCTION_WORDS").split("weight_grid = ")[0]
    assert src.count(OLD_PICK) == 1
    return src.replace(OLD_PICK, 'ng_pool = pd.concat([sample_pool(CFG["ngram_pool_per_label"], seed=%d), AUG_ROWS], ignore_index=True)' % int(seed))


def pool_weights(yp, r0):
    """설계 3장 3번: 행 가중치 = R0 / 18 / (그 라벨의 행 수). 더할 행이 0개(R0 = len(yp))이면 v10 식 len(yp) / K / counts와 같습니다."""
    counts = np.bincount(yp, minlength=K)
    return (r0 / K / counts)[yp]


# ------------------------------------------------------------------ filter (설계 2장)
def load_pool18(train):
    """노트북 데이터 셀과 같은 필터: 라벨 18개, train과 정규화 텍스트가 같은 지문 제외."""
    assert md5(POOL_SRC) == POOL_MD5
    raw = pd.read_parquet(POOL_SRC, columns=["text", "model", "match_weight"])
    assert len(raw) == POOL_ROWS
    pool = raw[raw.model.isin(LABELS)].reset_index(drop=True)
    pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)
    return pool


def dist(v):
    return f"최대 {v.max():.4f}, 99% {np.percentile(v, 99):.4f}" if len(v) else "(행 없음)"


def cmd_filter():
    t0 = time.time()
    train = pd.read_csv(TRAIN_CSV)
    train["text"] = train["text"].astype(str)
    pool18 = load_pool18(train)
    say(f"train {len(train):,}행, 11/18 판 풀(노트북 필터 뒤) {len(pool18):,}행")
    c0 = pd.read_csv(C0NN1E)
    c0["text"] = c0["text"].fillna("").astype(str)
    mb = pd.read_csv(MARKBARNEY)
    mb["text"] = mb["text"].fillna("").astype(str)
    em_col = c0["has_em_dash"].astype(bool).values
    em_txt = c0.text.str.contains("—", regex=False).values
    say(f"c0nn1e has_em_dash 열이 text.str.contains('—')와 같은가: {bool((em_col == em_txt).all())} (다른 행 {int((em_col != em_txt).sum())})")

    vec, C, pids, tau1, tau5 = h3_pool.leak_space(train, pool18)
    tau_ok = abs(tau1 - 0.184) <= 0.0005
    say(f"누수 공간 (h3_pool.leak_space, 어휘 train + 11/18 판 필터 뒤 풀): 다시 잰 τ1 = {tau1:.4f} (기대 0.184 ± 0.0005: {tau_ok}), "
        f"τ5 = {tau5:.4f} | 필터에 쓰는 τ1은 상수 {TAU1:.4f} | {(time.time() - t0) / 60:.1f}분")
    Xt = vec.transform(train.text)

    def leak_vals(texts):
        X = vec.transform(texts)
        sim = np.asarray(X @ C.T, dtype=np.float32).max(1) if X.shape[0] else np.zeros(0, np.float32)
        cos = np.zeros(X.shape[0], dtype=np.float32)
        for i in range(0, X.shape[0], 1000):  # S5 check_public_aug.py의 sim_tr와 같은 계산
            cos[i:i + 1000] = (X[i:i + 1000] @ Xt.T).toarray().max(1)
        return sim, cos

    srcs = [("c0nn1e", c0, [G37, G38]), ("markbarney", mb, [G37])]
    stages = {}
    kept = []
    tr_norm = set(train.text.map(norm))
    pool_norm = set(pool18.text.map(norm))
    seen = set()
    for name, df, labs in srcs:
        d = df[df.model.isin(labs)].copy()
        st = [("라벨", d)]
        if name == "c0nn1e":
            d = d[d["format_ok"] == True]  # noqa: E712
            st.append(("형식 format_ok", d))
            d = d[d["has_em_dash"] == False]  # noqa: E712
            st.append(("em dash 없음 (has_em_dash 열)", d))
        else:
            st.append(("형식 (열 없음)", d))
            d = d[~d.text.str.contains("—", regex=False)]
            st.append(("em dash 없음 (text)", d))
        d = d.assign(n_words=d.text.str.split().str.len())
        d = d[(d.n_words >= WORDS[0]) & (d.n_words <= WORDS[1])]
        st.append((f"단어 수 [{WORDS[0]}, {WORDS[1]}]", d))
        sim, cos = leak_vals(d.text)
        d = d.assign(sim=sim, cos=cos)
        say(f"[{name}] 단어 수 필터 뒤 {len(d):,}행 | sim_train_prompt(train 프롬프트 150개 중심과의 최대 코사인) {dist(d.sim.values)} | "
            f"cos_train(train 지문 2,699개와의 최대 코사인) {dist(d.cos.values)} | sim ≥ τ1 {int((d.sim >= TAU1).sum())}행, "
            f"cos ≥ 0.30 {int((d.cos >= COS_MAX).sum())}행")
        for lab in labs:
            m = d.model == lab
            say(f"    {lab}: sim {dist(d.sim[m].values)} | cos {dist(d.cos[m].values)}")
        d = d[d.sim < TAU1]
        st.append((f"누수: 프롬프트 sim < {TAU1:.4f}", d))
        if name == "markbarney":
            d = d[d.cos < COS_MAX]
            st.append((f"누수: 지문 cos < {COS_MAX:.2f}", d))
        else:
            st.append(("누수: 지문 (걸지 않음)", d))
        nrm = d.text.map(norm)
        dup_tr, dup_pool = nrm.isin(tr_norm), nrm.isin(pool_norm)
        dup_in = np.zeros(len(d), bool)
        for i, s in enumerate(nrm.values):  # 더할 행 안: 앞(c0nn1e 먼저, 파일 순서)에 같은 행이 있으면 뺌
            dup_in[i] = s in seen
            if not (dup_tr.values[i] or dup_pool.values[i] or dup_in[i]):
                seen.add(s)
        say(f"[{name}] 중복: train {int(dup_tr.sum())}행, 11/18 풀(필터 뒤) {int(dup_pool.sum())}행, 더할 행 안 {int(dup_in.sum())}행")
        d = d[~(dup_tr.values | dup_pool.values | dup_in)]
        st.append(("중복 제외", d))
        stages[name] = (labs, st)
        kept.append(d.assign(source=name, id=d["id"].astype(str))[["text", "model", "source", "id", "n_words", "sim", "cos"]])

    say("\n단계마다 남은 행 수 (출처 · 라벨)")
    for name, (labs, st) in stages.items():
        for lab in labs:
            say(f"  {name:10s} {lab:17s} " + " → ".join(f"{s} {int((d.model == lab).sum()):,}" for s, d in st))
    aug = pd.concat(kept, ignore_index=True)
    aug["n_words"] = aug.n_words.astype(np.int64)
    ok_rows = True
    for (name, lab), (lo, hi) in EXPECT.items():
        n = int(((aug.source == name) & (aug.model == lab)).sum())
        ok = lo <= n <= hi
        ok_rows &= ok
        say(f"  기대 범위: {name} {lab} {n:,}행 ∈ [{lo:,}, {hi:,}] {ok}")
    say(f"더할 행 합계 {len(aug):,}행 (3.7 {int((aug.model == G37).sum()):,}, 3.8 {int((aug.model == G38).sum()):,}) | "
        f"em dash 있는 행 {int(aug.text.str.contains('—', regex=False).sum())}개")

    # 7장 진단 1: 기본 표본(시드 0, 1) 3.7·3.8의 em dash 비율 (노트북과 같은 sample_pool)
    for seed in (0, 1):
        s = sample_pool(pool18, N, seed=seed)
        r = {lab: float(s.text[s.model == lab].str.contains("—", regex=False).mean()) for lab in (G37, G38)}
        say(f"  기본 표본 시드 {seed}: em dash 있는 행 비율 3.7 {r[G37]:.3f}, 3.8 {r[G38]:.3f} (더한 행은 0)")
    if not (ok_rows and tau_ok):
        say(f"{FAIL}: 필터 (행 수 기대 범위 {ok_rows}, τ1 {tau1:.4f} 범위 {tau_ok})")
        sys.exit(2)
    OUT.mkdir(parents=True, exist_ok=True)
    aug.to_parquet(OUT / "aug_rows.parquet", index=False)
    (OUT / "filter.json").write_text(json.dumps(dict(
        tau1_measured=tau1, tau5=tau5, tau1_used=TAU1, rows=len(aug),
        by=aug.groupby(["source", "model"]).size().rename("n").reset_index().to_dict("records"),
        stages={name: {lab: [[s, int((d.model == lab).sum())] for s, d in st] for lab in labs} for name, (labs, st) in stages.items()}),
        indent=1, ensure_ascii=False))
    say(f"저장: {(OUT / 'aug_rows.parquet').relative_to(ROOT)} ({len(aug):,}행), filter.json | {(time.time() - t0) / 60:.1f}분")


# ------------------------------------------------------------------ check (설계 4.1절 1·2번)
def draw(seed, aug_rows):
    """감싼 노트북 셀(설정·데이터 셀 + n-gram 셀의 표본 뽑기까지)로 표본을 뽑습니다(벡터화 없음)."""
    cell = ngram_cell(seed)
    cut = cell.index("vectorizer = MultiViewVectorizer()")
    G = pool_oof.run_notebook([pool_oof.nb_cell("import gc, glob"), pool_oof.nb_cell("COMP = locate_competition_dir()"), cell[:cut]],
                              {"ngram_pool_per_label": N}, {"AUG_ROWS": aug_rows})
    return G["ng_pool"]


def cmd_check():
    setup_input()
    ok = True
    _, aug_rows = load_aug()
    say(f"더할 행 {AUG.relative_to(ROOT) if AUG.is_relative_to(ROOT) else AUG}: {len(aug_rows):,}행")
    for seed, a, b in ((0, "A0", "B0"), (1, "A1", "B1")):
        base = draw(seed, empty_aug())
        meta = json.loads((CACHES[a] / "meta.json").read_text())
        r0 = len(base)
        say(f"시드 {seed}: 더할 행 없이 뽑은 표본 {r0:,}행 (기대 {R0_EXPECT:,}, {a} meta {meta['rows']:,}), "
            f"라벨별 {np.bincount(base.model.map(L2I), minlength=K).tolist()}")
        ok &= r0 == R0_EXPECT == meta["rows"]
        ok &= h3_pool.check_aligned(base, CACHES[a], f"점검 1: 시드 {seed} 더할 행 없음 대 {a} 캐시")
        withaug = draw(seed, aug_rows)
        head_same = bool(len(withaug) == r0 + len(aug_rows) and (withaug.text.values[:r0] == base.text.values).all()
                         and (withaug.model.values[:r0] == base.model.values).all())
        tail_same = bool((withaug.text.values[r0:] == aug_rows.text.values).all() and (withaug.model.values[r0:] == aug_rows.model.values).all()
                         and (withaug.match_weight.values[r0:] == 1.0).all())
        ok &= head_same and tail_same and h3_pool.check_aligned(withaug.iloc[:r0].reset_index(drop=True), CACHES[a], f"점검 1: {b} 표본 앞 R0행 대 {a} 캐시")
        say(f"  점검 1: {b} 표본 {len(withaug):,}행 = R0 {r0:,} + 더할 행 {len(aug_rows):,} | 앞 R0행이 더할 행 없는 표본과 같은 행·같은 순서 {head_same} | "
            f"뒤가 더할 행 그대로 (match_weight 1.0) {tail_same}")
        yb = base.model.map(L2I).values
        w_new, w_v10 = pool_weights(yb, r0), (len(yb) / K / np.bincount(yb, minlength=K))[yb]
        same_w = bool(np.array_equal(w_new.view(np.uint64), w_v10.view(np.uint64)))
        yp = np.load(CACHES[a] / "y_pool.npy")
        same_c = bool(np.array_equal(pool_weights(yp, meta["rows"]).view(np.uint64), ((len(yp) / K / np.bincount(yp, minlength=K))[yp]).view(np.uint64)))
        ok &= same_w and same_c
        say(f"  점검 2: 더할 행 0개일 때 새 가중치 식 (R0/18/counts)이 v10 식 (len/18/counts)과 비트 단위로 같은가: 표본 {same_w}, {a} 캐시 y_pool {same_c}")
        if len(aug_rows):
            yw = withaug.model.map(L2I).values
            w = pool_weights(yw, r0)
            oth = [k for k in range(K) if LABELS[k] not in (G37, G38)]
            same_oth = bool(np.array_equal(w[:r0][np.isin(yb, oth)], w_v10[np.isin(yb, oth)]))
            sums = np.bincount(yw, weights=w, minlength=K)
            say(f"  (참고) {b} 가중치: 다른 16개 라벨 행 가중치가 v10과 같음 {same_oth} | 라벨별 가중치 합 최소 {sums.min():.3f} 최대 {sums.max():.3f} "
                f"(R0/18 = {r0 / K:.3f}) | 전체 합 {w.sum():.3f} (R0 {r0:,}) | 3.7 행 가중치 {w[yw == L2I[G37]][0]:.4f}, 3.8 {w[yw == L2I[G38]][0]:.4f}")
            ok &= same_oth and abs(w.sum() - r0) < 1e-6 * r0
    say("check 통과" if ok else f"{FAIL}: 재현 점검 1·2")
    sys.exit(0 if ok else 2)


# ------------------------------------------------------------------ prepare (설계 3장 1·2번)
def set_out(g):
    pool_oof.OUT = OUT / g
    pool_oof.OUT.mkdir(parents=True, exist_ok=True)


def cmd_prepare(g):
    assert g in ("B0", "B1")
    seed = GROUPS[g][0]
    setup_input()
    set_out(g)
    cache = pool_oof.OUT / f"cache_n{N}"
    if (cache / "meta.json").exists():
        say(f"prepare {g}: 이미 있음 ({cache.relative_to(ROOT)})"); return
    aug, aug_rows = load_aug()
    rows_est = R0_EXPECT + len(aug_rows)
    above = [(r, gb) for r, gb in pool_oof.PREP_MEASURED if r >= rows_est]
    need = above[0][1] + 0.5 if above else pool_oof.PREP_MEASURED[-1][1] + (rows_est - pool_oof.PREP_MEASURED[-1][0]) * pool_oof.PREP_KB_PER_ROW / 2**20
    avail = pool_oof.require_memory(need, f"prepare {g} (약 {rows_est:,}행)", wait_min=START_WAIT_MIN)
    say(f"prepare {g}: 시드 {seed}, 기본 표본 약 {R0_EXPECT:,}행 + 더할 행 {len(aug_rows):,}행, 예상 최대 메모리 {need:.1f}GB, 남은 메모리 {avail:.1f}GB")
    peak, t0 = pool_oof.PeakMemory(), time.time()
    G = pool_oof.run_notebook([pool_oof.nb_cell("import gc, glob"), pool_oof.nb_cell("COMP = locate_competition_dir()"), ngram_cell(seed)],
                              {"ngram_pool_per_label": N}, {"AUG_ROWS": aug_rows})
    ng, Xp, Xt = G["ng_pool"], G["X_pool"], G["X_train"]
    assert Xp.dtype == np.float32 and Xp.indices.dtype == np.int32 and G["LABELS"] == LABELS
    r0 = len(ng) - len(aug_rows)
    assert r0 == R0_EXPECT and (ng.text.values[r0:] == aug_rows.text.values).all()
    Xp.sort_indices()  # pool_oof.prepare와 같음 (stack_blocks 설명 참고)
    assert Xt.has_sorted_indices
    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / "Xp_data.npy", Xp.data); np.save(cache / "Xp_indices.npy", Xp.indices)
    np.save(cache / "Xp_indptr.npy", Xp.indptr)
    sparse.save_npz(cache / "X_train.npz", Xt, compressed=False)
    np.save(cache / "S_train.npy", G["S_train"]); np.save(cache / "S_pool.npy", G["S_pool"])
    np.save(cache / "y_pool.npy", G["y_pool"])
    counts = np.bincount(G["y_pool"], minlength=K)
    mw = ng.match_weight.to_numpy(dtype=float)
    auc, dist_mean, dist_max = pool_oof.drift(G["S_train"], G["y"], G["S_pool"], G["y_pool"])
    base_counts = np.bincount(G["y_pool"][:r0], minlength=K)
    meta = dict(n=N, rows=int(len(ng)), R0=int(r0), n_aug=int(len(aug_rows)), seed=seed, base_counts=base_counts.tolist(),
                aug_counts=(counts - base_counts).tolist(), nnz_pool=int(Xp.nnz), nnz_train=int(Xt.nnz), n_features=int(Xp.shape[1]),
                counts=counts.tolist(), match_weight_mean=float(mw.mean()), match_weight_median=float(np.median(mw)),
                match_weight_by_label=[float(mw[G["y_pool"] == k].mean()) for k in range(K)],
                drift_auc=auc, drift_label_dist_mean=dist_mean, drift_label_dist_max=dist_max,
                prepare_min=(time.time() - t0) / 60, prepare_peak_anon_gb=peak.anon, aug_file=str(AUG))
    (cache / "meta.json").write_text(json.dumps(meta, indent=1))
    say(f"prepare {g}: 풀 표본 {meta['rows']:,}행 = R0 {r0:,} + 더할 행 {meta['n_aug']:,} (라벨별 {meta['counts']}), 특성 {meta['n_features']:,}개, "
        f"풀 행렬 nnz {meta['nnz_pool'] / 1e6:.0f}M | match_weight 평균 {meta['match_weight_mean']:.3f} | train 대 표본 AUC {auc:.3f}, "
        f"라벨 평균 거리 {dist_mean:.3f} (최대 {dist_max:.3f}) | {meta['prepare_min']:.1f}분, 최대 메모리 {peak.anon:.1f}GB")


# ------------------------------------------------------------------ fit (설계 3장 3번, 4장)
def fit_bal(cache_dir, r0, only_folds=None):
    """pool_oof.fit의 n5000_bal 경로와 같습니다(train 가중치 12, 누수 통제 없음). 바뀐 곳은 w_pool 한 줄(설계 3장 3번 식)뿐입니다.
    only_folds를 주면 그 fold만 돌립니다(재현 점검 3: fold 0. fold 0이 notebook_defs 다음 첫 fit이라 난수 상태가 같습니다)."""
    meta = json.loads((cache_dir / "meta.json").read_text())
    nnz_fit = meta["nnz_pool"] + meta["nnz_train"] * 0.8 + (meta["rows"] + 2160) * 27
    need = 1.5 + 28 * nnz_fit / 2**30
    avail = pool_oof.require_memory(need, "fit", wait_min=START_WAIT_MIN)
    train_weight = 12.0
    say(f"fit: 풀 {meta['rows']:,}행 (R0 {r0:,}), train 가중치 {train_weight:.2f}, 라벨 균형 가중치 R0/18/counts | "
        f"예상 최대 메모리 {need:.1f}GB, 남은 메모리 {avail:.1f}GB")
    peak, t0 = pool_oof.PeakMemory(), time.time()
    G = pool_oof.notebook_defs()
    y = G["y"]
    old_out = pool_oof.OUT
    pool_oof.OUT = cache_dir.parent
    _, Xp, Xt, St, Sp, yp = pool_oof.load_cache(cache_dir.name.removeprefix("cache_n"))
    pool_oof.OUT = old_out
    assert len(yp) == meta["rows"]
    w_pool = pool_weights(yp, r0)
    BA = G["balanced_accuracy_score"]
    oof, n_iter, fold_min = np.zeros((len(y), K)), [], []
    done = []
    for k, (a, b) in enumerate(G["cv_folds"]):
        if only_folds is not None and k not in only_folds:
            continue
        pool_oof.require_memory(need, f"fit의 fold {k}", wait_min=FOLD_WAIT_MIN)
        t1 = time.time()
        stats = (St[a].mean(0), St[a].std(0) + 1e-6)
        keep = np.arange(len(yp))
        X_fit = pool_oof.stack_blocks([(pool_oof.csr_parts(Xt[a]), G["stylo_block"](St[a], stats)), (Xp, G["stylo_block"](Sp[keep], stats), keep)],
                                      meta["n_features"])
        model = G["LinearSVC"](C=G["CFG"]["svc_c"])
        model.fit(X_fit, np.concatenate([y[a], yp[keep]]), sample_weight=np.concatenate([np.full(len(a), train_weight), w_pool[keep]]))
        del X_fit; gc.collect()
        oof[b] = model.decision_function(G["with_stylo"](Xt[b], St[b], stats))
        n_iter.append(int(np.max(model.n_iter_))); fold_min.append((time.time() - t1) / 60)
        done.append(k)
        say(f"  fold {k}: {fold_min[-1]:.1f}분, liblinear 반복 수 {n_iter[-1]}, 지금까지 최대 메모리 {peak.anon:.1f}GB, 검증 BA {BA(y[b], oof[b].argmax(1)):.3f}")
        del model
    info = dict(train_weight=train_weight, fold_min=fold_min, n_iter=n_iter, peak_anon_gb=peak.anon, total_min=(time.time() - t0) / 60,
                folds=done, w_pool=w_pool, yp=yp, G=G)
    return oof, info


def cmd_repro():
    """설계 4.1절 3번: A0 캐시(out/pool/cache_n5000)로 fold 0만 새 fit 코드를 돌려 기존 OOF의 fold 0 행과 비교합니다."""
    setup_input()
    meta = json.loads((CACHES["A0"] / "meta.json").read_text())
    oof, info = fit_bal(CACHES["A0"], meta["rows"], only_folds=[0])
    b = info["G"]["cv_folds"][0][1]
    ref = np.load(A0_OOF)["oof_ng"]
    diff = float(np.abs(oof[b] - ref[b]).max())
    nd = int((oof[b].argmax(1) != ref[b].argmax(1)).sum())
    ok = diff <= 1e-6 and nd == 0
    say(f"점검 3: A0 캐시 fold 0 ({len(b)}행) 새 fit 대 {A0_OOF.relative_to(ROOT)}: 최대 절대 차이 {diff:.2e} (기준 ≤ 1e-6), "
        f"argmax 다른 행 {nd} (기준 0) | {info['fold_min'][0]:.1f}분, 반복 수 {info['n_iter'][0]}, 최대 메모리 {info['peak_anon_gb']:.1f}GB → {'통과' if ok else '실패'}")
    if not ok:
        say(f"{FAIL}: 재현 점검 3")
        sys.exit(2)


def cmd_fit(g):
    assert g in ("B0", "B1")
    setup_input()
    set_out(g)
    cache = pool_oof.OUT / f"cache_n{N}"
    dest = pool_oof.OUT / f"ngram_oof_n{N}_bal.npz"
    if dest.exists():
        say(f"fit {g}: 이미 있음 ({dest.relative_to(ROOT)})"); return
    if not (cache / "meta.json").exists():
        say(f"{FAIL}: fit {g} (prepare 결과 없음)"); sys.exit(2)
    meta = json.loads((cache / "meta.json").read_text())
    r0 = meta["R0"]
    oof, info = fit_bal(cache, r0)
    y, G, yp, w = info["G"]["y"], info["G"], info["yp"], info["w_pool"]
    BA = G["balanced_accuracy_score"]
    ba = BA(y, oof.argmax(1))
    folds = [round(float(BA(y[b], oof[b].argmax(1))), 3) for _, b in G["cv_folds"]]
    tw = info["train_weight"]
    train_share = tw * len(y) / (tw * len(y) + w.sum())
    np.savez_compressed(dest, oof_ng=oof, n=N, rows=meta["rows"], R0=r0, train_weight=tw, balanced=True, fit_min=sum(info["fold_min"]),
                        fold_min=np.array(info["fold_min"]), peak_anon_gb=info["peak_anon_gb"], n_iter=np.array(info["n_iter"]),
                        dropped=np.zeros(len(info["fold_min"]), int), leak_tau=-1.0)
    sums = np.bincount(yp, weights=w, minlength=K)
    rw = {l: float(w[yp == k][0]) for k, l in enumerate(LABELS)}
    say(f"fit {g} n5000_bal: n-gram OOF BA {ba:.4f} (fold별 {folds}) | 행 가중치 3.7 {rw[G37]:.4f}, 3.8 {rw[G38]:.4f}, "
        f"다른 라벨 {min(v for l, v in rw.items() if l not in (G37, G38)):.4f}~{max(v for l, v in rw.items() if l not in (G37, G38)):.4f} | "
        f"라벨별 가중치 합 {sums.min():.2f}~{sums.max():.2f}, 전체 {w.sum():.1f} | train 가중치 몫 {train_share:.3f} | "
        f"liblinear 반복 수 {info['n_iter']} | fold별 {[round(m, 1) for m in info['fold_min']]}분, 합 {sum(info['fold_min']):.1f}분, "
        f"전체 {info['total_min']:.1f}분, 최대 메모리 {info['peak_anon_gb']:.1f}GB")
    say(f"저장: {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "filter":
        cmd_filter()
    elif cmd == "check":
        cmd_check()
    elif cmd == "repro":
        cmd_repro()
    elif cmd == "prepare":
        cmd_prepare(args[0])
    elif cmd == "fit":
        cmd_fit(args[0])
    else:
        sys.exit(f"알 수 없는 명령 {cmd}")
