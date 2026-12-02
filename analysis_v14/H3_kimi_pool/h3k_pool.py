"""실험 14-H3: n-gram 분기 풀 표본의 kimi-k3 행을 reasoning=high 정제 출처로 바꾸기 (design.md 2~4장). CPU만 씁니다.

analysis_v11/H9_aug_gemini/h9_pool.py를 복사해 바꿨습니다(setup_input, ngram_cell, pool_weights, draw, cmd_prepare, fit_bal, cmd_repro).
analysis_pool/pool_oof.py, analysis_v11/H3_pool1125/h3_pool.py, analysis_corpus/common.py는 고치지 않고 import해서 씁니다.
  - pool_oof.OUT을 out/v14/H3/<군>/으로 바꿉니다(캐시 out/v14/H3/<군>/cache_n5000/, OOF out/v14/H3/<군>/ngram_oof_n5000_bal.npz).
  - 입력 폴더: out/v14/H3/input_1118/ (대회 데이터 폴더와 11/18 판 풀 파일의 심볼릭 링크, md5 확인).
  - prepare: n-gram 셀의 `ng_pool = sample_pool(CFG["ngram_pool_per_label"])` 한 줄을
        ng_pool = sample_pool(CFG["ngram_pool_per_label"], seed=<s>)
        ng_pool = pd.concat([ng_pool[ng_pool.model != "kimi-k3"], KIMI_ROWS], ignore_index=True)
    로 바꿉니다(설계 3장 1·2번: 표본 뒤에 바꿈). KIMI_ROWS(text, model, match_weight=1.0)는 run_notebook의 extra로 넣습니다.
  - fit: w_pool 한 줄만 설계 3장 3번 식 (R0 / 18 / counts)[y_pool], R0 = 88,107로 바꿉니다.

군: C0 = 시드 0 v11 kimi (기존 out/pool, 읽기만), C1 = 시드 1 v11 kimi (기존 out/v11_H3/A1, 읽기만),
    K0 = 시드 0 + kimi 5,165행, K1 = 시드 1 + kimi 5,165행, KH0 = 시드 0 + 11/18 판 kimi high 2,673행만 (진단).

사용법 (저장소 루트에서, 하위 명령마다 따로 프로세스):
  python -I -W ignore analysis_v14/H3_kimi_pool/h3k_pool.py kimi          설계 2장 → out/v14/H3/kimi_pool.parquet, kimi_pool_high.parquet (expq만)
  python -I -W ignore analysis_v14/H3_kimi_pool/h3k_pool.py check         설계 4.1 R0·R2·R3·R4 (벡터화 없음, expq만)
  python -I -W ignore analysis_v14/H3_kimi_pool/h3k_pool.py repro         설계 4.1 R5: C0 캐시로 fold 0만 새 fit 코드 (expq만)
  python -I -W ignore analysis_v14/H3_kimi_pool/h3k_pool.py prepare K0    (K0 | K1 | KH0, expq만)
  python -I -W ignore analysis_v14/H3_kimi_pool/h3k_pool.py fit K0        (K0 | K1 | KH0, expq만)

대회 지문 원문은 출력하지 않습니다.
"""
import gc, hashlib, json, os, re, sys, time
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
import h3_pool  # noqa: E402  (analysis_v11/H3_pool1125/h3_pool.py, 고치지 않음: check_aligned)
from common import LABELS, L2I, norm, sample_pool  # noqa: E402  (analysis_corpus/common.py)

OUT = ROOT / "out" / "v14" / "H3"
INPUT = OUT / "input_1118"
SAMPLES = OUT / "samples"
N = 5000
K = len(LABELS)
KIMI = "kimi-k3"
GPT = "gpt-5.5"
POOL_SRC = ROOT / "data" / "open-pool" / "ntl_open_pool.parquet"
POOL_MD5, POOL_ROWS = "10d1c13b5a9f9a8c3c2cf64a1d4508b8", 231_036
MARKBARNEY = ROOT / "data/aug_pairs/filtered_v12/markbarney_4labels_f2_filtered.parquet"
ADISAK = ROOT / "data/aug_pairs/filtered_v14/adisak_kimi_k3_f2_filtered.parquet"
TRAIN_CSV = ROOT / "data" / "name-that-llm" / "train.csv"
KIMI_FILES = {"full": OUT / "kimi_pool.parquet", "high": OUT / "kimi_pool_high.parquet"}
GROUPS = {"K0": (0, "full"), "K1": (1, "full"), "KH0": (0, "high")}
BASE_OF = {"K0": "C0", "K1": "C1", "KH0": "C0"}
CACHES = {"C0": ROOT / "out/pool/cache_n5000", "C1": ROOT / "out/v11_H3/A1/cache_n5000",
          "K0": OUT / "K0" / "cache_n5000", "K1": OUT / "K1" / "cache_n5000", "KH0": OUT / "KH0" / "cache_n5000"}
C0_OOF = ROOT / "out" / "pool" / "ngram_oof_n5000_bal.npz"
R0_EXPECT = 88_107
OLD_PICK = 'ng_pool = sample_pool(CFG["ngram_pool_per_label"])'
EXPECT = {"pool18_high": 2673, "markbarney_f2": 905, "adisak_high_f3": 1587}
EXPECT_TOTAL = 5165
V11_NB = ROOT / "name_that_llm_v11.ipynb"
FAIL = "### H3 실패"
START_WAIT_MIN, FOLD_WAIT_MIN = 120, 30


def say(*a):
    print(*a, flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p):
    p = Path(p)
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


def setup_input():
    """out/v14/H3/input_1118/을 만들고(심볼릭 링크) NTL_INPUT을 그 폴더로 둡니다. 풀 파일이 하나이고 md5가 맞는지 확인합니다."""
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
    say(f"입력 폴더 {rel(INPUT)}: 풀 파일 1개 -> {rel(Path(hits[0]).resolve())}, md5 {got} 일치")


def load_kimi(kind):
    kp = pd.read_parquet(KIMI_FILES[kind])
    assert set(kp.model) == {KIMI}
    rows = kp[["text", "model"]].copy()
    rows["match_weight"] = 1.0
    return kp, rows.reset_index(drop=True)


def ngram_cell(seed, swap):
    """n-gram 셀(weight_grid 앞까지)에서 표본 추출 한 줄만 바꿉니다. swap=False면 시드만 넣은 v11 셀(점검용)."""
    src = pool_oof.nb_cell("FUNCTION_WORDS").split("weight_grid = ")[0]
    assert src.count(OLD_PICK) == 1
    new = 'ng_pool = sample_pool(CFG["ngram_pool_per_label"], seed=%d)' % int(seed)
    if swap:
        new += '\nng_pool = pd.concat([ng_pool[ng_pool.model != "kimi-k3"], KIMI_ROWS], ignore_index=True)'
    return src.replace(OLD_PICK, new)


def pool_weights(yp, r0):
    """설계 3장 3번: 행 가중치 = R0 / 18 / (그 라벨의 행 수). kimi를 바꾸지 않으면(R0 = len(yp)) v11 식 len(yp) / K / counts와 같습니다."""
    counts = np.bincount(yp, minlength=K)
    return (r0 / K / counts)[yp]


def pair_rows(s):
    """D2(이진 전이)용: 표본의 gpt-5.5 행과 kimi-k3 행 (text, model)."""
    return s.loc[s.model.isin([GPT, KIMI]), ["text", "model"]].reset_index(drop=True)


# ------------------------------------------------------------------ kimi (설계 2장)
def load_pool18(train, cols=("text", "model", "match_weight")):
    """노트북 데이터 셀과 같은 필터: 라벨 18개, train과 정규화 텍스트가 같은 지문 제외 (v11-H9 load_pool18 + 열 선택)."""
    assert md5(POOL_SRC) == POOL_MD5
    raw = pd.read_parquet(POOL_SRC, columns=list(cols))
    assert len(raw) == POOL_ROWS
    pool = raw[raw.model.isin(LABELS)].reset_index(drop=True)
    n18 = len(pool)
    pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)
    return pool, n18


def text_stats(t):
    t = pd.Series(t).astype(str)
    return f"{len(t):,}행, 단어 수 평균 {t.str.split().str.len().mean():.1f}, em dash 있는 행 비율 {t.str.contains('—', regex=False).mean():.3f}"


def cmd_kimi():
    t0 = time.time()
    train = pd.read_csv(TRAIN_CSV)
    train["text"] = train["text"].astype(str)
    pool18, n18 = load_pool18(train, ("id", "text", "model", "match_weight", "gen_reasoning"))
    say(f"train {len(train):,}행 | 11/18 판 풀 {POOL_ROWS:,}행 → 라벨 18개 {n18:,}행 → train 정규화 중복 제외 {len(pool18):,}행")
    pk = pool18[pool18.model == KIMI]
    say(f"[pool18] kimi-k3 (노트북 필터 뒤) {len(pk):,}행, gen_reasoning: "
        + ", ".join(f"{k} {v:,}" for k, v in pk.gen_reasoning.fillna("(없음)").value_counts().items()))
    s1 = pk[pk.gen_reasoning == "high"]
    say(f"[pool18] gen_reasoning == 'high' → {len(s1):,}행 (기대 {EXPECT['pool18_high']:,})")

    mb = pd.read_parquet(MARKBARNEY)
    mb["text"] = mb["text"].fillna("").astype(str)
    s2 = mb[mb.model == KIMI]
    say(f"[markbarney] {rel(MARKBARNEY)} (md5 {md5(MARKBARNEY)}) {len(mb):,}행 → model == kimi-k3 {len(s2):,}행 (기대 {EXPECT['markbarney_f2']:,})")

    ad = pd.read_parquet(ADISAK)
    ad["text"] = ad["text"].fillna("").astype(str)
    a_hi = ad[ad.reasoning_effort == "high"]
    s3 = a_hi[a_hi.pass_f3_typo.astype(bool)]
    say(f"[adisak] {rel(ADISAK)} (md5 {md5(ADISAK)}) {len(ad):,}행 (model {sorted(set(ad.model))}) → reasoning_effort == 'high' {len(a_hi):,}행 "
        f"→ pass_f3_typo {len(s3):,}행 (기대 {EXPECT['adisak_high_f3']:,}) | (참고) low {int((ad.reasoning_effort == 'low').sum()):,}행")

    kp = pd.concat([
        pd.DataFrame({"text": s1.text.values, "source": "pool18_high", "src_id": s1["id"].astype(str).values}),
        pd.DataFrame({"text": s2.text.values, "source": "markbarney_f2", "src_id": s2["id"].astype(str).values}),
        pd.DataFrame({"text": s3.text.values, "source": "adisak_high_f3", "src_id": s3["id"].astype(str).values}),
    ], ignore_index=True)
    kp.insert(1, "model", KIMI)
    kp["n_words"] = kp.text.str.split().str.len().astype(np.int64)
    kp["sha1"] = kp.text.map(lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest())

    # 정규화 중복 (설계 2장: 세고, 0이 아니면 멈춤)
    nk = kp.text.map(norm)
    dup_in = int(nk.duplicated(keep="first").sum())
    tr_norm = set(train.text.map(norm))
    dup_tr = int(nk.isin(tr_norm).sum())
    oth_norm = set(pool18.text[pool18.model != KIMI].map(norm))
    dup_oth = int(nk.isin(oth_norm).sum())
    ext = kp.source != "pool18_high"
    all_norm = set(pool18.text.map(norm))
    dup_ext = int(nk[ext].isin(all_norm).sum())
    say(f"\n정규화 중복 (common.norm): 5,165행 안 {dup_in} | train {dup_tr} | 11/18 풀(필터 뒤) kimi 밖 라벨 {dup_oth} | "
        f"(참고) 외부 {int(ext.sum()):,}행 중 11/18 풀(필터 뒤, 모든 라벨)에 있는 행 {dup_ext}")

    say("\nD1: 출처별 행 수, 단어 수 평균, em dash 있는 행 비율")
    for src in EXPECT:
        say(f"  {src:15s} {text_stats(kp.text[kp.source == src])}")
    say(f"  {'합계':15s} {text_stats(kp.text)}")
    say(f"  {'(참고) high만':15s} {text_stats(kp.text[kp.source == 'pool18_high'])}")
    for seed in (0, 1):
        s = sample_pool(pool18[["text", "model", "match_weight"]], N, seed=seed)
        say(f"  (참고) v11 기본 표본 시드 {seed}의 kimi-k3 행: {text_stats(s.text[s.model == KIMI])} | gpt-5.5 행: {text_stats(s.text[s.model == GPT])}")
    say(f"  (참고) train kimi-k3: {text_stats(train.text[train.model == KIMI])} | train gpt-5.5: {text_stats(train.text[train.model == GPT])}")

    by = kp.source.value_counts().to_dict()
    ok_rows = all(by.get(k, 0) == v for k, v in EXPECT.items()) and len(kp) == EXPECT_TOTAL
    ok_dup = dup_in == 0 and dup_tr == 0 and dup_oth == 0
    say(f"\n행 수 {len(kp):,} (기대 {EXPECT_TOTAL:,}), 출처별 {by} → {'맞음' if ok_rows else '틀림'} | 중복 0 → {'맞음' if ok_dup else '틀림'}")
    if not (ok_rows and ok_dup):
        say(f"{FAIL}: kimi 풀 (행 수 {ok_rows}, 중복 {ok_dup})")
        sys.exit(2)
    OUT.mkdir(parents=True, exist_ok=True)
    kp.to_parquet(KIMI_FILES["full"], index=False)
    kh = kp[kp.source == "pool18_high"].reset_index(drop=True)
    assert len(kh) == EXPECT["pool18_high"]
    kh.to_parquet(KIMI_FILES["high"], index=False)
    (OUT / "kimi_pool.json").write_text(json.dumps(dict(
        rows=len(kp), by_source=by, dup_in=dup_in, dup_train=dup_tr, dup_pool_other=dup_oth, dup_ext_pool=dup_ext,
        pool18_kimi=len(pk), pool18_kimi_reasoning=pk.gen_reasoning.fillna("(없음)").value_counts().to_dict(),
        n_words_mean={s: float(kp.n_words[kp.source == s].mean()) for s in EXPECT},
        em_dash={s: float(kp.text[kp.source == s].str.contains("—", regex=False).mean()) for s in EXPECT},
        md5_markbarney=md5(MARKBARNEY), md5_adisak=md5(ADISAK)), indent=1, ensure_ascii=False))
    say(f"저장: {rel(KIMI_FILES['full'])} ({len(kp):,}행), {rel(KIMI_FILES['high'])} ({len(kh):,}행), kimi_pool.json | {(time.time() - t0) / 60:.1f}분")


# ------------------------------------------------------------------ check (설계 4.1 R0·R2·R3·R4)
def nb_code_cells(path):
    nb = json.loads(Path(path).read_text())
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"] if c["cell_type"] == "code"]


def check_r0():
    """R0 (S2 해석, 2026-12-02 msg_42386d40df4d): (a) v11 노트북 n-gram 셀과 pool_oof.nb_cell이 읽는 v5 셀의 `def fit_svc` 앞 코드가
    주석 줄·빈 줄과 v8 w_pool 블록을 빼면 글자까지 같음, (b) w_pool 식 = pool_oof _bal 식(R4), (c) fit 경로는 R5."""
    v11 = [c for c in nb_code_cells(V11_NB) if c.startswith("FUNCTION_WORDS")]
    assert len(v11) == 1
    a, b = v11[0], pool_oof.nb_cell("FUNCTION_WORDS")
    say(f"R0: v11 셀 {len(a):,}자, pool_oof.nb_cell 셀({rel(Path(sys.modules['common'].__file__))}가 읽는 name_that_llm_v5.ipynb) {len(b):,}자, "
        f"글자까지 같음 {a == b}")

    def strip(s, who):
        s = s.split("def fit_svc")[0]
        removed = []
        i = s.find("# v8: 풀 행 가중치")
        if i >= 0:
            j = s.index("\n\n\n", i)
            removed += [f"[w_pool 블록] {l}" for l in s[i:j].splitlines()]
            s = s[:i] + s[j:]
        keep = []
        for l in s.splitlines():
            if not l.strip():
                continue
            if l.strip().startswith("#"):
                removed.append(f"[주석] {l.strip()}")
                continue
            keep.append(l)
        say(f"  {who}: def fit_svc 앞 {len(s.splitlines()):,}줄 중 뺀 줄 {len(removed)}개 (주석 {sum(r.startswith('[주석]') for r in removed)}, "
            f"w_pool 블록 {sum(r.startswith('[w_pool') for r in removed)}), 남은 코드 {len(chr(10).join(keep)):,}자")
        return "\n".join(keep), removed

    ca, ra = strip(a, "v11 셀")
    cb, rb = strip(b, "v5 셀")
    only_a = [r for r in ra if r not in rb]
    only_b = [r for r in rb if r not in ra]
    say("  v11 셀에서만 뺀 줄:")
    for r in only_a:
        say(f"    {r}")
    say("  v5 셀에서만 뺀 줄:" + ("" if only_b else " 없음"))
    for r in only_b:
        say(f"    {r}")
    same = ca == cb
    say(f"  R0 (a) 주석·빈 줄·v8 w_pool 블록을 뺀 def fit_svc 앞 코드가 글자까지 같음: {same} ({len(ca):,}자 / {len(cb):,}자) | (b) R4, (c) R5에서 봄")
    return same


def draw(seed, kimi_rows):
    """감싼 노트북 셀(설정·데이터 셀 + n-gram 셀의 표본 뽑기까지)로 표본을 뽑습니다(벡터화 없음). kimi_rows가 None이면 v11 셀(시드만)."""
    cell = ngram_cell(seed, kimi_rows is not None)
    cut = cell.index("vectorizer = MultiViewVectorizer()")
    extra = {} if kimi_rows is None else {"KIMI_ROWS": kimi_rows}
    G = pool_oof.run_notebook([pool_oof.nb_cell("import gc, glob"), pool_oof.nb_cell("COMP = locate_competition_dir()"), cell[:cut]],
                              {"ngram_pool_per_label": N}, extra)
    return G["ng_pool"]


def cmd_check():
    setup_input()
    SAMPLES.mkdir(parents=True, exist_ok=True)
    ok = check_r0()
    kimis = {k: load_kimi(k)[1] for k in KIMI_FILES}
    say(f"kimi 풀: full {len(kimis['full']):,}행, high {len(kimis['high']):,}행")
    ik = L2I[KIMI]
    for seed, c in ((0, "C0"), (1, "C1")):
        base = draw(seed, None)
        meta = json.loads((CACHES[c] / "meta.json").read_text())
        r0 = len(base)
        yb = base.model.map(L2I).values
        say(f"\n시드 {seed}: v11 셀로 뽑은 표본 {r0:,}행 (기대 {R0_EXPECT:,}, {c} meta {meta['rows']:,}), 라벨별 {np.bincount(yb, minlength=K).tolist()}")
        ok &= r0 == R0_EXPECT == meta["rows"]
        ok &= int((yb == ik).sum()) == N
        ok &= h3_pool.check_aligned(base, CACHES[c], f"R2: 시드 {seed} v11 셀 표본 대 {c} 캐시")
        pair_rows(base).to_parquet(SAMPLES / f"{c}_pairrows.parquet", index=False)
        # R4: kimi를 바꾸지 않을 때 3장 식 = v11 식 (비트 단위)
        w_v11 = (len(yb) / K / np.bincount(yb, minlength=K))[yb]
        same_w = bool(np.array_equal(pool_weights(yb, r0).view(np.uint64), w_v11.view(np.uint64)))
        yp = np.load(CACHES[c] / "y_pool.npy")
        same_c = bool(np.array_equal(pool_weights(yp, meta["rows"]).view(np.uint64), ((len(yp) / K / np.bincount(yp, minlength=K))[yp]).view(np.uint64)))
        ok &= same_w and same_c
        say(f"  R4: kimi를 바꾸지 않을 때 3장 식 (R0/18/counts) = v11 식 (len/18/counts) 비트 단위: 표본 {same_w}, {c} 캐시 y_pool {same_c}")
        other = base[base.model != KIMI].reset_index(drop=True)
        for g, (gs, kind) in GROUPS.items():
            if gs != seed:
                continue
            kr = kimis[kind]
            sw = draw(seed, kr)
            n_oth = len(other)
            head = bool(len(sw) == n_oth + len(kr) and (sw.text.values[:n_oth] == other.text.values).all()
                        and (sw.model.values[:n_oth] == other.model.values).all())
            tail = bool((sw.text.values[n_oth:] == kr.text.values).all() and (sw.model.values[n_oth:] == KIMI).all()
                        and (sw.match_weight.values[n_oth:] == 1.0).all())
            ys = sw.model.map(L2I).values
            cnt = np.bincount(ys, minlength=K)
            want = np.bincount(yb, minlength=K)
            want[ik] = len(kr)
            cnt_ok = bool((cnt == want).all() and (np.delete(cnt, ik) == np.delete(np.bincount(yb, minlength=K), ik)).all())
            r3 = head and tail and cnt_ok
            ok &= r3
            say(f"  R3: {g} 표본 {len(sw):,}행 = kimi 밖 {n_oth:,} + kimi {len(kr):,} | kimi 밖 17개 라벨 행이 {c} 표본의 kimi 밖 행과 같은 행·같은 상대 순서 {head} | "
                f"끝이 kimi 풀 그대로 (match_weight 1.0) {tail} | 라벨별 행 수 = v11 (kimi만 {len(kr):,}) {cnt_ok} → {'맞음' if r3 else '틀림'}")
            say(f"      라벨별 {cnt.tolist()}")
            w = pool_weights(ys, r0)
            oth_mask_b = yb != ik
            same_oth = bool(np.array_equal(w[:n_oth].view(np.uint64), w_v11[oth_mask_b].view(np.uint64)))
            tot_ok = abs(w.sum() - r0) <= 1e-6 * r0
            sums = np.bincount(ys, weights=w, minlength=K)
            ok &= same_oth and tot_ok
            say(f"  R4: {g} 가중치: kimi 밖 행 가중치 = v11 (비트 단위) {same_oth} | 전체 합 {w.sum():.6f} (R0 {r0:,}, 1e-6 상대) {tot_ok} | "
                f"kimi 행 가중치 {w[ys == ik][0]:.4f} (= {r0:,}/18/{len(kr):,}), 다른 라벨 {w[ys == L2I[GPT]][0]:.4f} | "
                f"라벨별 가중치 합 최소 {sums.min():.3f} 최대 {sums.max():.3f}")
            pair_rows(sw).to_parquet(SAMPLES / f"{g}_pairrows.parquet", index=False)
    say(f"\n저장: {rel(SAMPLES)}/<군>_pairrows.parquet (D2용 gpt-5.5·kimi-k3 표본 행)")
    say("check 통과 (R0·R2·R3·R4)" if ok else f"{FAIL}: 재현 점검 R0·R2·R3·R4")
    sys.exit(0 if ok else 2)


# ------------------------------------------------------------------ prepare (설계 3장 1·2번)
def set_out(g):
    pool_oof.OUT = OUT / g
    pool_oof.OUT.mkdir(parents=True, exist_ok=True)


def cmd_prepare(g):
    assert g in GROUPS
    seed, kind = GROUPS[g]
    setup_input()
    set_out(g)
    cache = pool_oof.OUT / f"cache_n{N}"
    if (cache / "meta.json").exists():
        say(f"prepare {g}: 이미 있음 ({rel(cache)})"); return
    kp, kimi_rows = load_kimi(kind)
    rows_est = R0_EXPECT - N + len(kimi_rows)
    above = [(r, gb) for r, gb in pool_oof.PREP_MEASURED if r >= rows_est]
    need = above[0][1] + 0.5 if above else pool_oof.PREP_MEASURED[-1][1] + (rows_est - pool_oof.PREP_MEASURED[-1][0]) * pool_oof.PREP_KB_PER_ROW / 2**20
    avail = pool_oof.require_memory(need, f"prepare {g} (약 {rows_est:,}행)", wait_min=START_WAIT_MIN)
    say(f"prepare {g}: 시드 {seed}, 기본 표본 {R0_EXPECT:,}행에서 kimi {N:,}행을 빼고 kimi 풀({kind}) {len(kimi_rows):,}행을 붙임 → {rows_est:,}행, "
        f"예상 최대 메모리 {need:.1f}GB, 남은 메모리 {avail:.1f}GB")
    peak, t0 = pool_oof.PeakMemory(), time.time()
    G = pool_oof.run_notebook([pool_oof.nb_cell("import gc, glob"), pool_oof.nb_cell("COMP = locate_competition_dir()"), ngram_cell(seed, True)],
                              {"ngram_pool_per_label": N}, {"KIMI_ROWS": kimi_rows})
    ng, Xp, Xt = G["ng_pool"], G["X_pool"], G["X_train"]
    assert Xp.dtype == np.float32 and Xp.indices.dtype == np.int32 and G["LABELS"] == LABELS
    n_oth = len(ng) - len(kimi_rows)
    assert len(ng) == rows_est and (ng.text.values[n_oth:] == kimi_rows.text.values).all() and (ng.model.values[:n_oth] != KIMI).all()
    Xp.sort_indices()  # pool_oof.prepare와 같음 (stack_blocks 설명 참고)
    assert Xt.has_sorted_indices
    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / "Xp_data.npy", Xp.data); np.save(cache / "Xp_indices.npy", Xp.indices)
    np.save(cache / "Xp_indptr.npy", Xp.indptr)
    sparse.save_npz(cache / "X_train.npz", Xt, compressed=False)
    np.save(cache / "S_train.npy", G["S_train"]); np.save(cache / "S_pool.npy", G["S_pool"])
    np.save(cache / "y_pool.npy", G["y_pool"])
    SAMPLES.mkdir(parents=True, exist_ok=True)
    pair_rows(ng).to_parquet(SAMPLES / f"{g}_pairrows.parquet", index=False)
    counts = np.bincount(G["y_pool"], minlength=K)
    mw = ng.match_weight.to_numpy(dtype=float)
    auc, dist_mean, dist_max = pool_oof.drift(G["S_train"], G["y"], G["S_pool"], G["y_pool"])
    meta = dict(n=N, rows=int(len(ng)), R0=R0_EXPECT, n_kimi=int(len(kimi_rows)), kimi_kind=kind, seed=seed,
                nnz_pool=int(Xp.nnz), nnz_train=int(Xt.nnz), n_features=int(Xp.shape[1]), counts=counts.tolist(),
                match_weight_mean=float(mw.mean()), match_weight_median=float(np.median(mw)),
                match_weight_by_label=[float(mw[G["y_pool"] == k].mean()) for k in range(K)],
                drift_auc=auc, drift_label_dist_mean=dist_mean, drift_label_dist_max=dist_max,
                prepare_min=(time.time() - t0) / 60, prepare_peak_anon_gb=peak.anon, kimi_file=str(KIMI_FILES[kind]))
    (cache / "meta.json").write_text(json.dumps(meta, indent=1))
    say(f"prepare {g}: 풀 표본 {meta['rows']:,}행 = kimi 밖 {n_oth:,} + kimi {meta['n_kimi']:,} (라벨별 {meta['counts']}), 특성 {meta['n_features']:,}개, "
        f"풀 행렬 nnz {meta['nnz_pool'] / 1e6:.0f}M | match_weight 평균 {meta['match_weight_mean']:.3f} | train 대 표본 AUC {auc:.3f}, "
        f"라벨 평균 거리 {dist_mean:.3f} (최대 {dist_max:.3f}) | {meta['prepare_min']:.1f}분, 최대 메모리 {peak.anon:.1f}GB")


# ------------------------------------------------------------------ fit (설계 3장 3번, 4장)
def fit_bal(cache_dir, r0, only_folds=None):
    """pool_oof.fit의 n5000_bal 경로와 같습니다(train 가중치 12, 누수 통제 없음). 바뀐 곳은 w_pool 한 줄(설계 3장 3번 식)뿐입니다.
    only_folds를 주면 그 fold만 돌립니다(R5: fold 0. fold 0이 notebook_defs 다음 첫 fit이라 난수 상태가 같습니다)."""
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
    """설계 4.1 R5: C0 캐시(out/pool/cache_n5000)로 fold 0만 새 fit 코드를 돌려 기존 OOF의 fold 0 행과 비교합니다."""
    setup_input()
    meta = json.loads((CACHES["C0"] / "meta.json").read_text())
    oof, info = fit_bal(CACHES["C0"], meta["rows"], only_folds=[0])
    b = info["G"]["cv_folds"][0][1]
    ref = np.load(C0_OOF)["oof_ng"]
    diff = float(np.abs(oof[b] - ref[b]).max())
    nd = int((oof[b].argmax(1) != ref[b].argmax(1)).sum())
    ok = diff <= 1e-6 and nd == 0
    say(f"R5: C0 캐시 fold 0 ({len(b)}행) 새 fit 대 {rel(C0_OOF)}: 최대 절대 차이 {diff:.2e} (기준 ≤ 1e-6), "
        f"argmax 다른 행 {nd} (기준 0) | {info['fold_min'][0]:.1f}분, 반복 수 {info['n_iter'][0]}, 최대 메모리 {info['peak_anon_gb']:.1f}GB → {'통과' if ok else '실패'}")
    if not ok:
        say(f"{FAIL}: 재현 점검 R5")
        sys.exit(2)


def cmd_fit(g):
    assert g in GROUPS
    setup_input()
    set_out(g)
    cache = pool_oof.OUT / f"cache_n{N}"
    dest = pool_oof.OUT / f"ngram_oof_n{N}_bal.npz"
    if dest.exists():
        say(f"fit {g}: 이미 있음 ({rel(dest)})"); return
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
    oth = [v for l, v in rw.items() if l != KIMI]
    say(f"fit {g} n5000_bal: n-gram OOF BA {ba:.4f} (fold별 {folds}) | 행 가중치 kimi-k3 {rw[KIMI]:.4f}, 다른 라벨 {min(oth):.4f}~{max(oth):.4f} | "
        f"라벨별 가중치 합 {sums.min():.2f}~{sums.max():.2f}, 전체 {w.sum():.1f} | train 가중치 몫 {train_share:.3f} | "
        f"liblinear 반복 수 {info['n_iter']} | fold별 {[round(m, 1) for m in info['fold_min']]}분, 합 {sum(info['fold_min']):.1f}분, "
        f"전체 {info['total_min']:.1f}분, 최대 메모리 {info['peak_anon_gb']:.1f}GB")
    say(f"저장: {rel(dest)}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "kimi":
        cmd_kimi()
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
