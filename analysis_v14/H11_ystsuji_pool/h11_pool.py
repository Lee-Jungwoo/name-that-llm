"""실험 14-H11: n-gram 풀 표본에 ystsuji 정제 행(Claude Code 5종 + maniceet GLM 2종) 더하기 (design.md 2~5장). CPU만 씁니다.

analysis_v14/H7_matched_pool/h7_pool.py(그 위 v14-H3 h3k_pool.py)를 복사해 바꿨습니다(cmd_cand → cmd_add, draw(seed, kind, fable),
cmd_p0, 군 이름). analysis_pool/pool_oof.py, analysis_v11/H3_pool1125/h3_pool.py, analysis_corpus/common.py,
analysis_v12/AUG_pairs/eval_generated.py는 고치지 않고 import해서 씁니다.
  - pool_oof.OUT을 out/v14/H11/<군>/으로 바꿉니다(캐시 out/v14/H11/<군>/cache_n5000/, OOF out/v14/H11/<군>/ngram_oof_n5000_bal.npz).
  - 입력 폴더: out/v14/H11/input_1118/ (대회 데이터 폴더와 11/18 판 풀 파일의 심볼릭 링크, md5 확인).
  - prepare: n-gram 셀의 `ng_pool = sample_pool(CFG["ngram_pool_per_label"])` 한 줄을
        ng_pool = sample_pool(CFG["ngram_pool_per_label"], seed=<s>)
        ng_pool = pd.concat([ng_pool, ADD_ROWS], ignore_index=True)                                   (Y: 설계 3장 2번, 더하기만)
        ng_pool = pd.concat([ng_pool[~ng_pool.model.isin(Q3)], Q_ROWS, ADD_ROWS], ignore_index=True)  (YQ: 설계 4장)
    로 바꿉니다. ADD_ROWS·Q_ROWS(text, model, match_weight)는 run_notebook의 extra로 넣습니다.
  - fit: w_pool 한 줄만 설계 3장 3번 식 (R0 / 18 / counts)[y_pool], R0 = 88,107로 바꿉니다 (H3·H7과 같음).

표본 (design 3·4·5장):
  C  = 기본 표본 sample_pool(5000, seed=s) (v11과 같은 행·순서)
  Y  = C + ADD (2장 행, fable-5는 F2 또는 F6_prop70; P0-sel로 고정)
  YQ = C에서 fable-5·glm-5.3·glm-5.3-flash 행을 빼고 v14-H7 Q0_target의 그 3개 라벨 행 15,000행 + ADD (s = 0만)
  N  = C + 저충실도 행 (5장, 음성 대조; P0만)
  R  = C + 7개 라벨마다 고른 판 ADD에서 |L_l|행 무작위 (rng default_rng(3000 + s), 라벨 순서대로 하나를 이어 씀; P0만)
군: C0·C1 (기존 out/pool, out/v11_H3/A1, 읽기만), Y0·Y1 (판정), YQ0 (진단).

사용법 (저장소 루트에서, 하위 명령마다 따로 프로세스):
  python -I -W ignore analysis_v14/H11_ystsuji_pool/h11_pool.py add        설계 2장 → out/v14/H11/add_rows.parquet, lowfid_rows.parquet, D1 (expq만)
  python -I -W ignore analysis_v14/H11_ystsuji_pool/h11_pool.py check      설계 4.1 R0·R2·R3·R4 + 결정성 (F2·F6 두 판), D1 (expq만)
  python -I -W ignore analysis_v14/H11_ystsuji_pool/h11_pool.py repro      설계 4.1 R5: C0 캐시로 fold 0만 새 fit 코드 (expq만)
  python -I -W ignore analysis_v14/H11_ystsuji_pool/h11_pool.py p0         설계 5장 P0 (binary_transfer 60회, expq만)
  python -I -W ignore analysis_v14/H11_ystsuji_pool/h11_pool.py prepare Y0 (Y0 | Y1 | YQ0, expq만)
  python -I -W ignore analysis_v14/H11_ystsuji_pool/h11_pool.py fit Y0     (Y0 | Y1 | YQ0, expq만)
  python -I -W ignore analysis_v14/H11_ystsuji_pool/h11_pool.py fold0      설계 5.1 P0-c 입력: Y0 캐시로 fold 0만 fit → out/v14/H11/Y0/fold0_oof.npz (expq만)
                                                                            (P0-c 값은 p0c_h11.py가 계산해 p0.json에 최종 P0와 함께 적음)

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
import h3_pool  # noqa: E402  (analysis_v11/H3_pool1125/h3_pool.py, 고치지 않음: check_aligned)
from common import LABELS, L2I, norm, sample_pool  # noqa: E402  (analysis_corpus/common.py)

OUT = ROOT / "out" / "v14" / "H11"
INPUT = OUT / "input_1118"
SAMPLES = OUT / "samples"
N = 5000
K = len(LABELS)
FABLE = "claude-fable-5"
TARGETS = [FABLE, "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "glm-5.3", "glm-5.3-flash"]  # 2장 순서
Q3 = [FABLE, "glm-5.3", "glm-5.3-flash"]  # YQ0에서 바꾸는 3개 라벨 (4장)
P0_PAIRS = [("glm-5.3", "glm-5.3-flash"), (FABLE, "glm-5.3"), (FABLE, "glm-5.3-flash"), ("claude-opus-4-8", "claude-sonnet-5"),
            (FABLE, "claude-opus-4-8"), (FABLE, "claude-sonnet-5")]  # 5장 6쌍
FABLE_PAIRS = [p for p in P0_PAIRS if FABLE in p]  # P0-sel 4쌍
assert len(FABLE_PAIRS) == 4
POOL_SRC = ROOT / "data" / "open-pool" / "ntl_open_pool.parquet"
POOL_MD5, POOL_ROWS = "10d1c13b5a9f9a8c3c2cf64a1d4508b8", 231_036
TRAIN_CSV = ROOT / "data" / "name-that-llm" / "train.csv"
FDIR = ROOT / "data" / "aug_pairs" / "filtered_v14"
CC_FILE = FDIR / "ystsuji_claude_code_f2_filtered.parquet"
GLM_FILE = FDIR / "ystsuji_maniceet_glm_f2_filtered.parquet"
NLM_FILE = FDIR / "ystsuji_nlm_v5_novel_f2_filtered.parquet"
SRC_SPEC = {"cc": (CC_FILE, "self/claude-code-cli", TARGETS[:5]),
            "maniceet": (GLM_FILE, "maniceet/name-that-llm-openrouter-openai-generations", ["glm-5.3", "glm-5.3-flash"])}
LOWFID_SRCS = ["prvsiyan/prvsiyans-extended-name-that-llm-dataset", "ayhampar/ntl-ft-olmo-pair:pool_clean"]  # 5장 음성 대조 출처
Q0_FILE = ROOT / "out" / "v14" / "H7" / "samples" / "Q0_target.parquet"  # v14-H7 S3 (읽기만)
ADD_FILE = OUT / "add_rows.parquet"
LOW_FILE = OUT / "lowfid_rows.parquet"
P0_FILE = OUT / "p0.json"
CAP = 3000            # 2장: 라벨당 상한 (실험 전 고정)
DROP_MAX = 0.01       # 2장: 라벨별 뺀 행이 1%를 넘으면 멈춤
TAU_SIM, TAU_COS = 0.1840, 0.30
DESIGN_ADD = {FABLE: 2785, "claude-opus-4-6": 2778, "claude-opus-4-8": 2812, "claude-opus-5": 2850, "claude-sonnet-5": 2780,
              "glm-5.3": 1694, "glm-5.3-flash": 2680}  # 2장 표 (설계 전 셈)
DESIGN_FABLE_F6 = 1949
DESIGN_LOW = {FABLE: 364, "claude-opus-4-6": 380, "claude-opus-4-8": 336, "claude-opus-5": 292, "claude-sonnet-5": 379,
              "glm-5.3": 389, "glm-5.3-flash": 386}  # 5장 (설계 전 셈)
GROUPS = {"Y0": (0, "Y"), "Y1": (1, "Y"), "YQ0": (0, "YQ")}
BASE_OF = {"Y0": "C0", "Y1": "C1", "YQ0": "C0"}
CACHES = {"C0": ROOT / "out/pool/cache_n5000", "C1": ROOT / "out/v11_H3/A1/cache_n5000",
          "Y0": OUT / "Y0" / "cache_n5000", "Y1": OUT / "Y1" / "cache_n5000", "YQ0": OUT / "YQ0" / "cache_n5000"}
C0_OOF = ROOT / "out" / "pool" / "ngram_oof_n5000_bal.npz"
R0_EXPECT = 88_107
OLD_PICK = 'ng_pool = sample_pool(CFG["ngram_pool_per_label"])'
V11_NB = ROOT / "name_that_llm_v11.ipynb"
FOLD0_FILE = OUT / "Y0" / "fold0_oof.npz"  # 5.1 P0-c (본 OOF 파일과 따로)
FAIL = "### H11 실패"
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


def tf(v):
    return "참" if v else "거짓"


def setup_input():
    """out/v14/H11/input_1118/을 만들고(심볼릭 링크) NTL_INPUT을 그 폴더로 둡니다. 풀 파일이 하나이고 md5가 맞는지 확인합니다."""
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


def text_stats(t):
    t = pd.Series(t).astype(str)
    if not len(t):
        return "0행"
    return f"{len(t):,}행, 단어 수 평균 {t.str.split().str.len().mean():.1f}, em dash 있는 행 비율 {t.str.contains('—', regex=False).mean():.3f}"


def label_order(df):
    """2장 행 순서: 라벨 순서(TARGETS), 라벨 안에서는 원래 순서 (안정 정렬)."""
    o = df.model.map({l: i for i, l in enumerate(TARGETS)}).to_numpy()
    return df.iloc[np.argsort(o, kind="stable")].reset_index(drop=True)


# ------------------------------------------------------------------ 추가 행 (설계 2장) + 저충실도 행 (5장)
def load_pool18(train, cols):
    """노트북 데이터 셀과 같은 필터: 라벨 18개, train과 정규화 텍스트가 같은 지문 제외. (필터 전 표, 필터 뒤 표)."""
    assert md5(POOL_SRC) == POOL_MD5
    raw = pd.read_parquet(POOL_SRC, columns=list(cols))
    assert len(raw) == POOL_ROWS
    pool = raw[raw.model.isin(LABELS)].reset_index(drop=True)
    pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)
    return raw, pool


def std_rows(d, origin):
    d = d.copy()
    d["text"] = d["text"].fillna("").astype(str)
    return pd.DataFrame({"text": d.text.values, "model": d.model.astype(str).values, "prompt_canon": d.prompt_canon.fillna("").astype(str).values,
                         "origin": origin, "src_id": d["id"].astype(str).values, "source": d.source.fillna("").astype(str).values,
                         "pass_f6_prop70": d.pass_f6_prop70.fillna(False).astype(bool).values,
                         "sim_train_prompt": d.sim_train_prompt.astype(float).values, "max_cos_train": d.max_cos_train.astype(float).values})


def run_checks(df, tr_norm, pool_norm, name):
    """2장 점검 (1)~(6). 각 점검은 전체 행에 따로 매기고(겹칠 수 있음), 하나라도 걸리면 뺍니다. (1)은 정해진 행 순서에서 앞 행을 남김."""
    nn = df.text.map(norm)
    flags = {
        "(1) 안 중복": nn.duplicated(keep="first").to_numpy(),
        "(2) train 중복": nn.isin(tr_norm).to_numpy(),
        "(3) 11/18 풀 중복": nn.isin(pool_norm).to_numpy(),
        "(4) 누수": (~(df.sim_train_prompt.fillna(0.0) < TAU_SIM) | ~(df.max_cos_train.fillna(0.0) < TAU_COS)).to_numpy(),
        "(5) 빈 텍스트": (df.text.str.strip() == "").to_numpy(),
        "(6) 18개 라벨 밖": (~df.model.isin(LABELS)).to_numpy(),
    }
    bad = np.zeros(len(df), dtype=bool)
    for v in flags.values():
        bad |= v
    tab = {}
    say(f"\n  [{name}] 점검 (1)~(6) 라벨별 행 수 (정규화 = common.norm; 누수 = sim_train_prompt ≥ {TAU_SIM} 또는 max_cos_train ≥ {TAU_COS}, 결측은 0)")
    say("  | 라벨 | 행 | " + " | ".join(flags) + " | 뺀 행 (하나라도) | 뺀 비율 | 남은 행 |")
    say("  |---|---|" + "---|" * len(flags) + "---|---|---|")
    for l in [x for x in TARGETS if (df.model == x).any()] + sorted(set(df.model) - set(TARGETS)):
        m = (df.model == l).to_numpy()
        n, nb = int(m.sum()), int((m & bad).sum())
        tab[l] = dict(rows=n, **{k: int((m & v).sum()) for k, v in flags.items()}, dropped=nb, kept=n - nb, drop_frac=nb / max(n, 1))
        say(f"  | {l} | {n:,} | " + " | ".join(f"{tab[l][k]:,}" for k in flags) + f" | {nb:,} | {nb / max(n, 1):.4f} | {n - nb:,} |")
    say(f"  [{name}] 합계 {len(df):,}행 → 뺀 행 {int(bad.sum()):,} → {int((~bad).sum()):,}행")
    return df[~bad].reset_index(drop=True), tab


def cmd_add():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(TRAIN_CSV)
    train["text"] = train["text"].astype(str)
    tr_norm = set(train.text.map(norm))
    _, pool18 = load_pool18(train, ["text", "model"])
    pool_norm = set(pool18.text.map(norm))
    say(f"train {len(train):,}행 | 11/18 판 풀 {POOL_ROWS:,}행 (md5 {POOL_MD5}) → 노트북 필터(라벨 18개, train 정규화 중복 제외) {len(pool18):,}행")
    md5s = {}
    parts = []
    for origin, (path, src, labs) in SRC_SPEC.items():
        d = pd.read_parquet(path)
        md5s[str(rel(path))] = md5(path)
        say(f"[{origin}] {rel(path)} (md5 {md5s[str(rel(path))]}) {len(d):,}행 | source {d.source.value_counts().to_dict()} | "
            f"model {d.model.value_counts().reindex(labs).to_dict()}")
        assert set(d.source) == {src}, f"{origin}: source가 {src}만이 아님"
        assert set(d.model) <= set(labs), f"{origin}: 라벨이 {labs} 밖"
        parts.append(std_rows(d, origin))
    allr = label_order(pd.concat(parts, ignore_index=True))
    cnt_file = allr.model.value_counts().reindex(TARGETS).fillna(0).astype(int).to_dict()
    f6_file = int(allr.pass_f6_prop70[allr.model == FABLE].sum())
    same_design = cnt_file == DESIGN_ADD and f6_file == DESIGN_FABLE_F6
    say(f"라벨별 파일 행 수 {cnt_file} | fable-5 pass_f6_prop70 {f6_file:,} | 설계 2장 표(설계 전 셈)와 같음: {same_design}")

    kept, tab = run_checks(allr, tr_norm, pool_norm, "추가 행 (2장, fable-5는 F2 전체)")
    # fable F6 판의 뺀 행 (기록)
    f6m = (allr.model == FABLE) & allr.pass_f6_prop70
    f6_kept = int(((kept.model == FABLE) & kept.pass_f6_prop70).sum())
    say(f"  (참고) fable-5 F6_prop70 판: 파일 {int(f6m.sum()):,}행 → 점검 뒤 {f6_kept:,}행 (뺀 비율 {1 - f6_kept / max(int(f6m.sum()), 1):.4f})")
    # 상한 (라벨당 3,000행, 원 파일 순서로 앞에서부터)
    capped = {}
    keep_parts = []
    for l in TARGETS:
        g = kept[kept.model == l]
        capped[l] = max(0, len(g) - CAP)
        keep_parts.append(g.head(CAP))
    add = pd.concat(keep_parts, ignore_index=True)
    say(f"  상한 라벨당 {CAP:,}행: 걸린 라벨 " + (", ".join(f"{l} {v:,}행 뺌" for l, v in capped.items() if v) or "없음"))
    over = {l: v["drop_frac"] for l, v in tab.items() if v["drop_frac"] > DROP_MAX}
    add["n_words"] = add.text.str.split().str.len().astype(np.int64)
    add["sha1"] = add.text.map(lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest())
    add = add[["text", "model", "prompt_canon", "origin", "src_id", "n_words", "pass_f6_prop70", "sha1", "source"]]
    assert add.src_id.is_unique

    # 저충실도 행 (5장 N): nlm_v5 중 7개 라벨이고 출처가 prvsiyan 또는 ayhampar
    nlm = pd.read_parquet(NLM_FILE)
    md5s[str(rel(NLM_FILE))] = md5(NLM_FILE)
    lo = nlm[nlm.model.isin(TARGETS) & nlm.source.isin(LOWFID_SRCS)]
    lo = label_order(std_rows(lo, "lowfid"))
    cnt_lo = lo.model.value_counts().reindex(TARGETS).fillna(0).astype(int).to_dict()
    say(f"\n[저충실도] {rel(NLM_FILE)} (md5 {md5s[str(rel(NLM_FILE))]}) {len(nlm):,}행 → 7개 라벨 · 출처 {LOWFID_SRCS} {len(lo):,}행 | 라벨별 {cnt_lo} | "
        f"설계 5장 셈과 같음: {cnt_lo == DESIGN_LOW}")
    say("  출처 × 라벨: " + "; ".join(f"{s.split('/')[0]} " + ", ".join(f"{l} {int(((lo.source == s) & (lo.model == l)).sum())}" for l in TARGETS)
                                    for s in LOWFID_SRCS))
    lo_kept, tab_lo = run_checks(lo, tr_norm, pool_norm, "저충실도 행 (5장 N, 같은 점검)")
    lo_kept = lo_kept.copy()
    lo_kept["n_words"] = lo_kept.text.str.split().str.len().astype(np.int64)
    lo_kept["sha1"] = lo_kept.text.map(lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest())
    lo_kept = lo_kept[["text", "model", "prompt_canon", "origin", "src_id", "n_words", "pass_f6_prop70", "sha1", "source"]]
    ov_add = int(lo_kept.text.map(norm).isin(set(add.text.map(norm))).sum())
    say(f"  (기록) 저충실도 행 중 추가 행과 정규화 텍스트가 같은 행 {ov_add} (빼지 않음)")

    # D1: 라벨·출처별 단어 수, em dash 비율
    say("\nD1: 라벨·출처별 행 수, 단어 수 평균, em dash 있는 행 비율")
    say("| 라벨 | 추가 행 F2 (출처) | 추가 행 F6 판 (fable만) | 저충실도 행 | train |")
    say("|---|---|---|---|---|")
    d1 = {}
    for l in TARGETS:
        a = add[add.model == l]
        f6 = a[a.pass_f6_prop70] if l == FABLE else None
        lw = lo_kept[lo_kept.model == l]
        tr_ = train[train.model == l]
        d1[l] = dict(add=len(a), add_origin=sorted(set(a.origin)), add_words=float(a.n_words.mean()),
                     add_emdash=float(a.text.str.contains("—", regex=False).mean()),
                     low=len(lw), low_words=float(lw.n_words.mean()) if len(lw) else None,
                     low_emdash=float(lw.text.str.contains("—", regex=False).mean()) if len(lw) else None,
                     low_by_source={s: int((lw.source == s).sum()) for s in LOWFID_SRCS})
        say(f"| {l} | {text_stats(a.text)} ({'/'.join(sorted(set(a.origin)))}) | {text_stats(f6.text) if f6 is not None else '-'} | "
            f"{text_stats(lw.text)} | {text_stats(tr_.text)} |")
    for s in LOWFID_SRCS:
        say(f"  저충실도 출처 {s}: {text_stats(lo_kept.text[lo_kept.source == s])}")
    n_f2, n_f6 = len(add), len(add) - int(((add.model == FABLE) & ~add.pass_f6_prop70).sum())
    say(f"\n추가 행 합계 a = {n_f2:,} (fable F2) / {n_f6:,} (fable F6) | 설계 18,379 / 17,543 | 표본 크기 {R0_EXPECT + n_f2:,} / {R0_EXPECT + n_f6:,}")

    add.to_parquet(ADD_FILE, index=False)
    lo_kept.to_parquet(LOW_FILE, index=False)
    (OUT / "add.json").write_text(json.dumps(dict(
        md5=md5s, file_counts=cnt_file, fable_f6_file=f6_file, design_same=same_design, checks=tab, capped=capped, over_1pct=over,
        add_rows=n_f2, add_rows_f6=n_f6, add_by_label=add.model.value_counts().reindex(TARGETS).astype(int).to_dict(),
        fable_f6_kept=f6_kept, low_file_counts=cnt_lo, low_design_same=cnt_lo == DESIGN_LOW, low_checks=tab_lo,
        low_rows=len(lo_kept), low_by_label=lo_kept.model.value_counts().reindex(TARGETS).fillna(0).astype(int).to_dict(),
        low_dup_add=ov_add, d1=d1), indent=1, ensure_ascii=False, default=str))
    say(f"저장: {rel(ADD_FILE)} ({n_f2:,}행), {rel(LOW_FILE)} ({len(lo_kept):,}행), add.json | {(time.time() - t0) / 60:.1f}분")
    if over:
        say(f"{FAIL}: 추가 행 점검에서 뺀 행이 라벨별 1%를 넘음 {over} (설계 2장: 멈추고 S2에 ask)")
        sys.exit(2)
    say("### H11 add 끝")


# ------------------------------------------------------------------ 표본 (설계 3·4·5장)
def load_add(fable):
    a = pd.read_parquet(ADD_FILE)
    assert list(a.model.drop_duplicates()) == TARGETS
    if fable == "F6":
        a = a[(a.model != FABLE) | a.pass_f6_prop70].reset_index(drop=True)
    else:
        assert fable == "F2"
    return a


def load_low():
    return pd.read_parquet(LOW_FILE)


def load_q3():
    """YQ0의 3개 라벨 행 (v14-H7 Q0_target, 파일 순서). 조건이 안 맞으면 (None, 사유)."""
    if not Q0_FILE.exists():
        return None, f"{rel(Q0_FILE)} 없음"
    q = pd.read_parquet(Q0_FILE)
    q = q[q.model.isin(Q3)].reset_index(drop=True)
    cnt = q.model.value_counts().reindex(Q3).fillna(0).astype(int).tolist()
    if cnt != [N] * 3:
        return None, f"{rel(Q0_FILE)}의 3개 라벨 행 수 {cnt} (기대 각 5,000)"
    return q, f"{rel(Q0_FILE)} (md5 {md5(Q0_FILE)}) 3개 라벨 {cnt}, NIM 행 {int((q.source != 'pool1118').sum())}"


def r_rows(add_sel, low, s):
    """5장 R_s: 7개 라벨마다 고른 판 ADD에서 |L_l|행을 default_rng(3000 + s)로 비복원 무작위 (라벨 순서, rng 하나를 이어 씀)."""
    rng = np.random.default_rng(3000 + s)
    out = []
    for l in TARGETS:
        g = add_sel[add_sel.model == l]
        k = int((low.model == l).sum())
        assert k <= len(g), (l, k, len(g))
        out.append(g.iloc[rng.choice(len(g), k, replace=False)])
    return pd.concat(out, ignore_index=True)


def nb_rows(df):
    """노트북 셀에 넣는 행 (text, model, match_weight). match_weight가 없으면 1.0 (H3과 같음, fit에는 쓰이지 않음)."""
    r = df[["text", "model"]].copy()
    r["match_weight"] = df["match_weight"].to_numpy(dtype=float) if "match_weight" in df else 1.0
    return r.reset_index(drop=True)


def extra_rows(kind, fable, s=0):
    """kind별 노트북 extra와 바꾸는 방식: C → None, Y·N·R → ("add", ADD_ROWS), YQ → ("yq", Q_ROWS, ADD_ROWS)."""
    if kind == "C":
        return None
    if kind == "Y":
        return ("add", nb_rows(load_add(fable)))
    if kind == "N":
        return ("add", nb_rows(load_low()))
    if kind == "R":
        return ("add", nb_rows(r_rows(load_add(fable), load_low(), s)))
    if kind == "YQ":
        q, why = load_q3()
        if q is None:
            raise FileNotFoundError(why)
        return ("yq", nb_rows(q), nb_rows(load_add(fable)))
    raise ValueError(kind)


def ngram_cell(seed, mode):
    """n-gram 셀(weight_grid 앞까지)에서 표본 추출 한 줄만 바꿉니다. mode None = 시드만 넣은 v11 셀(점검용)."""
    src = pool_oof.nb_cell("FUNCTION_WORDS").split("weight_grid = ")[0]
    assert src.count(OLD_PICK) == 1
    new = 'ng_pool = sample_pool(CFG["ngram_pool_per_label"], seed=%d)' % int(seed)
    if mode == "add":
        new += '\nng_pool = pd.concat([ng_pool, ADD_ROWS], ignore_index=True)'
    elif mode == "yq":
        new += '\nng_pool = pd.concat([ng_pool[~ng_pool.model.isin(Q3)], Q_ROWS, ADD_ROWS], ignore_index=True)'
    else:
        assert mode is None
    return src.replace(OLD_PICK, new)


def nb_extra(ex):
    if ex is None:
        return None, {}
    if ex[0] == "add":
        return "add", {"ADD_ROWS": ex[1]}
    return "yq", {"Q_ROWS": ex[1], "ADD_ROWS": ex[2], "Q3": Q3}


def draw(seed, kind, fable="F2"):
    """감싼 노트북 셀(설정·데이터 셀 + n-gram 셀의 표본 뽑기까지)로 표본을 뽑습니다(벡터화 없음). kind ∈ {C, Y, N, R, YQ}, fable ∈ {F2, F6}.
    반환: (표본, 노트북에 넣은 extra 행 튜플 또는 None)."""
    ex = extra_rows(kind, fable, seed)
    mode, extra = nb_extra(ex)
    cell = ngram_cell(seed, mode)
    cut = cell.index("vectorizer = MultiViewVectorizer()")
    G = pool_oof.run_notebook([pool_oof.nb_cell("import gc, glob"), pool_oof.nb_cell("COMP = locate_competition_dir()"), cell[:cut]],
                              {"ngram_pool_per_label": N}, extra)
    return G["ng_pool"], ex


def pool_weights(yp, r0):
    """설계 3장 3번: 행 가중치 = R0 / 18 / (그 라벨의 행 수). 행을 더하지 않으면(R0 = len(yp)) v11 식 len(yp) / K / counts와 같습니다."""
    counts = np.bincount(yp, minlength=K)
    return (r0 / K / counts)[yp]


# ------------------------------------------------------------------ check (설계 4.1 R0·R2·R3·R4, 결정성, D1)
def nb_code_cells(path):
    nb = json.loads(Path(path).read_text())
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"] if c["cell_type"] == "code"]


def check_r0():
    """R0 (v14-H3·H7과 같은 해석, S2 2026-12-02 msg_42386d40df4d): v11 노트북 n-gram 셀과 pool_oof.nb_cell이 읽는 v5 셀의 `def fit_svc` 앞 코드가
    주석 줄·빈 줄과 v8 w_pool 블록을 빼면 글자까지 같음 (w_pool 식은 R4, fit 경로는 R5)."""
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
    say(f"  R0 주석·빈 줄·v8 w_pool 블록을 뺀 def fit_svc 앞 코드가 글자까지 같음: {same} ({len(ca):,}자 / {len(cb):,}자) | w_pool 식은 R4, fit 경로는 R5")
    return same


def same_rows(a, b):
    return bool(len(a) == len(b) and (a.text.values == b.text.values).all() and (a.model.values == b.model.values).all())


def cmd_check():
    setup_input()
    SAMPLES.mkdir(parents=True, exist_ok=True)
    ok = check_r0()
    add = {f: load_add(f) for f in ("F2", "F6")}
    low = load_low()
    say(f"추가 행 {rel(ADD_FILE)}: F2 {len(add['F2']):,}행, F6 {len(add['F6']):,}행 | 저충실도 행 {len(low):,}")
    q3, why = load_q3()
    say(f"YQ0 입력: {why}")
    # 기본 표본의 prompt_canon·id를 찾기 위한 (text, model) → (id, prompt_canon) (노트북 필터 뒤 풀, 첫 행)
    train = pd.read_csv(TRAIN_CSV)
    train["text"] = train["text"].astype(str)
    _, p18 = load_pool18(train, ["id", "text", "model", "prompt_canon"])
    tm2 = p18[p18.model.isin(TARGETS)].drop_duplicates(["text", "model"], keep="first").set_index(["text", "model"])
    i7 = [L2I[l] for l in TARGETS]
    i3 = [L2I[l] for l in Q3]
    D1 = {}
    for seed, c in ((0, "C0"), (1, "C1")):
        base, _ = draw(seed, "C")
        meta = json.loads((CACHES[c] / "meta.json").read_text())
        r0 = len(base)
        yb = base.model.map(L2I).values
        cb = np.bincount(yb, minlength=K)
        say(f"\n시드 {seed}: v11 셀로 뽑은 표본 {r0:,}행 (기대 {R0_EXPECT:,}, {c} meta {meta['rows']:,}), 라벨별 {cb.tolist()}")
        ok &= r0 == R0_EXPECT == meta["rows"]
        ok &= h3_pool.check_aligned(base, CACHES[c], f"R2: 시드 {seed} v11 셀 표본 대 {c} 캐시")
        w_v11 = (len(yb) / K / cb)[yb]
        same_w = bool(np.array_equal(pool_weights(yb, r0).view(np.uint64), w_v11.view(np.uint64)))
        yp = np.load(CACHES[c] / "y_pool.npy")
        same_c = bool(np.array_equal(pool_weights(yp, meta["rows"]).view(np.uint64), ((len(yp) / K / np.bincount(yp, minlength=K))[yp]).view(np.uint64)))
        ok &= same_w and same_c
        say(f"  R4: 행을 더하지 않을 때 3장 식 (R0/18/counts) = v11 식 (len/18/counts) 비트 단위: 표본 {same_w}, {c} 캐시 y_pool {same_c}")
        # 기본 표본의 7개 라벨 행 (P0 입력, D1)
        ct = base[base.model.isin(TARGETS)].reset_index(drop=True)
        hit = tm2.reindex(pd.MultiIndex.from_arrays([ct.text, ct.model]))
        ct["id"] = hit["id"].astype(str).values
        ct["prompt_canon"] = hit["prompt_canon"].fillna("").astype(str).values
        say(f"  {c} 표본 7개 라벨 행 {len(ct):,} (라벨별 {ct.model.value_counts().reindex(TARGETS).tolist()}) | 풀에서 못 찾은 행 {int(hit['id'].isna().sum())}")
        ct[["id", "text", "model", "prompt_canon"]].to_parquet(SAMPLES / f"{c}_target.parquet", index=False)
        # D1: 더한 행의 prompt_canon이 기본 표본 같은 라벨 프롬프트와 겹치는 비율
        D1[c] = {}
        for fab in ("F2", "F6"):
            a = add[fab]
            ovs = {}
            for l in TARGETS:
                bp = set(ct.prompt_canon[(ct.model == l) & (ct.prompt_canon != "")])
                al = a[a.model == l]
                ovs[l] = float(al.prompt_canon.isin(bp).mean()) if len(al) else float("nan")
            allp = set(ct.prompt_canon[ct.prompt_canon != ""])
            ovs["(7개 라벨 아무 프롬프트)"] = float(a.prompt_canon.isin(allp).mean())
            ovs["(train 프롬프트 수준: 빈 prompt_canon 비율)"] = float((a.prompt_canon == "").mean())
            D1[c][fab] = ovs
            say(f"  D1 더한 행({fab})의 prompt_canon이 {c} 같은 라벨 행 프롬프트와 겹치는 비율: " + ", ".join(f"{l} {v:.3f}" for l, v in ovs.items()))
        low_ov = {l: float(low.prompt_canon[low.model == l].isin(set(ct.prompt_canon[(ct.model == l) & (ct.prompt_canon != "")])).mean())
                  for l in TARGETS}
        D1[c]["lowfid"] = low_ov
        say(f"  (참고) 저충실도 행의 같은 비율: " + ", ".join(f"{l} {v:.3f}" for l, v in low_ov.items()))
        for l in TARGETS:
            say(f"    {c} 기본 표본 {l:16s}: {text_stats(ct.text[ct.model == l])}")

        kinds = [("Y", "F2"), ("Y", "F6")] + ([("YQ", "F2"), ("YQ", "F6")] if seed == 0 and q3 is not None else [])
        for kind, fab in kinds:
            name = f"{kind}{seed} ({fab})"
            sw, ex = draw(seed, kind, fab)
            sw2, _ = draw(seed, kind, fab)
            det = same_rows(sw, sw2)
            ok &= det
            ys = sw.model.map(L2I).values
            cnt = np.bincount(ys, minlength=K)
            a = add[fab]
            na = len(a)
            want = cb.copy()
            for l in TARGETS:
                want[L2I[l]] += int((a.model == l).sum())
            tail = bool(same_rows(sw.iloc[len(sw) - na:], a) and (sw.match_weight.values[len(sw) - na:] == 1.0).all())
            if kind == "Y":
                head = same_rows(sw.iloc[:r0], base)
                cnt_ok = bool((cnt == want).all())
                r3 = head and tail and cnt_ok and len(sw) == r0 + na
                say(f"\n  R3: {name} 표본 {len(sw):,}행 = 기본 {r0:,} + 추가 {na:,} | 앞 {r0:,}행이 R2 표본과 같은 행·같은 순서 {head} | "
                    f"끝 {na:,}행이 추가 행({fab}) 그대로 (match_weight 1.0) {tail} | 라벨별 행 수 = 5,000 + a_l (7개), 나머지 v11 {cnt_ok} → "
                    f"{'맞음' if r3 else '틀림'} | 결정성 (같은 s로 두 번 뽑아 같은 행·순서) {det}")
            else:
                q_rows = ex[1]
                oth_b = base[~base.model.isin(Q3)].reset_index(drop=True)
                no = len(oth_b)
                head = same_rows(sw.iloc[:no], oth_b)
                mid = same_rows(sw.iloc[no:no + len(q_rows)], q_rows)
                o7b = base[~base.model.isin(TARGETS)].reset_index(drop=True)
                o7s = sw[~sw.model.isin(TARGETS)].reset_index(drop=True)
                out7 = same_rows(o7s, o7b)
                cnt_ok = bool((cnt == want).all())  # 3개 라벨은 5,000 + a_l (기본과 같은 수)
                r3 = head and mid and tail and out7 and cnt_ok and len(sw) == r0 + na
                say(f"\n  R3: {name} 표본 {len(sw):,}행 = 3개 라벨 밖 기본 {no:,} + Q0 3개 라벨 {len(q_rows):,} + 추가 {na:,} | "
                    f"7개 라벨 밖 행이 기본 표본과 같은 행·같은 상대 순서 {out7} | 3개 라벨 밖 행 = 기본 표본 같은 행·순서 {head} | "
                    f"가운데가 Q0 3개 라벨 행 그대로 {mid} | 끝이 추가 행 그대로 {tail} | 라벨별 행 수 {cnt_ok} → {'맞음' if r3 else '틀림'} | "
                    f"결정성 {det}")
            ok &= r3
            say(f"      라벨별 {cnt.tolist()}")
            w = pool_weights(ys, R0_EXPECT)
            o_s = ~np.isin(ys, i7)
            o_b = ~np.isin(yb, i7)
            same_oth = bool(np.array_equal(w[o_s].view(np.uint64), w_v11[o_b].view(np.uint64)))
            tot_ok = abs(w.sum() - R0_EXPECT) <= 1e-6 * R0_EXPECT
            sums = np.bincount(ys, weights=w, minlength=K)
            sums_ok = bool(np.allclose(sums, R0_EXPECT / K, rtol=1e-9))
            r4 = same_oth and tot_ok and sums_ok
            ok &= r4
            say(f"  R4: {name} 가중치: 7개 라벨 밖 행 가중치 = v11 (비트 단위) {same_oth} | 전체 합 {w.sum():.6f} (R0 {R0_EXPECT:,}, 1e-6 상대) {tot_ok} | "
                f"라벨별 가중치 합 {sums.min():.3f}~{sums.max():.3f} (= {R0_EXPECT / K:.3f}) {sums_ok} | 7개 라벨 행 가중치 "
                + ", ".join(f"{l} {w[ys == L2I[l]][0]:.4f}" for l in TARGETS) + f" → {'맞음' if r4 else '틀림'}")
            if kind == "YQ":
                q_s = sw[sw.model.isin(Q3)]
                say(f"  D1 {name}: 3개 라벨 " + ", ".join(f"{l} {int((q_s.model == l).sum()):,}" for l in Q3))
            del sw, sw2
            gc.collect()
        if seed == 0 and q3 is None:
            say(f"\n  YQ0 점검 건너뜀 ({why}) — 설계 4장: YQ0만 빼고 진행")
    (OUT / "d1_check.json").write_text(json.dumps(D1, indent=1, ensure_ascii=False, default=str))
    say(f"\n저장: {rel(SAMPLES)}/C0_target.parquet, C1_target.parquet (기본 표본 7개 라벨 행, P0 입력), d1_check.json")
    say("check 통과 (R0·R2·R3·R4·결정성, F2·F6)" if ok else f"{FAIL}: 재현 점검 R0·R2·R3·R4·결정성")
    sys.exit(0 if ok else 2)


# ------------------------------------------------------------------ P0 (설계 5장)
def _p0_job(args):
    arm, a, b = args
    from eval_generated import binary_transfer  # analysis_v12/AUG_pairs (import만)
    t0 = time.time()
    r = binary_transfer(_P0["train"], a, b, _P0["samples"][arm])
    r["sec"] = time.time() - t0
    return arm, a, b, r


_P0 = {}


def _run_jobs(jobs, res, t0):
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    with ctx.Pool(4) as pool:
        for arm, a, b, r in pool.imap_unordered(_p0_job, jobs):
            res[(arm, a, b)] = r
            say(f"  {a} · {b} {arm}: 학습 {r['n_a']:,} / {r['n_b']:,}행 | 쌍 AUC {r['train_auc']} | 짝 정확도 {r['train_pair_acc']} | {r['sec'] / 60:.1f}분 "
                f"[{(time.time() - t0) / 60:.1f}분]")


def cmd_p0():
    sys.path.insert(0, str(ROOT / "analysis_v12" / "AUG_pairs"))
    t0 = time.time()
    train = pd.read_csv(TRAIN_CSV)
    train["text"] = train["text"].astype(str)
    add = {f: load_add(f) for f in ("F2", "F6")}
    low = load_low()
    base = {}
    for s in (0, 1):
        f = SAMPLES / f"C{s}_target.parquet"
        if not f.exists():
            say(f"{FAIL}: P0 입력 없음 {rel(f)} (check를 먼저 돌려야 함)"); sys.exit(2)
        base[s] = pd.read_parquet(f, columns=["text", "model"])
        say(f"기본 표본 C{s} 7개 라벨 행 ({rel(f)}): {base[s].model.value_counts().reindex(TARGETS).fillna(0).astype(int).tolist()}")
    cols = ["text", "model"]
    samples = {}
    for s in (0, 1):
        samples[f"C{s}"] = base[s]
        samples[f"YF2{s}"] = pd.concat([base[s], add["F2"][cols]], ignore_index=True)
        samples[f"YF6{s}"] = pd.concat([base[s], add["F6"][cols]], ignore_index=True)
        samples[f"N{s}"] = pd.concat([base[s], low[cols]], ignore_index=True)
    _P0.update(train=train, samples=samples)
    arms1 = ["C0", "C1", "YF20", "YF21", "YF60", "YF61", "N0", "N1"]
    jobs = [(arm, a, b) for a, b in P0_PAIRS for arm in arms1]
    say(f"P0: binary_transfer (analysis_v12/AUG_pairs/eval_generated.py, import), 1단계 {len(jobs)}회 (C·YF2·YF6·N), 프로세스 4개 | "
        f"학습 = 군 표본의 두 라벨 행, 평가 = train 두 라벨 행")
    for arm in arms1:
        say(f"  표본 {arm}: 7개 라벨 " + ", ".join(f"{l} {int((samples[arm].model == l).sum()):,}" for l in TARGETS))
    res = {}
    _run_jobs(jobs, res, t0)
    auc = lambda arm, a, b: res[(arm, a, b)]["train_auc"]
    sel2 = float(np.mean([auc(f"YF2{s}", a, b) for a, b in FABLE_PAIRS for s in (0, 1)]))
    sel6 = float(np.mean([auc(f"YF6{s}", a, b) for a, b in FABLE_PAIRS for s in (0, 1)]))
    fable = "F6" if sel6 > sel2 else "F2"
    say(f"\nP0-sel: fable 4쌍 × 2시드 평균 쌍 AUC YF2 {sel2:.4f} ({sel2:.6f}), YF6 {sel6:.4f} ({sel6:.6f}) → YF6 > YF2 {tf(sel6 > sel2)} → **{fable}**")
    # 2단계: 고른 판으로 R
    for s in (0, 1):
        rr = r_rows(add[fable], low, s)
        rr.to_parquet(SAMPLES / f"R{s}_rows.parquet", index=False)
        samples[f"R{s}"] = pd.concat([base[s], rr[cols]], ignore_index=True)
        say(f"  R{s} ({fable}, rng default_rng({3000 + s})): 더한 행 " + ", ".join(f"{l} {int((rr.model == l).sum())}" for l in TARGETS)
            + f" (= 저충실도 행 수 {low.model.value_counts().reindex(TARGETS).fillna(0).astype(int).tolist()})")
    _P0.update(samples=samples)
    jobs2 = [(f"R{s}", a, b) for a, b in P0_PAIRS for s in (0, 1)]
    say(f"P0 2단계: {len(jobs2)}회 (R, {fable})")
    _run_jobs(jobs2, res, t0)

    cell = lambda r: f"{r['train_auc']:.4f} / {r['train_pair_acc']:.4f} ({r['n_a']:,}/{r['n_b']:,})"
    say("\n== P0 표 (train 전이 쌍 AUC / 같은 프롬프트 짝 정확도; 학습 행 수 A / B)")
    say(f"| 쌍 | 시드 | C | YF2 | YF6 | N | R ({fable}) | YF2 − C | YF6 − C | Y* − C | R − N | Y* − C 짝 | R − N 짝 |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    Y = f"YF{fable[1]}"
    D = {k: [] for k in ("y2c", "y6c", "yc", "rn", "yc_p", "rn_p", "y2c_p", "y6c_p")}
    rows = []
    for a, b in P0_PAIRS:
        for s in (0, 1):
            g = {x: res[(f"{x}{s}", a, b)] for x in ("C", "YF2", "YF6", "N", "R")}
            v = dict(y2c=g["YF2"]["train_auc"] - g["C"]["train_auc"], y6c=g["YF6"]["train_auc"] - g["C"]["train_auc"],
                     yc=g[Y]["train_auc"] - g["C"]["train_auc"], rn=g["R"]["train_auc"] - g["N"]["train_auc"],
                     yc_p=g[Y]["train_pair_acc"] - g["C"]["train_pair_acc"], rn_p=g["R"]["train_pair_acc"] - g["N"]["train_pair_acc"],
                     y2c_p=g["YF2"]["train_pair_acc"] - g["C"]["train_pair_acc"], y6c_p=g["YF6"]["train_pair_acc"] - g["C"]["train_pair_acc"])
            for k_, x in v.items():
                D[k_].append(x)
            say(f"| {a} · {b} | {s} | " + " | ".join(cell(g[x]) for x in ("C", "YF2", "YF6", "N", "R"))
                + f" | {v['y2c']:+.4f} | {v['y6c']:+.4f} | {v['yc']:+.4f} | {v['rn']:+.4f} | {v['yc_p']:+.4f} | {v['rn_p']:+.4f} |")
            rows.append(dict(a=a, b=b, seed=s, **{x: g[x] for x in g}, **v))
    say("쌍별 두 시드 평균:")
    for i, (a, b) in enumerate(P0_PAIRS):
        m = lambda k_: float(np.mean(D[k_][2 * i:2 * i + 2]))
        say(f"  {a} · {b}: AUC YF2 − C {m('y2c'):+.4f}, YF6 − C {m('y6c'):+.4f}, Y* − C {m('yc'):+.4f}, R − N {m('rn'):+.4f} | "
            f"짝 정확도 Y* − C {m('yc_p'):+.4f}, R − N {m('rn_p'):+.4f}")
    p0a_v, p0b_v = float(np.mean(D["yc"])), float(np.mean(D["rn"]))
    p0a, p0b = p0a_v > 0, p0b_v > 0
    p0_ab = p0a and p0b
    # 최종 P0 = a·b·c (5.1). a·b가 거짓이면 바로 거짓, 참이면 P0-c 전까지 None (p0c_h11.py가 p0c·p0c_ok·p0를 채움)
    out = dict(rows=rows, fable_variant=fable, p0_sel_yf2=sel2, p0_sel_yf6=sel6, p0a=p0a_v, p0b=p0b_v, p0a_ok=p0a, p0b_ok=p0b, p0_ab=p0_ab,
               p0c=None, p0c_ok=None, p0=(None if p0_ab else False),
               yf2_c=float(np.mean(D["y2c"])), yf6_c=float(np.mean(D["y6c"])), pair_acc_yc=float(np.mean(D["yc_p"])),
               pair_acc_rn=float(np.mean(D["rn_p"])), pair_acc_y2c=float(np.mean(D["y2c_p"])), pair_acc_y6c=float(np.mean(D["y6c_p"])),
               minutes=(time.time() - t0) / 60)
    P0_FILE.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    say(f"\n== P0 판정 입력 (design 5장, 실행 전 고정. 판정은 S2)")
    say(f"  P0-sel fable 4쌍 × 2시드 평균 쌍 AUC: YF2 {sel2:.4f}, YF6 {sel6:.4f} → 고른 판 {fable}")
    say(f"  (참고) 6쌍 · 2시드 평균 쌍 AUC Δ: YF2 − C {out['yf2_c']:+.4f} ({out['yf2_c']:+.6f}), YF6 − C {out['yf6_c']:+.4f} ({out['yf6_c']:+.6f}) | "
        f"짝 정확도 Δ YF2 − C {out['pair_acc_y2c']:+.4f}, YF6 − C {out['pair_acc_y6c']:+.4f}")
    say(f"  P0-a 6쌍 · 2시드 평균 쌍 AUC Δ(Y* − C) (Y* = Y{fable}) {p0a_v:+.4f} ({p0a_v:+.6f}) > 0 -> {tf(p0a)}")
    say(f"  P0-b 6쌍 · 2시드 평균 쌍 AUC Δ(R − N) {p0b_v:+.4f} ({p0b_v:+.6f}) > 0 -> {tf(p0b)}")
    say(f"  (참고) 평균 짝 정확도 Δ(Y* − C) {out['pair_acc_yc']:+.4f}, Δ(R − N) {out['pair_acc_rn']:+.4f}")
    say(f"  P0-a 그리고 P0-b -> {tf(p0_ab)}")
    if p0_ab:
        say("  P0-c (5.1, 블렌드 SK 방향 점검 fold 0)와 최종 P0 = P0-a 그리고 P0-b 그리고 P0-c: 다음 단계 (logs/h11_p0c.log '== P0 판정 입력 (최종)')")
    else:
        say("  P0-c: 하지 않음 (P0-a·P0-b 중 거짓) | 최종 P0 = P0-a 그리고 P0-b 그리고 P0-c -> 거짓")
    say(f"저장: {rel(P0_FILE)} | {(time.time() - t0) / 60:.1f}분")
    say("### H11 P0 끝")


def fable_variant():
    if not P0_FILE.exists():
        say(f"{FAIL}: {rel(P0_FILE)} 없음 (fable 판을 모름; p0를 먼저 돌려야 함)"); sys.exit(2)
    fv = json.loads(P0_FILE.read_text()).get("fable_variant")
    if fv not in ("F2", "F6"):
        say(f"{FAIL}: {rel(P0_FILE)}에 fable_variant 없음 ({fv})"); sys.exit(2)
    return fv


# ------------------------------------------------------------------ prepare (설계 3장 1·2번, 4장)
def set_out(g):
    pool_oof.OUT = OUT / g
    pool_oof.OUT.mkdir(parents=True, exist_ok=True)


def cmd_prepare(g):
    assert g in GROUPS
    seed, kind = GROUPS[g]
    fab = fable_variant()
    setup_input()
    set_out(g)
    cache = pool_oof.OUT / f"cache_n{N}"
    if (cache / "meta.json").exists():
        cf = json.loads((cache / "meta.json").read_text()).get("fable_variant")
        if cf != fab:
            say(f"{FAIL}: prepare {g} 캐시의 fable 판 {cf} ≠ p0.json {fab} ({rel(cache)})"); sys.exit(2)
        say(f"prepare {g}: 이미 있음 ({rel(cache)}, fable 판 {cf} = p0.json) → 건너뜀"); return
    try:
        ex = extra_rows(kind, fab, seed)
    except FileNotFoundError as e:
        say(f"prepare {g}: 입력 조건이 안 맞아 건너뜀 ({e}) — 설계 4장: YQ0만 빼고 진행")
        sys.exit(4)
    mode, extra = nb_extra(ex)
    add_rows = ex[-1]
    # 기본 캐시 meta는 YQ(3개 라벨 행 수)에만 씁니다. out/v11_H3/A1/cache_n5000이 2026-12-03 05:28에 지워져 Y1은 읽지 않습니다.
    n_q = len(ex[1]) if mode == "yq" else 0
    if mode == "yq":
        meta_c = json.loads((CACHES[BASE_OF[g]] / "meta.json").read_text())
        n_base_q = sum(meta_c["counts"][L2I[l]] for l in Q3)
    else:
        n_base_q = 0
    rows_est = R0_EXPECT - n_base_q + n_q + len(add_rows)
    above = [(r, gb) for r, gb in pool_oof.PREP_MEASURED if r >= rows_est]
    need = above[0][1] + 0.5 if above else pool_oof.PREP_MEASURED[-1][1] + (rows_est - pool_oof.PREP_MEASURED[-1][0]) * pool_oof.PREP_KB_PER_ROW / 2**20
    avail = pool_oof.require_memory(need, f"prepare {g} (약 {rows_est:,}행)", wait_min=START_WAIT_MIN)
    say(f"prepare {g}: 시드 {seed}, 표본 {kind}, fable 판 {fab} (p0.json) | 기본 표본 {R0_EXPECT:,}행"
        + (f"에서 3개 라벨 {n_base_q:,}행을 빼고 Q0 3개 라벨 {n_q:,}행" if mode == "yq" else "")
        + f" + 추가 행 {len(add_rows):,}행 → {rows_est:,}행, 예상 최대 메모리 {need:.1f}GB, 남은 메모리 {avail:.1f}GB")
    peak, t0 = pool_oof.PeakMemory(), time.time()
    G = pool_oof.run_notebook([pool_oof.nb_cell("import gc, glob"), pool_oof.nb_cell("COMP = locate_competition_dir()"), ngram_cell(seed, mode)],
                              {"ngram_pool_per_label": N}, extra)
    ng, Xp, Xt = G["ng_pool"], G["X_pool"], G["X_train"]
    assert Xp.dtype == np.float32 and Xp.indices.dtype == np.int32 and G["LABELS"] == LABELS
    assert len(ng) == rows_est and same_rows(ng.iloc[len(ng) - len(add_rows):], add_rows)
    if mode == "yq":
        assert same_rows(ng.iloc[len(ng) - len(add_rows) - n_q:len(ng) - len(add_rows)], ex[1])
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
    meta = dict(n=N, rows=int(len(ng)), R0=R0_EXPECT, n_add=int(len(add_rows)), n_q=int(n_q), kind=kind, seed=seed, fable_variant=fab,
                n_by_target={l: int(counts[L2I[l]]) for l in TARGETS},
                nnz_pool=int(Xp.nnz), nnz_train=int(Xt.nnz), n_features=int(Xp.shape[1]), counts=counts.tolist(),
                match_weight_mean=float(mw.mean()), match_weight_median=float(np.median(mw)),
                match_weight_by_label=[float(mw[G["y_pool"] == k].mean()) for k in range(K)],
                drift_auc=auc, drift_label_dist_mean=dist_mean, drift_label_dist_max=dist_max,
                prepare_min=(time.time() - t0) / 60, prepare_peak_anon_gb=peak.anon, add_file=str(ADD_FILE))
    (cache / "meta.json").write_text(json.dumps(meta, indent=1))
    say(f"prepare {g}: 풀 표본 {meta['rows']:,}행 (추가 {meta['n_add']:,}, 라벨별 {meta['counts']}), 특성 {meta['n_features']:,}개, "
        f"풀 행렬 nnz {meta['nnz_pool'] / 1e6:.0f}M | match_weight 평균 {meta['match_weight_mean']:.3f} | train 대 표본 AUC {auc:.3f}, "
        f"라벨 평균 거리 {dist_mean:.3f} (최대 {dist_max:.3f}) | {meta['prepare_min']:.1f}분, 최대 메모리 {peak.anon:.1f}GB")


# ------------------------------------------------------------------ fit (설계 3장 3·4번, 4장)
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


def cmd_fold0():
    """설계 5.1 P0-c 입력: P0-sel 판 Y0 캐시로 fold 0만 fit (fit_bal(cache, R0, only_folds=[0]), R5와 같은 경로).
    결과는 FOLD0_FILE(본 OOF 파일과 따로). 본 실행의 fit Y0는 5 fold 전부 새로 돌립니다."""
    setup_input()
    d = json.loads(P0_FILE.read_text()) if P0_FILE.exists() else {}
    if d.get("p0_ab") is not True:
        say(f"{FAIL}: fold0 — p0.json의 P0-a·P0-b가 참이 아님 ({d.get('p0_ab')})"); sys.exit(2)
    fab = fable_variant()
    cache = CACHES["Y0"]
    if not (cache / "meta.json").exists():
        say(f"{FAIL}: fold0 (Y0 prepare 결과 없음 {rel(cache)})"); sys.exit(2)
    meta = json.loads((cache / "meta.json").read_text())
    if meta.get("fable_variant") != fab:
        say(f"{FAIL}: fold0 Y0 캐시의 fable 판 {meta.get('fable_variant')} ≠ p0.json {fab}"); sys.exit(2)
    if FOLD0_FILE.exists():
        say(f"fold0: 이미 있음 ({rel(FOLD0_FILE)})"); return
    oof, info = fit_bal(cache, meta["R0"], only_folds=[0])
    b = np.asarray(info["G"]["cv_folds"][0][1])
    y = info["G"]["y"]
    ba0 = info["G"]["balanced_accuracy_score"](y[b], oof[b].argmax(1))
    ref = np.load(C0_OOF)["oof_ng"]
    ba_c0 = info["G"]["balanced_accuracy_score"](y[b], ref[b].argmax(1))
    np.savez_compressed(FOLD0_FILE, oof_ng=oof, fold=0, fold_rows=b, rows=meta["rows"], R0=meta["R0"], fable_variant=fab,
                        fit_min=info["fold_min"][0], n_iter=info["n_iter"][0], peak_anon_gb=info["peak_anon_gb"])
    say(f"fold0 Y0 (fable 판 {fab}, 풀 {meta['rows']:,}행): fold 0 {len(b)}행 n-gram 단독 BA {ba0:.4f} (C0 같은 행 {ba_c0:.4f}, Δ {ba0 - ba_c0:+.4f}) | "
        f"{info['fold_min'][0]:.1f}분, 반복 수 {info['n_iter'][0]}, 최대 메모리 {info['peak_anon_gb']:.1f}GB")
    say(f"저장: {rel(FOLD0_FILE)} (oof_ng는 fold 0 행만 채움, 나머지 0)")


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
    fab = fable_variant()
    if meta.get("fable_variant") != fab:
        say(f"{FAIL}: fit {g} 캐시의 fable 판 {meta.get('fable_variant')} ≠ p0.json {fab}"); sys.exit(2)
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
    oth = [v for l, v in rw.items() if l not in TARGETS]
    say(f"fit {g} n5000_bal: n-gram OOF BA {ba:.4f} (fold별 {folds}) | 행 가중치 " + ", ".join(f"{l} {rw[l]:.4f}" for l in TARGETS)
        + f", 다른 라벨 {min(oth):.4f}~{max(oth):.4f} | 라벨별 가중치 합 {sums.min():.2f}~{sums.max():.2f}, 전체 {w.sum():.1f} | train 가중치 몫 {train_share:.3f} | "
        f"liblinear 반복 수 {info['n_iter']} | fold별 {[round(m, 1) for m in info['fold_min']]}분, 합 {sum(info['fold_min']):.1f}분, "
        f"전체 {info['total_min']:.1f}분, 최대 메모리 {info['peak_anon_gb']:.1f}GB")
    say(f"저장: {rel(dest)}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "add":
        cmd_add()
    elif cmd == "check":
        cmd_check()
    elif cmd == "repro":
        cmd_repro()
    elif cmd == "p0":
        cmd_p0()
    elif cmd == "prepare":
        cmd_prepare(args[0])
    elif cmd == "fit":
        cmd_fit(args[0])
    elif cmd == "fold0":
        cmd_fold0()
    else:
        sys.exit(f"알 수 없는 명령 {cmd}")
