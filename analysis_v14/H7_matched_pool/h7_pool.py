"""실험 14-H7: n-gram 풀 표본의 목표 5개 라벨을 같은 프롬프트 짝 우선으로 뽑기 (+ S5 NIM glm-5.3-flash 행) (design.md 2~5장). CPU만 씁니다.

analysis_v14/H3_kimi_pool/h3k_pool.py를 복사해 바꿨습니다(cmd_kimi → cmd_cand, draw(seed, kind), target_rows, cmd_p0, 군 이름).
analysis_pool/pool_oof.py, analysis_v11/H3_pool1125/h3_pool.py, analysis_corpus/common.py, analysis_v12/AUG_pairs/eval_generated.py는
고치지 않고 import해서 씁니다.
  - pool_oof.OUT을 out/v14/H7/<군>/으로 바꿉니다(캐시 out/v14/H7/<군>/cache_n5000/, OOF out/v14/H7/<군>/ngram_oof_n5000_bal.npz).
  - 입력 폴더: out/v14/H7/input_1118/ (대회 데이터 폴더와 11/18 판 풀 파일의 심볼릭 링크, md5 확인).
  - prepare: n-gram 셀의 `ng_pool = sample_pool(CFG["ngram_pool_per_label"])` 한 줄을
        ng_pool = sample_pool(CFG["ngram_pool_per_label"], seed=<s>)
        ng_pool = pd.concat([ng_pool[~ng_pool.model.isin(TARGETS)], TARGET_ROWS], ignore_index=True)
    로 바꿉니다(설계 3.1-1·2: 표본 뒤에 바꿈). TARGET_ROWS(text, model, match_weight)는 run_notebook의 extra로 넣습니다.
  - fit: w_pool 한 줄만 설계 3.1-4 식 (R0 / 18 / counts)[y_pool], R0 = 88,107로 바꿉니다 (H3과 같음).

추출 (설계 3장, 실험 전 고정):
  후보 (2.1, 보완 0abf543): S5 저충실도·누수 제외 + glm-5.3 gen_reasoning == "low" 제외 + match_weight > 0 (+ NIM, 2.2).
  M (3.2): 묶음 G1 = {fable, glm-5.3, glm-5.3-flash}, G2 = {gemini-3.7, gemini-3.8}. rng = default_rng(1000 + s) 하나를
     G1 → G2 순서로 씁니다. 묶음마다 층 k = |G| → 1의 프롬프트(키 순으로 정렬한 뒤)를 rng.permutation으로 한 번 섞고(층 순서 k 내림차순),
     라벨 순서(2.1 표 순서)대로: NIM 행(0층, glm-5.3-flash만) 전부 → 위 층부터 회차마다 프롬프트당 한 행(match_weight 비례,
     같은 rng; 남은 행이 하나면 rng 없이 그 행) → n_l에 닿으면 멈춤. 빈 prompt_canon 행은 행마다 따로인 키(k = 1).
  Q (3.3): rng = default_rng(2000 + s) 하나를 라벨 순서대로: NIM 행 전부 → 나머지 n_l − (NIM 수)를 풀 후보에서
     rng.choice(len, k, replace=False, p=w/w.sum()) (sample_pool 방식).
  n_l = min(5,000, 후보 수) (glm-5.3-flash 후보는 + NIM 행).

군: C0 = 시드 0 v11 (기존 out/pool, 읽기만), C1 = 시드 1 v11 (기존 out/v11_H3/A1, 읽기만),
    M0 = 시드 0 + M(s=0), M1 = 시드 1 + M(s=1), Q0 = 시드 0 + Q(s=0) (음성 대조). P0에는 Q1(시드 1 + Q(s=1)) 표본도 씁니다(fit 없음).

사용법 (저장소 루트에서, 하위 명령마다 따로 프로세스):
  python -I -W ignore analysis_v14/H7_matched_pool/h7_pool.py cand          설계 2장 → out/v14/H7/cand.parquet, nim_rows.parquet, D1 (expq만)
  python -I -W ignore analysis_v14/H7_matched_pool/h7_pool.py check         설계 4.1 R0·R2·R3·R4 + 결정성 + D1 (벡터화 없음, expq만)
  python -I -W ignore analysis_v14/H7_matched_pool/h7_pool.py repro         설계 4.1 R5: C0 캐시로 fold 0만 새 fit 코드 (expq만)
  python -I -W ignore analysis_v14/H7_matched_pool/h7_pool.py p0            설계 5장 P0 (binary_transfer 24회, expq만)
  python -I -W ignore analysis_v14/H7_matched_pool/h7_pool.py prepare M0    (M0 | M1 | Q0, expq만)
  python -I -W ignore analysis_v14/H7_matched_pool/h7_pool.py fit M0        (M0 | M1 | Q0, expq만)

대회 지문 원문은 출력하지 않습니다.
"""
import ast, gc, hashlib, json, os, re, sys, time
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

OUT = ROOT / "out" / "v14" / "H7"
INPUT = OUT / "input_1118"
SAMPLES = OUT / "samples"
N = 5000
K = len(LABELS)
TARGETS = ["claude-fable-5", "glm-5.3", "glm-5.3-flash", "gemini-3.7-flash", "gemini-3.8-flash"]  # 2.1 표 순서
BUNDLES = [["claude-fable-5", "glm-5.3", "glm-5.3-flash"], ["gemini-3.7-flash", "gemini-3.8-flash"]]
FLASH = "glm-5.3-flash"
P0_PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3"),
            ("claude-fable-5", "glm-5.3-flash")]
POOL_SRC = ROOT / "data" / "open-pool" / "ntl_open_pool.parquet"
POOL_MD5, POOL_ROWS = "10d1c13b5a9f9a8c3c2cf64a1d4508b8", 231_036
TRAIN_CSV = ROOT / "data" / "name-that-llm" / "train.csv"
NIM_DIR = ROOT / "data" / "aug_pairs" / "gen_glm-5_3-flash"
NIM_FILES = {"nim_v14clean": NIM_DIR / "nim_glm53flash_v14_clean.parquet", "nim_v12clean": NIM_DIR / "nim_glm53flash_v12_clean.parquet"}
S5_JOB = "s5_v14_nim_eval"
CPU_QUEUE = ROOT / "out" / "orchestration" / "cpu_queue.md"
S5_BUILD = ROOT / "analysis_v14" / "AUG_pairs" / "build_matched_pairs_v14.py"
CAND = OUT / "cand.parquet"
NIM_ROWS = OUT / "nim_rows.parquet"
POOL_TAG = "pool1118"
GROUPS = {"M0": (0, "M"), "M1": (1, "M"), "Q0": (0, "Q")}
DRAWN = {"M0": (0, "M"), "M1": (1, "M"), "Q0": (0, "Q"), "Q1": (1, "Q")}  # check가 표본을 뽑는 군 (Q1은 P0용)
BASE_OF = {"M0": "C0", "M1": "C1", "Q0": "C0"}
CACHES = {"C0": ROOT / "out/pool/cache_n5000", "C1": ROOT / "out/v11_H3/A1/cache_n5000",
          "M0": OUT / "M0" / "cache_n5000", "M1": OUT / "M1" / "cache_n5000", "Q0": OUT / "Q0" / "cache_n5000"}
C0_OOF = ROOT / "out" / "pool" / "ngram_oof_n5000_bal.npz"
R0_EXPECT = 88_107
OLD_PICK = 'ng_pool = sample_pool(CFG["ngram_pool_per_label"])'
V11_NB = ROOT / "name_that_llm_v11.ipynb"
FAIL = "### H7 실패"
START_WAIT_MIN, FOLD_WAIT_MIN = 120, 30

# 설계 2.1: S5 정제 규칙 (analysis_v14/AUG_pairs/build_matched_pairs_v14.py LOW_FID_BY_MODEL 그대로 옮김, check에서 원본과 같은지 확인)
LOW_FID_BY_MODEL = {
    "gemini-3.7-flash": {"prvsiyan/prvsiyans-extended-name-that-llm-dataset"},
    "gemini-3.8-flash": {"adurey/ntl-proxy-gen-20261031", "bingli283/ntl-gen-pilot-v1", "kilupy/ntl-18-model-corpus"},
    "glm-5.3": {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"},
    "glm-5.3-flash": {"kilupy/ntl-18-model-corpus", "hansamaqht/name-that-llm-glm-extra"},
    "claude-fable-5": {"bingli283/ntl-gen-pilot-v1"},
    "gpt-5.5": {"kilupy/ntl-18-model-corpus"},
    "kimi-k3": {"kilupy/ntl-18-model-corpus"},
}
TAU_SIM, TAU_COS = 0.1840, 0.30
LEAK_COLS = ["max_sim_train_prompt", "max_cos_train", "flag_near_train_prompt", "flag_train_prompt_regen"]
# 설계 2.1 보완 (S2 2026-12-03, 커밋 0abf543, 실행 전): glm-5.3 gen_reasoning == "low" 행도 후보에서 뺌 (M·Q 같은 후보)
LOW_REASON = {"glm-5.3": "low"}
# 설계 2.1 표 (설계 전 직접 셈, train 정규화 중복 제외 전): 노트북 필터 전, 저충실도, 누수, 정제 후
DESIGN_COUNTS = {"claude-fable-5": (12773, 48, 954, 11781), "glm-5.3": (12450, 503, 783, 11204), "glm-5.3-flash": (12745, 511, 825, 11463),
                 "gemini-3.7-flash": (3541, 266, 115, 3162), "gemini-3.8-flash": (23542, 772, 1319, 21519)}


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
    """out/v14/H7/input_1118/을 만들고(심볼릭 링크) NTL_INPUT을 그 폴더로 둡니다. 풀 파일이 하나이고 md5가 맞는지 확인합니다."""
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


# ------------------------------------------------------------------ 후보 (설계 2장)
def load_pool18(train, cols):
    """노트북 데이터 셀과 같은 필터: 라벨 18개, train과 정규화 텍스트가 같은 지문 제외. (필터 전 표, 필터 뒤 표)."""
    assert md5(POOL_SRC) == POOL_MD5
    raw = pd.read_parquet(POOL_SRC, columns=list(cols))
    assert len(raw) == POOL_ROWS
    pool = raw[raw.model.isin(LABELS)].reset_index(drop=True)
    pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)
    return raw, pool


def lowfid_mask(df):
    bad = np.zeros(len(df), dtype=bool)
    for m, srcs in LOW_FID_BY_MODEL.items():
        bad |= ((df["model"] == m) & df["source_dataset"].isin(srcs)).to_numpy()
    return bad


def lowreason_mask(df):
    """설계 2.1 보완: glm-5.3 중 gen_reasoning == "low"인 행."""
    bad = np.zeros(len(df), dtype=bool)
    for m, r in LOW_REASON.items():
        bad |= ((df["model"] == m) & (df["gen_reasoning"] == r)).to_numpy()
    return bad


def leak_ok_mask(df):
    """build_matched_pairs_v14.py의 leak_ok 식 그대로 (결측은 0·거짓)."""
    return ((df["max_sim_train_prompt"].fillna(0.0) < TAU_SIM)
            & (df["max_cos_train"].fillna(0.0) < TAU_COS)
            & (~df["flag_near_train_prompt"].fillna(False).astype(bool))
            & (~df["flag_train_prompt_regen"].fillna(False).astype(bool))).to_numpy()


def s5_job_status():
    """cpu_queue.md에서 S5 작업 s5_v14_nim_eval 줄의 상태 (없으면 None)."""
    if not CPU_QUEUE.exists():
        return None, None
    for line in CPU_QUEUE.read_text(encoding="utf-8").splitlines():
        if f"| {S5_JOB} |" in line:
            m = re.search(r"\| (queued|running|done|failed|cancelled|timeout) \|", line)
            return (m.group(1) if m else "?"), line
    return None, None


def check_lowfid_copy():
    """LOW_FID_BY_MODEL이 S5 원본(build_matched_pairs_v14.py)과 같은지 (원본은 import하지 않고 ast로 읽음)."""
    tree = ast.parse(S5_BUILD.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "LOW_FID_BY_MODEL" for t in node.targets):
            orig = ast.literal_eval(node.value)
            return orig == LOW_FID_BY_MODEL
    return False


def cmd_cand():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    same_rule = check_lowfid_copy()
    say(f"S5 정제 규칙 LOW_FID_BY_MODEL이 {rel(S5_BUILD)} 원본과 같음: {same_rule} | 누수 규칙: max_sim_train_prompt < {TAU_SIM}, "
        f"max_cos_train < {TAU_COS}, flag_near_train_prompt·flag_train_prompt_regen 거짓 (결측은 0·거짓)")
    train = pd.read_csv(TRAIN_CSV)
    train["text"] = train["text"].astype(str)
    tr_norm = set(train.text.map(norm))
    raw, pool18 = load_pool18(train, ["id", "text", "model", "match_weight", "prompt_canon", "source_dataset", "gen_reasoning", *LEAK_COLS])
    say(f"train {len(train):,}행 | 11/18 판 풀 {POOL_ROWS:,}행 → 노트북 필터(라벨 18개, train 정규화 중복 제외) {len(pool18):,}행")
    assert pool18["id"].is_unique, "풀 id가 유일하지 않음"

    say("\nD1: 목표 라벨 후보·정제 단계별 행 수")
    say("| 라벨 | 노트북 필터 전 | 저충실도 | 누수 | 둘 중 하나 | 정제 후 (필터 전 기준, low 제외 전) | 설계 2.1 표 (전/저/누/후) | 같음 | "
        "glm-5.3 low (필터 전) | 노트북 필터 뒤 | + 정제 (저충실도·누수·low) | + match_weight > 0 (후보) | colajia |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    rawt = raw[raw.model.isin(TARGETS)].reset_index(drop=True)
    rb, rl, rr = lowfid_mask(rawt), ~leak_ok_mask(rawt), lowreason_mask(rawt)
    pt = pool18[pool18.model.isin(TARGETS)].reset_index(drop=True)
    pb, pl, pr = lowfid_mask(pt), ~leak_ok_mask(pt), lowreason_mask(pt)
    keep = ~pb & ~pl & ~pr & (pt.match_weight.fillna(0).to_numpy(dtype=float) > 0)
    cand_pool = pt[keep].copy()
    d1 = {}
    all_same = True
    for l in TARGETS:
        mr, mp = (rawt.model == l).to_numpy(), (pt.model == l).to_numpy()
        n_raw, n_b, n_l_, n_any = int(mr.sum()), int((mr & rb).sum()), int((mr & rl).sum()), int((mr & (rb | rl)).sum())
        clean_raw = n_raw - n_any
        n_nb = int(mp.sum())
        n_clean = int((mp & ~pb & ~pl & ~pr).sum())
        n_low = int((mr & rr).sum())
        n_cand = int((mp & keep).sum())
        n_cola = int(cand_pool.source_dataset[cand_pool.model == l].fillna("").str.contains("colajia", case=False).sum())
        same = (n_raw, n_b, n_l_, clean_raw) == DESIGN_COUNTS[l]
        all_same &= same
        d1[l] = dict(raw=n_raw, lowfid=n_b, leak=n_l_, removed=n_any, clean_raw=clean_raw, low_reason=n_low, nb_filter=n_nb, nb_clean=n_clean,
                     cand_pool=n_cand, colajia=n_cola)
        say(f"| {l} | {n_raw:,} | {n_b:,} | {n_l_:,} | {n_any:,} | {clean_raw:,} | {'/'.join(f'{x:,}' for x in DESIGN_COUNTS[l])} | {same} | "
            f"{n_low:,} | {n_nb:,} | {n_clean:,} | {n_cand:,} | {n_cola} |")
    say(f"설계 2.1 표(설계 전 셈, low 제외 전)와 단계별 행 수가 모두 같음: {all_same} (기록) | glm-5.3 gen_reasoning == 'low' (노트북 필터 전) "
        f"{int(((rawt.model == 'glm-5.3').to_numpy() & rr).sum()):,}행 (설계 보완 1,933)")

    # NIM (설계 2.2)
    st, line = s5_job_status()
    if NIM_FILES["nim_v14clean"].exists() and st != "failed":
        src = "nim_v14clean"
    else:
        src = "nim_v12clean"
    say(f"\nNIM 파일 선택: S5 작업 {S5_JOB} 상태 {st} | 1순위 {rel(NIM_FILES['nim_v14clean'])} 있음 {NIM_FILES['nim_v14clean'].exists()} → "
        f"**{src}** ({rel(NIM_FILES[src])}, md5 {md5(NIM_FILES[src])})")
    nim = pd.read_parquet(NIM_FILES[src])
    n_file = len(nim)
    nim = nim[nim.pass_f6_prop70.astype(bool)].reset_index(drop=True)
    say(f"  파일 {n_file:,}행 → pass_f6_prop70 == True {len(nim):,}행 (model {nim.model.value_counts().to_dict()})")
    nim["text"] = nim["text"].fillna("").astype(str)
    nn = nim.text.map(norm)
    pool_norm = set(pool18.text.map(norm))
    flags = {
        "format_ok 거짓": ~nim.format_ok.astype(bool).to_numpy(),
        "빈 텍스트": (nim.text.str.strip() == "").to_numpy(),
        f"sim_train_prompt ≥ {TAU_SIM}": ~(nim.sim_train_prompt.fillna(0.0) < TAU_SIM).to_numpy(),
        f"max_cos_train ≥ {TAU_COS}": ~(nim.max_cos_train.fillna(0.0) < TAU_COS).to_numpy(),
        "train 정규화 중복": nn.isin(tr_norm).to_numpy(),
        "11/18 풀(필터 뒤) 정규화 중복": nn.isin(pool_norm).to_numpy(),
        "NIM 안 정규화 중복": nn.duplicated(keep="first").to_numpy(),
        "model ≠ glm-5.3-flash": (nim.model != FLASH).to_numpy(),
    }
    bad = np.zeros(len(nim), dtype=bool)
    for k_, v in flags.items():
        say(f"  추가 점검 {k_}: {int(v.sum())}행")
        bad |= v
    nim = nim[~bad].reset_index(drop=True)
    say(f"  추가 점검으로 뺀 행 {int(bad.sum())} (기대 0) → NIM 행 {len(nim):,}")
    nim_rows = pd.DataFrame({"text": nim.text.values, "model": FLASH, "prompt_canon": nim.prompt_canon.fillna("").astype(str).values,
                             "source": src, "src_id": nim["id"].astype(str).values})
    nim_rows["n_words"] = nim_rows.text.str.split().str.len().astype(np.int64)
    nim_rows["sha1"] = nim_rows.text.map(lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest())
    nim_rows.to_parquet(NIM_ROWS, index=False)

    cand = pd.concat([
        pd.DataFrame({"id": cand_pool["id"].astype(str).values, "text": cand_pool.text.values, "model": cand_pool.model.values,
                      "prompt_canon": cand_pool.prompt_canon.fillna("").astype(str).values,
                      "source_dataset": cand_pool.source_dataset.fillna("").astype(str).values,
                      "match_weight": cand_pool.match_weight.to_numpy(dtype=float), "source": POOL_TAG}),
        pd.DataFrame({"id": ("nim:" + nim_rows.src_id).values, "text": nim_rows.text.values, "model": FLASH, "prompt_canon": nim_rows.prompt_canon.values,
                      "source_dataset": "nvidia_nim_" + src.removeprefix("nim_").removesuffix("clean"), "match_weight": 1.0, "source": src}),
    ], ignore_index=True)
    # 라벨 순서(2.1 표) → 풀 행(풀 순서) → NIM 행
    cand["_o"] = cand.model.map({l: i for i, l in enumerate(TARGETS)})
    cand = cand.iloc[np.lexsort((np.arange(len(cand)), cand["_o"].to_numpy()))].drop(columns="_o").reset_index(drop=True)
    assert cand["id"].is_unique
    cand.to_parquet(CAND, index=False)

    say("\nD1: 후보 (풀 정제 뒤 + NIM) | n_l = min(5,000, 후보 수) | 빈 prompt_canon 행 | 프롬프트 수 | 텍스트 통계")
    n_l = {}
    for l in TARGETS:
        c = cand[cand.model == l]
        n_l[l] = min(N, len(c))
        say(f"  {l:18s} 후보 {len(c):,} (풀 {int((c.source == POOL_TAG).sum()):,} + NIM {int((c.source != POOL_TAG).sum()):,}) | n_l {n_l[l]:,} | "
            f"빈 prompt_canon {int((c.prompt_canon == '').sum()):,} | 프롬프트 {c.prompt_canon[c.prompt_canon != ''].nunique():,} | {text_stats(c.text)}")
    say(f"  (참고) NIM 행: {text_stats(nim_rows.text)}")
    # 같은 프롬프트 수 (설계 2.1 끝: 정제 후, train 중복 제외 전 셈 4,312 / 7,546 / 2,946)
    for G in BUNDLES:
        sub = cand[cand.model.isin(G) & (cand.prompt_canon != "")]
        k = sub.groupby("prompt_canon").model.nunique()
        sub_p = sub[sub.source == POOL_TAG]
        kp = sub_p.groupby("prompt_canon").model.nunique()
        say(f"  묶음 {G}: 프롬프트별 라벨 수 k 분포 (NIM 포함) " + ", ".join(f"k={j} {int((k == j).sum()):,}" for j in range(len(G), 0, -1))
            + " | (풀만) " + ", ".join(f"k={j} {int((kp == j).sum()):,}" for j in range(len(G), 0, -1))
            + (f" | 둘 이상 {int((k >= 2).sum()):,}" if len(G) > 2 else ""))
    nim_p = set(nim_rows.prompt_canon) - {""}
    for l in ("claude-fable-5", "glm-5.3", FLASH):
        pl_ = set(cand.prompt_canon[(cand.model == l) & (cand.source == POOL_TAG)]) - {""}
        say(f"  NIM 프롬프트 {len(nim_p):,}개 중 {l} 풀 후보 프롬프트와 겹치는 수 {len(nim_p & pl_):,}")
    (OUT / "cand.json").write_text(json.dumps(dict(d1=d1, design_counts_same=all_same, lowfid_rule_same=same_rule, nim_source=src,
                                                   nim_file=str(rel(NIM_FILES[src])), nim_md5=md5(NIM_FILES[src]), s5_status=st,
                                                   nim_file_rows=n_file, nim_rows=len(nim_rows), nim_dropped=int(bad.sum()),
                                                   nim_flags={k_: int(v.sum()) for k_, v in flags.items()}, n_l=n_l,
                                                   cand_rows=len(cand)), indent=1, ensure_ascii=False))
    ok = same_rule and int(bad.sum()) == 0 and all(d1[l]["colajia"] == 0 for l in TARGETS)
    say(f"\n저장: {rel(CAND)} ({len(cand):,}행), {rel(NIM_ROWS)} ({len(nim_rows):,}행, {src}), cand.json | {(time.time() - t0) / 60:.1f}분")
    if not same_rule:
        say(f"{FAIL}: 정제 규칙이 S5 원본과 다름"); sys.exit(2)
    if not ok:
        say(f"(주의) NIM 추가 점검에서 뺀 행 {int(bad.sum())} 또는 colajia 행이 있음 — 기록하고 계속")
    say("### H7 cand 끝")


# ------------------------------------------------------------------ 추출 (설계 3장)
def load_cand():
    c = pd.read_parquet(CAND)
    assert list(c.model.drop_duplicates()) == TARGETS
    return c


def n_target(cand):
    return {l: min(N, int((cand.model == l).sum())) for l in TARGETS}


def prompt_keys(df):
    """빈 prompt_canon 행은 행마다 따로인 키 (k = 1)."""
    p = df.prompt_canon.astype(str).to_numpy()
    ids = df["id"].astype(str).to_numpy()
    return np.where(p == "", np.char.add("\x00row:", ids.astype(str)), p).astype(object)


def draw_m(cand, s):
    """설계 3.2. 반환: 뽑힌 행(라벨 순서, 라벨 안 뽑힌 순서), 열 + layer(0 = NIM, k = 층)."""
    rng = np.random.default_rng(1000 + s)
    nl = n_target(cand)
    out = []
    for G in BUNDLES:
        sub = cand[cand.model.isin(G)]
        key = pd.Series(prompt_keys(sub), index=sub.index)
        kk = sub.groupby(key.values).model.nunique()
        layers = {}
        for k in range(len(G), 0, -1):
            ps = np.sort(kk.index[kk.values == k].to_numpy().astype(str))
            layers[k] = ps[rng.permutation(len(ps))]
        for l in G:
            rows_l = sub[sub.model == l]
            nim_idx = rows_l.index[rows_l.source != POOL_TAG].to_numpy()
            picked, layer_of = list(nim_idx[: nl[l]]), [0] * min(len(nim_idx), nl[l])
            pool_l = rows_l[rows_l.source == POOL_TAG]
            byp = {}
            for idx, kv, w in zip(pool_l.index.to_numpy(), key[pool_l.index].to_numpy(), pool_l.match_weight.to_numpy(dtype=float)):
                byp.setdefault(kv, ([], []))
                byp[kv][0].append(idx)
                byp[kv][1].append(w)
            for k in range(len(G), 0, -1):
                if len(picked) >= nl[l]:
                    break
                ps = [p for p in layers[k] if p in byp]
                while len(picked) < nl[l]:
                    live = [p for p in ps if byp[p][0]]
                    if not live:
                        break
                    for p in live:
                        ix, ws = byp[p]
                        if len(ix) == 1:
                            j = 0
                        else:
                            w = np.asarray(ws, dtype=float)
                            j = int(rng.choice(len(ix), p=w / w.sum()))
                        picked.append(ix.pop(j)); ws.pop(j); layer_of.append(k)
                        if len(picked) >= nl[l]:
                            break
            assert len(picked) == nl[l], (l, len(picked), nl[l])
            o = cand.loc[picked].copy()
            o["layer"] = layer_of
            out.append(o)
    res = pd.concat(out)
    res["_o"] = res.model.map({l: i for i, l in enumerate(TARGETS)})
    res = res.iloc[np.argsort(res["_o"].to_numpy(), kind="stable")].drop(columns="_o").reset_index(drop=True)
    return res


def draw_q(cand, s):
    """설계 3.3. NIM 행 전부 + 나머지는 풀 후보에서 match_weight 비례 비복원 무작위 (sample_pool 방식), rng default_rng(2000 + s)."""
    rng = np.random.default_rng(2000 + s)
    nl = n_target(cand)
    out = []
    for l in TARGETS:
        rows_l = cand[cand.model == l]
        nim = rows_l[rows_l.source != POOL_TAG]
        pool_l = rows_l[rows_l.source == POOL_TAG]
        k = nl[l] - len(nim)
        assert k >= 0
        w = pool_l.match_weight.to_numpy(dtype=float)
        pick = pool_l.index.to_numpy()[rng.choice(len(pool_l), k, replace=False, p=w / w.sum())]
        o = cand.loc[np.concatenate([nim.index.to_numpy(), pick])].copy()
        o["layer"] = [0] * len(nim) + [-1] * k
        out.append(o)
    return pd.concat(out).reset_index(drop=True)


def target_rows(cand, s, kind):
    return draw_m(cand, s) if kind == "M" else draw_q(cand, s)


def nb_rows(tr):
    """노트북 셀에 넣는 TARGET_ROWS (text, model, match_weight)."""
    return tr[["text", "model", "match_weight"]].reset_index(drop=True)


def ngram_cell(seed, swap):
    """n-gram 셀(weight_grid 앞까지)에서 표본 추출 한 줄만 바꿉니다. swap=False면 시드만 넣은 v11 셀(점검용)."""
    src = pool_oof.nb_cell("FUNCTION_WORDS").split("weight_grid = ")[0]
    assert src.count(OLD_PICK) == 1
    new = 'ng_pool = sample_pool(CFG["ngram_pool_per_label"], seed=%d)' % int(seed)
    if swap:
        new += '\nng_pool = pd.concat([ng_pool[~ng_pool.model.isin(TARGETS)], TARGET_ROWS], ignore_index=True)'
    return src.replace(OLD_PICK, new)


def pool_weights(yp, r0):
    """설계 3.1-4: 행 가중치 = R0 / 18 / (그 라벨의 행 수). 목표 라벨을 바꾸지 않으면(R0 = len(yp)) v11 식 len(yp) / K / counts와 같습니다."""
    counts = np.bincount(yp, minlength=K)
    return (r0 / K / counts)[yp]


# ------------------------------------------------------------------ check (설계 4.1 R0·R2·R3·R4, 결정성, D1)
def nb_code_cells(path):
    nb = json.loads(Path(path).read_text())
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"] if c["cell_type"] == "code"]


def check_r0():
    """R0 (v14-H3과 같은 해석, S2 2026-12-02 msg_42386d40df4d): v11 노트북 n-gram 셀과 pool_oof.nb_cell이 읽는 v5 셀의 `def fit_svc` 앞 코드가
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


def draw(seed, rows):
    """감싼 노트북 셀(설정·데이터 셀 + n-gram 셀의 표본 뽑기까지)로 표본을 뽑습니다(벡터화 없음). rows가 None이면 v11 셀(시드만)."""
    cell = ngram_cell(seed, rows is not None)
    cut = cell.index("vectorizer = MultiViewVectorizer()")
    extra = {} if rows is None else {"TARGET_ROWS": nb_rows(rows), "TARGETS": TARGETS}
    G = pool_oof.run_notebook([pool_oof.nb_cell("import gc, glob"), pool_oof.nb_cell("COMP = locate_competition_dir()"), cell[:cut]],
                              {"ngram_pool_per_label": N}, extra)
    return G["ng_pool"]


def sel_stats(name, tr):
    """D1: 라벨별 행 수, 프롬프트 수, 빈 prompt_canon, 묶음 안 다른 라벨과 프롬프트가 겹치는 행 비율, 텍스트 통계."""
    res = {}
    for G in BUNDLES:
        sets = {l: set(tr.prompt_canon[(tr.model == l) & (tr.prompt_canon != "")]) for l in G}
        for l in G:
            t = tr[tr.model == l]
            others = set().union(*[sets[o] for o in G if o != l])
            ov = float(t.prompt_canon.isin(others).mean()) if len(t) else float("nan")
            res[l] = dict(rows=len(t), prompts=int(t.prompt_canon[t.prompt_canon != ""].nunique()), empty=int((t.prompt_canon == "").sum()),
                          overlap=ov, nim=int((t.get("source", pd.Series(POOL_TAG, index=t.index)) != POOL_TAG).sum()))
            say(f"    {name} {l:18s} 행 {len(t):,} (NIM {res[l]['nim']:,}) | 프롬프트 {res[l]['prompts']:,} | 빈 prompt_canon {res[l]['empty']:,} | "
                f"묶음 안 다른 라벨과 프롬프트가 겹치는 행 비율 {ov:.3f} | {text_stats(t.text)}")
        allp = set.intersection(*sets.values())
        res["|".join(G)] = len(allp)
        say(f"    {name} 묶음 {G}: 모든 라벨이 뽑힌 프롬프트 {len(allp):,}개")
    for a, b in P0_PAIRS:
        sa = set(tr.prompt_canon[(tr.model == a) & (tr.prompt_canon != "")])
        sb = set(tr.prompt_canon[(tr.model == b) & (tr.prompt_canon != "")])
        res[f"{a}|{b}"] = len(sa & sb)
    say(f"    {name} 목표 4쌍 공동 프롬프트 수: " + ", ".join(f"{a} · {b} {res[f'{a}|{b}']:,}" for a, b in P0_PAIRS))
    return res


def cmd_check():
    setup_input()
    SAMPLES.mkdir(parents=True, exist_ok=True)
    ok = check_r0()
    cand = load_cand()
    nl = n_target(cand)
    say(f"후보 {rel(CAND)} {len(cand):,}행, n_l {nl}")
    # 선택 행 출처 점검용: 풀 원본 플래그 (id 기준)
    flagsrc = pd.read_parquet(POOL_SRC, columns=["id", "model", "source_dataset", "gen_reasoning", *LEAK_COLS])
    flagsrc["id"] = flagsrc["id"].astype(str)
    flagsrc = flagsrc.set_index("id")
    # C 표본의 prompt_canon·id를 찾기 위한 (text, model) → (id, prompt_canon) (노트북 필터 뒤 풀, 첫 행)
    train = pd.read_csv(TRAIN_CSV)
    train["text"] = train["text"].astype(str)
    _, p18 = load_pool18(train, ["id", "text", "model", "prompt_canon", "source_dataset", "gen_reasoning", *LEAK_COLS])
    p18 = p18[p18.model.isin(TARGETS)].drop_duplicates(["text", "model"], keep="first")
    tm2 = p18.set_index(["text", "model"])
    nim_rows = pd.read_parquet(NIM_ROWS)
    nim_ids = set("nim:" + nim_rows.src_id)
    say(f"NIM 행 {len(nim_rows):,} (출처 {sorted(set(nim_rows.source))})")
    D1 = {}
    for seed, c in ((0, "C0"), (1, "C1")):
        base = draw(seed, None)
        meta = json.loads((CACHES[c] / "meta.json").read_text())
        r0 = len(base)
        yb = base.model.map(L2I).values
        say(f"\n시드 {seed}: v11 셀로 뽑은 표본 {r0:,}행 (기대 {R0_EXPECT:,}, {c} meta {meta['rows']:,}), 라벨별 {np.bincount(yb, minlength=K).tolist()}")
        ok &= r0 == R0_EXPECT == meta["rows"]
        ok &= h3_pool.check_aligned(base, CACHES[c], f"R2: 시드 {seed} v11 셀 표본 대 {c} 캐시")
        w_v11 = (len(yb) / K / np.bincount(yb, minlength=K))[yb]
        same_w = bool(np.array_equal(pool_weights(yb, r0).view(np.uint64), w_v11.view(np.uint64)))
        yp = np.load(CACHES[c] / "y_pool.npy")
        same_c = bool(np.array_equal(pool_weights(yp, meta["rows"]).view(np.uint64), ((len(yp) / K / np.bincount(yp, minlength=K))[yp]).view(np.uint64)))
        ok &= same_w and same_c
        say(f"  R4: 목표 라벨을 바꾸지 않을 때 3.1-4 식 (R0/18/counts) = v11 식 (len/18/counts) 비트 단위: 표본 {same_w}, {c} 캐시 y_pool {same_c}")
        # C 표본의 목표 라벨 행 (P0, D1)
        ct = base[base.model.isin(TARGETS)].reset_index(drop=True)
        hit = tm2.reindex(pd.MultiIndex.from_arrays([ct.text, ct.model]))
        ct["id"] = hit["id"].astype(str).values
        ct["prompt_canon"] = hit["prompt_canon"].fillna("").astype(str).values
        ct["source_dataset"] = hit["source_dataset"].fillna("").astype(str).values
        ct["source"] = POOL_TAG
        n_lf = int(lowfid_mask(hit.reset_index(drop=True).assign(model=ct.model.values)).sum())
        n_lk = int((~leak_ok_mask(hit.reset_index(drop=True))).sum())
        n_lr = int(lowreason_mask(hit.reset_index(drop=True).assign(model=ct.model.values)).sum())
        say(f"  {c} 표본 목표 라벨 행 {len(ct):,} (라벨별 {ct.model.value_counts().reindex(TARGETS).tolist()}) | 풀에서 못 찾은 행 {int(hit['id'].isna().sum())} | "
            f"(참고) 저충실도 출처 행 {n_lf:,}, 누수 행 {n_lk:,}, glm-5.3 low 행 {n_lr:,}")
        ct[["id", "text", "model", "prompt_canon", "source_dataset", "source"]].to_parquet(SAMPLES / f"{c}_target.parquet", index=False)
        say(f"  D1 {c}:")
        D1[c] = sel_stats(c, ct)
        other = base[~base.model.isin(TARGETS)].reset_index(drop=True)
        n_oth = len(other)
        drawn_here = {}
        for g, (gs, kind) in DRAWN.items():
            if gs != seed:
                continue
            t1 = time.time()
            tr = target_rows(cand, seed, kind)
            tr2 = target_rows(cand, seed, kind)
            det = bool(len(tr) == len(tr2) and (tr["id"].values == tr2["id"].values).all())
            ok &= det
            say(f"\n  {g} ({kind}, s = {seed}): 목표 행 {len(tr):,} ({time.time() - t1:.1f}초 × 2) | 결정성 (같은 s로 두 번 뽑아 id·순서 같음) {det}")
            sw = draw(seed, tr)
            head = bool(len(sw) == n_oth + len(tr) and (sw.text.values[:n_oth] == other.text.values).all()
                        and (sw.model.values[:n_oth] == other.model.values).all())
            tail = bool((sw.text.values[n_oth:] == tr.text.values).all() and (sw.model.values[n_oth:] == tr.model.values).all())
            ys = sw.model.map(L2I).values
            cnt = np.bincount(ys, minlength=K)
            want = np.bincount(yb, minlength=K)
            for l in TARGETS:
                want[L2I[l]] = nl[l]
            cnt_ok = bool((cnt == want).all())
            nim_in = set(tr["id"]) & nim_ids
            nim_all = nim_in == nim_ids
            pool_ids = [i for i in tr["id"] if not i.startswith("nim:")]
            fr = flagsrc.loc[pool_ids]
            sel_cola = int(fr.source_dataset.fillna("").str.contains("colajia", case=False).sum())
            sel_lf = int(lowfid_mask(fr.reset_index(drop=True)).sum())
            sel_lk = int((~leak_ok_mask(fr.reset_index(drop=True))).sum())
            sel_lr = int(lowreason_mask(fr.reset_index(drop=True)).sum())
            in_cand = bool(set(tr["id"]) <= set(cand["id"]))
            uniq = bool(tr["id"].is_unique)
            r3 = head and tail and cnt_ok and nim_all and sel_cola == 0 and sel_lf == 0 and sel_lk == 0 and sel_lr == 0 and in_cand and uniq
            ok &= r3
            say(f"  R3: {g} 표본 {len(sw):,}행 = 목표 밖 {n_oth:,} + 목표 {len(tr):,} | 목표 밖 13개 라벨 행이 {c} 표본의 같은 라벨 행과 같은 행·같은 상대 순서 {head} | "
                f"끝이 뽑은 목표 행 그대로 {tail} | 라벨별 행 수 = v11 (목표 5개는 n_l) {cnt_ok} | NIM 행 {len(nim_ids):,}개 전부 있음 {nim_all} | "
                f"선택 행 colajia {sel_cola} · 저충실도 {sel_lf} · 누수 {sel_lk} · glm-5.3 low {sel_lr} | 후보 안 {in_cand} | id 중복 없음 {uniq} → {'맞음' if r3 else '틀림'}")
            say(f"      라벨별 {cnt.tolist()}")
            w = pool_weights(ys, r0)
            oth_mask_b = ~np.isin(yb, [L2I[l] for l in TARGETS])
            same_oth = bool(np.array_equal(w[:n_oth].view(np.uint64), w_v11[oth_mask_b].view(np.uint64)))
            tot_ok = abs(w.sum() - r0) <= 1e-6 * r0
            sums = np.bincount(ys, weights=w, minlength=K)
            ok &= same_oth and tot_ok
            say(f"  R4: {g} 가중치: 목표 밖 행 가중치 = v11 (비트 단위) {same_oth} | 전체 합 {w.sum():.6f} (R0 {r0:,}, 1e-6 상대) {tot_ok} | 목표 라벨 행 가중치 "
                + ", ".join(f"{l} {w[ys == L2I[l]][0]:.4f}" for l in TARGETS) + f" | 라벨별 가중치 합 최소 {sums.min():.3f} 최대 {sums.max():.3f}")
            if kind == "M":
                lay = tr.groupby(["model", "layer"]).size().unstack(fill_value=0).reindex(TARGETS)
                say("  D1 층별 뽑힌 행 수 (층 0 = NIM, k = 묶음 안 라벨 수):")
                for l in TARGETS:
                    say(f"    {l:18s} " + ", ".join(f"층 {int(k)} {int(v):,}" for k, v in lay.loc[l].items() if v))
            say(f"  D1 {g}:")
            D1[g] = sel_stats(g, tr)
            if kind == "M":
                D1[g]["layers"] = {l: {int(k): int(v) for k, v in tr[tr.model == l].layer.value_counts().items()} for l in TARGETS}
            tr.to_parquet(SAMPLES / f"{g}_target.parquet", index=False)
            drawn_here[g] = tr
        # M_s와 Q_s의 라벨별 행 수가 같음
        gm, gq = f"M{seed}", f"Q{seed}"
        cm = drawn_here[gm].model.value_counts().reindex(TARGETS).tolist()
        cq = drawn_here[gq].model.value_counts().reindex(TARGETS).tolist()
        same_n = cm == cq == [nl[l] for l in TARGETS]
        ok &= same_n
        say(f"\n  R3: {gm}와 {gq} 라벨별 행 수 같음 (= n_l) {same_n}: {cm} / {cq}")
    (OUT / "d1_selection.json").write_text(json.dumps(D1, indent=1, ensure_ascii=False, default=str))
    say(f"\n저장: {rel(SAMPLES)}/<군>_target.parquet (C0·C1·M0·M1·Q0·Q1 목표 라벨 행), d1_selection.json")
    say("check 통과 (R0·R2·R3·R4·결정성)" if ok else f"{FAIL}: 재현 점검 R0·R2·R3·R4·결정성")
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


def cmd_p0():
    import multiprocessing as mp
    sys.path.insert(0, str(ROOT / "analysis_v12" / "AUG_pairs"))
    t0 = time.time()
    train = pd.read_csv(TRAIN_CSV)
    train["text"] = train["text"].astype(str)
    arms = ["C0", "C1", "Q0", "Q1", "M0", "M1"]
    samples = {}
    for arm in arms:
        f = SAMPLES / f"{arm}_target.parquet"
        if not f.exists():
            say(f"{FAIL}: P0 입력 없음 {rel(f)} (check를 먼저 돌려야 함)"); sys.exit(2)
        samples[arm] = pd.read_parquet(f, columns=["text", "model"])
    _P0.update(train=train, samples=samples)
    jobs = [(arm, a, b) for a, b in P0_PAIRS for arm in arms]
    say(f"P0: binary_transfer (analysis_v12/AUG_pairs/eval_generated.py, import) {len(jobs)}회, 프로세스 4개 | 학습 = 군 표본의 두 라벨 행, 평가 = train 두 라벨 행")
    res = {}
    ctx = mp.get_context("fork")
    with ctx.Pool(4) as pool:
        for arm, a, b, r in pool.imap_unordered(_p0_job, jobs):
            res[(arm, a, b)] = r
            say(f"  {a} · {b} {arm}: 학습 {r['n_a']:,} / {r['n_b']:,}행 | 쌍 AUC {r['train_auc']} | 짝 정확도 {r['train_pair_acc']} | {r['sec'] / 60:.1f}분 "
                f"[{(time.time() - t0) / 60:.1f}분]")
    say("\n== P0 표 (train 전이 쌍 AUC / 같은 프롬프트 짝 정확도; 학습 행 수 A / B)")
    say("| 쌍 | 시드 | C | Q | M | M − C AUC | M − Q AUC | M − C 짝 | M − Q 짝 |")
    say("|---|---|---|---|---|---|---|---|---|")
    dmc, dmq, dmc_p, dmq_p = [], [], [], []
    rows = []
    for a, b in P0_PAIRS:
        for s in (0, 1):
            C, Q, M = (res[(f"{x}{s}", a, b)] for x in "CQM")
            d1_, d2_ = M["train_auc"] - C["train_auc"], M["train_auc"] - Q["train_auc"]
            p1_, p2_ = M["train_pair_acc"] - C["train_pair_acc"], M["train_pair_acc"] - Q["train_pair_acc"]
            dmc.append(d1_); dmq.append(d2_); dmc_p.append(p1_); dmq_p.append(p2_)
            cell = lambda r: f"{r['train_auc']:.4f} / {r['train_pair_acc']:.4f} ({r['n_a']:,}/{r['n_b']:,})"
            say(f"| {a} · {b} | {s} | {cell(C)} | {cell(Q)} | {cell(M)} | {d1_:+.4f} | {d2_:+.4f} | {p1_:+.4f} | {p2_:+.4f} |")
            rows.append(dict(a=a, b=b, seed=s, C=C, Q=Q, M=M))
    say("쌍별 두 시드 평균:")
    for i, (a, b) in enumerate(P0_PAIRS):
        say(f"  {a} · {b}: AUC M − C {np.mean(dmc[2 * i:2 * i + 2]):+.4f}, M − Q {np.mean(dmq[2 * i:2 * i + 2]):+.4f} | "
            f"짝 정확도 M − C {np.mean(dmc_p[2 * i:2 * i + 2]):+.4f}, M − Q {np.mean(dmq_p[2 * i:2 * i + 2]):+.4f}")
    p0a_v, p0b_v = float(np.mean(dmc)), float(np.mean(dmq))
    p0a, p0b = p0a_v > 0, p0b_v > 0
    p0 = p0a and p0b
    out = dict(rows=rows, p0a=p0a_v, p0b=p0b_v, p0a_ok=p0a, p0b_ok=p0b, p0=p0, pair_acc_mc=float(np.mean(dmc_p)), pair_acc_mq=float(np.mean(dmq_p)),
               minutes=(time.time() - t0) / 60)
    (OUT / "p0.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    tf = lambda v: "참" if v else "거짓"
    say(f"\n== P0 판정 입력 (design 5장, 실행 전 고정. 판정은 S2)")
    say(f"  P0-a 4쌍 · 2시드 평균 쌍 AUC Δ(M − C) {p0a_v:+.4f} ({p0a_v:+.6f}) > 0 -> {tf(p0a)}")
    say(f"  P0-b 4쌍 · 2시드 평균 쌍 AUC Δ(M − Q) {p0b_v:+.4f} ({p0b_v:+.6f}) > 0 -> {tf(p0b)}")
    say(f"  (참고) 평균 짝 정확도 Δ(M − C) {out['pair_acc_mc']:+.4f}, Δ(M − Q) {out['pair_acc_mq']:+.4f}")
    say(f"  P0 = P0-a 그리고 P0-b -> {tf(p0)}")
    say(f"저장: {rel(OUT / 'p0.json')} | {(time.time() - t0) / 60:.1f}분")
    say("### H7 P0 끝")


# ------------------------------------------------------------------ prepare (설계 3.1-1·2)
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
    cand = load_cand()
    tr = target_rows(cand, seed, kind)
    saved = SAMPLES / f"{g}_target.parquet"
    if saved.exists():
        sv = pd.read_parquet(saved, columns=["id"])
        same = bool(len(sv) == len(tr) and (sv["id"].values == tr["id"].values).all())
        say(f"prepare {g}: 다시 뽑은 목표 행이 check 때 저장한 {rel(saved)}와 같음 (id·순서) {same}")
        if not same:
            say(f"{FAIL}: prepare {g} (목표 행이 check와 다름)"); sys.exit(2)
    rows = nb_rows(tr)
    meta_c = json.loads((CACHES[BASE_OF[g]] / "meta.json").read_text())
    n_base_t = sum(meta_c["counts"][L2I[l]] for l in TARGETS)
    rows_est = R0_EXPECT - n_base_t + len(rows)
    above = [(r, gb) for r, gb in pool_oof.PREP_MEASURED if r >= rows_est]
    need = above[0][1] + 0.5 if above else pool_oof.PREP_MEASURED[-1][1] + (rows_est - pool_oof.PREP_MEASURED[-1][0]) * pool_oof.PREP_KB_PER_ROW / 2**20
    avail = pool_oof.require_memory(need, f"prepare {g} (약 {rows_est:,}행)", wait_min=START_WAIT_MIN)
    say(f"prepare {g}: 시드 {seed}, 기본 표본 {R0_EXPECT:,}행에서 목표 5개 라벨 {n_base_t:,}행을 빼고 {kind} 목표 행 {len(rows):,}행을 붙임 → {rows_est:,}행, "
        f"예상 최대 메모리 {need:.1f}GB, 남은 메모리 {avail:.1f}GB")
    peak, t0 = pool_oof.PeakMemory(), time.time()
    G = pool_oof.run_notebook([pool_oof.nb_cell("import gc, glob"), pool_oof.nb_cell("COMP = locate_competition_dir()"), ngram_cell(seed, True)],
                              {"ngram_pool_per_label": N}, {"TARGET_ROWS": rows, "TARGETS": TARGETS})
    ng, Xp, Xt = G["ng_pool"], G["X_pool"], G["X_train"]
    assert Xp.dtype == np.float32 and Xp.indices.dtype == np.int32 and G["LABELS"] == LABELS
    n_oth = len(ng) - len(rows)
    assert len(ng) == rows_est and (ng.text.values[n_oth:] == rows.text.values).all()
    assert not np.isin(ng.model.values[:n_oth], TARGETS).any()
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
    meta = dict(n=N, rows=int(len(ng)), R0=R0_EXPECT, n_target=int(len(rows)), kind=kind, seed=seed,
                n_by_target={l: int(counts[L2I[l]]) for l in TARGETS},
                nnz_pool=int(Xp.nnz), nnz_train=int(Xt.nnz), n_features=int(Xp.shape[1]), counts=counts.tolist(),
                match_weight_mean=float(mw.mean()), match_weight_median=float(np.median(mw)),
                match_weight_by_label=[float(mw[G["y_pool"] == k].mean()) for k in range(K)],
                drift_auc=auc, drift_label_dist_mean=dist_mean, drift_label_dist_max=dist_max,
                prepare_min=(time.time() - t0) / 60, prepare_peak_anon_gb=peak.anon, cand_file=str(CAND))
    (cache / "meta.json").write_text(json.dumps(meta, indent=1))
    say(f"prepare {g}: 풀 표본 {meta['rows']:,}행 = 목표 밖 {n_oth:,} + 목표 {meta['n_target']:,} (라벨별 {meta['counts']}), 특성 {meta['n_features']:,}개, "
        f"풀 행렬 nnz {meta['nnz_pool'] / 1e6:.0f}M | match_weight 평균 {meta['match_weight_mean']:.3f} | train 대 표본 AUC {auc:.3f}, "
        f"라벨 평균 거리 {dist_mean:.3f} (최대 {dist_max:.3f}) | {meta['prepare_min']:.1f}분, 최대 메모리 {peak.anon:.1f}GB")


# ------------------------------------------------------------------ fit (설계 3.1-4·5, 4장)
def fit_bal(cache_dir, r0, only_folds=None):
    """pool_oof.fit의 n5000_bal 경로와 같습니다(train 가중치 12, 누수 통제 없음). 바뀐 곳은 w_pool 한 줄(설계 3.1-4 식)뿐입니다.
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
    oth = [v for l, v in rw.items() if l not in TARGETS]
    say(f"fit {g} n5000_bal: n-gram OOF BA {ba:.4f} (fold별 {folds}) | 행 가중치 " + ", ".join(f"{l} {rw[l]:.4f}" for l in TARGETS)
        + f", 다른 라벨 {min(oth):.4f}~{max(oth):.4f} | 라벨별 가중치 합 {sums.min():.2f}~{sums.max():.2f}, 전체 {w.sum():.1f} | train 가중치 몫 {train_share:.3f} | "
        f"liblinear 반복 수 {info['n_iter']} | fold별 {[round(m, 1) for m in info['fold_min']]}분, 합 {sum(info['fold_min']):.1f}분, "
        f"전체 {info['total_min']:.1f}분, 최대 메모리 {info['peak_anon_gb']:.1f}GB")
    say(f"저장: {rel(dest)}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "cand":
        cmd_cand()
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
    else:
        sys.exit(f"알 수 없는 명령 {cmd}")
