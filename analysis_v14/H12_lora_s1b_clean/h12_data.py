"""실험 14-H12: LoRA Stage 1b 데이터 (design.md 2·3·5장). CPU만 씁니다. 대회 지문 원문은 출력하지 않습니다.

analysis_v14/H11_ystsuji_pool/h11_pool.py의 추가 행 점검(run_checks)·P0 틀을 복사해 바꿨습니다(n-gram 표본 대신 LoRA Stage 1b 표본).
고치지 않고 import만 하는 것: analysis_corpus/common.py (LABELS, norm), analysis_v14/AUG_pairs/build_matched_pairs_v14.py (LOW_FID_BY_MODEL),
analysis_v12/AUG_pairs/eval_generated.py (binary_transfer).

v9 Stage 1 풀 (design 2.1): 11/18 판 풀(md5 10d1c13b…) → 노트북 데이터 셀 필터(라벨 18개, train 정규화 텍스트 같은 행 제외)
  → v9 lora_drop_train_prompt_ids(prompt_group 마지막 부분이 train prompt_id인 행 86개 제외) = 230,950행. 행 순서 = 풀 순서(pool_idx).
정제 (design 2.1): Q1 LOW_FID_BY_MODEL 출처 제거 → Q2 kimi-k3 gen_reasoning == "high"만 → Q3 glm-5.3 gen_reasoning == "low" 제거 (차례로 셈).
추가 행 (design 2.2): A1 cc · A2 maniceet · A3 NIM(pass_f6_prop70) · A4 adisak(high & pass_f3_typo) · A5 markbarney(kimi-k3, gemini-3.7-flash).
Stage 1b 표본 (design 3.1): 라벨당 3,500행. k_l = LABELS(노트북·common.LABELS 순서) 안 위치, s = 표본 시드.
  π_l = default_rng(7000 + 100·s + k_l).permutation(그 라벨 v9 풀 행, 풀 순서)
  C0_s  = π_l 앞 3,500행
  H12_s = 추가 행 u_l = min(a_l, 1,750) (a_l > 1,750이면 default_rng(8000 + 100·s + k_l).permutation(그 라벨 추가 행, add_rows 순서) 앞 u_l행)
          + π_l 순서로 정제를 통과한 행 앞 3,500 − u_l행.  행 순서: 라벨(LABELS) → 라벨 안 추가 행 → replay.

사용법 (저장소 루트에서, 하위 명령마다 따로 프로세스, expq로):
  python -I -W ignore analysis_v14/H12_lora_s1b_clean/h12_data.py add     2.2 추가 행 + 점검 (1)~(6) → out/v14/H12/add_rows.parquet, add.json
  python -I -W ignore analysis_v14/H12_lora_s1b_clean/h12_data.py check   v9 풀 재현, 2.3 표 재계산 (R-D1, 다르면 멈춤), D1
  python -I -W ignore analysis_v14/H12_lora_s1b_clean/h12_data.py sample  3장 표본 s = 0, 1 × {C0, H12-F2, H12-F6}, 결정성, 3.2 표 → stage1b/
  python -I -W ignore analysis_v14/H12_lora_s1b_clean/h12_data.py p0      5장 P0 (84회, 4프로세스) → p0.json, H12_train.parquet, C0_train.parquet
  python -I -W ignore analysis_v14/H12_lora_s1b_clean/h12_data.py p0ref   5장 참고: 풀 전체(선택지 A 풀 vs v9 풀) T·G 쌍 AUC (판정 무관, 2프로세스)
"""
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis_corpus"))
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import LABELS, norm  # noqa: E402  (analysis_corpus/common.py, 고치지 않음)
from analysis_v14.AUG_pairs.build_matched_pairs_v14 import LOW_FID_BY_MODEL  # noqa: E402  (S5, 고치지 않음)

OUT = ROOT / "out" / "v14" / "H12"
S1B = OUT / "stage1b"
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
FABLE, KIMI, GLM, FLASH, G37 = "claude-fable-5", "kimi-k3", "glm-5.3", "glm-5.3-flash", "gemini-3.7-flash"
POOL_SRC = ROOT / "data" / "open-pool" / "ntl_open_pool.parquet"
POOL_MD5, POOL_ROWS = "10d1c13b5a9f9a8c3c2cf64a1d4508b8", 231_036
V9_ROWS, V9_DROP_PID = 230_950, 86
V9_STAGE1 = ROOT / "out" / "v9" / "ntl_lora_v9_stage1.pt"
V9_STAGE1_MD5 = "8dc7e64718c355674cf5af37126e1fa7"
# v9 Stage 1 데이터 라벨별 행 수 (out/v9/v9_run1.log 48줄 "Stage 1 데이터 (full): 230,950행")
V9_COUNTS = {"gpt-5.5": 14315, "gpt-5.6-luna": 18874, "gpt-5.6-sol": 14720, "gpt-5.6-terra": 15697, "gpt-6-astra": 11841,
             "gemini-3.1-pro-preview": 10513, "gemini-3.6-flash": 18447, "gemini-3.7-flash": 3541, "gemini-3.8-flash": 23537,
             "claude-fable-5": 12764, "claude-opus-4-6": 11168, "claude-opus-4-8": 12158, "claude-opus-5": 9880, "claude-sonnet-5": 13218,
             "qwen3.8-max": 4566, "glm-5.3": 12450, "glm-5.3-flash": 12745, "kimi-k3": 10516}
TRAIN_CSV = ROOT / "data" / "name-that-llm" / "train.csv"
AUG = ROOT / "data" / "aug_pairs"
CLAUDE5 = [FABLE, "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"]
# 2.2 표: origin -> (파일, 쓰는 라벨, 파일 필터 설명, 설계 행 수)
ADD_SPEC = {
    "cc": (AUG / "filtered_v14/ystsuji_claude_code_f2_filtered.parquet", CLAUDE5, "F2(파일 그대로)",
           {FABLE: 2785, "claude-opus-4-6": 2778, "claude-opus-4-8": 2812, "claude-opus-5": 2850, "claude-sonnet-5": 2780}),
    "maniceet": (AUG / "filtered_v14/ystsuji_maniceet_glm_f2_filtered.parquet", [GLM, FLASH], "F2(파일 그대로)", {GLM: 1694, FLASH: 2680}),
    "nim": (AUG / "gen_glm-5_3-flash/nim_glm53flash_v14_clean.parquet", [FLASH], "pass_f6_prop70", {FLASH: 576}),
    "adisak": (AUG / "filtered_v14/adisak_kimi_k3_f2_filtered.parquet", [KIMI], 'reasoning_effort == "high" & pass_f3_typo', {KIMI: 1587}),
    "markbarney": (AUG / "filtered_v12/markbarney_4labels_f2_filtered.parquet", [KIMI, G37], "F2 (그 두 라벨만)", {KIMI: 905, G37: 785}),
}
DESIGN_FABLE_F6 = 1949
ADD_FILE = OUT / "add_rows.parquet"
P0_FILE = OUT / "p0.json"
MANIFEST = S1B / "manifest.json"
DROP_MAX = 0.01
TAU_SIM, TAU_COS = 0.1840, 0.30
N_PER, HALF = 3500, 1750
SEEDS = (0, 1)
UNTOUCHED7 = ["gpt-5.6-luna", "gemini-3.6-flash", "gpt-5.6-terra", "gpt-5.6-sol", "gpt-6-astra", "gemini-3.1-pro-preview", "qwen3.8-max"]
# 2.3 표 (설계 전 셈): 라벨 -> (v9 풀, Q1, Q2, Q3, 정제 뒤, 추가 (fable F2))
DESIGN_23 = {
    "gemini-3.8-flash": (23537, 767, 0, 0, 22770, 0), "gpt-5.6-luna": (18874, 0, 0, 0, 18874, 0),
    "gemini-3.6-flash": (18447, 0, 0, 0, 18447, 0), "gpt-5.6-terra": (15697, 0, 0, 0, 15697, 0),
    "gpt-5.6-sol": (14720, 0, 0, 0, 14720, 0), "gpt-5.5": (14315, 299, 0, 0, 14016, 0),
    "claude-sonnet-5": (13218, 0, 0, 0, 13218, 2780), "claude-fable-5": (12764, 39, 0, 0, 12725, 2785),
    "glm-5.3-flash": (12745, 511, 0, 0, 12234, 3256), "glm-5.3": (12450, 503, 0, 1933, 10014, 1694),
    "claude-opus-4-8": (12158, 0, 0, 0, 12158, 2812), "gpt-6-astra": (11841, 0, 0, 0, 11841, 0),
    "claude-opus-4-6": (11168, 0, 0, 0, 11168, 2778), "kimi-k3": (10516, 295, 7548, 0, 2673, 2492),
    "gemini-3.1-pro-preview": (10513, 0, 0, 0, 10513, 0), "claude-opus-5": (9880, 0, 0, 0, 9880, 2850),
    "qwen3.8-max": (4566, 0, 0, 0, 4566, 0), "gemini-3.7-flash": (3541, 266, 0, 0, 3275, 785),
}
DESIGN_23_TOTAL = (230950, 2680, 7548, 1933, 218789, 22232, 241021)
# 3.2 표 (s = 0, 설계 전 계산): 라벨 -> (u_l, a_l, replay). 표에 없는 라벨 = (0, 0, 3500)
DESIGN_32 = {FABLE: (1750, 2785, 1750), "claude-opus-4-6": (1750, 2778, 1750), "claude-opus-4-8": (1750, 2812, 1750),
             "claude-opus-5": (1750, 2850, 1750), "claude-sonnet-5": (1750, 2780, 1750), GLM: (1694, 1694, 1806),
             FLASH: (1750, 3256, 1750), KIMI: (1750, 2492, 1750), G37: (785, 785, 2715)}
DESIGN_32_F6 = {**DESIGN_32, FABLE: (1750, 1949, 1750)}
DESIGN_32_TOTAL_ADD = 14729
# 5장 P0 쌍
T_PAIRS = [(G37, "gemini-3.8-flash"), (GLM, FLASH), (FABLE, GLM), (FABLE, FLASH), ("gpt-5.5", KIMI),
           ("claude-opus-4-8", "claude-sonnet-5"), (FABLE, "claude-opus-4-8"), (FABLE, "claude-sonnet-5")]
G_PAIRS = [("gemini-3.6-flash", G37), ("gemini-3.1-pro-preview", "gemini-3.8-flash"), ("gpt-5.5", "gpt-5.6-luna"),
           (KIMI, "qwen3.8-max"), ("claude-opus-4-6", "claude-opus-4-8"), ("claude-opus-4-8", "claude-opus-5")]
FABLE_PAIRS = [(FABLE, GLM), (FABLE, FLASH), (FABLE, "claude-opus-4-8"), (FABLE, "claude-sonnet-5")]
P0A_MIN, P0B_MIN = 0.0050, -0.0050
FAIL = "### H12 실패"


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


def stop(msg):
    say(f"{FAIL}: {msg}")
    sys.exit(2)


def text_stats(t):
    t = pd.Series(t).astype(str)
    if not len(t):
        return "0행"
    return f"{len(t):,}행, 단어 수 평균 {t.str.split().str.len().mean():.1f}, em dash 있는 행 비율 {t.str.contains('—', regex=False).mean():.3f}"


def load_train():
    train = pd.read_csv(TRAIN_CSV)
    train["text"] = train["text"].astype(str)
    return train


# ------------------------------------------------------------------ v9 Stage 1 풀과 정제 (design 2.1)
def load_v9pool(train):
    """노트북 데이터 셀(name_that_llm_v12_H4.ipynb 셀 10)과 lora_stage1_pool()의 v9 경로를 그대로 따름. 반환: v9 풀(풀 순서, pool_idx 열), 기록."""
    got = md5(POOL_SRC)
    if got != POOL_MD5:
        stop(f"{rel(POOL_SRC)} md5 {got} (기대 {POOL_MD5})")
    raw = pd.read_parquet(POOL_SRC, columns=["id", "text", "model", "prompt_group", "source_dataset", "gen_reasoning"])
    assert len(raw) == POOL_ROWS, len(raw)
    pool = raw[raw.model.isin(LABELS)].reset_index(drop=True)
    n18 = len(pool)
    pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)
    n_dup = n18 - len(pool)
    tail = pool.prompt_group.fillna("").astype(str).str.split(":").str[-1]
    drop = tail.isin(set(train.prompt_id.astype(str))).values
    pool = pool[~drop].reset_index(drop=True)
    pool["pool_idx"] = np.arange(len(pool), dtype=np.int64)
    info = dict(raw=len(raw), labels18=n18, train_dup=n_dup, drop_pid=int(drop.sum()), rows=len(pool))
    say(f"v9 Stage 1 풀: {rel(POOL_SRC)} (md5 {got}) {len(raw):,}행 → 라벨 18개 {n18:,} → train 정규화 중복 {n_dup:,}행 제외 → "
        f"출처 프롬프트 id가 train prompt_id인 행 {int(drop.sum())}개 제외 → {len(pool):,}행 (기대 {V9_ROWS:,}, {V9_DROP_PID}개)")
    return pool, info


def clean_flags(pool):
    """Q1 → Q2 → Q3을 차례로 매김 (뒤 규칙은 앞 규칙을 통과한 행에서만 셈). 반환: dict(q1, q2, q3, clean) 불 배열."""
    m = pool.model.values
    src = pool.source_dataset.fillna("").astype(str).values
    gr = pool.gen_reasoning.fillna("").astype(str).values
    q1 = np.zeros(len(pool), dtype=bool)
    for lab, bad in LOW_FID_BY_MODEL.items():
        q1 |= (m == lab) & np.isin(src, sorted(bad))
    q2 = ~q1 & (m == KIMI) & (gr != "high")
    q3 = ~q1 & ~q2 & (m == GLM) & (gr == "low")
    return dict(q1=q1, q2=q2, q3=q3, clean=~(q1 | q2 | q3))


# ------------------------------------------------------------------ 추가 행 (design 2.2)
def load_origin(origin):
    path, labs, _, _ = ADD_SPEC[origin]
    d = pd.read_parquet(path)
    if origin == "nim":
        d = d[d.pass_f6_prop70.fillna(False).astype(bool)]
    elif origin == "adisak":
        d = d[(d.reasoning_effort == "high") & d.pass_f3_typo.fillna(False).astype(bool)]
    elif origin == "markbarney":
        d = d[d.model.isin(labs)]
    d = d.reset_index(drop=True)
    pc = d["prompt_canon"] if "prompt_canon" in d else d["prompt_id"] if "prompt_id" in d else d["pair_id"]
    out = pd.DataFrame({"text": d["text"].fillna("").astype(str).values, "model": d.model.astype(str).values, "origin": origin,
                        "src_id": d["id"].astype(str).values, "prompt_canon": pc.fillna("").astype(str).values,
                        "pass_f6_prop70": d.pass_f6_prop70.fillna(False).astype(bool).values,
                        "sim_train_prompt": d.sim_train_prompt.astype(float).values, "max_cos_train": d.max_cos_train.astype(float).values})
    return out, path


def run_checks(df, tr_norm, pool_norm):
    """2.2 점검 (1)~(6). 각 점검은 전체 행에 따로 매기고(겹칠 수 있음), 하나라도 걸리면 뺍니다. (1)은 add_rows 순서에서 앞 행을 남김.
    (h11_pool.run_checks와 같은 계산, (3)은 v9 Stage 1 풀 230,950행)"""
    nn = df.text.map(norm)
    flags = {
        "(1) 안 중복": nn.duplicated(keep="first").to_numpy(),
        "(2) train 중복": nn.isin(tr_norm).to_numpy(),
        "(3) v9 풀 중복": nn.isin(pool_norm).to_numpy(),
        "(4) 누수": (~(df.sim_train_prompt.fillna(0.0) < TAU_SIM) | ~(df.max_cos_train.fillna(0.0) < TAU_COS)).to_numpy(),
        "(5) 빈 텍스트": (df.text.str.strip() == "").to_numpy(),
        "(6) 18개 라벨 밖": (~df.model.isin(LABELS)).to_numpy(),
    }
    bad = np.zeros(len(df), dtype=bool)
    for v in flags.values():
        bad |= v
    tab = {}
    say(f"\n  점검 (1)~(6) 라벨·출처별 행 수 (정규화 = common.norm; 누수 = sim_train_prompt ≥ {TAU_SIM} 또는 max_cos_train ≥ {TAU_COS}, 결측은 0)")
    say("  | 라벨 | 출처 | 행 | " + " | ".join(flags) + " | 뺀 행 (하나라도) | 뺀 비율 | 남은 행 |")
    say("  |---|---|---|" + "---|" * len(flags) + "---|---|---|")
    for l in [x for x in LABELS if (df.model == x).any()] + sorted(set(df.model) - set(LABELS)):
        for o in [None] + sorted(set(df.origin[df.model == l])):
            m = (df.model == l).to_numpy() & ((df.origin == o).to_numpy() if o else True)
            n, nb = int(m.sum()), int((m & bad).sum())
            row = dict(rows=n, **{k: int((m & v).sum()) for k, v in flags.items()}, dropped=nb, kept=n - nb, drop_frac=nb / max(n, 1))
            if o is None:
                tab[l] = row
            say(f"  | {l} | {o or '(라벨 합)'} | {n:,} | " + " | ".join(f"{row[k]:,}" for k in flags) + f" | {nb:,} | {nb / max(n, 1):.4f} | {n - nb:,} |")
    say(f"  합계 {len(df):,}행 → 뺀 행 {int(bad.sum()):,} → {int((~bad).sum()):,}행")
    return df[~bad].reset_index(drop=True), tab


def cmd_add():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    train = load_train()
    tr_norm = set(train.text.map(norm))
    pool, pinfo = load_v9pool(train)
    if pinfo["rows"] != V9_ROWS or pinfo["drop_pid"] != V9_DROP_PID:
        stop(f"v9 Stage 1 풀 {pinfo['rows']:,}행 / 뺀 행 {pinfo['drop_pid']} (기대 {V9_ROWS:,} / {V9_DROP_PID})")
    pool_norm = set(pool.text.map(norm))
    md5s, parts, file_ok = {}, [], True
    for origin, (path, labs, filt, want) in ADD_SPEC.items():
        d, p = load_origin(origin)
        md5s[str(rel(p))] = md5(p)
        cnt = d.model.value_counts().reindex(labs).fillna(0).astype(int).to_dict()
        same = cnt == want and set(d.model) <= set(labs)
        file_ok &= same
        f6 = f" | fable-5 pass_f6_prop70 {int(d.pass_f6_prop70[d.model == FABLE].sum()):,} (설계 {DESIGN_FABLE_F6:,})" if origin == "cc" else ""
        say(f"[{origin}] {rel(p)} (md5 {md5s[str(rel(p))]}) 필터 {filt} → {len(d):,}행 | 라벨별 {cnt} | 설계 2.2 표와 같음 {same}{f6}")
        parts.append(d)
    allr = pd.concat(parts, ignore_index=True)  # A1 → A5 순서, 파일 안 순서
    allr = allr.iloc[np.argsort(allr.model.map(L2I).fillna(K).to_numpy(), kind="stable")].reset_index(drop=True)  # 라벨(LABELS) 순서, 안정 정렬
    f6_file = int(((allr.model == FABLE) & allr.pass_f6_prop70).sum())
    file_ok &= f6_file == DESIGN_FABLE_F6
    say(f"추가 행 후보 {len(allr):,}행 (A1~A5, 행 순서 = 라벨(LABELS) → 출처 A1~A5 → 파일 순서) | 2.2 표와 같음: {file_ok}")

    kept, tab = run_checks(allr, tr_norm, pool_norm)
    f6m = int(((allr.model == FABLE) & allr.pass_f6_prop70).sum())
    f6_kept = int(((kept.model == FABLE) & kept.pass_f6_prop70).sum())
    say(f"  (참고) fable-5 F6_prop70 판: {f6m:,}행 → 점검 뒤 {f6_kept:,}행 (뺀 비율 {1 - f6_kept / max(f6m, 1):.4f})")
    over = {l: v["drop_frac"] for l, v in tab.items() if v["drop_frac"] > DROP_MAX}
    if f6m and 1 - f6_kept / f6m > DROP_MAX:
        over["claude-fable-5 (F6 판)"] = 1 - f6_kept / f6m
    add = kept.copy()
    add["n_words"] = add.text.str.split().str.len().astype(np.int64)
    add["sha1"] = add.text.map(lambda s: hashlib.sha1(s.encode("utf-8")).hexdigest())
    add = add[["text", "model", "origin", "src_id", "prompt_canon", "pass_f6_prop70", "n_words", "sha1"]]
    assert not add.duplicated(["origin", "src_id"]).any()

    say("\nD1 (진단): 추가 행 라벨·출처별 행 수, 단어 수 평균, em dash 있는 행 비율 | 같은 라벨 v9 풀 행 | train")
    say("| 라벨 | 출처 | 추가 행 | v9 풀 | train |")
    say("|---|---|---|---|---|")
    d1 = {}
    for l in [x for x in LABELS if (add.model == x).any()]:
        for o in sorted(set(add.origin[add.model == l])):
            a = add[(add.model == l) & (add.origin == o)]
            d1[f"{l}|{o}"] = dict(rows=len(a), words=float(a.n_words.mean()), emdash=float(a.text.str.contains("—", regex=False).mean()))
            say(f"| {l} | {o} | {text_stats(a.text)} | {text_stats(pool.text[pool.model == l])} | {text_stats(train.text[train.model == l])} |")
    cnt = add.model.value_counts().reindex(LABELS).fillna(0).astype(int)
    say(f"\n추가 행 {len(add):,}행 (fable F2) / {len(add) - int(((add.model == FABLE) & ~add.pass_f6_prop70).sum()):,}행 (fable F6) | 라벨별 "
        + ", ".join(f"{l} {v:,}" for l, v in cnt.items() if v))
    add.to_parquet(ADD_FILE, index=False)
    (OUT / "add.json").write_text(json.dumps(dict(md5=md5s, pool=pinfo, file_same_as_design=file_ok, checks=tab, over_1pct=over,
                                                  add_rows=len(add), add_by_label=cnt[cnt > 0].to_dict(), fable_f6_kept=f6_kept,
                                                  add_md5=md5(ADD_FILE), d1=d1), indent=1, ensure_ascii=False, default=str))
    say(f"저장: {rel(ADD_FILE)} ({len(add):,}행, md5 {md5(ADD_FILE)}), {rel(OUT / 'add.json')} | {(time.time() - t0) / 60:.1f}분")
    if not file_ok:
        stop("추가 행 파일의 필터 뒤 행 수가 설계 2.2 표와 다름 (멈추고 S2에 알림)")
    if over:
        stop(f"추가 행 점검에서 뺀 행이 라벨별 1%를 넘음 {over} (설계 2.2: 멈추고 S2에 ask)")
    say("### H12 add 끝")


def load_add(fable):
    a = pd.read_parquet(ADD_FILE)
    if fable == "F6":
        a = a[(a.model != FABLE) | a.pass_f6_prop70].reset_index(drop=True)
    else:
        assert fable == "F2", fable
    return a


# ------------------------------------------------------------------ check: v9 풀 재현, 2.3 표 (R-D1), D1
def table23(pool, fl, add2, add6):
    """2.3 표를 다시 셈. 반환: 라벨 -> (v9, Q1, Q2, Q3, 정제 뒤, 추가 F2), 합계, fable F6 풀 전체."""
    m = pool.model.values
    tab = {}
    for l in LABELS:
        x = m == l
        tab[l] = (int(x.sum()), int((x & fl["q1"]).sum()), int((x & fl["q2"]).sum()), int((x & fl["q3"]).sum()),
                  int((x & fl["clean"]).sum()), int((add2.model == l).sum()))
    tot = tuple(int(sum(v[i] for v in tab.values())) for i in range(6))
    tot = tot + (tot[4] + tot[5],)
    return tab, tot, tab[FABLE][4] + int((add6.model == FABLE).sum())


def cmd_check():
    t0 = time.time()
    train = load_train()
    pool, pinfo = load_v9pool(train)
    cnt = pool.model.value_counts().reindex(LABELS).fillna(0).astype(int).to_dict()
    ok_v9 = pinfo["rows"] == V9_ROWS and pinfo["drop_pid"] == V9_DROP_PID and cnt == V9_COUNTS
    say(f"v9 Stage 1 풀 라벨별 행 수 = out/v9/v9_run1.log 'Stage 1 데이터 (full)' 줄: {cnt == V9_COUNTS} | 행 {pinfo['rows']:,}, "
        f"뺀 행 {pinfo['drop_pid']} -> {'맞음' if ok_v9 else '틀림'}")
    if cnt != V9_COUNTS:
        say("  다른 라벨: " + ", ".join(f"{l} {cnt[l]} (로그 {V9_COUNTS[l]})" for l in LABELS if cnt[l] != V9_COUNTS[l]))
    s1 = md5(V9_STAGE1)
    say(f"v9 Stage 1 가중치 {rel(V9_STAGE1)} md5 {s1} (기대 {V9_STAGE1_MD5}) {s1 == V9_STAGE1_MD5} (읽기만)")
    say("LOW_FID_BY_MODEL (analysis_v14/AUG_pairs/build_matched_pairs_v14.py, import): "
        + "; ".join(f"{k} {sorted(v)}" for k, v in LOW_FID_BY_MODEL.items()))
    fl = clean_flags(pool)
    add2, add6 = load_add("F2"), load_add("F6")
    say(f"추가 행 {rel(ADD_FILE)} (md5 {md5(ADD_FILE)}): F2 {len(add2):,}행, F6 {len(add6):,}행")
    tab, tot, fable_f6_full = table23(pool, fl, add2, add6)
    say("\n== R-D1: 2.3 행 수 변화표 다시 셈 (괄호 = 설계 표, 다르면 *)")
    say("| 라벨 | v9 풀 | Q1 저충실도 | Q2 kimi ≠ high | Q3 glm low | 정제 뒤 | 추가 (2.2, fable F2) | 풀 전체 (A) |")
    say("|---|--:|--:|--:|--:|--:|--:|--:|")
    same = True
    for l in sorted(LABELS, key=lambda x: -tab[x][0]):
        v, d = tab[l], DESIGN_23[l]
        same &= v == d
        cell = lambda i: f"{v[i]:,}" + ("" if v[i] == d[i] else f"* ({d[i]:,})")
        say(f"| {l} | " + " | ".join(cell(i) for i in range(6)) + f" | {v[4] + v[5]:,} |")
    tsame = tot == DESIGN_23_TOTAL
    same &= tsame
    say(f"| 합계 | " + " | ".join(f"{x:,}" for x in tot) + f" |  (설계 {DESIGN_23_TOTAL}) {'같음' if tsame else '다름'}")
    say(f"  fable F6이면 풀 전체 fable {fable_f6_full:,} (설계 14,674) {fable_f6_full == 14674}")
    same &= fable_f6_full == 14674
    untouched = [l for l in LABELS if tab[l][0] == tab[l][4] and tab[l][5] == 0]
    say(f"  손대지 않은 라벨 {len(untouched)}개: {untouched} | 설계 7개와 같음 {sorted(untouched) == sorted(UNTOUCHED7)}")
    same &= sorted(untouched) == sorted(UNTOUCHED7)

    say("\nD1 (진단): 정제로 뺀 풀 행 (규칙·라벨·출처별 행 수, 단어 수, em dash) | 남은 풀 행")
    for q in ("q1", "q2", "q3"):
        x = fl[q]
        if not x.any():
            continue
        g = pool[x]
        for (l, s_), gg in g.groupby(["model", "source_dataset"]):
            say(f"  {q.upper()} {l} · {s_}: {text_stats(gg.text)}")
    for l in LABELS:
        if tab[l][0] != tab[l][4]:
            say(f"  남은 풀 {l}: {text_stats(pool.text[(pool.model == l).values & fl['clean']])}")
    (OUT / "check.json").write_text(json.dumps(dict(pool=pinfo, v9_counts_same=cnt == V9_COUNTS, stage1_md5=s1,
                                                    table23={l: list(v) for l, v in tab.items()}, total=list(tot), same=same,
                                                    untouched=untouched), indent=1, ensure_ascii=False))
    say(f"\nR-D1 2.3 표와 한 행도 다르지 않음 -> {'맞음' if same else '틀림'} | v9 풀 재현 {'맞음' if ok_v9 else '틀림'} | "
        f"Stage 1 md5 {'맞음' if s1 == V9_STAGE1_MD5 else '틀림'} | {(time.time() - t0) / 60:.1f}분")
    if not (same and ok_v9 and s1 == V9_STAGE1_MD5):
        stop("R-D1 (2.3 표) 또는 v9 풀 재현 어긋남 (설계: 멈추고 S2에 알림)")
    say("### H12 check 끝")


# ------------------------------------------------------------------ sample (design 3장)
def build(pool, clean, add_sel, s):
    """3.1 규칙으로 C0_s, H12_s 표본과 라벨별 기록을 만듦."""
    cols = ["text", "model", "row_src", "pool_idx", "src_id"]
    m = pool.model.values
    c_parts, h_parts, info = [], [], {}
    for k, l in enumerate(LABELS):
        idx = np.where(m == l)[0]  # 풀 순서
        pi = idx[np.random.default_rng(7000 + 100 * s + k).permutation(len(idx))]
        c0 = pool.iloc[pi[:N_PER]]
        c_parts.append(pd.DataFrame({"text": c0.text.values, "model": l, "row_src": "pool", "pool_idx": c0.pool_idx.values,
                                     "src_id": c0["id"].astype(str).values}))
        a = add_sel[add_sel.model == l]
        a_l = len(a)
        u = min(a_l, HALF)
        if a_l > HALF:
            a = a.iloc[np.random.default_rng(8000 + 100 * s + k).permutation(a_l)[:u]]
        rep = pi[clean[pi]][:N_PER - u]
        if len(rep) != N_PER - u:
            raise RuntimeError(f"{l}: 정제 통과 행 {int(clean[pi].sum())}개 < 필요 {N_PER - u}")
        rp = pool.iloc[rep]
        h = pd.concat([pd.DataFrame({"text": a.text.values, "model": l, "row_src": a.origin.values, "pool_idx": -1,
                                     "src_id": a.src_id.astype(str).values}),
                       pd.DataFrame({"text": rp.text.values, "model": l, "row_src": "pool", "pool_idx": rp.pool_idx.values,
                                     "src_id": rp["id"].astype(str).values})], ignore_index=True)
        h_parts.append(h)
        info[l] = dict(c0=len(c0), u=int(u), a=int(a_l), replay=int(len(rep)), h12=len(h),
                       overlap_c0=int(np.isin(rep, pi[:N_PER]).sum()), add_by_origin=a.origin.value_counts().to_dict())
    c0 = pd.concat(c_parts, ignore_index=True)[cols]
    h12 = pd.concat(h_parts, ignore_index=True)[cols]
    for df in (c0, h12):
        df["pool_idx"] = df.pool_idx.astype(np.int64)
    return c0, h12, info


def same_rows(a, b):
    return bool(len(a) == len(b) and all((a[c].values == b[c].values).all() for c in a.columns))


def cmd_sample():
    t0 = time.time()
    S1B.mkdir(parents=True, exist_ok=True)
    train = load_train()
    pool, pinfo = load_v9pool(train)
    if pinfo["rows"] != V9_ROWS:
        stop(f"v9 풀 {pinfo['rows']}행")
    fl = clean_flags(pool)
    clean = fl["clean"]
    say(f"정제 통과 풀 행 {int(clean.sum()):,} (설계 218,789) | LABELS 순서(k_l): " + ", ".join(f"{k}:{l}" for k, l in enumerate(LABELS)))
    adds = {f: load_add(f) for f in ("F2", "F6")}
    man = dict(rule="design 3.1: π_l = default_rng(7000 + 100·s + k_l).permutation(라벨 l의 v9 풀 행, 풀 순서); C0_s = π_l 앞 3,500; "
                    "H12_s = 추가 u_l = min(a_l, 1,750) (a_l > 1,750이면 default_rng(8000 + 100·s + k_l).permutation(add_rows 순서) 앞 u_l) "
                    "+ π_l 순서 정제 통과 행 앞 3,500 − u_l; k_l = LABELS 위치",
               labels=LABELS, inputs=dict(pool=POOL_MD5, add_rows=md5(ADD_FILE)), files={}, info={}, table32={})
    ok = True
    for s in SEEDS:
        for fab in ("F2", "F6"):
            c0, h12, info = build(pool, clean, adds[fab], s)
            c0b, h12b, _ = build(pool, clean, adds[fab], s)
            det = same_rows(c0, c0b) and same_rows(h12, h12b)
            ok &= det
            cnt_c = c0.model.value_counts().reindex(LABELS).tolist()
            cnt_h = h12.model.value_counts().reindex(LABELS).tolist()
            shape_ok = len(c0) == len(h12) == N_PER * K and cnt_c == cnt_h == [N_PER] * K
            unt = all(same_rows(c0[c0.model == l].reset_index(drop=True), h12[h12.model == l].reset_index(drop=True)) for l in UNTOUCHED7)
            ok &= shape_ok and unt
            tot_add = int((h12.row_src != "pool").sum())
            say(f"\n[s = {s}, fable {fab}] C0 {len(c0):,}행, H12 {len(h12):,}행 (라벨별 3,500: {shape_ok}) | H12 추가 행 {tot_add:,} "
                f"({tot_add / len(h12):.1%}) | 손대지 않은 7개 라벨 H12 = C0 같은 행·순서 {unt} | 결정성 (두 번 만들어 같음) {det}")
            if s == 0:
                want = DESIGN_32 if fab == "F2" else DESIGN_32_F6
                say("  == 3.2 표 비교 (s = 0): | 라벨 | C0 | H12 추가 u_l / a_l | H12 replay | C0와 같은 replay 행 | 설계 |")
                same32 = True
                for l in LABELS:
                    i = info[l]
                    w = want.get(l, (0, 0, N_PER))
                    eq = (i["u"], i["a"], i["replay"]) == w and i["c0"] == N_PER
                    same32 &= eq
                    say(f"  | {l} | {i['c0']:,} | {i['u']:,} / {i['a']:,} | {i['replay']:,} | {i['overlap_c0']:,} | {w} {'같음' if eq else '다름'} |")
                same32 &= tot_add == DESIGN_32_TOTAL_ADD
                say(f"  합계 추가 {tot_add:,} (설계 {DESIGN_32_TOTAL_ADD:,}) → 3.2 표와 같음 {same32}")
                man["table32"][fab] = same32
                ok &= same32
            say("  추가 행 출처별: " + "; ".join(f"{l} {info[l]['add_by_origin']}" for l in LABELS if info[l]["u"]))
            names = {"C0": c0, f"H12{fab}": h12}
            for nm, df in names.items():
                f = S1B / f"{nm}_s{s}.parquet"
                if nm == "C0" and fab == "F6":
                    assert same_rows(df, pd.read_parquet(f)), "C0 표본이 fable 판에 따라 달라짐"
                    continue
                df.to_parquet(f, index=False)
                man["files"][f.name] = md5(f)
                say(f"  저장 {rel(f)} md5 {man['files'][f.name]}")
            man["info"][f"s{s}_{fab}"] = info
    man["ok"] = ok
    MANIFEST.write_text(json.dumps(man, indent=1, ensure_ascii=False, default=str))
    say(f"\n저장: {rel(MANIFEST)} | {(time.time() - t0) / 60:.1f}분")
    if not ok:
        stop("표본 점검 (3.2 표·라벨별 행 수·손대지 않은 라벨·결정성) 어긋남")
    say("### H12 sample 끝")


# ------------------------------------------------------------------ P0 (design 5장)
_P0 = {}


def _p0_job(args):
    arm, a, b = args
    from analysis_v12.AUG_pairs.eval_generated import binary_transfer  # import만
    t0 = time.time()
    r = binary_transfer(_P0["train"], a, b, _P0["samples"][arm])
    r["sec"] = time.time() - t0
    return arm, a, b, r


def _run_jobs(jobs, res, t0, procs=4):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(procs) as pool:
        for arm, a, b, r in pool.imap_unordered(_p0_job, jobs):
            res[(arm, a, b)] = r
            say(f"  {a} · {b} {arm}: 학습 {r['n_a']:,} / {r['n_b']:,}행 | 쌍 AUC {r['train_auc']} | 짝 정확도 {r['train_pair_acc']} | "
                f"{r['sec'] / 60:.1f}분 [{(time.time() - t0) / 60:.1f}분]")


def cmd_p0():
    t0 = time.time()
    train = load_train()
    samples = {}
    for s in SEEDS:
        for nm in ("C0", "H12F2", "H12F6"):
            f = S1B / f"{nm}_s{s}.parquet"
            if not f.exists():
                stop(f"P0 입력 없음 {rel(f)} (sample을 먼저 돌려야 함)")
            samples[f"{nm}_s{s}"] = pd.read_parquet(f, columns=["text", "model"])
    _P0.update(train=train, samples=samples)
    pairs = T_PAIRS + G_PAIRS
    jobs = [(f"{nm}_s{s}", a, b) for a, b in pairs for s in SEEDS for nm in ("C0", "H12F2", "H12F6")]
    say(f"P0: binary_transfer (analysis_v12/AUG_pairs/eval_generated.py, import) {len(jobs)}회 = (T {len(T_PAIRS)} + G {len(G_PAIRS)}) × 시드 "
        f"{len(SEEDS)} × {{C0, H12-F2, H12-F6}}, 프로세스 4개 | 학습 = Stage 1b 표본의 두 라벨 행, 평가 = train 두 라벨 행")
    res = {}
    _run_jobs(jobs, res, t0)
    auc = lambda nm, s, a, b: res[(f"{nm}_s{s}", a, b)]["train_auc"]
    acc = lambda nm, s, a, b: res[(f"{nm}_s{s}", a, b)]["train_pair_acc"]
    bad = [k for k, r in res.items() if r["train_auc"] is None]
    if bad:
        stop(f"binary_transfer가 값을 못 낸 실행 {bad}")
    sel2 = float(np.mean([auc("H12F2", s, a, b) for a, b in FABLE_PAIRS for s in SEEDS]))
    sel6 = float(np.mean([auc("H12F6", s, a, b) for a, b in FABLE_PAIRS for s in SEEDS]))
    fab = "F6" if sel6 > sel2 else "F2"
    H = f"H12{fab}"

    cell = lambda r: f"{r['train_auc']:.4f} / {r['train_pair_acc']:.4f}"
    rows, D = [], {}
    for grp, plist in (("T", T_PAIRS), ("G", G_PAIRS)):
        say(f"\n== P0 표 {grp} {'목표 8쌍' if grp == 'T' else '가드 6쌍'} (train 전이 쌍 AUC / 같은 프롬프트 짝 정확도; 학습 행 A / B는 C0 기준)")
        say("| 쌍 | 시드 | 학습 행 A / B | C0 | H12-F2 | H12-F6 | F2 − C0 AUC | F6 − C0 AUC | F2 − C0 짝 | F6 − C0 짝 |")
        say("|---|---|---|---|---|---|---|---|---|---|")
        for a, b in plist:
            for s in SEEDS:
                g = {nm: res[(f"{nm}_s{s}", a, b)] for nm in ("C0", "H12F2", "H12F6")}
                v = {f"{nm}_{k}": g[f"H12{nm}"][k2] - g["C0"][k2] for nm in ("F2", "F6") for k, k2 in (("auc", "train_auc"), ("acc", "train_pair_acc"))}
                for k_, x in v.items():
                    D.setdefault((grp, k_), []).append(x)
                say(f"| {a} · {b} | {s} | {g['C0']['n_a']:,} / {g['C0']['n_b']:,} | " + " | ".join(cell(g[nm]) for nm in ("C0", "H12F2", "H12F6"))
                    + f" | {v['F2_auc']:+.4f} | {v['F6_auc']:+.4f} | {v['F2_acc']:+.4f} | {v['F6_acc']:+.4f} |")
                rows.append(dict(group=grp, a=a, b=b, seed=s, **{nm: g[nm] for nm in g}, **v))
        say("  쌍별 두 시드 평균 Δ AUC (F2 − C0 / F6 − C0): " + "; ".join(
            f"{a} · {b} {np.mean([r['F2_auc'] for r in rows if (r['a'], r['b']) == (a, b)]):+.4f} / "
            f"{np.mean([r['F6_auc'] for r in rows if (r['a'], r['b']) == (a, b)]):+.4f}" for a, b in plist))
    mean = lambda grp, k: float(np.mean(D[(grp, k)]))
    p0a_v = mean("T", f"{fab}_auc")
    p0b_v = mean("G", f"{fab}_auc")
    p0a, p0b = p0a_v >= P0A_MIN - 1e-12, p0b_v >= P0B_MIN - 1e-12
    p0 = p0a and p0b
    out = dict(rows=rows, fable_variant=fab, p0_sel_f2=sel2, p0_sel_f6=sel6, p0a=p0a_v, p0b=p0b_v, p0a_ok=p0a, p0b_ok=p0b, p0=p0,
               T_auc_f2=mean("T", "F2_auc"), T_auc_f6=mean("T", "F6_auc"), G_auc_f2=mean("G", "F2_auc"), G_auc_f6=mean("G", "F6_auc"),
               T_acc_f2=mean("T", "F2_acc"), T_acc_f6=mean("T", "F6_acc"), G_acc_f2=mean("G", "F2_acc"), G_acc_f6=mean("G", "F6_acc"))

    # 고른 판의 표본을 H12_s{0,1}로, 학습용 H12_train·C0_train으로 (새 파일)
    man = json.loads(MANIFEST.read_text())
    for s in SEEDS:
        for src, dst in ((S1B / f"{H}_s{s}.parquet", S1B / f"H12_s{s}.parquet"),):
            shutil.copyfile(src, dst)
            man["files"][dst.name] = md5(dst)
    for src, dst in ((S1B / f"{H}_s0.parquet", S1B / "H12_train.parquet"), (S1B / "C0_s0.parquet", S1B / "C0_train.parquet")):
        shutil.copyfile(src, dst)
        man["files"][dst.name] = md5(dst)
        assert man["files"][dst.name] == md5(src)
    man["fable_variant"] = fab
    man["train_files"] = {"H12_train.parquet": dict(md5=man["files"]["H12_train.parquet"], same_as=f"{H}_s0.parquet"),
                          "C0_train.parquet": dict(md5=man["files"]["C0_train.parquet"], same_as="C0_s0.parquet")}
    MANIFEST.write_text(json.dumps(man, indent=1, ensure_ascii=False, default=str))
    out["minutes"] = (time.time() - t0) / 60
    P0_FILE.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    say(f"\n학습용 표본: {rel(S1B / 'H12_train.parquet')} (= {H}_s0, md5 {man['files']['H12_train.parquet']}), "
        f"{rel(S1B / 'C0_train.parquet')} (= C0_s0, md5 {man['files']['C0_train.parquet']}) | manifest 갱신")
    say(f"\n== P0 판정 입력 (design 5장, 실행 전 고정. 판정은 S2)")
    say(f"  P0-sel fable 4쌍 × 2시드 평균 쌍 AUC: H12(F2) {sel2:.4f} ({sel2:.6f}), H12(F6) {sel6:.4f} ({sel6:.6f}) → F6 > F2 {tf(sel6 > sel2)} → 고른 판 {fab}")
    say(f"  H12(F2) − C0: T 8쌍 × 2시드 평균 쌍 AUC Δ {out['T_auc_f2']:+.4f} ({out['T_auc_f2']:+.6f}), G 6쌍 {out['G_auc_f2']:+.4f} ({out['G_auc_f2']:+.6f}) | "
        f"짝 정확도 Δ T {out['T_acc_f2']:+.4f}, G {out['G_acc_f2']:+.4f}")
    say(f"  H12(F6) − C0: T 8쌍 × 2시드 평균 쌍 AUC Δ {out['T_auc_f6']:+.4f} ({out['T_auc_f6']:+.6f}), G 6쌍 {out['G_auc_f6']:+.4f} ({out['G_auc_f6']:+.6f}) | "
        f"짝 정확도 Δ T {out['T_acc_f6']:+.4f}, G {out['G_acc_f6']:+.4f}")
    say(f"  P0-a T 8쌍 × 2시드 평균 쌍 AUC Δ(H12({fab}) − C0) {p0a_v:+.4f} ({p0a_v:+.6f}) ≥ +0.0050 -> {tf(p0a)}")
    say(f"  P0-b G 6쌍 × 2시드 평균 쌍 AUC Δ(H12({fab}) − C0) {p0b_v:+.4f} ({p0b_v:+.6f}) ≥ −0.0050 -> {tf(p0b)}")
    say(f"  P0 = P0-a 그리고 P0-b -> {tf(p0)}")
    say(f"저장: {rel(P0_FILE)} | {(time.time() - t0) / 60:.1f}분")
    say("### H12 P0 끝")


def cmd_p0ref():
    """참고 (판정 무관): 풀 전체로 같은 binary_transfer. A = 2.3 표 '풀 전체 (A)'(정제 풀 + 추가 행, P0-sel로 고른 fable 판), V9 = v9 풀."""
    t0 = time.time()
    if not P0_FILE.exists():
        stop(f"{rel(P0_FILE)} 없음 (p0를 먼저)")
    fab = json.loads(P0_FILE.read_text())["fable_variant"]
    train = load_train()
    pool, _ = load_v9pool(train)
    clean = clean_flags(pool)["clean"]
    add = load_add(fab)
    v9 = pool[["text", "model"]]
    full_a = pd.concat([pool.loc[clean, ["text", "model"]], add[["text", "model"]]], ignore_index=True)
    _P0.update(train=train, samples={"V9": v9, "A": full_a})
    del pool
    jobs = [(arm, a, b) for a, b in T_PAIRS + G_PAIRS for arm in ("V9", "A")]
    say(f"P0 참고: 풀 전체 binary_transfer {len(jobs)}회 (V9 = v9 풀 {len(v9):,}행, A = 정제 풀 + 추가 행(fable {fab}) {len(full_a):,}행), 프로세스 2개")
    res = {}
    _run_jobs(jobs, res, t0, procs=2)
    say("\n== P0 참고 표 (풀 전체; 판정 무관): | 군 | 쌍 | V9 쌍 AUC / 짝 | A 쌍 AUC / 짝 | A − V9 AUC |")
    out = {}
    for grp, plist in (("T", T_PAIRS), ("G", G_PAIRS)):
        ds = []
        for a, b in plist:
            r9, ra = res[("V9", a, b)], res[("A", a, b)]
            d = ra["train_auc"] - r9["train_auc"]
            ds.append(d)
            out[f"{a}|{b}"] = dict(V9=r9, A=ra)
            say(f"| {grp} | {a} · {b} | {r9['train_auc']:.4f} / {r9['train_pair_acc']:.4f} | {ra['train_auc']:.4f} / {ra['train_pair_acc']:.4f} | {d:+.4f} |")
        say(f"  {grp} 평균 Δ AUC (A − V9) {np.mean(ds):+.4f}")
        out[f"{grp}_mean"] = float(np.mean(ds))
    (OUT / "p0_ref.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    say(f"저장: {rel(OUT / 'p0_ref.json')} | {(time.time() - t0) / 60:.1f}분")
    say("### H12 P0 참고 끝")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"add": cmd_add, "check": cmd_check, "sample": cmd_sample, "p0": cmd_p0, "p0ref": cmd_p0ref}.get(cmd)
    if fn is None:
        sys.exit(__doc__)
    fn()
