# 실험 15-H4 학습 스크립트: H3m(Qwen3-8B-Base 앞 18층 L18A) Stage 1 어댑터에서 새 공개 행 38,193행으로 Stage 1을 1 epoch 이어 학습(Stage 1b)
# → Stage 2 fold 0~4 시드 42 → oof.npz (이 PC RTX 3060).
# analysis_v15/H3_qwen8b_l24/train_h3.py를 복사해 analysis_v15/H4_newrows/design.md 3장 표의 "H4에서 바꾸는 것"만 바꿨습니다. "H4:" 표시가 바꾼 줄입니다.
#   (H3 설명) 몸통: AutoModel(= Qwen3Model).from_pretrained(config.num_hidden_layers = keep, config.layer_types도 앞 keep개로 자름,
#         nf4 4비트 double quant, compute bf16, device_map {"": 0}, sdpa). trunk.norm = Identity. LoRA A·B는 base와 같은 장치에 fp32.
#   L18A: 앞 18층, 깊이 [2, 4, 6, 9, 12, 15, 18], LoRA q·k·v·o (72개), echo: 접두 + 지문 + "\n\n" + 지문(사본당 383토큰), 두 번째 사본만 풀링.
#   pad 151643(오른쪽, attention_mask로 가림), bf16 autocast(GradScaler 없음), gradient checkpointing 켬.
#   H4: Stage 1 데이터 = 새 행 parquet(lora_pool_mode "newrows", md5·본문 sha1 확인, 18라벨 밖·train 정규화 본문 같음·고정 풀 정규화 본문 같음 행 뺌,
#       h4_cap_per_label이 있으면 라벨마다 그 수까지 default_rng(42) 비복원 추출·원래 순서 유지), 라벨 균형 가중치(H3m 식).
#   H4: Stage 1 시작점 = H3m Stage 1 어댑터(md5 확인, 저장값 lora_pool_mode "full" 기대), AdamW·스케줄은 새로. Stage 1b 체크포인트가 있으면 그 상태로 이어 함.
#   H4: 탐침 없음. run_h4_gpu.sh가 복사한 H3m probe.json(P3 8 x 1, checkpointing)만 적용. Stage 1 warmup = max(1, ⌊0.03 x 스텝⌋).
#   H4: Stage 1 곡선 = 0% 점(학습 전, T9) + 12.5%마다 8점. 12.5% 점에서 (경과 학습 분 ÷ 0.125)/60 + 2.4시간 > 16시간이면 체크포인트를 남기고 멈춤.
#
# 사용 (저장소 루트에서, run_h4_gpu.sh가 probe.json 복사·nohup·로그를 맡음):
#   python -u analysis_v15/H4_newrows/train_h4.py --stage main --struct L18A
# 같은 명령을 다시 돌리면 체크포인트·저장된 가중치에서 이어 합니다.
# 끝 표시 줄: "== H4 MAIN GPU DONE ==", 실패 "== H4 FAIL ==" (종료 코드 1), 예산 초과 "== H4 OVER BUDGET ==" (종료 코드 3).
# 대회 지문 원문은 출력하지 않습니다.
import argparse
import os
import shutil
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["main"], default="main")  # H4: main만 (p0 경로 막음)
ap.add_argument("--struct", choices=["L18A"], default="L18A")  # H4: H3m과 같은 L18A만
ARGS = ap.parse_args()
DONE_MARK = "== H4 MAIN GPU DONE =="  # H4
FAIL_MARK = "== H4 FAIL =="  # H4
OVER_MARK = "== H4 OVER BUDGET =="  # H4: 12.5% 점 다시 셈이 main_budget_h를 넘으면 (설계 4장), 종료 코드 3


def _excepthook(tp, val, tb):
    """잡지 못한 예외는 Traceback을 찍고 실패 표시 줄을 남긴 뒤 종료 코드 1로 끝냅니다."""
    traceback.print_exception(tp, val, tb)
    print(f"{FAIL_MARK} {tp.__name__}: {val}", flush=True)
    sys.exit(1)


sys.excepthook = _excepthook

# H3: 구조별 값 (설계 2.2절 표). T2 기대값은 식으로: 층당 LoRA(L24M 1,212,416 / L18A 425,984) x 층 + LayerNorm 8,192 x 깊이 + 머리 4,096 x 깊이 x 18 + 18
STRUCTS = {
    "L24M": dict(keep_layers=24, depths=[2, 4, 6, 8, 12, 16, 20, 24], echo_input=False,
                 lora_targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                 h3_expect=dict(model_type="qwen3", hidden_size=4096, num_hidden_layers=36, keep=24, n_linear4bit=168, n_lora=168,
                                n_trainable=29753362, missing=0, unexpected=12 * 11 + 1)),
    "L18A": dict(keep_layers=18, depths=[2, 4, 6, 9, 12, 15, 18], echo_input=True,
                 lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
                 h3_expect=dict(model_type="qwen3", hidden_size=4096, num_hidden_layers=36, keep=18, n_linear4bit=126, n_lora=72,
                                n_trainable=8241170, missing=0, unexpected=18 * 11 + 1)),
}
# 단계별 기본값 (NTL_CFG가 있으면 그 뒤에 덮어씀)
STAGE_CFG = {  # H3: P0는 예산 A 표본·fold 0 시드 두 개, main은 풀 전체·fold 0~4 시드 42·test = fold 5개 평균
    "p0": dict(lora_stage2_seeds=[42, 1042], lora_fold_subset=[0], lora_test="none", lora_pool_mode="sample",
               stage1_budget_h=6.5, probe_max_stage1_h=6.0, h3_expect_stage1_rows=44984),
    "main": dict(lora_stage2_seeds=[42], lora_fold_subset=[0, 1, 2, 3, 4], lora_test="folds", lora_pool_mode="newrows",  # H4
                 stage1_budget_h=13.2, probe_max_stage1_h=None, h3_expect_stage1_rows=38193, main_budget_h=16.0, lora_mem_probe=False),
}[ARGS.stage]
os.environ.setdefault("NTL_INPUT", str(ROOT / "data"))
os.environ.setdefault("NTL_WORK", str(ROOT / "out/v15/H4/run_main"))  # H4
os.environ.setdefault("NTL_BASE_MODEL", "/home/linux/jw/models/Qwen3-8B-Base")
os.environ.setdefault("NTL_OUT", str(ROOT / "out/v15/H4"))  # H4: h4_gpu_main.json, oof.npz
Path(os.environ["NTL_WORK"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["NTL_OUT"]).mkdir(parents=True, exist_ok=True)

# ==== 셀 8 ====
import gc, glob, hashlib, json, math, os, re, time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

T0 = time.time()
INPUT_ROOT = Path(os.environ.get("NTL_INPUT", "/kaggle/input"))
WORK_DIR = Path(os.environ["NTL_WORK"])
OUT_DIR = Path(os.environ["NTL_OUT"])

CFG = dict(
    seed=42,
    n_folds=5,
    # LoRA 분류기
    use_lora=True,
    force_lora=False,            # GPU가 없어도 실행(동작 점검용)
    struct=ARGS.struct,          # H3: L24M | L18A
    lora_r=16, lora_alpha=32, lora_dropout=0.05,
    head_lr_mult=5,              # 분류 헤드는 LoRA보다 빠르게 학습
    max_len=384, batch_size=8,   # H3: echo 없음이면 접두 포함 입력 길이(접두 + 지문 최대 383토큰), echo면 사본당 지문 383토큰
    grad_accum=1,                # 마이크로 배치 몇 개마다 가중치를 갱신할지 (실효 배치 = batch_size * grad_accum). 탐침이 정함
    predict_batch_size=16,       # 추론 배치 16
    bos_id=151643,               # H3: 접두 토큰 <|endoftext|> (Qwen3 config bos_token_id). 풀링에서 뺌
    pad_id=151643,               # H3: Qwen3 pad_token과 같음, 오른쪽 패딩, attention_mask로 가림
    echo_sep="\n\n",             # H3: L18A echo 구분 (v12-H6·v14-H6과 같음)
    lora_test="none",            # "none" = test 로짓 안 만듦(P0), "folds" = fold 모델 5개 평균
    lora_pool_mode="sample",     # "sample" = 라벨당 lora_pool_per_label개를 match_weight 비례로 추출(예산 A), "full" = 풀 전체(예산 B)
    lora_pool_per_label=2500,    # 약 45,000행
    lora_pool_balance=True,      # Stage 1 손실에 라벨 균형 가중치 (풀 행 수 / 라벨 수) / (그 라벨의 풀 행 수). 평균 1
    lora_drop_train_prompt_ids=True,  # 출처의 프롬프트 id가 train prompt_id와 같은 풀 행을 Stage 1에서 뺌
    stage1_epochs=1, stage1_lr=2e-4,
    stage1_budget_h=6.5,         # H3: p0 4.1-4(b) 6.5시간. main은 None이면 40 - (탐침 기준 Stage 2·예측 추정 + 0.5)시간 (6.1-4(b))
    stage1_frac=1.0,             # H3: 6.1-4(a) 기본값용. 배치 순서(seed 42)의 앞 이 비율 갱신에서 Stage 1을 끝냄(cosine은 줄인 스텝 수로 다시 잡음)
    main_budget_h=40.0,          # H3: 본 학습 GPU 승인 범위 (Stage 1 + Stage 2 5 fold + 예측)
    h3_speed_ratio=1.0,          # H3m(설계 10.1): main 40시간 점검에서 탐침 예상 합계에 곱하는 실측 비 r (P0 실측 ÷ P0 탐침). Stage 1 시간 예산(6.1-4(b))에는 안 씀
    probe_max_stage1_h=6.0,      # H3: p0 4.1-4(a). main은 None(대신 main_budget_h로 전체 예상을 봄)
    stage1_ckpt_min=30,          # 30분마다 체크포인트
    stage2_epochs=2, stage2_lr=5e-5, stage2_budget_h=1.5,
    lora_stage2_seed=42,         # Stage 2 배치 순서(seed + epoch)와 dropout 난수. 시드마다 바꿔 씀
    lora_stage2_seeds=[42],      # 이 실행에서 Stage 2를 돌릴 시드 (순서대로)
    lora_file_tag="v15h4",       # H4: 모든 LoRA 파일 이름 ntl_lora_{tag}_*
    lora_grad_ckpt=True,         # gradient checkpointing 켬 (use_reentrant=False)
    lora_mem_probe=True,         # Stage 1 전에 마이크로 배치 설정 P1~P4를 재고 하나를 고름 (probe.json)
    lora_fold_subset=[0],        # Stage 2에서 학습할 fold
    lora_stage1_eval_points=8,   # H3: Stage 1 스텝의 12.5%마다 train fold 0으로 검증 손실·BA (8점)
    pool_path="data/open-pool/ntl_open_pool.parquet",  # data/ 아래에 같은 이름 파일이 둘이라 고정판을 직접 지정
    pool_md5="10d1c13b5a9f9a8c3c2cf64a1d4508b8",
    gpu_mem_cap_gib=10.5,        # set_per_process_memory_fraction 상한 (WSL에서 넘치면 느려지는 대신 OOM이 나게)
    stage1_skip_max=0.01,        # 4.1-4(c) / 6.1-4(c): 비정상 손실로 건너뛴 마이크로 배치가 Stage 1의 1%를 넘으면 멈춤
    quant_4bit=True,             # nf4 (GPU에서만. CPU 점검은 양자화 없이 nn.Linear fp32)
    h3_expect_stage1_rows=44984,  # T3 (p0 예산 A 44,984, main 풀 전체는 설계 2.3절 행 수)
    h3_h6_rows="out/v14/H6/run/ntl_lora_v14h6_stage1_rows.npz",  # T3: 예산 A 표본 지문 md5 대조 (v14-H6 Gemma 표본)
    # CPU 점검(smoke_cpu.py) 전용. 실제 실행에서는 모두 None
    h3_smoke_limit=None,         # Stage 1 행 수와 Stage 2 학습 행 수를 이만큼으로 자름
    h3_fake_probe=None,          # {후보 이름: 가짜 최대 메모리 GiB}
    h3_fake_oom=None,            # [가짜 OOM 후보 이름]
    h3_fake_s_per_step=None,     # {후보 이름: 가짜 s/스텝}
    h3_smoke_stop_step=None,     # Stage 1을 이 스텝에서 예산 도달처럼 끊음 (체크포인트·이어 하기 점검)
    # H4 (design.md 3장 새 CFG)
    h4_rows_path="out/v15/H4/h4_new_rows.parquet",  # 새 공개 행 (S1 입력, 읽기만)
    h4_rows_md5="39fab83b6ee42043ab5fec22001ca586",
    h4_init="out/v15/H3/run_main/ntl_lora_v15h3_stage1.pt",  # H3m Stage 1 어댑터 (읽기만)
    h4_init_md5="9087ff0e8b1426e67f1b6b1ba90b0a82",
    h4_init_pool_mode="full",    # 이어 시작 어댑터의 저장값 lora_pool_mode (H3m)
    h4_probe_md5="6f79b94b4a0335446f67f5d786d7ab51",  # run_h4_gpu.sh가 복사한 H3m run_main/probe.json (None이면 확인 안 함, CPU 점검)
    h4_backbone_rev="49e3418fbbbca6ecbdf9608b4d22e5a407081db4",  # Qwen/Qwen3-8B-Base revision (기록)
    stage1_warmup_frac=0.03,     # Stage 1(b)에만: warmup = max(1, ⌊0.03 x 스텝⌋). Stage 2는 H3m 그대로 ⌊n/20⌋
    h4_cap_per_label=None,       # 설계 4장 기본값용: 라벨마다 이 수를 넘으면 default_rng(42)로 비복원 추출 (원래 순서 유지)
    h4_expect_per_label={"gemini-3.7-flash": 6202, "claude-sonnet-5": 5114, "claude-opus-4-8": 4435, "claude-opus-4-6": 4403,
                         "claude-opus-5": 4033, "gemini-3.8-flash": 3979, "claude-fable-5": 2764, "glm-5.3-flash": 1587,
                         "gpt-5.6-luna": 1229, "glm-5.3": 1199, "gpt-5.6-sol": 989, "gpt-5.6-terra": 954, "gemini-3.6-flash": 541,
                         "gpt-5.5": 378, "gemini-3.1-pro-preview": 221, "gpt-6-astra": 84, "kimi-k3": 81},  # T3 (design 2장, cap 전)
    h4_expect_dropped={"label": 0, "train": 0, "pool": 0, "prompt": 0},  # T3: 걸러져 빠진 행 (prompt는 prompt_key = train prompt_id, 기록·점검)
    h4_expect_w=(0.362, 27.74),  # T3: 라벨 균형 가중치 최소·최대 (cap 없을 때만 점검, 소수 셋째·둘째 자리 반올림)
    h4_t9_ba=0.5630, h4_t9_loss=1.1614, h4_t9_tol=0.01,  # T9: H3m 곡선 100% 점 (0% 점이 이 값과 0.01 안)
    h4_extra_h=2.4,              # 12.5% 점 다시 셈: (Stage 1b 경과 학습 분 ÷ 0.125)/60 + 2.4시간 (곡선·Stage 2·예측·준비)
)
CFG.update(STRUCTS[ARGS.struct])
CFG.update(STAGE_CFG)
CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기
if CFG["h4_cap_per_label"] is not None and "h3_expect_stage1_rows" not in json.loads(os.environ.get("NTL_CFG", "{}")):
    # H4 설계 4장: cap이면 기대 행 수 = 라벨마다 min(수, cap)의 합 (3,000이면 28,027)
    CFG["h3_expect_stage1_rows"] = sum(min(v, CFG["h4_cap_per_label"]) for v in CFG["h4_expect_per_label"].values())
np.random.seed(CFG["seed"])
print(f"== H4 시작: stage {ARGS.stage} | 구조 {ARGS.struct} | 작업 폴더 {WORK_DIR} | 산출 폴더 {OUT_DIR} | 백본 {os.environ['NTL_BASE_MODEL']} | "
      f"tag {CFG['lora_file_tag']} | Stage 1 {CFG['lora_pool_mode']} (stage1_frac {CFG['stage1_frac']}) | Stage 2 시드 {CFG['lora_stage2_seeds']} | "
      f"fold {CFG['lora_fold_subset']} | lora_test {CFG['lora_test']} | {time.strftime('%F %T')}", flush=True)
print("CFG", json.dumps({k: v for k, v in CFG.items()}, ensure_ascii=False, default=str), flush=True)
print(f"외부 가중치: 백본 {os.environ['NTL_BASE_MODEL']} (Qwen/Qwen3-8B-Base, revision {CFG['h4_backbone_rev']}) + 우리 H3m Stage 1 어댑터 "
      f"{CFG['h4_init']} (md5 {CFG['h4_init_md5']})뿐. 남이 학습한 가중치·어댑터 없음", flush=True)  # H4

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L2I = {name: i for i, name in enumerate(LABELS)}
K = len(LABELS)
CHECKS = {}   # H3: T1~T8 값, H4: T9 (h4_gpu_main.json)
RUN_STATS = {}  # 단계별 스텝·시간·건너뜀
PEAKS = []    # Stage 1 검증 예측 직전의 학습 GPU 최대 메모리 (예측 뒤 다시 잼)


def elapsed():
    return f"{(time.time() - T0) / 60:.1f}분"


def locate_competition_dir():
    for cand in (INPUT_ROOT / "competitions/name-that-llm", INPUT_ROOT / "name-that-llm"):
        if (cand / "train.csv").exists():
            return cand
    hits = glob.glob(str(INPUT_ROOT / "**/sample_submission.parquet"), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{INPUT_ROOT} 아래에서 대회 데이터를 찾지 못했습니다.")
    return Path(hits[0]).parent


def find_optional(name):
    hits = sorted(glob.glob(str(INPUT_ROOT / f"**/{name}"), recursive=True))
    return Path(hits[0]) if hits else None


def peak_rss_gb():
    """지금까지 이 프로세스가 쓴 메모리의 최댓값(GB). /proc이 없는 환경(macOS 등)에서는 None."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return None


def md5_file(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()

# ==== 셀 10 ====
COMP = locate_competition_dir()
train = pd.read_csv(COMP / "train.csv")
test = pd.read_csv(COMP / "test.csv")
train["text"] = train["text"].astype(str)
test["text"] = test["text"].fillna("").astype(str)
assert set(train.model) == set(LABELS), "라벨 집합이 대회 안내와 다릅니다."

y = train.model.map(L2I).values
groups = train.prompt_id.values

pool_path = ROOT / CFG["pool_path"]  # find_optional은 data/aug_pairs/의 다른 파일을 먼저 찾으므로 고정판 경로를 씀
pool = None
H4_FILTER = {}  # H4: T3 걸러내기 수
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()  # train_h3.py와 같은 정규화 (train·고정 풀 겹침)


def norm_sha1(t):
    """H4: 본문 sha1 = sha1(" ".join(text.lower().split())) (R7 make_proxy.py norm_sha1, parquet sha1 열)."""
    return hashlib.sha1(" ".join(t.lower().split()).encode("utf-8")).hexdigest()


def cap_per_label(models, cap, seed=42):
    """H4 설계 4장 기본값: 라벨마다 cap을 넘는 라벨만 np.random.default_rng(seed)로 cap개 비복원 추출합니다.
    라벨은 LABELS 순서로 돌며 난수를 씁니다. 돌려주는 것은 남길 행의 bool 마스크(원래 순서 유지)."""
    models = np.asarray(models)
    keep = np.ones(len(models), dtype=bool)
    if cap is None:
        return keep
    rng = np.random.default_rng(seed)
    for lab in LABELS:
        idx = np.where(models == lab)[0]
        if len(idx) > cap:
            keep[idx] = False
            keep[np.sort(rng.choice(idx, cap, replace=False))] = True
    return keep


def load_new_rows():
    """H4: 새 행 parquet(md5 확인) → 본문 sha1 일치 확인 → 18라벨 밖·train 정규화 본문 같음·고정 풀 정규화 본문 같음·
    prompt_key = train prompt_id 행을 빼고 수를 H4_FILTER에 적음 → (cap) → DataFrame(text, model)."""
    rp = ROOT / CFG["h4_rows_path"]
    md5 = md5_file(rp)
    print(f"새 행 파일 {rp} md5 {md5} (기대 {CFG['h4_rows_md5']})", flush=True)
    assert md5 == CFG["h4_rows_md5"], f"T3 실패: 새 행 parquet md5 {md5} != {CFG['h4_rows_md5']}"
    d = pd.read_parquet(rp, columns=["id", "sha1", "model", "prompt_key", "text"])
    n0 = len(d)
    d["text"] = d["text"].astype(str)
    sha_ok = d.text.map(norm_sha1).values == d.sha1.astype(str).values
    dup_sha1, dup_id = int(d.sha1.duplicated().sum()), int(d.id.duplicated().sum())
    print(f"새 행 {n0:,}행 | 본문 sha1 일치 {int(sha_ok.sum()):,}/{n0:,} | sha1 중복 {dup_sha1} / id 중복 {dup_id}", flush=True)
    assert sha_ok.all(), f"T3 실패: 본문 sha1이 맞지 않는 행 {int((~sha_ok).sum())}개"
    out_lab = ~d.model.isin(LABELS).values
    tn = d.text.map(norm)
    in_train = tn.isin(set(train.text.map(norm))).values & ~out_lab
    pmd5 = md5_file(pool_path)
    assert pmd5 == CFG["pool_md5"], f"Open Pool 고정판이 아닙니다 ({pmd5})."
    pool_norm = set(pd.read_parquet(pool_path, columns=["text"]).text.astype(str).map(norm))
    in_pool = tn.isin(pool_norm).values & ~out_lab & ~in_train
    del pool_norm
    in_prompt = d.prompt_key.astype(str).isin(set(train.prompt_id.astype(str))).values & ~out_lab & ~in_train & ~in_pool
    drop = out_lab | in_train | in_pool | in_prompt
    H4_FILTER.update(rows_in=n0, sha1_match=int(sha_ok.sum()), dup_sha1=dup_sha1, dup_id=dup_id, file_md5=md5,
                     dropped=dict(label=int(out_lab.sum()), train=int(in_train.sum()), pool=int(in_pool.sum()), prompt=int(in_prompt.sum())))
    print(f"새 행 걸러내기: 18라벨 밖 {int(out_lab.sum())} / train 정규화 본문 같음 {int(in_train.sum())} / 고정 풀 정규화 본문 같음 "
          f"{int(in_pool.sum())} / prompt_key = train prompt_id {int(in_prompt.sum())} -> 남은 {int((~drop).sum()):,}행", flush=True)
    d = d[~drop].reset_index(drop=True)
    H4_FILTER["rows_after_filter"] = len(d)
    if CFG["h4_cap_per_label"] is not None:
        keep = cap_per_label(d.model.values, CFG["h4_cap_per_label"], seed=42)
        print(f"h4_cap_per_label {CFG['h4_cap_per_label']}: {len(d):,}행 -> {int(keep.sum()):,}행 (라벨마다 default_rng(42) 비복원, 원래 순서 유지)", flush=True)
        d = d[keep].reset_index(drop=True)
    H4_FILTER["rows_used"] = len(d)
    return d[["text", "model"]]


if not (WORK_DIR / f"ntl_lora_{CFG['lora_file_tag']}_stage1.pt").exists():  # H3: Stage 1 가중치가 없을 때만 풀을 읽음
    assert CFG["lora_pool_mode"] == "newrows", CFG["lora_pool_mode"]  # H4: 새 행만 (고정 풀은 겹침 검사에만 읽음)
    pool = load_new_rows()

print(f"train {train.shape}, 프롬프트 {train.prompt_id.nunique()}개, test {test.shape}")
print("Stage 1b 새 행:", f"{len(pool):,}개 지문" if pool is not None else "읽지 않음 (Stage 1b는 저장된 가중치)")

# ==== 셀 14 ====
# 이 PC의 scikit-learn 1.9.1 StratifiedGroupKFold는 Kaggle 분할과 다르므로 analysis_v4/oof_v4.npz의 fold(Kaggle 분할)를 씁니다.
_v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
_v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
_t1 = dict(ids_v10=bool((_v10["ids"].astype(str) == train.id.astype(str).values).all()), y_v10=bool((_v10["y"] == y).all()),
           y_v4=bool((_v4["y"] == y).all()), pid_v4=bool((_v4["prompt_id"].astype(str) == train.prompt_id.astype(str).values).all()),
           labels_v4=list(_v4["labels"]) == LABELS)
FOLD_OF = _v4["fold"].astype(int)
cv_folds = [(np.where(FOLD_OF != k)[0], np.where(FOLD_OF == k)[0]) for k in range(CFG["n_folds"])]
_t1["group_ok"] = all(len(set(groups[a]) & set(groups[b])) == 0 for a, b in cv_folds)
_t1["fold0_rows_540"] = len(cv_folds[0][1]) == 540  # T1
print(f"T1 fold = analysis_v4/oof_v4.npz fold (로컬 StratifiedGroupKFold로 만들지 않음), ids·y = analysis_v10/oof_v10.npz | 점검 {_t1} | "
      f"fold별 행 {[len(b) for _, b in cv_folds]} -> {all(_t1.values())}", flush=True)
CHECKS["T1"] = dict(_t1, ok=all(_t1.values()))
assert all(_t1.values()), f"T1 실패: {_t1}"

# ==== 셀 16 sample_pool ====
def sample_pool(n_per_label, seed=0):
    """라벨당 최대 n개를 match_weight에 비례해 비복원 추출합니다."""
    if pool is None:
        return None
    rng = np.random.default_rng(seed)
    picks = []
    for _, g in pool.groupby("model"):
        w = g.match_weight.fillna(0).to_numpy(dtype=float)
        k = min(n_per_label, int((w > 0).sum()))
        picks.append(g.index.to_numpy()[rng.choice(len(g), k, replace=False, p=w / w.sum())])
    return pool.loc[np.concatenate(picks)].reset_index(drop=True)

# ==== 셀 18 ====
import torch
from torch import nn
from torch.nn import functional as F


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def find_base_model():
    # 백본은 NTL_BASE_MODEL(저장소 밖 폴더)로만 받습니다. safetensors가 나뉘어 있어 config.json으로 확인
    p = os.environ.get("NTL_BASE_MODEL")
    return p if p and Path(p, "config.json").exists() else None


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        dv = base.weight.device  # base(4비트)와 같은 장치에 fp32로 만듦
        self.A = nn.Linear(base.in_features, r, bias=False, device=dv, dtype=torch.float32)
        self.B = nn.Linear(r, base.out_features, bias=False, device=dv, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        delta = self.B(self.A(self.drop(x.to(self.A.weight.dtype))))
        return self.base(x) + (delta * self.scale).to(x.dtype)


def add_lora(trunk, targets):  # H3: 대상은 구조별 CFG["lora_targets"]
    for p in trunk.parameters():
        p.requires_grad_(False)
    n = 0
    for module in list(trunk.modules()):
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, nn.Linear):  # bnb Linear4bit도 nn.Linear의 하위 클래스
                setattr(module, name, LoRALinear(child, CFG["lora_r"], CFG["lora_alpha"], CFG["lora_dropout"]))
                n += 1
    assert n > 0, "LoRA를 붙일 층을 찾지 못했습니다."
    return n


class StyleClassifier(nn.Module):
    def __init__(self, trunk, depths, n_classes, amp_dtype):
        super().__init__()
        self.trunk, self.depths, self.amp_dtype = trunk, depths, amp_dtype
        hidden = trunk.config.hidden_size
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in depths)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden * len(depths), n_classes)

    def forward(self, input_ids, attention_mask, pool_mask):
        ctx = torch.autocast("cuda", dtype=self.amp_dtype) if self.amp_dtype is not None else nullcontext()  # bf16 autocast
        with ctx:
            out = self.trunk(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        mask = pool_mask.unsqueeze(-1).float()  # H3: echo 없음이면 접두 뒤 지문 전체, echo면 두 번째 사본만
        feats = []
        for depth, norm in zip(self.depths, self.norms):
            pooled = (out.hidden_states[depth].float() * mask).sum(1) / mask.sum(1).clamp(min=1)
            feats.append(norm(pooled))
        return self.head(self.drop(torch.cat(feats, dim=-1)))


def load_trunk(base_dir, device):
    """H3: s2_feas.py 방식. 앞 keep층만 남긴 config(layer_types도 앞 keep개)로 AutoModel(Qwen3Model)을 읽음.
    GPU면 nf4 4비트(임베딩 bf16), CPU 점검이면 fp32 nn.Linear."""
    from transformers import AutoConfig, AutoModel
    cfg = AutoConfig.from_pretrained(base_dir)
    n_orig = cfg.num_hidden_layers
    keep = min(CFG["keep_layers"], n_orig)
    cfg.num_hidden_layers = keep
    if getattr(cfg, "layer_types", None):  # H3: Qwen3 config의 층별 어텐션 종류도 앞 keep개로
        cfg.layer_types = cfg.layer_types[:keep]
    kw = dict(config=cfg, attn_implementation="sdpa", output_loading_info=True)
    if device.type == "cuda" and CFG["quant_4bit"]:
        from transformers import BitsAndBytesConfig
        kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                         bnb_4bit_compute_dtype=torch.bfloat16),
                  dtype=torch.bfloat16, device_map={"": 0})
    else:
        kw.update(dtype=torch.float32)
    t = time.time()
    trunk, linfo = AutoModel.from_pretrained(base_dir, **kw)
    lt = getattr(trunk.config, "layer_types", None)
    info = dict(model_class=type(trunk).__name__, layer_types_len=None if lt is None else len(lt),
                layer_types_set=None if lt is None else sorted(set(lt)), model_type=cfg.model_type, hidden_size=cfg.hidden_size, num_hidden_layers=n_orig, keep=len(trunk.layers),
                missing=sorted(linfo["missing_keys"]), unexpected=sorted(linfo["unexpected_keys"]), load_sec=round(time.time() - t, 1),
                emb_dtype=str(trunk.embed_tokens.weight.dtype), emb_device=str(trunk.embed_tokens.weight.device))
    try:
        import bitsandbytes as bnb
        info["n_linear4bit"] = sum(1 for m in trunk.modules() if isinstance(m, bnb.nn.Linear4bit))
    except ImportError:
        info["n_linear4bit"] = 0
    return trunk, info


def build_classifier(base_dir, device):
    import transformers
    from transformers import AutoTokenizer
    transformers.logging.set_verbosity_error()
    tok = AutoTokenizer.from_pretrained(base_dir, padding_side="right")
    assert tok.convert_ids_to_tokens(CFG["bos_id"]) == "<|endoftext|>" and tok.pad_token_id == CFG["pad_id"], (
        tok.convert_ids_to_tokens(CFG["bos_id"]), tok.pad_token_id)  # H3: Qwen3 토크나이저는 BOS를 붙이지 않음 -> 접두 151643을 직접 붙임
    if device.type == "cuda":
        assert torch.cuda.get_device_capability(0)[0] >= 8, "H3은 bf16 GPU(3060)를 전제로 합니다."
        amp = torch.bfloat16  # bf16 autocast, GradScaler 없음
    else:
        amp = None
    trunk, info = load_trunk(base_dir, device)
    trunk.norm = nn.Identity()  # 마지막 정규화는 쓰지 않고 은닉 상태를 그대로 사용
    torch.manual_seed(CFG["seed"])  # LoRA A·헤드 초기화 난수 고정 (v9에는 없음, 재현용)
    n_lora = add_lora(trunk, tuple(CFG["lora_targets"]))
    depths = [d for d in CFG["depths"] if d <= info["keep"]]
    model = StyleClassifier(trunk, depths, K, amp)
    model.norms.to(device)  # 머리만 옮김. 모델 전체 .to(device)는 부르지 않음(4비트 가중치)
    model.head.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_by = {t: sum(1 for n_, m in trunk.named_modules() if isinstance(m, LoRALinear) and n_.endswith("." + t)) for t in CFG["lora_targets"]}
    print(f"LoRA 층 {n_lora}개 (종류별 {n_by}), 학습 파라미터 {trainable:,}개, 깊이 {depths} | 몸통 {info['model_class']} | "
          f"layer_types {info['layer_types_len']}개 {info['layer_types_set']}")
    info.update(n_lora=n_lora, n_trainable=trainable, attn=trunk.config._attn_implementation, depths=depths, n_lora_by_type=n_by)
    check_backbone_config(info)
    lora_dev = {str(m.A.weight.device) + "/" + str(m.A.weight.dtype) for m in trunk.modules() if isinstance(m, LoRALinear)}
    gpu_w = (torch.cuda.memory_allocated() / 2**30) if device.type == "cuda" else sum(p.numel() * p.element_size() for p in model.parameters()) / 2**30
    print(f"가중치: {device} {gpu_w:.2f}GiB (nf4 몸통 + 임베딩 {info['emb_dtype']} + LoRA + 머리) | LoRA A·B 장치/dtype {sorted(lora_dev)} | "
          f"머리 {model.head.weight.device} | 몸통 읽기 {info['load_sec']}초", flush=True)
    info["weights_gib"] = round(gpu_w, 3)
    CHECKS["T2"]["weights_gib"] = round(gpu_w, 3)
    CHECKS["T2"]["lora_device_dtype"] = sorted(lora_dev)
    set_grad_ckpt(model, CFG["lora_grad_ckpt"])
    return model, tok


def check_backbone_config(info):
    """H3 T2: 읽은 백본이 Qwen3-8B-Base 앞 keep층(nf4)인지 확인합니다. CPU 점검은 h3_expect를 작은 모델 값으로 바꿉니다."""
    ex = CFG["h3_expect"]
    got = dict(model_type=info["model_type"], hidden_size=info["hidden_size"], num_hidden_layers=info["num_hidden_layers"],
               keep=info["keep"], n_linear4bit=info["n_linear4bit"], n_lora=info["n_lora"], n_trainable=info["n_trainable"],
               missing=len(info["missing"]), unexpected=len(info["unexpected"]))
    ok = got == ex and info["layer_types_len"] in (None, info["keep"])  # H3: layer_types도 keep개
    print(f"T2 백본 config: 몸통 {info['model_class']} / layer_types {info['layer_types_len']}개 / model_type {got['model_type']} / hidden {got['hidden_size']} / 원래 층 {got['num_hidden_layers']} / "
          f"남긴 층 {got['keep']} / Linear4bit {got['n_linear4bit']} / LoRA 층 {got['n_lora']} / 학습 파라미터 {got['n_trainable']:,} / "
          f"누락 키 {got['missing']} / 남는 키 {got['unexpected']} (예 {info['unexpected'][:2]}) | 어텐션 {info['attn']} | "
          f"임베딩 {info['emb_dtype']} {info['emb_device']} | 기대 {ex} -> {ok}", flush=True)
    CHECKS["T2"] = dict(got, ok=ok, attn=info["attn"], emb_dtype=info["emb_dtype"], depths=info["depths"], load_sec=info["load_sec"],
                        model_class=info["model_class"], layer_types_len=info["layer_types_len"], n_lora_by_type=info["n_lora_by_type"])
    assert ok, f"T2 실패: {got} != {ex}"
    # 남는 키는 남기지 않은 층(keep 이상)과 lm_head뿐이어야 함
    def _left(k):
        m = re.search(r"layers\.(\d+)\.", k)
        return k.startswith("lm_head") or (m is not None and int(m.group(1)) >= info["keep"])
    extra = [k for k in info["unexpected"] if not _left(k)]
    assert not extra, f"T2 실패: 남는 키에 남긴 층이 있음 {extra[:3]}"


def set_grad_ckpt(model, on):
    """gradient checkpointing 켜기/끄기."""
    if on:
        model.trunk.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif getattr(model.trunk, "is_gradient_checkpointing", False):
        model.trunk.gradient_checkpointing_disable()
    CFG["lora_grad_ckpt"] = bool(on)


ATTN_T, MLP_T = ("q_proj", "k_proj", "v_proj", "o_proj"), ("gate_proj", "up_proj", "down_proj")


def lora_b_grad_norm(model, kinds=None):
    """LoRA B 행렬 기울기의 L2 노름(kinds가 있으면 그 이름의 LoRA만). 0보다 커야 LoRA까지 기울기가 흐르는 것입니다."""
    sq = [m.B.weight.grad.float().norm() ** 2 for n, m in model.named_modules()
          if isinstance(m, LoRALinear) and m.B.weight.grad is not None and (kinds is None or n.split(".")[-1] in kinds)]
    return float(torch.stack(sq).sum().sqrt()) if sq else 0.0


def batch_order_hash(batches):
    """배치 순서(배치 경계 포함)의 md5 앞 12자리. 시드가 실제로 바뀌었는지 로그로 확인할 때 씁니다."""
    h = hashlib.md5()
    for b in batches:
        h.update(np.asarray(b, dtype=np.int64).tobytes() + b"|")
    return h.hexdigest()[:12]


def make_batches(lengths, batch_size, shuffle, seed=0):
    order = np.arange(len(lengths))
    if not shuffle:
        order = order[np.argsort(lengths)]
        return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    rng = np.random.default_rng(seed)
    rng.shuffle(order)
    # 길이가 비슷한 지문끼리 묶어 패딩 낭비를 줄입니다.
    batches = []
    for i in range(0, len(order), batch_size * 50):
        chunk = order[i:i + batch_size * 50]
        chunk = chunk[np.argsort(lengths[chunk])]
        batches += [chunk[j:j + batch_size] for j in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


TOK_STATS = {}  # T5 (잘린 지문 수, 접두 첫 토큰, 지문 안 151643 개수)
TOK_CACHE = {}  # H3: 같은 지문 목록을 여러 번(T5·탐침·Stage 1) 토큰화하지 않게 (풀 전체 230,950행)


def tokenize_all(tok, texts, chunk=10000, tag=None):
    """토큰 id 배열(int32) 목록과, 풀링을 시작할 위치를 돌려줍니다.
    H3: 맨 앞에 접두 151643 하나. echo 없음(L24M): 접두 + 지문(max_len − 1 = 383토큰에서 자름), 풀링은 1부터.
        echo(L18A, v14-H6 tokenize_all의 echo 분기): 접두 + 지문 + "\n\n" + 지문(사본마다 383토큰에서 자름), 풀링은 두 번째 사본 시작부터."""
    texts = list(texts)
    echo = CFG["echo_input"]
    sep = tok(CFG["echo_sep"], add_special_tokens=False)["input_ids"] if echo else []
    bos = [CFG["bos_id"]]
    lim = CFG["max_len"] - len(bos)
    h = hashlib.md5()
    for t in texts:
        h.update(t.encode() + b"\x00")
    key = (h.hexdigest(), echo, lim)
    if key in TOK_CACHE:
        out, starts, n_trunc, n_in_rows, n_in = TOK_CACHE[key]
    else:
        out, starts, n_trunc, n_in_rows, n_in = [], [], 0, 0, 0
        for i in range(0, len(texts), chunk):
            enc = tok(texts[i:i + chunk], add_special_tokens=False)["input_ids"]
            for ids in enc:
                n_trunc += len(ids) > lim
                ids = ids[:lim]
                ids = ids if ids else [CFG["pad_id"]]
                c = sum(1 for t in ids if t == CFG["bos_id"])  # 지문 안 151643 (기록만)
                n_in += c
                n_in_rows += c > 0
                if echo:
                    out.append(np.asarray(bos + ids + sep + ids, dtype=np.int32))
                    starts.append(len(bos) + len(ids) + len(sep))
                else:
                    out.append(np.asarray(bos + ids, dtype=np.int32))
                    starts.append(len(bos))
        starts = np.array(starts, dtype=int)
        TOK_CACHE.clear()  # 가장 최근 목록 하나만 둠 (메모리)
        TOK_CACHE[key] = (out, starts, n_trunc, n_in_rows, n_in)
    bos_ok = all(s_[0] == CFG["bos_id"] for s_ in out)
    if tag is not None:
        TOK_STATS[tag] = dict(rows=len(texts), truncated=int(n_trunc), bos_first=bool(bos_ok), prefix_inside_rows=int(n_in_rows),
                              prefix_inside_tokens=int(n_in), max_tokens=int(max(map(len, out))), echo=bool(echo), sep=list(sep))
        print(f"[tok] {tag}: {len(texts):,}행 | {'사본당 ' if echo else '접두 포함 '}{CFG['max_len'] if not echo else lim}토큰 넘어 잘린 지문 "
              f"{n_trunc}개 ({n_trunc / max(1, len(texts)):.4%}) | 접두 {CFG['bos_id']}이 모든 입력의 첫 토큰 {bos_ok} | "
              f"지문 안 {CFG['bos_id']} {n_in}개 ({n_in_rows}행, 기록만) | echo {echo} 구분 {list(sep)} | 최대 {max(map(len, out))}토큰", flush=True)
    assert bos_ok
    return out, starts


def collate(ids_list, starts, idx, pad_id, device):
    seqs = [ids_list[i] for i in idx]
    width = max(map(len, seqs))
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    pool = torch.zeros((len(seqs), width), dtype=torch.long)
    for row, (i, s) in enumerate(zip(idx, seqs)):
        ids[row, :len(s)] = torch.from_numpy(s)
        mask[row, :len(s)] = 1
        pool[row, starts[i]:len(s)] = 1  # H3: 접두(0번 자리)·패딩은 0, echo면 첫 사본·구분도 0
    return ids.to(device), mask.to(device), pool.to(device)  # 임베딩이 GPU에 있으므로 ids도 GPU로


def pool_mask_check(ids_list, starts, n=64, sep_len=0):
    """H3 T5: 풀링 마스크에 접두·패딩 자리가 없는지 (앞 n개 길이순 배치 몇 개 + 가장 긴 배치 둘로 확인).
    위치로 봅니다(접두 151643은 pad와 같은 id라 id로 가리지 않음). echo면 풀링 자리 = 두 번째 사본 = 첫 사본과 같은 토큰."""
    lengths = np.array([len(s) for s in ids_list])
    ok = True
    for b in make_batches(lengths, 8, False)[:max(1, n // 8)] + make_batches(lengths, 8, False)[-2:]:
        ids, mask, pool = collate(ids_list, starts, b, CFG["pad_id"], torch.device("cpu"))
        ok &= bool((pool[:, 0] == 0).all())                       # 접두 자리
        ok &= bool((pool <= mask).all())                          # 패딩 자리
        for row, i in enumerate(b):
            L, st = len(ids_list[i]), int(starts[i])
            if CFG["echo_input"]:
                cl = L - st                                       # 두 번째 사본 길이
                ok &= st == 1 + cl + sep_len and bool((ids[row, st:L] == ids[row, 1:1 + cl]).all())
                ok &= int(pool[row].sum()) == cl and bool(pool[row, :st].sum() == 0)
            else:
                ok &= st == 1 and int(pool[row].sum()) == L - 1   # 지문 토큰 전체
    return bool(ok)


STAGE_CLOCK = {}  # H4: 곡선 점을 부를 때의 Stage 1 경과 학습 초(검증 뺌)·스텝


def stage1_warmup(n_steps):
    """H4: Stage 1(b) warmup = max(1, ⌊stage1_warmup_frac x 스텝⌋) (4,775스텝 -> 143)."""
    return max(1, int(math.floor(CFG["stage1_warmup_frac"] * n_steps)))


def h4_budget_estimate(train_min, frac):
    """H4 설계 4장: 12.5% 점의 다시 셈 = (Stage 1b 경과 학습 분 ÷ frac)/60 + h4_extra_h 시간."""
    return train_min / frac / 60 + CFG["h4_extra_h"]


def train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, eval_fn=None, epoch_fn=None,
                frac=1.0):
    """weights: 행마다 손실 가중치(None이면 모두 1). ckpt_path: 주면 CFG["stage1_ckpt_min"]분마다 저장하고, 파일이 있으면 이어 합니다.
    끝까지 돌면 True, 시간 예산에 닿으면 False. 체크포인트를 쓰면 예산에 닿을 때 갱신 경계에서 그 자리를 저장합니다.
    eval_fn(step, n_steps): 전체 스텝의 j/CFG["lora_stage1_eval_points"] (j = 1..점 수, 마지막 점 = 끝 스텝)마다 부릅니다.
    H3: epoch_fn(epoch): 마지막이 아닌 epoch이 끝날 때마다 부릅니다(Stage 2 epoch별 fold BA).
    H3: frac < 1이면 배치 순서의 앞 ⌈frac x 전체 갱신 수⌉ 갱신에서 끝내고, warmup·cosine은 줄인 스텝 수로 잡습니다(설계 6.1-4(a))."""
    params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(model.head.parameters()) + list(model.norms.parameters())
    head_ids = {id(p) for p in head_params}
    optim = torch.optim.AdamW([{"params": [p for p in params if id(p) not in head_ids], "lr": lr},
                               {"params": head_params, "lr": lr * CFG["head_lr_mult"]}], weight_decay=0.01)
    ids_list, starts = tokenize_all(tok, texts, tag=name)
    lengths = np.array([len(s) for s in ids_list])
    accum = CFG["grad_accum"]
    n_steps_full = epochs * math.ceil(math.ceil(len(texts) / CFG["batch_size"]) / accum)  # 가중치 갱신 횟수
    n_steps = n_steps_full if frac >= 1 else max(1, math.ceil(frac * n_steps_full))  # H3: stage1_frac
    n_micro = epochs * math.ceil(len(texts) / CFG["batch_size"]) if frac >= 1 else min(n_steps * accum, epochs * math.ceil(len(texts) / CFG["batch_size"]))
    warmup = stage1_warmup(n_steps) if name == "stage1" else max(1, n_steps // 20)  # H4: Stage 1(b)만 warmup 3%
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / n_steps))))
    use_scaler = device.type == "cuda" and model.amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)  # bf16이라 꺼짐 (T6)
    labels = torch.tensor(np.array(labels), dtype=torch.long)
    if weights is not None:
        weights = torch.tensor(np.asarray(weights, dtype=np.float32))
        assert len(weights) == len(labels)
    start, step, skipped, running = time.time(), 0, 0, 0.0
    t_prev = 0.0
    resume_epoch, resume_bi, step0 = 0, 0, 0
    eval_sec_prev = 0.0  # H4
    use_ckpt = ckpt_path is not None and CFG["stage1_ckpt_min"] > 0
    if use_ckpt and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ck["n_rows"] == len(texts) and ck["n_steps"] == n_steps, (
            f"{ckpt_path}는 행 {ck['n_rows']:,}개 / {ck['n_steps']}스텝 학습의 체크포인트인데 지금은 {len(texts):,}개 / {n_steps}스텝입니다.")
        assert (ck.get("batch_size", CFG["batch_size"]), ck.get("grad_accum", accum)) == (CFG["batch_size"], accum), (
            f"체크포인트의 배치 설정 {ck.get('batch_size')} x {ck.get('grad_accum')}이 지금 {CFG['batch_size']} x {accum}과 다릅니다.")
        assert ck.get("frac", 1.0) == frac, f"체크포인트의 stage1_frac {ck.get('frac')}이 지금 {frac}과 다릅니다."
        missing = model.load_state_dict(ck["state"], strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
        optim.load_state_dict(ck["optim"])
        sched.load_state_dict(ck["sched"])
        if ck["scaler"] and scaler.is_enabled():  # bf16에서는 스케일러를 쓰지 않아 상태가 비어 있음
            scaler.load_state_dict(ck["scaler"])
        if ck.get("rng_cpu") is not None:  # dropout 난수도 이어 감
            torch.set_rng_state(ck["rng_cpu"])
            if device.type == "cuda" and ck.get("rng_cuda") is not None:
                torch.cuda.set_rng_state_all(ck["rng_cuda"])
        resume_epoch, resume_bi = ck["epoch"], ck["bi"]
        step, skipped, running = ck["step"], ck["skipped"], ck["running"]
        step0 = step
        eval_sec_prev = float(ck.get("eval_sec", 0.0))  # H4: 앞 실행들의 검증 시간 (12.5% 점 다시 셈에서 뺌)
        t_prev = float(ck.get("train_sec", 0.0))  # H3: 앞 실행들의 학습 시간 (시간 예산·분은 이어서 셈)
        start = time.time() - t_prev
        print(f"[{name}] 체크포인트에서 이어 하기: {step}/{n_steps} 스텝 (epoch {resume_epoch}, 마이크로 배치 {resume_bi}부터), "
              f"loss {running:.3f} | 이어 한 시각 {time.strftime('%F %T')}", flush=True)
    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
    P_ = CFG["lora_stage1_eval_points"] if eval_fn is not None else 0  # H3: 점 j = ⌈n_steps x j / P⌉ (마지막 점 = 끝 스텝)
    eval_steps = {math.ceil(n_steps * j / P_) for j in range(1, P_ + 1)} if P_ > 0 else set()
    first_gn = None  # 첫 갱신의 LoRA B grad norm (T6)
    eval_sec = 0.0
    PEAKS.clear()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def save_ckpt(epoch, next_bi):  # 주기 저장과 예산 도달 저장이 함께 씀
        torch.save({"state": trainable_state(model), "optim": optim.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "bi": next_bi, "step": step, "skipped": skipped,
                    "running": float(running), "train_sec": time.time() - start, "eval_sec": eval_sec_prev + eval_sec, "n_rows": len(texts), "n_steps": n_steps, "frac": frac, "n_steps_full": n_steps_full,
                    "batch_size": CFG["batch_size"], "grad_accum": accum, "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}, str(ckpt_path) + ".tmp")
        os.replace(str(ckpt_path) + ".tmp", ckpt_path)
        print(f"[{name}] 체크포인트 저장: {step}/{n_steps} 스텝 | {(time.time() - start) / 60:.1f}분", flush=True)

    batch_seed = CFG["seed"]
    hashes = {}
    if name.startswith("stage2"):  # Stage 2의 배치 순서와 dropout 난수는 lora_stage2_seed로 정함
        batch_seed = CFG["lora_stage2_seed"]
        torch.manual_seed(batch_seed)
        torch.cuda.manual_seed_all(batch_seed)
        hashes = dict(seed42=batch_order_hash(make_batches(lengths, CFG["batch_size"], True, seed=CFG["seed"])),
                      run=batch_order_hash(make_batches(lengths, CFG["batch_size"], True, seed=batch_seed)))
        print(f"[{name}] 첫 epoch 배치 순서 해시: seed {CFG['seed']} {hashes['seed42']} / 실행 seed {batch_seed} {hashes['run']}", flush=True)

    def record(done):
        RUN_STATS[name] = dict(step=step, n_steps=n_steps, n_steps_full=n_steps_full, frac=frac, warmup=warmup, rows=len(texts), skipped=skipped, n_micro=n_micro, done=done,
                               minutes=round((time.time() - start) / 60, 2), eval_minutes=round(eval_sec / 60, 2), resumed_from=step0,
                               batch_size=CFG["batch_size"], grad_accum=accum, grad_ckpt=CFG["lora_grad_ckpt"],
                               grad_ckpt_active=bool(getattr(model.trunk, "is_gradient_checkpointing", False)),
                               s_per_step=round((time.time() - start - t_prev - eval_sec) / max(1, step - step0), 4), prev_minutes=round(t_prev / 60, 2), lr=lr, epochs=epochs,
                               batch_seed=batch_seed, batch_hash=hashes, first_grad_norm=first_gn, scaler=bool(scaler.is_enabled()),
                               amp=str(model.amp_dtype), weights_sum=None if weights is None else round(float(weights.sum()), 2),
                               gpu_peak_gib=round(max([torch.cuda.max_memory_allocated()] + PEAKS) / 2**30, 3) if device.type == "cuda" else None,
                               final_loss=float(running))
    model.train()
    optim.zero_grad(set_to_none=True)
    for epoch in range(resume_epoch, epochs):
        batches = make_batches(lengths, CFG["batch_size"], True, seed=batch_seed + epoch)
        for bi, batch in enumerate(batches):
            if epoch == resume_epoch and bi < resume_bi:
                continue
            if step >= n_steps:  # H3: stage1_frac < 1이면 앞 n_steps 갱신에서 끝 (frac 1이면 마지막 마이크로 배치 뒤라 여기 오지 않음)
                break
            smoke_cut = name == "stage1" and CFG["h3_smoke_stop_step"] is not None and step >= CFG["h3_smoke_stop_step"]  # CPU 점검 전용
            if (time.time() - start > budget_h * 3600 or smoke_cut) and (not use_ckpt or bi % accum == 0):
                # 체크포인트를 쓰면 가중치 갱신 경계(누적 시작)에서만 멈추고, 이 자리를 저장해 이어 하기가 여기서 시작하게 함
                print(f"[{name}] 시간 예산 도달, {step}/{n_steps} 스텝에서 중단")
                if use_ckpt:
                    save_ckpt(epoch, bi)
                record(False)
                model.eval()
                return False
            ids, mask, pool = collate(ids_list, starts, batch, CFG["pad_id"], device)
            if weights is None:
                loss = F.cross_entropy(model(ids, mask, pool), labels[batch].to(device), label_smoothing=0.05)
            else:  # 가중치 평균이 1이므로 배치 크기로만 나눕니다(가중치 합으로 다시 나누지 않음).
                per_row = F.cross_entropy(model(ids, mask, pool), labels[batch].to(device), label_smoothing=0.05, reduction="none")
                loss = (per_row * weights[batch].to(device)).mean()
            if torch.isfinite(loss):
                scaler.scale(loss / accum).backward()
                running = 0.98 * running + 0.02 * loss.item() if running else loss.item()
            else:
                skipped += 1  # 이 마이크로 배치만 빼고 누적을 이어갑니다.
                if name == "stage1" and skipped > CFG["stage1_skip_max"] * n_micro:  # 4.1-4(c)
                    record(False)
                    raise RuntimeError(f"4.1-4(c): 비정상 손실로 건너뛴 마이크로 배치 {skipped}개가 Stage 1 전체 {n_micro}개의 "
                                       f"{CFG['stage1_skip_max']:.0%}를 넘었습니다.")
            if (bi + 1) % accum and bi + 1 < len(batches):
                continue
            scaler.unscale_(optim)
            if first_gn is None:
                first_gn = lora_b_grad_norm(model)
                gn_attn = lora_b_grad_norm(model, ATTN_T)  # H3: attention·MLP 따로
                gn_mlp = lora_b_grad_norm(model, MLP_T) if any(t in MLP_T for t in CFG["lora_targets"]) else None
                gc_on = bool(getattr(model.trunk, "is_gradient_checkpointing", False))
                t6 = dict(bf16_autocast=model.amp_dtype == torch.bfloat16 if device.type == "cuda" else True,  # CPU 점검은 autocast 없음
                          no_scaler=not scaler.is_enabled(), grad_ckpt=gc_on, grad_norm_pos=first_gn > 0, attn_pos=gn_attn > 0,
                          mlp_pos=gn_mlp is None or gn_mlp > 0)
                print(f"[{name}] T6 autocast {model.amp_dtype} | GradScaler {scaler.is_enabled()} | gradient checkpointing {gc_on} | "
                      f"첫 갱신 LoRA B grad norm {first_gn:.3e} (> 0; attention {gn_attn:.3e}, MLP "
                      f"{'없음' if gn_mlp is None else f'{gn_mlp:.3e}'}) | 마이크로 배치 {CFG['batch_size']} x 누적 {accum} | "
                      f"어텐션 {model.trunk.config._attn_implementation} | 패딩 id {CFG['pad_id']} -> {all(t6.values())}", flush=True)
                CHECKS.setdefault("T6", {})[name] = dict(t6, first_grad_norm=first_gn, grad_norm_attn=gn_attn, grad_norm_mlp=gn_mlp,
                                                         ok=all(t6.values()))
                assert all(t6.values()), f"T6 실패: {t6}"
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optim)
            scaler.update()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | 건너뜀 {skipped} | {(time.time() - start) / 60:.1f}분"
                      + (f" | GPU 최대 {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB" if device.type == "cuda" else ""), flush=True)
            if step in eval_steps:
                te = time.time()
                STAGE_CLOCK.update(train_sec=time.time() - start - eval_sec - eval_sec_prev, step=step, n_steps=n_steps)  # H4
                stop = eval_fn(step, n_steps)
                eval_sec += time.time() - te
                model.train()
                if stop == "over_budget":  # H4 설계 4장: 12.5% 점 다시 셈 > main_budget_h -> 체크포인트를 남기고 멈춤
                    if use_ckpt:
                        save_ckpt(epoch, bi + 1) if bi + 1 < len(batches) else save_ckpt(epoch + 1, 0)
                    record(False)
                    RUN_STATS[name]["over_budget"] = True
                    model.eval()
                    return False
            if use_ckpt and time.time() - last_ck > CFG["stage1_ckpt_min"] * 60 and bi + 1 < len(batches) and step < n_steps:
                # 가중치 갱신 직후에만 저장하므로 누적 중간에서 끊기지 않습니다. 다음 실행은 마이크로 배치 bi + 1부터 시작합니다.
                save_ckpt(epoch, bi + 1)
                last_ck = time.time()
        if epoch_fn is not None and epoch + 1 < epochs and step < n_steps:  # H3: Stage 2 epoch별 fold BA (마지막 epoch은 최종 예측이 냄)
            te = time.time()
            epoch_fn(epoch)
            eval_sec += time.time() - te
            model.train()
        if step >= n_steps:
            break
    print(f"[{name}] 완료: {step}스텝{f' (전체 {n_steps_full}스텝의 앞 {frac:.0%})' if frac < 1 else ''}, 비정상 손실로 건너뜀 {skipped}회, "
          f"{(time.time() - start) / 60:.1f}분")
    record(True)
    model.eval()
    return True


BAD_LOGITS = {}  # T8: 예측마다 NaN/inf 행 수 (0으로 바꾸기 전)


@torch.no_grad()
def predict_logits(model, tok, device, texts, tag="predict"):
    model.eval()
    ids_list, starts = tokenize_all(tok, texts)
    lengths = np.array([len(s) for s in ids_list])
    out = np.zeros((len(texts), K), dtype=np.float32)
    for batch in make_batches(lengths, CFG["predict_batch_size"], False):
        ids, mask, pool = collate(ids_list, starts, batch, CFG["pad_id"], device)
        out[batch] = model(ids, mask, pool).float().cpu().numpy()
    bad = ~np.isfinite(out).all(1)
    BAD_LOGITS[tag] = BAD_LOGITS.get(tag, 0) + int(bad.sum())
    if bad.any():
        print(f"경고: [{tag}] 비정상 로짓 {bad.sum()}개는 0으로 대체합니다(T8에서 멈춤).")
        out[bad] = 0
    return out


def trainable_state(model):
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.cpu() for k, v in model.state_dict().items() if k in keep}


TAG = CFG["lora_file_tag"]
STAGE1_FILE = f"ntl_lora_{TAG}_stage1.pt"
STAGE1_CKPT = f"ntl_lora_{TAG}_stage1_ckpt.pt"
PROBE_FILE = "probe.json"
STAGE1_VAL_FILE = f"ntl_lora_{TAG}_stage1_val.jsonl"
STAGE1_ROWS_FILE = f"ntl_lora_{TAG}_stage1_rows.npz"
MAIN_OOF = OUT_DIR / "oof.npz"  # H3: 설계 6.1-3 (이름 고정)
GPU_JSON = OUT_DIR / "h4_gpu_main.json"  # H4


def fold_file(k, s):
    return f"ntl_lora_{TAG}_fold{k}_s{s}.pt"


def piece_file(k, s):
    return f"ntl_lora_{TAG}_oof_fold{k}_s{s}.npz"


def state_md5(state):
    """H4: 학습 파라미터 상태의 md5 (키 순서대로 이름 + fp32 바이트). 어댑터가 그대로 읽혔는지 로그로 확인할 때 씁니다."""
    h = hashlib.md5()
    for k in sorted(state):
        h.update(k.encode() + b"|" + state[k].detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_lora(model, path, expect_mode=None):
    """H4: expect_mode가 있으면 저장값 lora_pool_mode가 그 값이어야 함(이어 시작 어댑터 = H3m "full"). 없으면 CFG 값."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    saved_echo = ckpt["cfg"].get("echo_input", False)
    assert saved_echo == CFG["echo_input"], (
        f"{path}는 echo_input={saved_echo}로 학습된 가중치인데 지금 설정은 {CFG['echo_input']}입니다.")
    saved_struct = ckpt["cfg"].get("struct")  # H3
    assert saved_struct == CFG["struct"], f"{path}는 구조 {saved_struct}로 학습된 가중치인데 지금 구조는 {CFG['struct']}입니다."
    saved_mode = ckpt["cfg"].get("lora_pool_mode", "sample")
    want_mode = CFG["lora_pool_mode"] if expect_mode is None else expect_mode
    assert saved_mode == want_mode, (
        f"{path}는 lora_pool_mode={saved_mode!r}로 학습된 가중치인데 기대값은 {want_mode!r}입니다.")
    missing = model.load_state_dict(ckpt["state"], strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    tr = {n: p_ for n, p_ in model.named_parameters() if p_.requires_grad}
    n_tr = len(tr)
    assert len(ckpt["state"]) == n_tr, f"{path}: 학습 파라미터 {len(ckpt['state'])}개 != 모델 {n_tr}개"
    miss_tr = sorted(set(tr) - set(ckpt["state"]))  # H4: 학습 파라미터 중 파일에 없는 키 (누락 키 0)
    numel = sum(int(v.numel()) for v in ckpt["state"].values())
    assert not miss_tr and numel == sum(p_.numel() for p_ in tr.values()), f"{path}: 누락 키 {miss_tr[:3]} / 파라미터 수 {numel:,}"
    return dict(struct=saved_struct, echo=saved_echo, pool_mode=saved_mode, n_tensors=len(ckpt["state"]), n_params=numel, missing=len(miss_tr),
                tag=ckpt["cfg"].get("lora_file_tag"), state_md5=state_md5(ckpt["state"]))


def stage2_rows(a):
    """CPU 점검에서만 Stage 2 학습 행을 앞 h3_smoke_limit개로 자름."""
    return a if CFG["h3_smoke_limit"] is None else a[:CFG["h3_smoke_limit"]]


def stage2_fold(model, tok, device, k, seed, stage1_state, want_test):
    """H3: fold k(0~4)의 Stage 2를 시드 seed로 학습(저장된 가중치가 있으면 읽기만)하고,
    fold k 행 로짓과 test 로짓(want_test일 때)을 돌려줍니다. fold별 조각 파일을 저장합니다(조각이 있으면 그것을 읽음)."""
    wf = WORK_DIR / fold_file(k, seed)
    name = f"stage2-fold{k}-s{seed}"
    a, b = cv_folds[k]
    pf = WORK_DIR / piece_file(k, seed)
    if wf.exists() and pf.exists():  # H3: 이어 하기 (가중치·조각 모두 있으면 다시 예측하지 않음)
        z = np.load(pf)
        if (not want_test) or "test" in z.files:
            assert (z["idx"] == b).all() and int(z["seed"]) == seed
            print(f"{name}: 저장된 가중치·조각 {pf.name}를 씁니다. fold {k} 단독 BA {balanced_accuracy_score(y[b], z['oof'].argmax(1)):.4f}", flush=True)
            RUN_STATS.setdefault("ba", {})[name] = balanced_accuracy_score(y[b], z["oof"].argmax(1))
            return z["oof"], (z["test"] if want_test else None)
    if wf.exists():  # 이어 하기
        print(f"{name}: 저장된 가중치 {wf}를 사용합니다.", flush=True)
        load_lora(model, wf)
    else:
        model.load_state_dict(stage1_state, strict=False)
        a = stage2_rows(a)
        if b is not None:  # fold k 학습 행에 fold k 지문 0개 (행 번호, 지문 원문 md5)
            hb = {hashlib.md5(t.encode()).hexdigest() for t in train.text.values[b]}
            n_same = sum(hashlib.md5(t.encode()).hexdigest() in hb for t in train.text.values[a])
            inter = len(set(a) & set(b))
            print(f"[{name}] 학습 행 {len(a):,}개 | fold {k} 행과 겹치는 행 번호 {inter}개 | fold {k} 지문(md5)과 같은 학습 지문 {n_same}개 -> "
                  f"{inter == 0 and n_same == 0}", flush=True)
            CHECKS.setdefault("T1_stage2", {})[name] = dict(rows=len(a), overlap_rows=inter, same_text=n_same)
            assert inter == 0 and n_same == 0, f"{name}: 학습 행에 fold {k} 지문이 있음"
        CFG["lora_stage2_seed"] = seed
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        def ep_ba(epoch):  # H3: Stage 2 epoch마다 fold k BA (학습 중간 점검, 기록만)
            lg = predict_logits(model, tok, device, train.text.values[b], tag=f"epoch_{name}")
            ba_ = balanced_accuracy_score(y[b], lg.argmax(1))
            RUN_STATS.setdefault("epoch_ba", {}).setdefault(name, {})[str(epoch + 1)] = ba_
            print(f"[{name}] epoch {epoch + 1}/{CFG['stage2_epochs']} 끝: fold {k} BA {ba_:.4f} | {elapsed()}", flush=True)

        ok = train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                         CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], name, epoch_fn=ep_ba)
        assert ok, f"{name}가 시간 예산 {CFG['stage2_budget_h']}시간 안에 끝나지 않았습니다."
        st = RUN_STATS[name]
        exp_steps = CFG["stage2_epochs"] * math.ceil(math.ceil(len(a) / CFG["batch_size"]) / CFG["grad_accum"])
        t4 = dict(steps=st["step"] == st["n_steps"] == exp_steps, warmup=st["warmup"] == max(1, exp_steps // 20), done=st["done"])
        if k == 0 and CFG["h3_smoke_limit"] is None:
            t4.update(rows_2159=len(a) == 2159, steps_540=st["n_steps"] == 540, warmup_27=st["warmup"] == 27)
        print(f"T4 {name}: 행 {len(a):,} | 스텝 {st['step']}/{st['n_steps']} (식 {exp_steps}) | warmup {st['warmup']} | 건너뜀 {st['skipped']} | "
              f"{st['minutes']}분, {st['s_per_step']}초/스텝 | GPU 최대 {st['gpu_peak_gib']}GiB -> {all(t4.values())}", flush=True)
        CHECKS.setdefault("T4", {})[name] = dict(t4, ok=all(t4.values()))
        assert all(t4.values()), f"T4 실패: {t4}"
        torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS, "seed": seed, "fold": k}, wf)
    t = time.time()
    oof = predict_logits(model, tok, device, train.text.values[b], tag=f"L{seed}_fold{k}") if b is not None else None
    tst = predict_logits(model, tok, device, test.text.values, tag=f"test{seed}_fold{k}") if want_test else None
    RUN_STATS.setdefault("predict", {})[name] = round((time.time() - t) / 60, 2)
    if b is not None:
        RUN_STATS.setdefault("epoch_ba", {}).setdefault(name, {})[str(CFG["stage2_epochs"])] = balanced_accuracy_score(y[b], oof.argmax(1))
        np.savez(WORK_DIR / piece_file(k, seed), oof=oof, idx=b, fold=k, y=y[b], ids=train.id.astype(str).values[b].astype("U"),
                 seed=seed, **({} if tst is None else dict(test=tst, test_ids=test.id.astype(str).values.astype("U"))))
        ba = balanced_accuracy_score(y[b], oof.argmax(1))
        RUN_STATS.setdefault("ba", {})[name] = ba
        print(f"{name}: fold {k} 단독 BA {ba:.4f} (epoch {CFG['stage2_epochs']}) | 예측 {(time.time() - t) / 60:.2f}분 | 조각 {piece_file(k, seed)} | {elapsed()}", flush=True)
    return oof, tst


def lora_stage1_pool():
    """Stage 1 데이터와 행 가중치. lora_pool_mode="full"이면 풀 전체, "sample"이면 v8까지와 같은 추출."""
    if pool is None:
        return None, None
    if CFG["lora_pool_mode"] in ("full", "newrows"):  # H4: newrows = load_new_rows()가 거른 새 행
        lp = pool
    else:
        assert CFG["lora_pool_mode"] == "sample", CFG["lora_pool_mode"]
        lp = sample_pool(CFG["lora_pool_per_label"], seed=CFG["seed"])
    if CFG["lora_drop_train_prompt_ids"] and "prompt_group" in lp.columns:
        tail = lp.prompt_group.fillna("").astype(str).str.split(":").str[-1]
        drop = tail.isin(set(train.prompt_id.astype(str)))
        print(f"Stage 1: 출처의 프롬프트 id가 train prompt_id와 같은 풀 행 {int(drop.sum())}개를 뺍니다.")
        lp = lp[~drop.values]
    lp = lp.reset_index(drop=True)
    yl = lp.model.map(L2I).values
    counts = np.bincount(yl, minlength=K)
    md5s = np.array([hashlib.md5(t.encode()).hexdigest() for t in lp.text], dtype="U32")
    np.savez(WORK_DIR / STAGE1_ROWS_FILE, md5=md5s, label=yl)
    same_h6 = None
    if CFG["lora_pool_mode"] == "sample":  # H3: 예산 A는 H6·H46 표본과 같아야 함
        h6p = ROOT / CFG["h3_h6_rows"]
        if h6p.exists():
            h6 = np.load(h6p)
            same_h6 = bool(len(h6["md5"]) == len(md5s) and (h6["md5"] == md5s).all() and (h6["label"] == yl).all())
        t3 = dict(rows=len(lp) == CFG["h3_expect_stage1_rows"], per_label=bool(counts.min() >= 2496 and counts.max() <= 2500),
                  md5_same_as_h6=same_h6 is True)
        want = f"라벨별 기대 2,496 ~ 2,500 | 지문 md5·라벨·순서가 {CFG['h3_h6_rows']}와 같음 {same_h6}"
    elif CFG["lora_pool_mode"] == "newrows":  # H4 T3: md5·sha1·걸러져 빠진 행·행 수·17라벨·라벨별 수 (cap이면 min(수, cap))
        cap = CFG["h4_cap_per_label"]
        exp_lab = {k: (v if cap is None else min(v, cap)) for k, v in CFG["h4_expect_per_label"].items()}
        got_lab = {LABELS[k]: int(c) for k, c in enumerate(counts) if c > 0}
        exp_rows = sum(exp_lab.values())
        t3 = dict(md5=H4_FILTER["file_md5"] == CFG["h4_rows_md5"], sha1_all=H4_FILTER["sha1_match"] == H4_FILTER["rows_in"],
                  dropped=H4_FILTER["dropped"] == CFG["h4_expect_dropped"], rows=len(lp) == exp_rows == CFG["h3_expect_stage1_rows"],
                  n_labels=len(got_lab) == len(exp_lab), per_label=got_lab == exp_lab)
        want = (f"md5 {H4_FILTER['file_md5']} | 본문 sha1 일치 {H4_FILTER['sha1_match']:,}/{H4_FILTER['rows_in']:,} | 걸러져 빠진 행 {H4_FILTER['dropped']} "
                f"(기대 {CFG['h4_expect_dropped']}) | 라벨 {len(got_lab)}개 (기대 {len(exp_lab)}) | 라벨별 수 = 설계 2장{'' if cap is None else f' (cap {cap})'} "
                f"{got_lab == exp_lab} | 행 기대 {exp_rows:,}")
    else:  # H3: 풀 전체(예산 B) = 설계 2.3절 행 수, 18라벨 모두 있음
        t3 = dict(rows=len(lp) == CFG["h3_expect_stage1_rows"], all_labels=bool((counts > 0).all()))
        want = "18라벨 모두 있음"
    print(f"T3 Stage 1 데이터 ({CFG['lora_pool_mode']}): {len(lp):,}행 (기대 {CFG['h3_expect_stage1_rows']:,}) | 라벨별 최소 {counts.min():,} / "
          f"최대 {counts.max():,} | {want} -> {all(t3.values())} | 행 md5 {hashlib.md5(''.join(md5s).encode()).hexdigest()} | "
          + ", ".join(f"{LABELS[k]} {c:,}" for k, c in enumerate(counts)), flush=True)
    CHECKS["T3"] = dict(t3, n=len(lp), min=int(counts.min()), max=int(counts.max()), per_label={LABELS[k]: int(c) for k, c in enumerate(counts)},
                        filter=dict(H4_FILTER), cap=CFG["h4_cap_per_label"], ok=all(t3.values()))
    if CFG["h3_smoke_limit"] is not None:  # CPU 점검 전용
        lp = lp.sample(n=min(len(lp), CFG["h3_smoke_limit"]), random_state=0).reset_index(drop=True)
        yl = lp.model.map(L2I).values
        counts = np.bincount(yl, minlength=K)
        print(f"(smoke) Stage 1 데이터를 {len(lp)}행으로 자름")
    w = None
    if CFG["lora_pool_balance"]:
        w = (len(yl) / (counts > 0).sum() / np.maximum(counts, 1))[yl]
        sums = np.bincount(yl, weights=w, minlength=K)
        print(f"Stage 1 행 가중치(라벨 균형): 최소 {w.min():.3f} / 최대 {w.max():.3f} / 평균 {w.mean():.3f} | "
              f"라벨별 가중치 합 {sums.min():,.1f} ~ {sums.max():,.1f}")
        CHECKS["T3"].update(w_min=round(float(w.min()), 4), w_max=round(float(w.max()), 4), w_mean=round(float(w.mean()), 4))
        if CFG["lora_pool_mode"] == "newrows":  # H4 T3: 가중치 최소 0.362·최대 27.74·평균 1.000 (cap 없고 smoke 아닐 때 설계 값)
            ok_w = round(float(w.mean()), 3) == 1.0
            if CFG["h4_cap_per_label"] is None and CFG["h4_expect_w"] is not None and CFG["h3_smoke_limit"] is None:
                ok_w &= round(float(w.min()), 3) == CFG["h4_expect_w"][0] and round(float(w.max()), 2) == CFG["h4_expect_w"][1]
            CHECKS["T3"]["weights"] = bool(ok_w)
            print(f"T3 가중치: 최소 {w.min():.3f} / 최대 {w.max():.2f} / 평균 {w.mean():.3f} (기대 {CFG['h4_expect_w']} / 1.000"
                  f"{', cap이면 최소·최대는 기록만' if CFG['h4_cap_per_label'] is not None else ''}) -> {ok_w}", flush=True)
    CHECKS["T3"]["ok"] = all(v for k, v in CHECKS["T3"].items() if k in set(t3) | {"weights"})
    assert CHECKS["T3"]["ok"], f"T3 실패: {CHECKS['T3']}"
    return lp, w


# ---- 메모리 탐침 (설계 3장) ----
# H3: 후보 네 개(실효 배치 8, 모두 checkpointing 켬), 최대 메모리 10.0GiB 이하, 5% 안 동률이면 P2 → P3 → P1 → P4.
#     p0: 예상 Stage 1이 CFG["probe_max_stage1_h"](6.0시간)를 넘으면 멈춤 (설계 4.1-4(a)).
#     main: 예상 본 학습(Stage 1 x stage1_frac + Stage 2 5 fold + 예측)이 CFG["main_budget_h"](40시간)를 넘으면 멈춤 (설계 6.1-4(a)).
PROBE_CANDIDATES = [("P1", 2, 4, True), ("P2", 4, 2, True), ("P3", 8, 1, True), ("P4", 1, 8, True)]  # (이름, 마이크로 배치, 누적, checkpointing)
PROBE_TIE_ORDER = ["P2", "P3", "P1", "P4"]
PROBE_MAX_GIB, PROBE_TIE = 10.0, 0.05
STAGE2_ROWS_EST = 2160  # fold마다 Stage 2 학습 행 (2,699 x 4/5, 시간 추정용)
PREDICT_ROWS_EST = dict(p0=8 * 540 + 540 + 2 * (540 + 540), main=8 * 540 + 5 * (540 + 540 + 3))  # 곡선 8점 + (S1) + fold마다 epoch 1 + 최종 (+ test)


def infer_rows_per_s(s_per_step, bs, accum):
    """예측 행/초 추정: S2 탐침(out/v15/H3/s2_feas.json의 무작위 480행 값)이 있으면 그것, 없으면 학습 속도의 3배(추정)."""
    p = ROOT / "out/v15/H3/s2_feas.json"
    try:
        return float(json.load(open(p))["infer_rows_per_s"][CFG["struct"]]["rand"]), "s2_feas.json"
    except Exception:
        return 3.0 * bs * accum / max(s_per_step, 1e-9), "학습 속도 x 3 (추정)"


def time_estimate(pick, n_rows):
    """H3: 고른 후보의 s/스텝으로 Stage 1·Stage 2·예측 시간을 셉니다(시간)."""
    bs, ac, sps = pick["batch_size"], pick["grad_accum"], pick["s_per_step"]
    n1 = stage1_n_steps(n_rows, bs, ac)
    n1f = n1 if CFG["stage1_frac"] >= 1 else max(1, math.ceil(CFG["stage1_frac"] * n1))
    n_folds = len(CFG["lora_stage2_seeds"]) if ARGS.stage == "p0" else len(CFG["lora_fold_subset"])
    n2 = CFG["stage2_epochs"] * math.ceil(math.ceil(STAGE2_ROWS_EST / bs) / ac)
    rps, src = infer_rows_per_s(sps, bs, ac)
    e = dict(stage1_steps=n1, stage1_steps_run=n1f, stage1_h=sps * n1f / 3600, stage2_runs=n_folds, stage2_steps=n2,
             stage2_h=n_folds * n2 * sps / 3600, predict_rows=PREDICT_ROWS_EST[ARGS.stage], infer_rows_per_s=rps, infer_src=src)
    e["predict_h"] = e["predict_rows"] / rps / 3600
    e["total_h"] = e["stage1_h"] + e["stage2_h"] + e["predict_h"]
    return e


def find_saved(name):
    """입력이나 실행 폴더에 있는 파일."""
    return WORK_DIR / name if (WORK_DIR / name).exists() else None


def stage1_source():
    return WORK_DIR / STAGE1_FILE if (WORK_DIR / STAGE1_FILE).exists() else None


def probe_source():
    return WORK_DIR / PROBE_FILE if (WORK_DIR / PROBE_FILE).exists() else None


def stage1_n_steps(n_rows, batch_size, accum):
    return CFG["stage1_epochs"] * math.ceil(math.ceil(n_rows / batch_size) / accum)


def choose_probe_config(results, n_rows):
    """설계 3장 규칙: OOM 없고 최대 메모리 10.0GiB 이하인 후보 중 s/스텝이 가장 작은 것. 5% 안 동률이면 P2 → P3 → P1 → P4.
    H3: p0는 예상 Stage 1 시간(s/스텝 x 스텝 수)이 CFG["probe_max_stage1_h"]를 넘으면, main은 예상 본 학습 전체가
    CFG["main_budget_h"]를 넘으면, 또는 맞는 후보가 없으면 (None, 사유)."""
    ok = [r for r in results if not r["oom"] and r["peak_gib"] is not None and r["peak_gib"] <= PROBE_MAX_GIB
          and r["s_per_step"] is not None]
    if not ok:
        return None, f"후보 모두 OOM이거나 최대 메모리 {PROBE_MAX_GIB}GiB 초과"
    best = min(r["s_per_step"] for r in ok)
    near = [r for r in ok if r["s_per_step"] <= best * (1 + PROBE_TIE)]
    pick = sorted(near, key=lambda r: PROBE_TIE_ORDER.index(r["name"]))[0]
    est_h = pick["s_per_step"] * stage1_n_steps(n_rows, pick["batch_size"], pick["grad_accum"]) / 3600
    if CFG["probe_max_stage1_h"] is not None and est_h > CFG["probe_max_stage1_h"]:
        return None, f"{pick['name']}의 예상 Stage 1 {est_h:.2f}시간이 {CFG['probe_max_stage1_h']}시간을 넘음 (4.1-4(a))"
    if ARGS.stage == "main":
        e = time_estimate(pick, n_rows)
        r_ = CFG.get("h3_speed_ratio", 1.0)  # H3m 설계 10.1: 탐침 예상 합계 x 실측 비 r로 40시간 점검
        if e["total_h"] * r_ > CFG["main_budget_h"]:
            return None, (f"{pick['name']}의 예상 본 학습 {e['total_h']:.2f}시간 (Stage 1 {e['stage1_h']:.2f} (stage1_frac {CFG['stage1_frac']}) + "
                          f"Stage 2 {e['stage2_h']:.2f} + 예측 {e['predict_h']:.2f}) x 실측 비 {r_} = {e['total_h'] * r_:.2f}시간이 "
                          f"{CFG['main_budget_h']}시간을 넘음 (6.1-4(a))")
    return pick, f"{pick['name']} (가장 빠른 {best:.3f} s/스텝의 5% 안 후보 {[r['name'] for r in near]} 중 P2 → P3 → P1 → P4 순서상 처음)"


def probe_reset_peak(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def probe_peak_gib(name, device):
    """후보 name의 지금까지 최대 메모리(GiB). CPU 점검에서는 h3_fake_probe의 가짜 값을 씁니다."""
    if CFG["h3_fake_probe"] is not None:
        return float(CFG["h3_fake_probe"][name])
    return torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0


def _probe_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _probe_one(model, tok, device, ids_list, starts, lengths, labels_t, w_t, name, bs, accum, r):
    if CFG["h3_fake_oom"] and name in CFG["h3_fake_oom"]:  # CPU 점검 전용
        raise torch.cuda.OutOfMemoryError(f"(가짜) {name} OOM")
    params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(model.head.parameters()) + list(model.norms.parameters())
    head_ids = {id(p) for p in head_params}
    optim = torch.optim.AdamW([{"params": [p for p in params if id(p) not in head_ids], "lr": CFG["stage1_lr"]},
                               {"params": head_params, "lr": CFG["stage1_lr"] * CFG["head_lr_mult"]}], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and model.amp_dtype == torch.float16)

    def micro(batch):
        ids, mask, pool = collate(ids_list, starts, batch, CFG["pad_id"], device)
        per_row = F.cross_entropy(model(ids, mask, pool), labels_t[batch].to(device), label_smoothing=0.05, reduction="none")
        loss = per_row.mean() if w_t is None else (per_row * w_t[batch].to(device)).mean()
        scaler.scale(loss / accum).backward()

    model.train()
    probe_reset_peak(device)
    longest = np.argsort(-lengths, kind="stable")[:bs]  # (1) 가장 긴 지문으로만 채운 마이크로 배치 (BOS 포함 384토큰)
    r["longest_tokens"] = int(lengths[longest].min())
    for _ in range(3):
        micro(longest)
    _probe_sync(device)
    r["peak_gib"] = probe_peak_gib(name, device)
    optim.zero_grad(set_to_none=True)
    batches = make_batches(lengths, bs, True, seed=CFG["seed"] + 1000)  # (2) 무작위 배치 순서의 실제 갱신 20번
    times, bi = [], 0
    for _ in range(20):
        _probe_sync(device)
        t = time.time()
        for _ in range(accum):
            micro(batches[bi % len(batches)])
            bi += 1
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optim)
        scaler.update()
        optim.zero_grad(set_to_none=True)
        _probe_sync(device)
        times.append(time.time() - t)
    r["s_per_step"] = float(np.mean(times[3:]))  # 앞 3번은 시간에서 뺌
    if CFG["h3_fake_s_per_step"] is not None and name in CFG["h3_fake_s_per_step"]:  # CPU 점검 전용
        r["s_per_step"] = float(CFG["h3_fake_s_per_step"][name])
    r["peak_all_gib"] = probe_peak_gib(name, device)


def mem_probe(model, tok, device, texts, labels, weights):
    """설계 3장 탐침. 후보마다 가장 긴 배치 순전파·역전파 3번(최대 메모리)과 갱신 20번(s/스텝)을 재고 규칙대로 고릅니다.
    탐침이 바꾼 LoRA·헤드 가중치, 옵티마이저, torch 난수는 처음 상태로 되돌립니다. 결과는 probe.json. 고른 것이 없으면 None."""
    t0 = time.time()
    init = {k: v.detach().cpu().clone() for k, v in trainable_state(model).items()}
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    ids_list, starts = tokenize_all(tok, texts, tag="probe")
    lengths = np.array([len(s) for s in ids_list])
    labels_t = torch.tensor(np.asarray(labels), dtype=torch.long)
    w_t = None if weights is None else torch.tensor(np.asarray(weights, dtype=np.float32))
    print(f"[probe] Stage 1 데이터 {len(texts):,}행, 최대 {lengths.max()}토큰(BOS 포함). 후보 {[c[0] for c in PROBE_CANDIDATES]}", flush=True)
    results = []
    for name, bs, accum, ckpt in PROBE_CANDIDATES:
        r = dict(name=name, batch_size=bs, grad_accum=accum, grad_ckpt=ckpt, oom=False, error=None,
                 peak_gib=None, peak_all_gib=None, s_per_step=None, longest_tokens=None)
        set_grad_ckpt(model, ckpt)
        try:
            _probe_one(model, tok, device, ids_list, starts, lengths, labels_t, w_t, name, bs, accum, r)
        except torch.cuda.OutOfMemoryError as e:
            r["oom"], r["error"] = True, str(e).splitlines()[0][:200]
        model.zero_grad(set_to_none=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model.load_state_dict(init, strict=False)
        fit = (not r["oom"]) and r["peak_gib"] is not None and r["peak_gib"] <= PROBE_MAX_GIB
        print(f"[probe] {name} 마이크로 배치 {bs} x 누적 {accum}, checkpointing {ckpt} | OOM {r['oom']} | "
              f"최대 메모리(가장 긴 배치 {r['longest_tokens']}토큰) "
              + (f"{r['peak_gib']:.2f}GiB" if r["peak_gib"] is not None else "-")
              + (f" / 갱신 20번 뒤 {r['peak_all_gib']:.2f}GiB" if r["peak_all_gib"] is not None else "")
              + (f" | {r['s_per_step']:.3f} s/스텝" if r["s_per_step"] is not None else "")
              + f" | {PROBE_MAX_GIB}GiB 이하 {fit}", flush=True)
        results.append(r)
    pick, reason = choose_probe_config(results, len(texts))
    torch.set_rng_state(rng_cpu)
    if rng_cuda is not None:
        torch.cuda.set_rng_state_all(rng_cuda)
    model.zero_grad(set_to_none=True)
    out = dict(candidates=results, chosen=pick["name"] if pick else None, reason=reason, n_rows=len(texts),
               rule=f"OOM 없고 최대 메모리 <= {PROBE_MAX_GIB}GiB 중 s/스텝 최소, {PROBE_TIE:.0%} 안 동률이면 P2 > P3 > P1 > P4, "
                    + (f"예상 Stage 1 > {CFG['probe_max_stage1_h']}시간이면 멈춤" if ARGS.stage == "p0" else
                       f"예상 본 학습 > {CFG['main_budget_h']}시간이면 멈춤"), minutes=(time.time() - t0) / 60, stage=ARGS.stage, struct=CFG["struct"],
               gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else str(device), mem_cap_gib=CFG["gpu_mem_cap_gib"],
               fake=bool(CFG["h3_fake_probe"] or CFG["h3_fake_oom"] or CFG["h3_fake_s_per_step"]))
    if pick:
        n = stage1_n_steps(len(texts), pick["batch_size"], pick["grad_accum"])
        est = time_estimate(pick, len(texts))
        if CFG["stage1_budget_h"] is None:  # H3 main 6.1-4(b): Stage 1 예산 = 40 - (Stage 2·예측 추정 + 0.5)
            CFG["stage1_budget_h"] = round(CFG["main_budget_h"] - (est["stage2_h"] + est["predict_h"] + 0.5), 3)
        out.update(batch_size=pick["batch_size"], grad_accum=pick["grad_accum"], lora_grad_ckpt=pick["grad_ckpt"],
                   n_steps=n, est_stage1_h=pick["s_per_step"] * n / 3600, s_per_step=pick["s_per_step"], peak_gib=pick["peak_gib"],
                   estimate=est, stage1_budget_h=CFG["stage1_budget_h"], stage1_frac=CFG["stage1_frac"],
                   h3_speed_ratio=CFG.get("h3_speed_ratio", 1.0), est_total_h_x_ratio=est["total_h"] * CFG.get("h3_speed_ratio", 1.0))
        CFG.update(batch_size=pick["batch_size"], grad_accum=pick["grad_accum"])
        set_grad_ckpt(model, pick["grad_ckpt"])
        t7 = dict(cap_set=CHECKS.get("T7", {}).get("cap_set", device.type != "cuda"), peak_le_10=pick["peak_gib"] <= PROBE_MAX_GIB)
        CHECKS["T7"] = dict(CHECKS.get("T7", {}), **t7, chosen=pick["name"], chosen_peak_gib=pick["peak_gib"], ok=all(t7.values()))
        print(f"[probe] 고른 설정: {reason} | 마이크로 배치 {pick['batch_size']} x 누적 {pick['grad_accum']}, "
              f"checkpointing {pick['grad_ckpt']} | {pick['s_per_step']:.3f} s/스텝 x {n}스텝 = 예상 Stage 1 {out['est_stage1_h']:.2f}시간 "
              f"(stage1_frac {CFG['stage1_frac']}이면 {est['stage1_h']:.2f}시간) + Stage 2 {est['stage2_runs']}번 x {est['stage2_steps']}스텝 "
              f"{est['stage2_h']:.2f}시간 + 예측 {est['predict_rows']:,}행 {est['predict_h']:.2f}시간 ({est['infer_rows_per_s']:.1f}행/초, {est['infer_src']}) "
              f"= 전체 {est['total_h']:.2f}시간 (x 실측 비 {CFG.get('h3_speed_ratio', 1.0)} = {out['est_total_h_x_ratio']:.2f}시간) | Stage 1 시간 예산 {CFG['stage1_budget_h']}시간 | T7 메모리 상한 설정 {t7['cap_set']}, 고른 후보 최대 메모리 {pick['peak_gib']:.2f}GiB "
              f"(≤ {PROBE_MAX_GIB}) -> {all(t7.values())} | 탐침 {out['minutes']:.1f}분", flush=True)
    else:
        print(f"[probe] 멈춤: {reason}. Stage 1을 시작하지 않습니다.", flush=True)
    json.dump(out, open(WORK_DIR / PROBE_FILE, "w"), ensure_ascii=False, indent=1)
    print("[probe] 저장:", WORK_DIR / PROBE_FILE)
    return pick


def apply_probe(path, model):
    """탐침이 고른 설정(probe.json)을 그대로 씁니다(이어 하기, Stage 2). 파일이 없거나 고른 것이 없으면 False."""
    if path is None:
        print("probe.json이 없습니다. 배치 설정은 CFG 그대로입니다.")
        return False
    d = json.load(open(path))
    if not d.get("chosen"):
        print(f"{path}: 탐침이 고른 설정이 없습니다({d.get('reason')}).")
        return False
    CFG.update(batch_size=d["batch_size"], grad_accum=d["grad_accum"])
    if d.get("stage1_budget_h") is not None and CFG["stage1_budget_h"] is None:  # H3 main: 첫 실행이 정한 Stage 1 예산
        CFG["stage1_budget_h"] = d["stage1_budget_h"]
    set_grad_ckpt(model, d["lora_grad_ckpt"])
    print(f"탐침 결과를 씁니다({path}): {d['chosen']} 마이크로 배치 {d['batch_size']} x 누적 {d['grad_accum']}, "
          f"checkpointing {d['lora_grad_ckpt']}")
    return True


def stage1_val_points():
    """곡선 점 (이어 하기로 같은 스텝이 두 번 적혔으면 마지막 것)."""
    p = WORK_DIR / STAGE1_VAL_FILE
    pts = {}
    for l in (open(p) if p.exists() else []):
        d = json.loads(l)
        pts[(d["n_steps"], d["step"])] = d
    return [pts[k] for k in sorted(pts)]


def apply_h4_probe(model):
    """H4: WORK_DIR/probe.json(run_h4_gpu.sh가 복사한 H3m 파일, md5 확인)을 적용합니다. 탐침은 돌리지 않습니다.
    stage1_budget_h는 CFG 값(13.2)을 쓰고 복사본의 H3m 값을 쓰지 않습니다. T7(상한 설정·고른 후보 최대 메모리)을 적습니다."""
    pp = probe_source()
    assert pp is not None, f"{WORK_DIR / PROBE_FILE}이 없습니다. run_h4_gpu.sh가 H3m run_main/probe.json을 복사해야 합니다(탐침 안 돎)."
    pm = md5_file(pp)
    assert CFG["h4_probe_md5"] is None or pm == CFG["h4_probe_md5"], f"probe.json md5 {pm} != H3m {CFG['h4_probe_md5']}"
    budget_before = CFG["stage1_budget_h"]
    assert budget_before is not None, "H4 stage1_budget_h는 CFG로 고정합니다(13.2)."
    assert apply_probe(pp, model), "probe.json에 고른 설정이 없습니다."
    assert CFG["stage1_budget_h"] == budget_before
    d = json.load(open(pp))
    t7 = dict(cap_set=CHECKS.get("T7", {}).get("cap_set", False) or pick_device().type != "cuda", probe_peak_le_10=d["peak_gib"] <= PROBE_MAX_GIB,
              probe_p3=(d["chosen"], d["batch_size"], d["grad_accum"], d["lora_grad_ckpt"]) == ("P3", 8, 1, True))
    CHECKS["T7"] = dict(CHECKS.get("T7", {}), **t7, chosen=d["chosen"], chosen_peak_gib=d["peak_gib"], probe_md5=pm, ok=all(t7.values()))
    print(f"T7 probe.json md5 {pm} (H3m {CFG['h4_probe_md5']}) | 고른 {d['chosen']} {d['batch_size']} x {d['grad_accum']} checkpointing {d['lora_grad_ckpt']} | "
          f"H3m 탐침 최대 메모리 {d['peak_gib']:.2f}GiB (≤ {PROBE_MAX_GIB}) | 상한 설정 {t7['cap_set']} | Stage 1b 시간 예산 {CFG['stage1_budget_h']}시간 (CFG, "
          f"복사본 값 {d.get('stage1_budget_h')} 안 씀) -> {all(t7.values())}", flush=True)
    assert all(t7.values()), f"T7 실패: {t7}"


def check_t9():
    """H4 T9: 이어 시작 어댑터 md5, 0% 점 fold 0 BA·검증 손실이 H3m 곡선 100% 점(0.5630, 1.1614)과 0.01 안. 어긋나면 멈춤."""
    p0 = [d for d in stage1_val_points() if d["step"] == 0]
    assert p0, "0% 점이 곡선 파일에 없습니다."
    d = p0[-1]
    t9 = dict(CHECKS.get("T9", {}))
    ok_ = dict(adapter_md5=t9.get("adapter_md5") == CFG["h4_init_md5"], adapter_state=t9.get("state_loaded", False),
               ba=abs(d["val_ba"] - CFG["h4_t9_ba"]) <= CFG["h4_t9_tol"], loss=abs(d["val_loss"] - CFG["h4_t9_loss"]) <= CFG["h4_t9_tol"])
    t9.update(ba0=d["val_ba"], loss0=d["val_loss"], ba_diff=round(d["val_ba"] - CFG["h4_t9_ba"], 4), loss_diff=round(d["val_loss"] - CFG["h4_t9_loss"], 4),
              checks=ok_, ok=all(ok_.values()))
    CHECKS["T9"] = t9
    print(f"T9 이어 시작: 어댑터 md5 {t9.get('adapter_md5')} (기대 {CFG['h4_init_md5']}) | 0% 점 fold 0 BA {d['val_ba']:.4f} (H3m {CFG['h4_t9_ba']}, 차이 "
          f"{d['val_ba'] - CFG['h4_t9_ba']:+.4f}) | 검증 손실 {d['val_loss']:.4f} (H3m {CFG['h4_t9_loss']}, 차이 {d['val_loss'] - CFG['h4_t9_loss']:+.4f}) | "
          f"허용 ±{CFG['h4_t9_tol']} | {ok_} -> {all(ok_.values())}", flush=True)
    if not all(ok_.values()):
        save_gpu_json()
    assert all(ok_.values()), f"T9 실패: {ok_}"


def run_stage1(model, tok, device, lora_pool, lora_w):
    """(이어 하기면 저장된 탐침 결과, 아니면 탐침) → Stage 1 → 끝까지 돌았을 때만 Stage 1 가중치 저장. 끝까지 돌면 True."""
    texts, labels = lora_pool.text.tolist(), lora_pool.model.map(L2I).values
    # H4: 탐침을 돌리지 않음. run_h4_gpu.sh가 복사한 H3m probe.json(P3 8 x 1)만 적용 (설계 3장)
    assert not CFG["lora_mem_probe"], "H4는 탐침을 돌리지 않습니다."
    apply_h4_probe(model)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    val_idx = cv_folds[0][1]
    n_steps_1b = stage1_n_steps(len(texts), CFG["batch_size"], CFG["grad_accum"])
    first_pt = math.ceil(n_steps_1b / CFG["lora_stage1_eval_points"])  # 12.5% 점 스텝

    def stage1_val(step, n_steps):  # H3: Stage 1 스텝의 12.5%마다 train fold 0(Stage 1에 쓰지 않은 지문) 검증 손실·BA
        t = time.time()
        peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else None
        if peak is not None:
            PEAKS.append(peak)
        logits = predict_logits(model, tok, device, train.text.values[val_idx], tag="stage1_val")
        loss = F.cross_entropy(torch.from_numpy(logits).float(), torch.from_numpy(y[val_idx]).long()).item()
        ba = balanced_accuracy_score(y[val_idx], logits.argmax(1))
        print(f"[stage1-val] {step}/{n_steps} ({step / n_steps:.0%}) | fold 0 검증 손실 {loss:.4f} | BA {ba:.4f} | "
              f"{(time.time() - t) / 60:.1f}분 걸림 | {elapsed()}", flush=True)
        rec = dict(step=step, n_steps=n_steps, frac_point=round(step / n_steps, 4), val_loss=loss, val_ba=ba, n_rows=len(val_idx),
                   minutes=round((time.time() - T0) / 60, 2), eval_sec=round(time.time() - t, 1))
        over = False
        if step == first_pt and step > 0:  # H4 설계 4장: 12.5% 점에서 다시 셈
            frac = 1 / CFG["lora_stage1_eval_points"]
            tm = STAGE_CLOCK.get("train_sec", 0.0) / 60
            est = h4_budget_estimate(tm, frac)
            over = est > CFG["main_budget_h"]
            rec.update(train_min=round(tm, 2), est_total_h=round(est, 3))
            RUN_STATS["h4_budget"] = dict(step=step, n_steps=n_steps, train_min=round(tm, 3), s_per_step=round(tm * 60 / max(1, step), 4),
                                          est_total_h=round(est, 3), budget_h=CFG["main_budget_h"], over=bool(over), at=time.strftime("%F %T"))
            print(f"[H4 예산] 12.5% 점: Stage 1b 경과 학습 {tm:.2f}분 ({step}스텝, {tm * 60 / max(1, step):.4f}초/스텝, 검증 뺌) -> "
                  f"({tm:.2f}분 ÷ {frac})/60 + {CFG['h4_extra_h']}시간 = 예상 합계 {est:.2f}시간 (승인 {CFG['main_budget_h']}시간) -> "
                  f"{'넘음: 체크포인트를 남기고 멈춤' if over else '안'}", flush=True)
        with open(WORK_DIR / STAGE1_VAL_FILE, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if peak is not None:  # 예측 메모리는 학습 최대 메모리 기록에 넣지 않음
            torch.cuda.reset_peak_memory_stats()
        return "over_budget" if over else None

    if not (WORK_DIR / STAGE1_CKPT).exists():  # H4: 이어 시작 직후·학습 전 0% 점 (체크포인트에서 이어 하면 이미 있음)
        t9_t = time.time()
        stage1_val(0, n_steps_1b)
        RUN_STATS["stage1_val0_min"] = round((time.time() - t9_t) / 60, 2)
    check_t9()

    done = train_stage(model, tok, device, texts, labels, CFG["stage1_epochs"], CFG["stage1_lr"], CFG["stage1_budget_h"], "stage1",
                       weights=lora_w, ckpt_path=WORK_DIR / STAGE1_CKPT, eval_fn=stage1_val, frac=CFG["stage1_frac"])
    if not done and RUN_STATS.get("stage1", {}).get("over_budget"):  # H4
        print(f"STAGE1 멈춤(예산 초과): 12.5% 점 다시 셈 {RUN_STATS['h4_budget']['est_total_h']}시간 > {CFG['main_budget_h']}시간. "
              f"체크포인트 {WORK_DIR / STAGE1_CKPT}를 남김 (설계 4장, S2가 need를 씀).", flush=True)
        return False
    if not done:
        print(f"STAGE1 미완료: 시간 예산 {CFG['stage1_budget_h']}시간에 닿았습니다. 체크포인트 {WORK_DIR / STAGE1_CKPT}만 남기고 "
              f"Stage 1 가중치 파일은 쓰지 않습니다(같은 명령으로 이어 함). 판정하지 않음(설계 {'4.1-4(b)' if ARGS.stage == 'p0' else '6.1-4(b)'}).")
        return False
    st = RUN_STATS["stage1"]
    exp_full = stage1_n_steps(len(texts), CFG["batch_size"], CFG["grad_accum"])
    exp = exp_full if CFG["stage1_frac"] >= 1 else max(1, math.ceil(CFG["stage1_frac"] * exp_full))  # H3: stage1_frac
    t4 = dict(steps=st["step"] == st["n_steps"] == exp, skipped_lt_1pct=st["skipped"] < CFG["stage1_skip_max"] * st["n_micro"], done=st["done"],
              warmup=st["warmup"] == stage1_warmup(exp))  # H4: warmup 3%
    if CFG["h3_smoke_limit"] is None and CFG["stage1_frac"] >= 1:
        t4["steps_near_ceil_n_8"] = abs(exp - math.ceil(len(texts) / 8)) <= 1
        if CFG["h4_cap_per_label"] is None:  # H4 설계 3.1 T4: 4,775/4,775스텝, warmup 143
            t4.update(steps_4775=exp == 4775, warmup_143=st["warmup"] == 143)
    print(f"T4 Stage 1 스텝 {st['step']}/{st['n_steps']} (식 ⌈⌈{len(texts):,}/{CFG['batch_size']}⌉/{CFG['grad_accum']}⌉ = {exp_full}"
          + (f", stage1_frac {CFG['stage1_frac']} -> ⌈{CFG['stage1_frac']} x {exp_full}⌉ = {exp}" if CFG["stage1_frac"] < 1 else "") + ", "
          f"⌈{len(texts):,}/8⌉ = {math.ceil(len(texts) / 8)}) | warmup {st['warmup']} (= max(1, ⌊{CFG['stage1_warmup_frac']} x {exp}⌋)) | 비정상 손실로 건너뜀 {st['skipped']}/{st['n_micro']} "
          f"({st['skipped'] / max(1, st['n_micro']):.4%}, 기준 < {CFG['stage1_skip_max']:.0%}) | 예산 미완료 없음 | GPU 최대 {st['gpu_peak_gib']}GiB "
          f"-> {all(t4.values())}", flush=True)
    CHECKS.setdefault("T4", {})["stage1"] = dict(t4, ok=all(t4.values()))
    assert all(t4.values()), f"T4 실패: {t4}"
    if st.get("gpu_peak_gib") is not None:  # H4 T7: 실제 Stage 1b 최대 메모리 ≤ 10.0GiB
        CHECKS["T7"]["stage1_peak_gib"] = st["gpu_peak_gib"]
        CHECKS["T7"]["stage1_peak_le_10"] = st["gpu_peak_gib"] <= PROBE_MAX_GIB
        CHECKS["T7"]["ok"] = bool(CHECKS["T7"].get("ok", True) and CHECKS["T7"]["stage1_peak_le_10"])
        print(f"T7 Stage 1b 최대 메모리 {st['gpu_peak_gib']}GiB (≤ {PROBE_MAX_GIB}) -> {CHECKS['T7']['ok']}", flush=True)
    torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1_FILE)
    # H3m(설계 10.2): 체크포인트는 지우지 않음. 이어 하기는 stage1_source()가 Stage 1 가중치 파일을 먼저 읽으므로 Stage 1을 다시 돌리지 않음
    print(f"Stage 1 가중치 저장: {WORK_DIR / STAGE1_FILE} | Stage 1 체크포인트를 남김(판정 입력 뒤 삭제, 설계 9장): {WORK_DIR / STAGE1_CKPT} "
          f"(있음 {(WORK_DIR / STAGE1_CKPT).exists()})", flush=True)
    return True


def save_gpu_json(extra=None):
    info = dict(stage=ARGS.stage, cfg=CFG, checks=CHECKS, run=RUN_STATS, tok=TOK_STATS, bad_logits=BAD_LOGITS,
                probe=json.load(open(WORK_DIR / PROBE_FILE)) if (WORK_DIR / PROBE_FILE).exists() else None,
                stage1_curve=stage1_val_points(), total_min=round((time.time() - T0) / 60, 2), peak_rss_gb=peak_rss_gb(),
                versions=VERSIONS, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                base=os.environ["NTL_BASE_MODEL"])
    if extra:
        info.update(extra)
    tmp = GPU_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str))
    os.replace(tmp, GPU_JSON)


def check_t8(arrays):
    bad = {k: int((~np.isfinite(v)).sum()) for k, v in arrays.items()}
    rep_ = {k: v for k, v in BAD_LOGITS.items() if k != "stage1_val"}  # Stage 1 곡선 예측은 기록만
    ok = all(v == 0 for v in bad.values()) and all(v == 0 for v in rep_.values())
    print(f"T8 로짓 NaN/inf 개수 {bad} | 예측 중 0으로 바꾼 행 {rep_} (Stage 1 곡선 {BAD_LOGITS.get('stage1_val', 0)}, 기록만) -> {ok}", flush=True)
    CHECKS["T8"] = dict(nonfinite=bad, replaced=dict(BAD_LOGITS), ok=ok)
    assert ok, f"T8 실패: {bad} {rep_}"


def merge_pieces(seed):
    """H3 main: fold 0~4 조각(시드 seed)을 합쳐 v9 OOF와 같은 키로. test = fold 모델 5개 평균."""
    oof = np.full((len(train), K), np.nan, dtype=np.float32)
    fold_of = np.full(len(train), -1, dtype=int)
    tests = {}
    for k in range(CFG["n_folds"]):
        _, b = cv_folds[k]
        z = np.load(WORK_DIR / piece_file(k, seed))
        assert int(z["fold"]) == k and (z["idx"] == b).all() and int(z["seed"]) == seed, f"조각 {k}의 행이 fold {k}와 다릅니다."
        assert (z["ids"] == train.id.astype(str).values[b]).all() and (z["y"] == y[b]).all()
        assert (fold_of[b] == -1).all()
        oof[b], fold_of[b] = z["oof"], k
        assert "test" in z.files and (z["test_ids"] == test.id.astype(str).values).all(), f"조각 {k}에 test 로짓이 없습니다."
        tests[k] = z["test"]
    assert (fold_of >= 0).all() and np.isfinite(oof).all() and (fold_of == FOLD_OF).all()
    return oof, fold_of, tests


# ==== 셀 19 ====
if GPU_JSON.exists():  # 이어 하기면 앞 실행의 T 점검·단계 기록을 이어 받음 (이번 실행 값이 덮어씀)
    _prev = json.loads(GPU_JSON.read_text())
    CHECKS.update(_prev.get("checks", {}))
    RUN_STATS.update(_prev.get("run", {}))
    TOK_STATS.update(_prev.get("tok", {}))
    RUN_STATS.setdefault("resumes", []).append(time.strftime("%F %T"))  # H3: 이어 한 시각
    print(f"앞 실행 기록을 이어 받음: {GPU_JSON} (점검 {sorted(CHECKS)}, 단계 {sorted(RUN_STATS)}) | 이어 한 시각 {time.strftime('%F %T')}", flush=True)
import transformers  # noqa: E402
VERSIONS = dict(torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__, pandas=pd.__version__)
try:
    import bitsandbytes, accelerate  # noqa: E401
    VERSIONS.update(bitsandbytes=bitsandbytes.__version__, accelerate=accelerate.__version__)
except ImportError:
    pass
base_dir = find_base_model()
device = pick_device()
run_lora = CFG["use_lora"] and base_dir is not None and (device.type == "cuda" or CFG["force_lora"])
print(f"device={device}, base={base_dir}, LoRA 실행={run_lora} | 버전 {VERSIONS}")
assert run_lora, "GPU 또는 백본(NTL_BASE_MODEL)이 없습니다."
if device.type == "cuda":  # T7: WSL은 GPU 메모리를 넘으면 시스템 메모리로 넘쳐 느려지므로 상한을 걸어 진짜 OOM이 나게 함
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(CFG["gpu_mem_cap_gib"] * 2**30 / total, 0)
    free0, _ = torch.cuda.mem_get_info()
    print(f"T7 GPU {torch.cuda.get_device_name(0)} 전체 {total / 2**30:.2f}GiB, 빈 {free0 / 2**30:.2f}GiB, 메모리 상한 {CFG['gpu_mem_cap_gib']}GiB 설정 "
          f"(fraction {CFG['gpu_mem_cap_gib'] * 2**30 / total:.4f})", flush=True)
    CHECKS["T7"] = dict(CHECKS.get("T7", {}), cap_set=True, cap_gib=CFG["gpu_mem_cap_gib"], total_gib=round(total / 2**30, 2), free_gib=round(free0 / 2**30, 2))

model, tok = build_classifier(base_dir, device)
_sep_len = len(tok(CFG["echo_sep"], add_special_tokens=False)["input_ids"]) if CFG["echo_input"] else 0
_ids, _st = tokenize_all(tok, train.text.values, tag="train")
t5 = dict(train_trunc0=TOK_STATS["train"]["truncated"] == 0, prefix_first=TOK_STATS["train"]["bos_first"],
          pool_mask_ok=pool_mask_check(_ids, _st, sep_len=_sep_len))
print(f"T5 train {len(train):,}행: {'사본당 383' if CFG['echo_input'] else '접두 포함 ' + str(CFG['max_len'])}토큰 넘어 잘린 지문 "
      f"{TOK_STATS['train']['truncated']}개 | 첫 토큰 {CFG['bos_id']} {t5['prefix_first']} | "
      f"풀링 마스크에 접두·패딩 없음{', 두 번째 사본만' if CFG['echo_input'] else ', 지문 토큰 전체'} {t5['pool_mask_ok']} | "
      f"지문 안 {CFG['bos_id']} {TOK_STATS['train']['prefix_inside_tokens']}개 ({TOK_STATS['train']['prefix_inside_rows']}행, 기록만) "
      f"-> {all(t5.values())}", flush=True)
CHECKS["T5"] = dict(t5, prefix_inside_train=TOK_STATS["train"]["prefix_inside_tokens"], ok=all(t5.values()))
assert all(t5.values()), f"T5 실패: {t5}"
del _ids, _st

stage1_saved = stage1_source()
lora_stage_ok = True  # Stage 1이 끝나지 않았거나(예산) 탐침이 멈추면 False
if stage1_saved is not None:
    print("저장된 Stage 1b 가중치를 사용합니다:", stage1_saved, "md5", md5_file(stage1_saved))
    load_lora(model, stage1_saved)
    apply_h4_probe(model)  # H4
else:
    # H4: Stage 1b 시작점 = H3m Stage 1 어댑터 (md5 확인, 저장값 lora_pool_mode "full"). 체크포인트가 있으면 train_stage가 그 상태로 덮어씀
    init_p = ROOT / CFG["h4_init"]
    init_md5 = md5_file(init_p)
    CHECKS["T9"] = dict(adapter=str(init_p), adapter_md5=init_md5, state_loaded=False)
    assert init_md5 == CFG["h4_init_md5"], f"T9 실패: 이어 시작 어댑터 md5 {init_md5} != {CFG['h4_init_md5']}"
    li = load_lora(model, init_p, expect_mode=CFG["h4_init_pool_mode"])
    cur_md5 = state_md5(trainable_state(model))
    CHECKS["T9"].update(load=li, model_state_md5=cur_md5, state_loaded=cur_md5 == li["state_md5"])
    print(f"이어 시작 어댑터 읽음: {init_p} md5 {init_md5} | 저장값 구조 {li['struct']} echo {li['echo']} lora_pool_mode {li['pool_mode']!r} tag {li['tag']} | "
          f"텐서 {li['n_tensors']}개, 파라미터 {li['n_params']:,}개, 누락 키 {li['missing']} | 어댑터 상태 md5 {li['state_md5']} = 모델 상태 md5 {cur_md5} "
          f"{cur_md5 == li['state_md5']} | AdamW·스케줄은 새로", flush=True)
    assert cur_md5 == li["state_md5"], "T9 실패: 읽은 뒤 모델 상태가 어댑터와 다릅니다."
    lora_pool, lora_w = lora_stage1_pool()
    lp_ids, _ = tokenize_all(tok, lora_pool.text.values, tag="stage1_data")  # T5 Stage 1 데이터 잘림 (기록만)
    CHECKS["T5"]["stage1_truncated"] = TOK_STATS["stage1_data"]["truncated"]
    CHECKS["T5"]["stage1_prefix_first"] = TOK_STATS["stage1_data"]["bos_first"]
    CHECKS["T5"]["stage1_prefix_inside"] = TOK_STATS["stage1_data"]["prefix_inside_tokens"]
    print(f"T5 Stage 1 데이터 {len(lora_pool):,}행: 잘린 지문 {TOK_STATS['stage1_data']['truncated']}개 (기록만) | "
          f"첫 토큰 {CFG['bos_id']} {TOK_STATS['stage1_data']['bos_first']} | 지문 안 {CFG['bos_id']} {TOK_STATS['stage1_data']['prefix_inside_tokens']}개 (기록만)",
          flush=True)
    del lp_ids
    save_gpu_json()
    lora_stage_ok = run_stage1(model, tok, device, lora_pool, lora_w)  # H4: probe.json 적용 → 0% 점(T9) → Stage 1b → 다 돌았을 때만 저장
    del lora_pool, lora_w
    gc.collect()
save_gpu_json()
if not lora_stage_ok and RUN_STATS.get("stage1", {}).get("over_budget"):  # H4 설계 4장
    print(f"{OVER_MARK} 12.5% 점 다시 셈 {RUN_STATS['h4_budget']['est_total_h']}시간 > {CFG['main_budget_h']}시간 | 체크포인트 남김 | {elapsed()}", flush=True)
    sys.exit(3)
if not lora_stage_ok:
    print(f"{FAIL_MARK} LoRA 학습을 마치지 못했습니다(STAGE1 미완료 또는 탐침 멈춤). | {elapsed()}", flush=True)
    sys.exit(1)
if device.type == "cuda":
    torch.cuda.empty_cache()
pool = None  # 풀 메모리 풀기
TOK_CACHE.clear()
gc.collect()
stage1_state = {k: v.clone() for k, v in trainable_state(model).items()}
f0 = cv_folds[0][1]
curve = stage1_val_points()
print("Stage 1b 곡선 (fold 0 540행, 0% 점 포함): " + " | ".join(f"{d['frac_point']:.1%} BA {d['val_ba']:.4f} 손실 {d['val_loss']:.4f}" for d in curve), flush=True)

# H4: main만 (H3의 p0 분기 뺌)
seed = CFG["lora_stage2_seeds"][0]
for k in CFG["lora_fold_subset"]:
    stage2_fold(model, tok, device, k, seed, stage1_state, want_test=CFG["lora_test"] == "folds")
    save_gpu_json()
oof, fold_of, piece_tests = merge_pieces(seed)
test_m = np.mean([piece_tests[k] for k in range(CFG["n_folds"])], axis=0).astype(np.float32)
print(f"테스트 로짓: fold 모델 {CFG['n_folds']}개 평균 (시드 {seed}), {test_m.shape}")
check_t8(dict(oof=oof, test=test_m))
np.savez(MAIN_OOF, oof=oof, test=test_m, y=y, fold=fold_of, ids=train.id.astype(str).values.astype("U"),
         test_ids=test.id.astype(str).values.astype("U"), labels=np.array(LABELS, dtype="U"))
RUN_STATS.setdefault("ba", {})["oof"] = balanced_accuracy_score(y, oof.argmax(1))
RUN_STATS["ba"]["oof_folds"] = [balanced_accuracy_score(y[b], oof[b].argmax(1)) for _, b in cv_folds]
print(f"합친 OOF BA {RUN_STATS['ba']['oof']:.4f} | fold별 " + " ".join(f"{v:.4f}" for v in RUN_STATS["ba"]["oof_folds"])
      + f" | 저장: {MAIN_OOF} md5 {md5_file(MAIN_OOF)}")
print(f"OOF fold = oof_v4 fold {bool((fold_of == FOLD_OF).all())}, ids = oof_v10 ids "
      f"{bool((train.id.astype(str).values == _v10['ids'].astype(str)).all())}, y = oof_v10 y {bool((y == _v10['y']).all())}, "
      f"labels = oof_v4 labels {list(_v4['labels']) == LABELS}", flush=True)

RUN_STATS["total_min"] = round((time.time() - T0) / 60, 2)
RUN_STATS["peak_rss_gb"] = peak_rss_gb()
save_gpu_json()
print(f"저장: {GPU_JSON} md5 {md5_file(GPU_JSON)}")
print("T 요약: " + " | ".join(f"{k} {v.get('ok', all(x.get('ok', True) for x in v.values() if isinstance(x, dict)))}"
                             for k, v in sorted(CHECKS.items()) if isinstance(v, dict)), flush=True)
del model
gc.collect()
print(f"{DONE_MARK} | {elapsed()}", flush=True)
