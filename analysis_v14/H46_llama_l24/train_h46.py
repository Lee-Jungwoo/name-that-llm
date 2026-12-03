# 실험 14-H46 학습 스크립트: Llama-3.1-8B base 앞 24층 nf4 LoRA 판독기 (이 PC RTX 3060).
# analysis_v14/H6_gemma_lora/train_h6.py(v9·v12-H6 셀을 이 PC 스크립트로 옮긴 것)를 복사해 design.md 2.3절 표의 차이만 바꿨습니다.
#   몸통: LlamaModel.from_pretrained(config.num_hidden_layers=24, nf4 4비트 double quant, compute bf16, device_map {"": 0}, sdpa)
#         (Gemma 잘라 읽기·CPU 임베딩 코드는 버림). trunk.norm = Identity. LoRA A·B는 base와 같은 장치에 fp32.
#         모델 전체에 .to(device)를 부르지 않음(4비트 가중치). 풀링 머리(norms·head)만 장치로 옮김.
#   깊이 [2, 4, 6, 8, 12, 16, 20, 24], echo 끔, BOS 128000 + 지문(BOS 포함 최대 384토큰), pad 128001(오른쪽),
#   풀링 마스크 = attention_mask에서 BOS 자리 0, bf16 autocast(GradScaler 없음), gradient checkpointing 켬(탐침 후보 모두).
#   탐침 후보 P1 2x4 / P2 4x2 / P3 8x1 / P4 1x8 (모두 checkpointing 켬), 동률 순서 P2 → P3 → P1 → P4, 예상 Stage 1 > 7.0시간이면 멈춤.
#   Stage 1 예산 7.5시간, 30분마다 체크포인트. P0는 Stage 2 fold 0을 시드 42 → 1042 두 번(설계 4.1).
#   "H46:" 표시가 train_h6.py에서 바꾼 줄입니다.
#
# 사용 (저장소 루트에서, run_h46_gpu.sh가 nohup·로그를 맡음):
#   python -u analysis_v14/H46_llama_l24/train_h46.py --stage p0     # 탐침 → Stage 1 → Stage-1만 fold 0 로짓 → Stage 2 fold 0 시드 42 → 1042
#   ... --stage main   # (승인 뒤) 같은 Stage 1에서 시드 42 fold 1~4 + 전체 -> fold 0 = P0 L_42로 합침 (out/v14/H46/ntl_lora_v14h46_oof.npz)
#   ... --stage h46s   # (승인 뒤) 시드 1042 fold 1~4 -> fold 0 = P0 L_1042로 합침 (out/v14/H46/ntl_lora_v14h46s_oof.npz, test = fold 5개 평균)
# 끝 표시 줄: "== H46 P0 GPU DONE ==", "== H46 MAIN GPU DONE ==", "== H46S GPU DONE ==", 실패 "== H46 FAIL ==" (종료 코드 1).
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
ap.add_argument("--stage", choices=["p0", "main", "h46s"], required=True)
ARGS = ap.parse_args()
DONE_MARK = {"p0": "== H46 P0 GPU DONE ==", "main": "== H46 MAIN GPU DONE ==", "h46s": "== H46S GPU DONE =="}[ARGS.stage]
FAIL_MARK = "== H46 FAIL =="


def _excepthook(tp, val, tb):
    """잡지 못한 예외는 Traceback을 찍고 실패 표시 줄을 남긴 뒤 종료 코드 1로 끝냅니다."""
    traceback.print_exception(tp, val, tb)
    print(f"{FAIL_MARK} {tp.__name__}: {val}", flush=True)
    sys.exit(1)


sys.excepthook = _excepthook

# 단계별 기본값 (NTL_CFG가 있으면 그 뒤에 덮어씀)
STAGE_CFG = {  # H46: P0는 fold 0 시드 두 개, main은 시드 42 fold 1~4 + 전체, h46s는 시드 1042 fold 1~4
    "p0": dict(lora_stage2_seeds=[42, 1042], lora_fold_subset=[0], lora_test="none"),
    "main": dict(lora_stage2_seeds=[42], lora_fold_subset=[1, 2, 3, 4, "full"], lora_test="full", h46_oof_name="v14h46"),
    "h46s": dict(lora_stage2_seeds=[1042], lora_fold_subset=[1, 2, 3, 4], lora_test="folds", h46_oof_name="v14h46s"),
}[ARGS.stage]
os.environ.setdefault("NTL_INPUT", str(ROOT / "data"))
os.environ.setdefault("NTL_WORK", str(ROOT / "out/v14/H46/run"))
os.environ.setdefault("NTL_BASE_MODEL", "/home/linux/jw/models/Llama-3.1-8B")
os.environ.setdefault("NTL_OUT", str(ROOT / "out/v14/H46"))  # H46: h46_fold0_logits.npz, h46_gpu*.json, 합친 OOF 복사본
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
WORK_DIR = Path(os.environ.get("NTL_WORK", "."))
OUT_DIR = Path(os.environ["NTL_OUT"])

CFG = dict(
    seed=42,
    n_folds=5,
    # LoRA 분류기
    use_lora=True,
    force_lora=False,            # GPU가 없어도 실행(동작 점검용)
    keep_layers=24,              # H46: Llama-3.1-8B 32층 중 앞 24층
    depths=[2, 4, 6, 8, 12, 16, 20, 24],  # H46: 풀링할 은닉 상태 깊이 8개 (H39 L24 구조)
    lora_r=16, lora_alpha=32, lora_dropout=0.05,
    head_lr_mult=5,              # 분류 헤드는 LoRA보다 빠르게 학습
    max_len=384, batch_size=8,   # H46: max_len은 BOS 포함 입력 길이 (BOS + 지문 최대 383토큰)
    grad_accum=1,                # 마이크로 배치 몇 개마다 가중치를 갱신할지 (실효 배치 = batch_size * grad_accum). 탐침이 정함
    predict_batch_size=16,       # H46: 추론 배치 16 (설계 3장)
    echo_input=False,            # H46: echo 없음 (지문 한 번, BOS 뒤 지문 토큰 전체 평균 풀링)
    bos_id=128000,               # H46: Llama BOS
    pad_id=128001,               # H46: <|end_of_text|>, 오른쪽 패딩, attention_mask로 가림
    lora_test="none",            # "none" = test 로짓 안 만듦(P0), "full" = train 전체 Stage 2 모델, "folds" = fold 모델 5개 평균
    lora_pool_mode="sample",     # 라벨당 lora_pool_per_label개를 match_weight 비례로 추출 (v4·v12-H6·v14-H6과 같은 표본)
    lora_pool_per_label=2500,    # 약 45,000행
    lora_pool_balance=True,      # Stage 1 손실에 라벨 균형 가중치 (풀 행 수 / 라벨 수) / (그 라벨의 풀 행 수). 평균 1
    lora_drop_train_prompt_ids=True,  # 출처의 프롬프트 id가 train prompt_id와 같은 풀 행을 Stage 1에서 뺌
    stage1_epochs=1, stage1_lr=2e-4, stage1_budget_h=7.5,  # H46: 설계 4.1-4(b) 7.5시간 (닿으면 체크포인트만 남김)
    stage1_ckpt_min=30,          # 30분마다 체크포인트
    stage2_epochs=2, stage2_lr=5e-5, stage2_budget_h=1.0,
    lora_stage2_seed=42,         # Stage 2 배치 순서(seed + epoch)와 dropout 난수. 시드마다 바꿔 씀
    lora_stage2_seeds=[42],      # H46: 이 실행에서 Stage 2를 돌릴 시드 (순서대로)
    lora_file_tag="v14h46",      # 모든 LoRA 파일 이름 ntl_lora_{tag}_*
    lora_grad_ckpt=True,         # H46: gradient checkpointing 켬 (use_reentrant=False)
    lora_mem_probe=True,         # Stage 1 전에 마이크로 배치 설정 P1~P4를 재고 하나를 고름 (probe.json)
    lora_fold_subset=[0],        # Stage 2에서 학습할 fold
    lora_stage1_eval_points=10,  # Stage 1 스텝의 10%마다 train fold 0으로 검증 손실·BA
    pool_path="data/open-pool/ntl_open_pool.parquet",  # data/ 아래에 같은 이름 파일이 둘이라 고정판을 직접 지정
    pool_md5="10d1c13b5a9f9a8c3c2cf64a1d4508b8",
    gpu_mem_cap_gib=10.5,        # set_per_process_memory_fraction 상한 (WSL에서 넘치면 느려지는 대신 OOM이 나게)
    stage1_skip_max=0.01,        # 4.1-4(c): 비정상 손실로 건너뛴 마이크로 배치가 Stage 1의 1%를 넘으면 멈춤
    quant_4bit=True,             # H46: nf4 (GPU에서만. CPU 점검은 양자화 없이 nn.Linear fp32)
    h46_expect=dict(model_type="llama", hidden_size=4096, num_hidden_layers=32, keep=24, n_linear4bit=168, n_lora=96,
                    n_trainable=10878994, missing=0, unexpected=73),  # T2
    h46_expect_stage1_rows=44984,  # T3
    h46_h6_rows="out/v14/H6/run/ntl_lora_v14h6_stage1_rows.npz",  # T3: Stage 1 표본 지문 md5 대조 (v14-H6 Gemma 표본)
    h46_oof_name=None,           # main / h46s: 합친 OOF 이름 ntl_lora_{이름}_oof.npz
    # CPU 점검(smoke_cpu.py) 전용. 실제 실행에서는 모두 None
    h46_smoke_limit=None,        # Stage 1 행 수와 Stage 2 학습 행 수를 이만큼으로 자름
    h46_fake_probe=None,         # {후보 이름: 가짜 최대 메모리 GiB}
    h46_fake_oom=None,           # [가짜 OOM 후보 이름]
    h46_fake_s_per_step=None,    # {후보 이름: 가짜 s/스텝}
    h46_smoke_stop_step=None,    # Stage 1을 이 스텝에서 예산 도달처럼 끊음 (체크포인트·이어 하기 점검)
)
CFG.update(STAGE_CFG)
CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기
np.random.seed(CFG["seed"])
print(f"== H46 시작: stage {ARGS.stage} | 작업 폴더 {WORK_DIR} | 산출 폴더 {OUT_DIR} | 백본 {os.environ['NTL_BASE_MODEL']} | "
      f"tag {CFG['lora_file_tag']} | Stage 2 시드 {CFG['lora_stage2_seeds']} | fold {CFG['lora_fold_subset']} | lora_test {CFG['lora_test']}",
      flush=True)
print("CFG", json.dumps({k: v for k, v in CFG.items()}, ensure_ascii=False, default=str), flush=True)

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L2I = {name: i for i, name in enumerate(LABELS)}
K = len(LABELS)
CHECKS = {}   # H46: T1~T8 값 (h46_gpu.json)
RUN_STATS = {}  # 단계별 스텝·시간·건너뜀
PEAKS = []    # H46: Stage 1 검증 예측 직전의 학습 GPU 최대 메모리 (예측 뒤 다시 잼)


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
if ARGS.stage == "p0":  # H46: Stage 1은 P0에서만 학습 (main·h46s는 저장된 Stage 1을 읽음)
    import pyarrow.parquet as pq
    md5 = md5_file(pool_path)
    print(f"Open Pool 파일 {pool_path} md5 {md5}")
    assert md5 == CFG["pool_md5"], "Open Pool 고정판이 아닙니다."
    pool_cols = ["text", "model", "match_weight"] + [c for c in ["prompt_group"] if c in pq.ParquetFile(pool_path).schema_arrow.names]
    pool = pd.read_parquet(pool_path, columns=pool_cols)  # prompt_group은 LoRA Stage 1에서만 씀
    pool = pool[pool.model.isin(LABELS)].reset_index(drop=True)
    # 검증 누수 방지: train과 같은 지문은 풀에서 제외
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)

print(f"train {train.shape}, 프롬프트 {train.prompt_id.nunique()}개, test {test.shape}")
print("Open Pool:", f"{len(pool):,}개 지문" if pool is not None else "읽지 않음 (Stage 1은 저장된 가중치)")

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
_t1["fold0_rows_540"] = len(cv_folds[0][1]) == 540  # H46 T1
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
    # H46: 백본은 NTL_BASE_MODEL(저장소 밖 폴더)로만 받습니다. Llama는 safetensors가 4개로 나뉘어 있어 config.json으로 확인
    p = os.environ.get("NTL_BASE_MODEL")
    return p if p and Path(p, "config.json").exists() else None


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        dv = base.weight.device  # H46: base(4비트)와 같은 장치에 fp32로 만듦
        self.A = nn.Linear(base.in_features, r, bias=False, device=dv, dtype=torch.float32)
        self.B = nn.Linear(r, base.out_features, bias=False, device=dv, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        delta = self.B(self.A(self.drop(x.to(self.A.weight.dtype))))
        return self.base(x) + (delta * self.scale).to(x.dtype)


def add_lora(trunk, targets=("q_proj", "k_proj", "v_proj", "o_proj")):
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
        ctx = torch.autocast("cuda", dtype=self.amp_dtype) if self.amp_dtype is not None else nullcontext()  # H46: bf16 autocast
        with ctx:
            out = self.trunk(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        mask = pool_mask.unsqueeze(-1).float()  # H46: attention_mask에서 BOS 자리만 0
        feats = []
        for depth, norm in zip(self.depths, self.norms):
            pooled = (out.hidden_states[depth].float() * mask).sum(1) / mask.sum(1).clamp(min=1)
            feats.append(norm(pooled))
        return self.head(self.drop(torch.cat(feats, dim=-1)))


def load_trunk(base_dir, device):
    """H46: s2_feas.py 방식. 앞 keep층만 남긴 config로 LlamaModel을 읽음. GPU면 nf4 4비트(임베딩 bf16), CPU 점검이면 fp32 nn.Linear."""
    from transformers import AutoConfig, LlamaModel
    cfg = AutoConfig.from_pretrained(base_dir)
    n_orig = cfg.num_hidden_layers
    keep = min(CFG["keep_layers"], n_orig)
    cfg.num_hidden_layers = keep
    kw = dict(config=cfg, attn_implementation="sdpa", output_loading_info=True)
    if device.type == "cuda" and CFG["quant_4bit"]:
        from transformers import BitsAndBytesConfig
        kw.update(quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                         bnb_4bit_compute_dtype=torch.bfloat16),
                  dtype=torch.bfloat16, device_map={"": 0})
    else:
        kw.update(dtype=torch.float32)
    t = time.time()
    trunk, linfo = LlamaModel.from_pretrained(base_dir, **kw)
    info = dict(model_type=cfg.model_type, hidden_size=cfg.hidden_size, num_hidden_layers=n_orig, keep=len(trunk.layers),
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
    assert tok.bos_token_id == CFG["bos_id"] and tok.convert_ids_to_tokens(CFG["pad_id"]) == "<|end_of_text|>", (
        tok.bos_token_id, tok.convert_ids_to_tokens(CFG["pad_id"]))  # H46: Llama base에 pad 없음 -> 128001
    if device.type == "cuda":
        assert torch.cuda.get_device_capability(0)[0] >= 8, "H46은 bf16 GPU(3060)를 전제로 합니다."
        amp = torch.bfloat16  # H46: bf16 autocast, GradScaler 없음
    else:
        amp = None
    trunk, info = load_trunk(base_dir, device)
    trunk.norm = nn.Identity()  # 마지막 정규화는 쓰지 않고 은닉 상태를 그대로 사용
    torch.manual_seed(CFG["seed"])  # LoRA A·헤드 초기화 난수 고정 (v9에는 없음, 재현용)
    n_lora = add_lora(trunk)
    depths = [d for d in CFG["depths"] if d <= info["keep"]]
    model = StyleClassifier(trunk, depths, K, amp)
    model.norms.to(device)  # H46: 머리만 옮김. 모델 전체 .to(device)는 부르지 않음(4비트 가중치)
    model.head.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LoRA 층 {n_lora}개, 학습 파라미터 {trainable:,}개, 깊이 {depths}")
    info.update(n_lora=n_lora, n_trainable=trainable, attn=trunk.config._attn_implementation, depths=depths)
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
    """H46 T2: 읽은 백본이 Llama-3.1-8B 앞 24층(nf4)인지 확인합니다. CPU 점검은 h46_expect를 작은 모델 값으로 바꿉니다."""
    ex = CFG["h46_expect"]
    got = dict(model_type=info["model_type"], hidden_size=info["hidden_size"], num_hidden_layers=info["num_hidden_layers"],
               keep=info["keep"], n_linear4bit=info["n_linear4bit"], n_lora=info["n_lora"], n_trainable=info["n_trainable"],
               missing=len(info["missing"]), unexpected=len(info["unexpected"]))
    ok = got == ex
    print(f"T2 백본 config: model_type {got['model_type']} / hidden {got['hidden_size']} / 원래 층 {got['num_hidden_layers']} / "
          f"남긴 층 {got['keep']} / Linear4bit {got['n_linear4bit']} / LoRA 층 {got['n_lora']} / 학습 파라미터 {got['n_trainable']:,} / "
          f"누락 키 {got['missing']} / 남는 키 {got['unexpected']} (예 {info['unexpected'][:2]}) | 어텐션 {info['attn']} | "
          f"임베딩 {info['emb_dtype']} {info['emb_device']} | 기대 {ex} -> {ok}", flush=True)
    CHECKS["T2"] = dict(got, ok=ok, attn=info["attn"], emb_dtype=info["emb_dtype"], depths=info["depths"], load_sec=info["load_sec"])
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


def lora_b_grad_norm(model):
    """LoRA B 행렬 기울기의 전체 L2 노름. 0보다 커야 LoRA까지 기울기가 흐르는 것입니다."""
    sq = [m.B.weight.grad.float().norm() ** 2 for m in model.modules()
          if isinstance(m, LoRALinear) and m.B.weight.grad is not None]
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


TOK_STATS = {}  # T5 (잘린 지문 수, BOS 첫 토큰)


def tokenize_all(tok, texts, chunk=10000, tag=None):
    """토큰 id 배열(int32) 목록과, 풀링을 시작할 위치(BOS 다음 = 1)를 돌려줍니다.
    H46: echo 없음. 맨 앞에 BOS 하나를 붙이고, BOS 포함 max_len(384)토큰이 되도록 지문을 max_len − 1토큰에서 자릅니다(T5)."""
    texts = list(texts)
    assert not CFG["echo_input"], "H46은 echo를 쓰지 않습니다."
    bos = [CFG["bos_id"]]
    lim = CFG["max_len"] - len(bos)
    out, starts, n_trunc = [], [], 0
    for i in range(0, len(texts), chunk):
        enc = tok(texts[i:i + chunk], add_special_tokens=False)["input_ids"]
        for ids in enc:
            n_trunc += len(ids) > lim
            ids = ids[:lim]
            ids = ids if ids else [CFG["pad_id"]]
            out.append(np.asarray(bos + ids, dtype=np.int32))
            starts.append(len(bos))
    bos_ok = all(s[0] == CFG["bos_id"] for s in out)
    no_bos_inside = all((s[1:] != CFG["bos_id"]).all() for s in out)
    if tag is not None:
        TOK_STATS[tag] = dict(rows=len(texts), truncated=int(n_trunc), bos_first=bool(bos_ok), bos_inside=not no_bos_inside,
                              max_tokens=int(max(map(len, out))))
        print(f"[tok] {tag}: {len(texts):,}행 | BOS 포함 {CFG['max_len']}토큰 넘어 잘린 지문 {n_trunc}개 ({n_trunc / max(1, len(texts)):.4%}) | "
              f"BOS가 모든 입력의 첫 토큰 {bos_ok} | 지문 안 BOS 없음 {no_bos_inside} | 최대 {max(map(len, out))}토큰", flush=True)
    assert bos_ok
    return out, np.array(starts, dtype=int)


def collate(ids_list, starts, idx, pad_id, device):
    seqs = [ids_list[i] for i in idx]
    width = max(map(len, seqs))
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    pool = torch.zeros((len(seqs), width), dtype=torch.long)
    for row, (i, s) in enumerate(zip(idx, seqs)):
        ids[row, :len(s)] = torch.from_numpy(s)
        mask[row, :len(s)] = 1
        pool[row, starts[i]:len(s)] = 1  # H46: BOS(0번 자리)와 패딩은 0
    return ids.to(device), mask.to(device), pool.to(device)  # H46: 임베딩이 GPU에 있으므로 ids도 GPU로


def pool_mask_check(ids_list, starts, n=64):
    """H46 T5: 풀링 마스크에 BOS·패딩 자리가 없는지 (앞 n개 길이순 배치 몇 개로 확인)."""
    lengths = np.array([len(s) for s in ids_list])
    ok = True
    for b in make_batches(lengths, 8, False)[:max(1, n // 8)] + make_batches(lengths, 8, False)[-2:]:
        ids, mask, pool = collate(ids_list, starts, b, CFG["pad_id"], torch.device("cpu"))
        ok &= bool((pool[:, 0] == 0).all())                       # BOS 자리
        ok &= bool((pool <= mask).all())                          # 패딩 자리
        ok &= bool(((ids == CFG["bos_id"]) & (pool == 1)).sum() == 0)
        ok &= bool((pool.sum(1) == mask.sum(1) - 1).all())        # 지문 토큰 전체
    return ok


def train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, eval_fn=None):
    """weights: 행마다 손실 가중치(None이면 모두 1). ckpt_path: 주면 CFG["stage1_ckpt_min"]분마다 저장하고, 파일이 있으면 이어 합니다.
    끝까지 돌면 True, 시간 예산에 닿으면 False. 체크포인트를 쓰면 예산에 닿을 때 갱신 경계에서 그 자리를 저장합니다.
    eval_fn(step, n_steps): 전체 스텝의 1/CFG["lora_stage1_eval_points"]마다 부릅니다."""
    params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(model.head.parameters()) + list(model.norms.parameters())
    head_ids = {id(p) for p in head_params}
    optim = torch.optim.AdamW([{"params": [p for p in params if id(p) not in head_ids], "lr": lr},
                               {"params": head_params, "lr": lr * CFG["head_lr_mult"]}], weight_decay=0.01)
    ids_list, starts = tokenize_all(tok, texts, tag=name)
    lengths = np.array([len(s) for s in ids_list])
    accum = CFG["grad_accum"]
    n_steps = epochs * math.ceil(math.ceil(len(texts) / CFG["batch_size"]) / accum)  # 가중치 갱신 횟수
    n_micro = epochs * math.ceil(len(texts) / CFG["batch_size"])
    warmup = max(1, n_steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / n_steps))))
    use_scaler = device.type == "cuda" and model.amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)  # H46: bf16이라 꺼짐 (T6)
    labels = torch.tensor(np.array(labels), dtype=torch.long)
    if weights is not None:
        weights = torch.tensor(np.asarray(weights, dtype=np.float32))
        assert len(weights) == len(labels)
    start, step, skipped, running = time.time(), 0, 0, 0.0
    resume_epoch, resume_bi, step0 = 0, 0, 0
    use_ckpt = ckpt_path is not None and CFG["stage1_ckpt_min"] > 0
    if use_ckpt and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ck["n_rows"] == len(texts) and ck["n_steps"] == n_steps, (
            f"{ckpt_path}는 행 {ck['n_rows']:,}개 / {ck['n_steps']}스텝 학습의 체크포인트인데 지금은 {len(texts):,}개 / {n_steps}스텝입니다.")
        assert (ck.get("batch_size", CFG["batch_size"]), ck.get("grad_accum", accum)) == (CFG["batch_size"], accum), (
            f"체크포인트의 배치 설정 {ck.get('batch_size')} x {ck.get('grad_accum')}이 지금 {CFG['batch_size']} x {accum}과 다릅니다.")
        missing = model.load_state_dict(ck["state"], strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
        optim.load_state_dict(ck["optim"])
        sched.load_state_dict(ck["sched"])
        if ck["scaler"] and scaler.is_enabled():  # bf16에서는 스케일러를 쓰지 않아 상태가 비어 있음
            scaler.load_state_dict(ck["scaler"])
        if ck.get("rng_cpu") is not None:  # H46: dropout 난수도 이어 감
            torch.set_rng_state(ck["rng_cpu"])
            if device.type == "cuda" and ck.get("rng_cuda") is not None:
                torch.cuda.set_rng_state_all(ck["rng_cuda"])
        resume_epoch, resume_bi = ck["epoch"], ck["bi"]
        step, skipped, running = ck["step"], ck["skipped"], ck["running"]
        step0 = step
        print(f"[{name}] 체크포인트에서 이어 하기: {step}/{n_steps} 스텝 (epoch {resume_epoch}, 마이크로 배치 {resume_bi}부터), "
              f"loss {running:.3f}", flush=True)
    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
    eval_every = n_steps // CFG["lora_stage1_eval_points"] if eval_fn is not None and CFG["lora_stage1_eval_points"] > 0 else 0
    first_gn = None  # 첫 갱신의 LoRA B grad norm (T6)
    eval_sec = 0.0
    PEAKS.clear()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def save_ckpt(epoch, next_bi):  # 주기 저장과 예산 도달 저장이 함께 씀
        torch.save({"state": trainable_state(model), "optim": optim.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "bi": next_bi, "step": step, "skipped": skipped,
                    "running": float(running), "n_rows": len(texts), "n_steps": n_steps,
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
        RUN_STATS[name] = dict(step=step, n_steps=n_steps, warmup=warmup, rows=len(texts), skipped=skipped, n_micro=n_micro, done=done,
                               minutes=round((time.time() - start) / 60, 2), eval_minutes=round(eval_sec / 60, 2), resumed_from=step0,
                               batch_size=CFG["batch_size"], grad_accum=accum, grad_ckpt=CFG["lora_grad_ckpt"],
                               grad_ckpt_active=bool(getattr(model.trunk, "is_gradient_checkpointing", False)),
                               s_per_step=round((time.time() - start - eval_sec) / max(1, step - step0), 4), lr=lr, epochs=epochs,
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
            smoke_cut = name == "stage1" and CFG["h46_smoke_stop_step"] is not None and step >= CFG["h46_smoke_stop_step"]  # CPU 점검 전용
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
                gc_on = bool(getattr(model.trunk, "is_gradient_checkpointing", False))
                t6 = dict(bf16_autocast=model.amp_dtype == torch.bfloat16 if device.type == "cuda" else True,  # CPU 점검은 autocast 없음
                          no_scaler=not scaler.is_enabled(), grad_ckpt=gc_on, grad_norm_pos=first_gn > 0)
                print(f"[{name}] T6 autocast {model.amp_dtype} | GradScaler {scaler.is_enabled()} | gradient checkpointing {gc_on} | "
                      f"첫 갱신 LoRA B grad norm {first_gn:.3e} (> 0) | 마이크로 배치 {CFG['batch_size']} x 누적 {accum} | "
                      f"어텐션 {model.trunk.config._attn_implementation} | 패딩 id {CFG['pad_id']} -> {all(t6.values())}", flush=True)
                CHECKS.setdefault("T6", {})[name] = dict(t6, first_grad_norm=first_gn, ok=all(t6.values()))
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
            if eval_every and step % eval_every == 0 and step // eval_every <= CFG["lora_stage1_eval_points"]:
                te = time.time()
                eval_fn(step, n_steps)
                eval_sec += time.time() - te
                model.train()
            if use_ckpt and time.time() - last_ck > CFG["stage1_ckpt_min"] * 60 and bi + 1 < len(batches):
                # 가중치 갱신 직후에만 저장하므로 누적 중간에서 끊기지 않습니다. 다음 실행은 마이크로 배치 bi + 1부터 시작합니다.
                save_ckpt(epoch, bi + 1)
                last_ck = time.time()
    print(f"[{name}] 완료: {step}스텝, 비정상 손실로 건너뜀 {skipped}회, {(time.time() - start) / 60:.1f}분")
    record(True)
    model.eval()
    return True


BAD_LOGITS = {}  # H46 T8: 예측마다 NaN/inf 행 수 (0으로 바꾸기 전)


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
S1_LOGITS_FILE = f"ntl_lora_{TAG}_stage1only_fold0.npz"  # H46: Stage-1만 fold 0 로짓 (이어 하기용)
P0_NPZ = OUT_DIR / "h46_fold0_logits.npz"
GPU_JSON = OUT_DIR / {"p0": "h46_gpu.json", "main": "h46_gpu_main.json", "h46s": "h46_gpu_h46s.json"}[ARGS.stage]


def fold_file(k, s):
    return f"ntl_lora_{TAG}_fold{k}_s{s}.pt"


def piece_file(k, s):
    return f"ntl_lora_{TAG}_oof_fold{k}_s{s}.npz"


def load_lora(model, path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    saved_echo = ckpt["cfg"].get("echo_input", False)
    assert saved_echo == CFG["echo_input"], (
        f"{path}는 echo_input={saved_echo}로 학습된 가중치인데 지금 설정은 {CFG['echo_input']}입니다.")
    saved_mode = ckpt["cfg"].get("lora_pool_mode", "sample")
    assert saved_mode == CFG["lora_pool_mode"], (
        f"{path}는 lora_pool_mode={saved_mode!r}로 학습된 가중치인데 지금 설정은 {CFG['lora_pool_mode']!r}입니다.")
    missing = model.load_state_dict(ckpt["state"], strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    n_tr = sum(1 for _, p in model.named_parameters() if p.requires_grad)
    assert len(ckpt["state"]) == n_tr, f"{path}: 학습 파라미터 {len(ckpt['state'])}개 != 모델 {n_tr}개"


def stage2_rows(a):
    """CPU 점검에서만 Stage 2 학습 행을 앞 h46_smoke_limit개로 자름."""
    return a if CFG["h46_smoke_limit"] is None else a[:CFG["h46_smoke_limit"]]


def stage2_fold(model, tok, device, k, seed, stage1_state, want_test):
    """H46: fold k(0~4 또는 "full")의 Stage 2를 시드 seed로 학습(저장된 가중치가 있으면 읽기만)하고,
    fold k 행 로짓(전체면 None)과 test 로짓(want_test일 때)을 돌려줍니다. fold별 조각 파일을 저장합니다."""
    wf = WORK_DIR / fold_file(k, seed)
    name = f"stage2-fold{k}-s{seed}"
    if k == "full":
        a, b = np.arange(len(train)), None
    else:
        a, b = cv_folds[k]
    if wf.exists():  # 이어 하기
        print(f"{name}: 저장된 가중치 {wf}를 사용합니다.", flush=True)
        load_lora(model, wf)
    else:
        model.load_state_dict(stage1_state, strict=False)
        a = stage2_rows(a)
        if b is not None:  # H46: fold k 학습 행에 fold k 지문 0개 (행 번호, 지문 원문 md5)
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
        ok = train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                         CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], name)
        assert ok, f"{name}가 시간 예산 {CFG['stage2_budget_h']}시간 안에 끝나지 않았습니다."
        st = RUN_STATS[name]
        exp_steps = CFG["stage2_epochs"] * math.ceil(math.ceil(len(a) / CFG["batch_size"]) / CFG["grad_accum"])
        t4 = dict(steps=st["step"] == st["n_steps"] == exp_steps, warmup=st["warmup"] == max(1, exp_steps // 20), done=st["done"])
        if k == 0 and CFG["h46_smoke_limit"] is None:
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
        np.savez(WORK_DIR / piece_file(k, seed), oof=oof, idx=b, fold=k, y=y[b], ids=train.id.astype(str).values[b].astype("U"),
                 seed=seed, **({} if tst is None else dict(test=tst, test_ids=test.id.astype(str).values.astype("U"))))
        ba = balanced_accuracy_score(y[b], oof.argmax(1))
        RUN_STATS.setdefault("ba", {})[name] = ba
        print(f"{name}: fold {k} 단독 BA {ba:.4f} | 예측 {(time.time() - t) / 60:.2f}분 | 조각 {piece_file(k, seed)} | {elapsed()}", flush=True)
    return oof, tst


def lora_stage1_pool():
    """Stage 1 데이터와 행 가중치. lora_pool_mode="full"이면 풀 전체, "sample"이면 v8까지와 같은 추출."""
    if pool is None:
        return None, None
    if CFG["lora_pool_mode"] == "full":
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
    h6p = ROOT / CFG["h46_h6_rows"]
    same_h6 = None
    if h6p.exists():
        h6 = np.load(h6p)
        same_h6 = bool(len(h6["md5"]) == len(md5s) and (h6["md5"] == md5s).all() and (h6["label"] == yl).all())
    t3 = dict(rows=len(lp) == CFG["h46_expect_stage1_rows"], per_label=bool(counts.min() >= 2496 and counts.max() <= 2500),
              md5_same_as_h6=same_h6 is True)
    print(f"T3 Stage 1 데이터 ({CFG['lora_pool_mode']}): {len(lp):,}행 (기대 {CFG['h46_expect_stage1_rows']:,}) | 라벨별 최소 {counts.min():,} / "
          f"최대 {counts.max():,} (기대 2,496 ~ 2,500) | 지문 md5·라벨·순서가 {CFG['h46_h6_rows']}와 같음 {same_h6} -> {all(t3.values())} | "
          + ", ".join(f"{LABELS[k]} {c:,}" for k, c in enumerate(counts)), flush=True)
    CHECKS["T3"] = dict(t3, n=len(lp), min=int(counts.min()), max=int(counts.max()), ok=all(t3.values()))
    assert all(t3.values()), f"T3 실패: {t3}"
    if CFG["h46_smoke_limit"] is not None:  # CPU 점검 전용
        lp = lp.sample(n=min(len(lp), CFG["h46_smoke_limit"]), random_state=0).reset_index(drop=True)
        yl = lp.model.map(L2I).values
        counts = np.bincount(yl, minlength=K)
        print(f"(smoke) Stage 1 데이터를 {len(lp)}행으로 자름")
    w = None
    if CFG["lora_pool_balance"]:
        w = (len(yl) / (counts > 0).sum() / np.maximum(counts, 1))[yl]
        sums = np.bincount(yl, weights=w, minlength=K)
        print(f"Stage 1 행 가중치(라벨 균형): 최소 {w.min():.3f} / 최대 {w.max():.3f} / 평균 {w.mean():.3f} | "
              f"라벨별 가중치 합 {sums.min():,.1f} ~ {sums.max():,.1f}")
    return lp, w


# ---- 메모리 탐침 (설계 3장) ----
# H46: 후보 네 개(실효 배치 8, 모두 checkpointing 켬), 최대 메모리 10.0GiB 이하, 5% 안 동률이면 P2 → P3 → P1 → P4,
#      예상 Stage 1 7.0시간 넘으면 멈춤 (설계 4.1-4(a))
PROBE_CANDIDATES = [("P1", 2, 4, True), ("P2", 4, 2, True), ("P3", 8, 1, True), ("P4", 1, 8, True)]  # (이름, 마이크로 배치, 누적, checkpointing)
PROBE_TIE_ORDER = ["P2", "P3", "P1", "P4"]
PROBE_MAX_GIB, PROBE_TIE, PROBE_MAX_STAGE1_H = 10.0, 0.05, 7.0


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
    예상 Stage 1 시간(s/스텝 x 스텝 수)이 7.0시간을 넘거나 맞는 후보가 없으면 (None, 사유)."""
    ok = [r for r in results if not r["oom"] and r["peak_gib"] is not None and r["peak_gib"] <= PROBE_MAX_GIB
          and r["s_per_step"] is not None]
    if not ok:
        return None, f"후보 모두 OOM이거나 최대 메모리 {PROBE_MAX_GIB}GiB 초과"
    best = min(r["s_per_step"] for r in ok)
    near = [r for r in ok if r["s_per_step"] <= best * (1 + PROBE_TIE)]
    pick = sorted(near, key=lambda r: PROBE_TIE_ORDER.index(r["name"]))[0]
    est_h = pick["s_per_step"] * stage1_n_steps(n_rows, pick["batch_size"], pick["grad_accum"]) / 3600
    if est_h > PROBE_MAX_STAGE1_H:
        return None, f"{pick['name']}의 예상 Stage 1 {est_h:.2f}시간이 {PROBE_MAX_STAGE1_H}시간을 넘음"
    return pick, f"{pick['name']} (가장 빠른 {best:.3f} s/스텝의 5% 안 후보 {[r['name'] for r in near]} 중 P2 → P3 → P1 → P4 순서상 처음)"


def probe_reset_peak(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def probe_peak_gib(name, device):
    """후보 name의 지금까지 최대 메모리(GiB). CPU 점검에서는 h46_fake_probe의 가짜 값을 씁니다."""
    if CFG["h46_fake_probe"] is not None:
        return float(CFG["h46_fake_probe"][name])
    return torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0


def _probe_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _probe_one(model, tok, device, ids_list, starts, lengths, labels_t, w_t, name, bs, accum, r):
    if CFG["h46_fake_oom"] and name in CFG["h46_fake_oom"]:  # CPU 점검 전용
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
    if CFG["h46_fake_s_per_step"] is not None and name in CFG["h46_fake_s_per_step"]:  # CPU 점검 전용
        r["s_per_step"] = float(CFG["h46_fake_s_per_step"][name])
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
                    f"예상 Stage 1 > {PROBE_MAX_STAGE1_H}시간이면 멈춤", minutes=(time.time() - t0) / 60,
               gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else str(device), mem_cap_gib=CFG["gpu_mem_cap_gib"],
               fake=bool(CFG["h46_fake_probe"] or CFG["h46_fake_oom"] or CFG["h46_fake_s_per_step"]))
    if pick:
        n = stage1_n_steps(len(texts), pick["batch_size"], pick["grad_accum"])
        out.update(batch_size=pick["batch_size"], grad_accum=pick["grad_accum"], lora_grad_ckpt=pick["grad_ckpt"],
                   n_steps=n, est_stage1_h=pick["s_per_step"] * n / 3600, s_per_step=pick["s_per_step"], peak_gib=pick["peak_gib"])
        CFG.update(batch_size=pick["batch_size"], grad_accum=pick["grad_accum"])
        set_grad_ckpt(model, pick["grad_ckpt"])
        t7 = dict(cap_set=CHECKS.get("T7", {}).get("cap_set", device.type != "cuda"), peak_le_10=pick["peak_gib"] <= PROBE_MAX_GIB)
        CHECKS["T7"] = dict(CHECKS.get("T7", {}), **t7, chosen=pick["name"], chosen_peak_gib=pick["peak_gib"], ok=all(t7.values()))
        print(f"[probe] 고른 설정: {reason} | 마이크로 배치 {pick['batch_size']} x 누적 {pick['grad_accum']}, "
              f"checkpointing {pick['grad_ckpt']} | {pick['s_per_step']:.3f} s/스텝 x {n}스텝 = 예상 Stage 1 {out['est_stage1_h']:.2f}시간 "
              f"(멈춤 기준 > {PROBE_MAX_STAGE1_H}시간) | T7 메모리 상한 설정 {t7['cap_set']}, 고른 후보 최대 메모리 {pick['peak_gib']:.2f}GiB "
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
    set_grad_ckpt(model, d["lora_grad_ckpt"])
    print(f"탐침 결과를 씁니다({path}): {d['chosen']} 마이크로 배치 {d['batch_size']} x 누적 {d['grad_accum']}, "
          f"checkpointing {d['lora_grad_ckpt']}")
    return True


def stage1_val_points():
    p = WORK_DIR / STAGE1_VAL_FILE
    return [json.loads(l) for l in open(p)] if p.exists() else []


def run_stage1(model, tok, device, lora_pool, lora_w):
    """(이어 하기면 저장된 탐침 결과, 아니면 탐침) → Stage 1 → 끝까지 돌았을 때만 Stage 1 가중치 저장. 끝까지 돌면 True."""
    texts, labels = lora_pool.text.tolist(), lora_pool.model.map(L2I).values
    if (WORK_DIR / STAGE1_CKPT).exists():
        assert apply_probe(find_saved(PROBE_FILE), model), "이어 하기에는 첫 실행의 probe.json이 필요합니다(같은 배치 설정)."
    elif CFG["lora_mem_probe"]:
        if mem_probe(model, tok, device, texts, labels, lora_w) is None:
            print("STAGE1 시작 안 함: 탐침 멈춤 규칙(설계 3장, 4.1-4(a))")
            return False
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    val_idx = cv_folds[0][1]

    def stage1_val(step, n_steps):  # Stage 1 스텝의 10%마다 train fold 0(Stage 1에 쓰지 않은 지문) 검증 손실·BA
        t = time.time()
        peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else None
        if peak is not None:
            PEAKS.append(peak)
        logits = predict_logits(model, tok, device, train.text.values[val_idx], tag="stage1_val")
        loss = F.cross_entropy(torch.from_numpy(logits).float(), torch.from_numpy(y[val_idx]).long()).item()
        ba = balanced_accuracy_score(y[val_idx], logits.argmax(1))
        print(f"[stage1-val] {step}/{n_steps} ({step / n_steps:.0%}) | fold 0 검증 손실 {loss:.4f} | BA {ba:.4f} | "
              f"{(time.time() - t) / 60:.1f}분 걸림 | {elapsed()}", flush=True)
        with open(WORK_DIR / STAGE1_VAL_FILE, "a") as f:
            f.write(json.dumps(dict(step=step, n_steps=n_steps, val_loss=loss, val_ba=ba, n_rows=len(val_idx),
                                    minutes=round((time.time() - T0) / 60, 2), eval_sec=round(time.time() - t, 1))) + "\n")
        if peak is not None:  # 예측 메모리는 학습 최대 메모리 기록에 넣지 않음
            torch.cuda.reset_peak_memory_stats()

    done = train_stage(model, tok, device, texts, labels, CFG["stage1_epochs"], CFG["stage1_lr"], CFG["stage1_budget_h"], "stage1",
                       weights=lora_w, ckpt_path=WORK_DIR / STAGE1_CKPT, eval_fn=stage1_val)
    if not done:
        print(f"STAGE1 미완료: 시간 예산 {CFG['stage1_budget_h']}시간에 닿았습니다. 체크포인트 {WORK_DIR / STAGE1_CKPT}만 남기고 "
              f"Stage 1 가중치 파일은 쓰지 않습니다(같은 명령으로 이어 함). 판정하지 않음(설계 4.1-4(b)).")
        return False
    st = RUN_STATS["stage1"]
    exp = stage1_n_steps(len(texts), CFG["batch_size"], CFG["grad_accum"])
    t4 = dict(steps=st["step"] == st["n_steps"] == exp, skipped_lt_1pct=st["skipped"] < CFG["stage1_skip_max"] * st["n_micro"], done=st["done"])
    if CFG["h46_smoke_limit"] is None:
        t4["steps_near_ceil_n_8"] = abs(exp - math.ceil(len(texts) / 8)) <= 1
    print(f"T4 Stage 1 스텝 {st['step']}/{st['n_steps']} (식 ⌈⌈{len(texts):,}/{CFG['batch_size']}⌉/{CFG['grad_accum']}⌉ = {exp}, "
          f"⌈{len(texts):,}/8⌉ = {math.ceil(len(texts) / 8)}) | warmup {st['warmup']} | 비정상 손실로 건너뜀 {st['skipped']}/{st['n_micro']} "
          f"({st['skipped'] / max(1, st['n_micro']):.4%}, 기준 < {CFG['stage1_skip_max']:.0%}) | 예산 미완료 없음 | GPU 최대 {st['gpu_peak_gib']}GiB "
          f"-> {all(t4.values())}", flush=True)
    CHECKS.setdefault("T4", {})["stage1"] = dict(t4, ok=all(t4.values()))
    assert all(t4.values()), f"T4 실패: {t4}"
    torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1_FILE)
    (WORK_DIR / STAGE1_CKPT).unlink(missing_ok=True)  # Stage 1 가중치를 저장했으므로 체크포인트는 지움 (이 실행이 만든 파일)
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


def merge_pieces(seed, oof_name, p0_key):
    """main·h46s: fold 1~4 조각 + fold 0 = P0 로짓(h46_fold0_logits.npz의 p0_key)을 합쳐 v9 OOF와 같은 키로 저장."""
    z0 = np.load(P0_NPZ)
    f0 = cv_folds[0][1]
    assert (z0["rows"] == f0).all() and (z0["ids"] == train.id.astype(str).values[f0]).all() and (z0["y"] == y[f0]).all()
    oof = np.full((len(train), K), np.nan, dtype=np.float32)
    fold_of = np.full(len(train), -1, dtype=int)
    oof[f0], fold_of[f0] = z0[p0_key], 0
    tests = {}
    for k in range(1, CFG["n_folds"]):
        _, b = cv_folds[k]
        z = np.load(WORK_DIR / piece_file(k, seed))
        assert int(z["fold"]) == k and (z["idx"] == b).all() and int(z["seed"]) == seed, f"조각 {k}의 행이 fold {k}와 다릅니다."
        assert (z["ids"] == train.id.astype(str).values[b]).all() and (z["y"] == y[b]).all()
        assert (fold_of[b] == -1).all()
        oof[b], fold_of[b] = z["oof"], k
        if "test" in z.files:
            tests[k] = z["test"]
    assert (fold_of >= 0).all() and np.isfinite(oof).all() and (fold_of == FOLD_OF).all()
    return oof, fold_of, tests


# ==== 셀 19 ====
if GPU_JSON.exists():  # H46: 이어 하기면 앞 실행의 T 점검·단계 기록을 이어 받음 (이번 실행 값이 덮어씀)
    _prev = json.loads(GPU_JSON.read_text())
    CHECKS.update(_prev.get("checks", {}))
    RUN_STATS.update(_prev.get("run", {}))
    TOK_STATS.update(_prev.get("tok", {}))
    print(f"앞 실행 기록을 이어 받음: {GPU_JSON} (점검 {sorted(CHECKS)}, 단계 {sorted(RUN_STATS)})", flush=True)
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
_ids, _st = tokenize_all(tok, train.text.values, tag="train")
t5 = dict(train_trunc0=TOK_STATS["train"]["truncated"] == 0, bos_first=TOK_STATS["train"]["bos_first"], pool_mask_ok=pool_mask_check(_ids, _st))
print(f"T5 train {len(train):,}행: BOS 포함 {CFG['max_len']}토큰 넘어 잘린 지문 {TOK_STATS['train']['truncated']}개 | 첫 토큰 BOS {t5['bos_first']} | "
      f"풀링 마스크에 BOS·패딩 없음, 지문 토큰 전체 {t5['pool_mask_ok']} -> {all(t5.values())}", flush=True)
CHECKS["T5"] = dict(t5, ok=all(t5.values()))
assert all(t5.values()), f"T5 실패: {t5}"
del _ids, _st

stage1_saved = stage1_source()
lora_stage_ok = True  # Stage 1이 끝나지 않았거나(예산) 탐침이 멈추면 False
if ARGS.stage != "p0":  # main·h46s는 Stage 1을 새로 학습하지 않음
    assert stage1_saved is not None, f"Stage 1 가중치가 없습니다: {WORK_DIR / STAGE1_FILE}"
    assert P0_NPZ.exists(), f"P0 로짓이 없습니다: {P0_NPZ}"
if stage1_saved is not None:
    print("저장된 Stage 1 가중치를 사용합니다:", stage1_saved)
    load_lora(model, stage1_saved)
    assert apply_probe(probe_source(), model), "탐침이 고른 설정(probe.json)이 없습니다."
else:
    lora_pool, lora_w = lora_stage1_pool()
    lp_ids, _ = tokenize_all(tok, lora_pool.text.values, tag="stage1_sample")  # T5 표본 잘림 (설계 2.4: 최대 396이라 몇 행만 잘림)
    CHECKS["T5"]["stage1_sample_truncated"] = TOK_STATS["stage1_sample"]["truncated"]
    CHECKS["T5"]["stage1_sample_bos_first"] = TOK_STATS["stage1_sample"]["bos_first"]
    print(f"T5 Stage 1 표본 {len(lora_pool):,}행: BOS 포함 {CFG['max_len']}토큰 넘어 잘린 지문 {TOK_STATS['stage1_sample']['truncated']}개 "
          f"(설계 2.4 '0.00%, 몇 행만 잘림'; 기록만) | 첫 토큰 BOS {TOK_STATS['stage1_sample']['bos_first']}", flush=True)
    del lp_ids
    save_gpu_json()
    lora_stage_ok = run_stage1(model, tok, device, lora_pool, lora_w)  # 탐침 → Stage 1 → 다 돌았을 때만 저장
    del lora_pool, lora_w
    gc.collect()
save_gpu_json()
if not lora_stage_ok:
    print(f"{FAIL_MARK} LoRA 학습을 마치지 못했습니다(STAGE1 미완료 또는 탐침 멈춤). | {elapsed()}", flush=True)
    sys.exit(1)
if device.type == "cuda":
    torch.cuda.empty_cache()
stage1_state = {k: v.clone() for k, v in trainable_state(model).items()}
f0 = cv_folds[0][1]

if ARGS.stage == "p0":
    # Stage-1만 fold 0 로짓 (S1)
    s1p = WORK_DIR / S1_LOGITS_FILE
    if s1p.exists():
        S1 = np.load(s1p)["S1"]
        print(f"저장된 Stage-1만 fold 0 로짓을 씁니다: {s1p}")
    else:
        t = time.time()
        S1 = predict_logits(model, tok, device, train.text.values[f0], tag="S1")
        np.savez(s1p, S1=S1, rows=f0)
        RUN_STATS.setdefault("predict", {})["S1"] = round((time.time() - t) / 60, 2)
    RUN_STATS.setdefault("ba", {})["S1"] = balanced_accuracy_score(y[f0], S1.argmax(1))
    print(f"Stage-1만 fold 0 단독 BA {RUN_STATS['ba']['S1']:.4f} | {elapsed()}", flush=True)
    save_gpu_json()
    Ls = {}
    for s in CFG["lora_stage2_seeds"]:
        Ls[s], _ = stage2_fold(model, tok, device, 0, s, stage1_state, want_test=False)
        save_gpu_json()
    arrays = dict(S1=S1.astype(np.float32), **{f"L_{s}": v.astype(np.float32) for s, v in Ls.items()})
    check_t8(arrays)
    np.savez(P0_NPZ, ids=train.id.astype(str).values[f0].astype("U"), y=y[f0], rows=f0, labels=np.array(LABELS, dtype="U"), **arrays)
    print(f"저장: {P0_NPZ} | 키 {sorted(np.load(P0_NPZ).files)} | md5 {md5_file(P0_NPZ)} | "
          + " | ".join(f"{k} BA {balanced_accuracy_score(y[f0], v.argmax(1)):.4f}" for k, v in arrays.items()), flush=True)
    if len(Ls) >= 2:
        a_, b_ = list(Ls)[:2]
        print(f"시드 {a_} vs {b_} fold 0 1순위 불일치율 {float((Ls[a_].argmax(1) != Ls[b_].argmax(1)).mean()):.4f}", flush=True)
else:
    seed = CFG["lora_stage2_seeds"][0]
    tests = {}
    for k in CFG["lora_fold_subset"]:
        want = CFG["lora_test"] == "folds" or (CFG["lora_test"] == "full" and k == "full")
        _, tst = stage2_fold(model, tok, device, k, seed, stage1_state, want_test=want)
        if tst is not None:
            tests[k] = tst
        save_gpu_json()
    oof, fold_of, piece_tests = merge_pieces(seed, CFG["h46_oof_name"], f"L_{seed}")
    if CFG["lora_test"] == "folds":  # fold 0 test: P0 가중치에서 test만 예측
        wf0 = WORK_DIR / fold_file(0, seed)
        assert wf0.exists(), f"fold 0 가중치가 없습니다: {wf0}"
        load_lora(model, wf0)
        piece_tests[0] = predict_logits(model, tok, device, test.text.values, tag=f"test{seed}_fold0")
        test_m = np.mean([piece_tests[k] for k in range(CFG["n_folds"])], axis=0)
        print(f"테스트 로짓: fold 모델 {CFG['n_folds']}개 평균 (시드 {seed})")
    else:
        test_m = tests["full"]
        print(f"테스트 로짓: train 전체로 학습한 모델 1개 (시드 {seed})")
    check_t8(dict(oof=oof, test=test_m))
    name = f"ntl_lora_{CFG['h46_oof_name']}_oof.npz"
    np.savez(WORK_DIR / name, oof=oof, test=test_m, y=y, fold=fold_of, ids=train.id.astype(str).values.astype("U"),
             test_ids=test.id.astype(str).values.astype("U"))
    shutil.copy2(WORK_DIR / name, OUT_DIR / name)
    z0 = np.load(P0_NPZ)
    print(f"합친 OOF BA {balanced_accuracy_score(y, oof.argmax(1)):.4f} | fold별 "
          + " ".join(f"{balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f}" for _, b in cv_folds)
          + f" | fold 0 = P0 L_{seed} 최대 차이 {float(np.abs(oof[f0] - z0[f'L_{seed}']).max())} | 저장: {OUT_DIR / name} md5 {md5_file(OUT_DIR / name)}")
    print(f"OOF fold = oof_v4 fold {bool((fold_of == FOLD_OF).all())}, ids = oof_v10 ids "
          f"{bool((train.id.astype(str).values == _v10['ids'].astype(str)).all())}, y = oof_v10 y {bool((y == _v10['y']).all())}", flush=True)

RUN_STATS["total_min"] = round((time.time() - T0) / 60, 2)
RUN_STATS["peak_rss_gb"] = peak_rss_gb()
save_gpu_json()
print(f"저장: {GPU_JSON} md5 {md5_file(GPU_JSON)}")
print("T 요약: " + " | ".join(f"{k} {v.get('ok', all(x.get('ok', True) for x in v.values() if isinstance(x, dict)))}"
                             for k, v in sorted(CHECKS.items()) if isinstance(v, dict)), flush=True)
del model
gc.collect()
print(f"{DONE_MARK} | {elapsed()}", flush=True)
