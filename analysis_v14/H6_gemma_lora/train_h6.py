# 실험 14-H6 학습 스크립트: Gemma-4-E4B 앞 18층 LoRA (v9 LoRA 틀 + v12-H6 탐침·체크포인트·fold 부분 실행).
# name_that_llm_v12_H6.ipynb 셀 8·10·14·16(sample_pool)·18·19를 복사해 design.md 1장 "Gemma 때문에 바꾸는 것" 1~6번과
# 3.2·3.3절만 바꿨습니다. 셀과의 줄 단위 diff는 logs/train_h6_diff.log(diff_train_h6.py)에 있습니다.
#
# 사용 (저장소 루트에서):
#   NTL_BASE_MODEL=/home/linux/jw/models/gemma-4-E4B python analysis_v14/H6_gemma_lora/train_h6.py --stage p0    # Stage 1 + fold 0
#   ... --stage main   # 같은 작업 폴더의 Stage 1에서 fold 1~4 + 전체 -> 합치기 (out/v14/H6/ntl_lora_v14h6_oof.npz)
#   ... --stage h6s    # out/v14/H6/run의 Stage 1에서 Stage 2 fold 0~4 (seed 142) -> out/v14/H6/h6s/ntl_lora_v14h6s_oof.npz
# 끝 표시 줄: "== H6 P0 DONE ==", "== H6 MAIN DONE ==", "== H6S DONE ==", 실패 "== H6 FAIL ==" (종료 코드 1).
import argparse
import os
import shutil
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gemma_trunk import load_trunk, lookup  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["p0", "main", "h6s"], required=True)
ARGS = ap.parse_args()
DONE_MARK = {"p0": "== H6 P0 DONE ==", "main": "== H6 MAIN DONE ==", "h6s": "== H6S DONE =="}[ARGS.stage]
FAIL_MARK = "== H6 FAIL =="


def _excepthook(tp, val, tb):
    """잡지 못한 예외는 Traceback을 찍고 실패 표시 줄을 남긴 뒤 종료 코드 1로 끝냅니다."""
    traceback.print_exception(tp, val, tb)
    print(f"{FAIL_MARK} {tp.__name__}: {val}", flush=True)
    sys.exit(1)


sys.excepthook = _excepthook

# 단계별 기본값 (NTL_CFG가 있으면 그 뒤에 덮어씀)
STAGE_CFG = {
    "p0": dict(lora_file_tag="v14h6", lora_stage2_seed=42, lora_fold_subset=[0], lora_test="full"),
    "main": dict(lora_file_tag="v14h6", lora_stage2_seed=42, lora_fold_subset=[1, 2, 3, 4, "full"], lora_test="full"),
    "h6s": dict(lora_file_tag="v14h6s", lora_stage2_seed=142, lora_fold_subset=[0, 1, 2, 3, 4], lora_test="folds",
                lora_stage1_src="out/v14/H6/run/ntl_lora_v14h6_stage1.pt", lora_probe_src="out/v14/H6/run/probe.json"),
}[ARGS.stage]
STAGE_WORK = {"p0": "out/v14/H6/run", "main": "out/v14/H6/run", "h6s": "out/v14/H6/h6s"}[ARGS.stage]
os.environ.setdefault("NTL_INPUT", str(ROOT / "data"))
os.environ.setdefault("NTL_WORK", str(ROOT / STAGE_WORK))
os.environ.setdefault("NTL_BASE_MODEL", "/home/linux/jw/models/gemma-4-E4B")
Path(os.environ["NTL_WORK"]).mkdir(parents=True, exist_ok=True)

# ==== 셀 8 ====
import gc, glob, json, math, os, re, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

T0 = time.time()
INPUT_ROOT = Path(os.environ.get("NTL_INPUT", "/kaggle/input"))
WORK_DIR = Path(os.environ.get("NTL_WORK", "."))

CFG = dict(
    seed=42,
    n_folds=5,
    # LoRA 분류기
    use_lora=True,
    force_lora=False,            # GPU가 없어도 실행(동작 점검용)
    keep_layers=18,              # v14-H6: Gemma-4-E4B 42층 중 앞 18층 (층 17이 전역 주의)
    depths=[2, 4, 6, 9, 12, 15, 18],  # 풀링할 은닉 상태 깊이
    lora_r=16, lora_alpha=32, lora_dropout=0.05,
    head_lr_mult=5,              # 분류 헤드는 LoRA보다 빠르게 학습
    max_len=384, batch_size=16,
    grad_accum=1,                # 마이크로 배치 몇 개마다 가중치를 갱신할지 (실효 배치 = batch_size * grad_accum)
    echo_input=True,             # '지문 + 빈 줄 + 지문'을 넣고 두 번째 사본만 풀링
    bos_id=2,                    # v14-H6: Gemma는 BOS를 전제로 학습됨. 맨 앞에 BOS 하나를 붙임
    pad_id=0,                    # v14-H6: Gemma 패딩 id
    lora_test="full",            # 테스트 로짓: "folds" = fold 모델 5개 평균, "full" = train 전체로 Stage 2를 한 번 더 학습한 모델
    lora_pool_mode="sample",     # 라벨당 lora_pool_per_label개를 match_weight 비례로 추출 (v4·v12-H6·v14-H2·H4와 같은 표본)
    lora_pool_per_label=2500,    # 약 45,000행
    lora_pool_balance=True,      # Stage 1 손실에 라벨 균형 가중치 (풀 행 수 / 라벨 수) / (그 라벨의 풀 행 수). 평균 1
    lora_drop_train_prompt_ids=True,  # 출처의 프롬프트 id가 train prompt_id와 같은 풀 행을 Stage 1에서 뺌
    stage1_epochs=1, stage1_lr=2e-4, stage1_budget_h=3.2,  # v14-H6: 3.2시간 (예산에 닿으면 체크포인트만 남김)
    stage1_ckpt_min=30,          # v14-H6: 30분마다 체크포인트
    stage2_epochs=2, stage2_lr=5e-5, stage2_budget_h=1.0,
    lora_stage2_seed=42,         # Stage 2 배치 순서(seed + epoch)와 dropout 난수. H6s는 142
    lora_file_tag="v14h6",       # 모든 LoRA 파일 이름 ntl_lora_{tag}_*
    lora_grad_ckpt=False,        # gradient checkpointing (use_reentrant=False). 탐침이 고른 후보에 따름
    lora_mem_probe=True,         # Stage 1 전에 마이크로 배치 설정 P1~P4를 재고 하나를 고름 (probe.json)
    lora_fold_subset=None,       # Stage 2에서 학습할 fold (예 [0], [1, 2, 3, 4, "full"]). None = 전부
    lora_stage1_eval_points=10,  # Stage 1 스텝의 10%마다 train fold 0으로 검증 손실·BA
    # v14-H6 추가
    pool_path="data/open-pool/ntl_open_pool.parquet",  # data/ 아래에 같은 이름 파일이 둘이라 고정판을 직접 지정
    pool_md5="10d1c13b5a9f9a8c3c2cf64a1d4508b8",
    gpu_mem_cap_gib=10.5,        # set_per_process_memory_fraction 상한 (WSL에서 넘치면 느려지는 대신 OOM이 나게)
    stage1_skip_max=0.01,        # T4: 비정상 손실로 건너뛴 마이크로 배치가 Stage 1의 1%를 넘으면 멈춤
    h6_expect=dict(model_type="gemma4_text", hidden_size=2560, num_hidden_layers=42, hidden_size_per_layer_input=256,
                   keep=18, last_layer_type="full_attention", n_lora=72, n_trainable=5027858),  # T2
    h6_expect_stage1_rows=44984,  # T3
    lora_stage1_src=None,        # H6s: 읽을 Stage 1 가중치 (다른 작업 폴더)
    lora_probe_src=None,         # H6s: 읽을 probe.json
    h6_merge_copy_to=None,       # main: 합친 OOF를 복사할 폴더
    # CPU 점검(smoke_cpu.py) 전용. 실제 실행에서는 모두 None
    h6_smoke_limit=None,         # Stage 1 행 수와 Stage 2 학습 행 수를 이만큼으로 자름
    h6_fake_probe=None,          # {후보 이름: 가짜 최대 메모리 GiB}
    h6_fake_oom=None,            # [가짜 OOM 후보 이름]
    h6_fake_s_per_step=None,     # {후보 이름: 가짜 s/스텝}
)
CFG.update(STAGE_CFG)
CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기
np.random.seed(CFG["seed"])
print(f"== H6 시작: stage {ARGS.stage} | 작업 폴더 {WORK_DIR} | 백본 {os.environ['NTL_BASE_MODEL']} | "
      f"tag {CFG['lora_file_tag']} | Stage 2 seed {CFG['lora_stage2_seed']} | fold {CFG['lora_fold_subset']} | lora_test {CFG['lora_test']}",
      flush=True)
print("CFG", json.dumps({k: v for k, v in CFG.items()}, ensure_ascii=False, default=str), flush=True)

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L2I = {name: i for i, name in enumerate(LABELS)}
K = len(LABELS)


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

# ==== 셀 10 ====
COMP = locate_competition_dir()
train = pd.read_csv(COMP / "train.csv")
test = pd.read_csv(COMP / "test.csv")
train["text"] = train["text"].astype(str)
test["text"] = test["text"].fillna("").astype(str)
assert set(train.model) == set(LABELS), "라벨 집합이 대회 안내와 다릅니다."

y = train.model.map(L2I).values
groups = train.prompt_id.values

pool_path = ROOT / CFG["pool_path"]  # v14-H6: find_optional은 data/aug_pairs/의 다른 파일을 먼저 찾으므로 고정판 경로를 씀
pool = None
if pool_path is not None:
    import hashlib
    import pyarrow.parquet as pq
    md5 = hashlib.md5(pool_path.read_bytes()).hexdigest()
    print(f"Open Pool 파일 {pool_path} md5 {md5}")
    assert md5 == CFG["pool_md5"], "Open Pool 고정판이 아닙니다."
    pool_cols = ["text", "model", "match_weight"] + [c for c in ["prompt_group"] if c in pq.ParquetFile(pool_path).schema_arrow.names]
    pool = pd.read_parquet(pool_path, columns=pool_cols)  # prompt_group은 LoRA Stage 1에서만 씀
    pool = pool[pool.model.isin(LABELS)].reset_index(drop=True)
    # 검증 누수 방지: train과 같은 지문은 풀에서 제외
    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)

print(f"train {train.shape}, 프롬프트 {train.prompt_id.nunique()}개, test {test.shape}")
print("Open Pool:", f"{len(pool):,}개 지문" if pool is not None else "없음 (train만 사용)")

# ==== 셀 14 ====
# v14-H6: 이 PC의 scikit-learn 1.9.1 StratifiedGroupKFold는 Kaggle 분할과 다르므로 analysis_v4/oof_v4.npz의 fold(Kaggle 분할)를 씁니다.
_v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
_v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
_t1 = dict(ids_v10=bool((_v10["ids"].astype(str) == train.id.astype(str).values).all()), y_v10=bool((_v10["y"] == y).all()),
           y_v4=bool((_v4["y"] == y).all()), pid_v4=bool((_v4["prompt_id"].astype(str) == train.prompt_id.astype(str).values).all()),
           labels_v4=list(_v4["labels"]) == LABELS)
FOLD_OF = _v4["fold"].astype(int)
cv_folds = [(np.where(FOLD_OF != k)[0], np.where(FOLD_OF == k)[0]) for k in range(CFG["n_folds"])]
_t1["group_ok"] = all(len(set(groups[a]) & set(groups[b])) == 0 for a, b in cv_folds)
print(f"T1 fold = analysis_v4/oof_v4.npz fold (로컬 StratifiedGroupKFold로 만들지 않음) | 점검 {_t1} | "
      f"fold별 행 {[len(b) for _, b in cv_folds]}", flush=True)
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
    if CFG["force_lora"] and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def find_base_model():
    # v14-H6: 백본은 NTL_BASE_MODEL(저장소 밖 폴더)로만 받습니다.
    p = os.environ.get("NTL_BASE_MODEL")
    return p if p and Path(p, "model.safetensors").exists() else None


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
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
            if name in targets and isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, CFG["lora_r"], CFG["lora_alpha"], CFG["lora_dropout"]))
                n += 1
    assert n > 0, "LoRA를 붙일 층을 찾지 못했습니다."
    return n


class StyleClassifier(nn.Module):
    def __init__(self, trunk, depths, n_classes, amp_dtype, emb, emb_ple, keep, ple):
        super().__init__()
        self.trunk, self.depths, self.amp_dtype = trunk, depths, amp_dtype
        self.tables = (emb, emb_ple)  # v14-H6: 임베딩 두 표는 CPU에 둠(튜플이라 하위 모듈로 등록되지 않아 .to(device)로 옮겨지지 않음)
        self.keep, self.ple = keep, ple
        hidden = trunk.config.hidden_size
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in depths)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden * len(depths), n_classes)

    def forward(self, input_ids, attention_mask, pool_mask):
        # v14-H6: input_ids는 CPU에 있음. CPU 표에서 조회해 GPU로 보내고 inputs_embeds + per_layer_inputs로 넘김
        dev = attention_mask.device
        ie, pl = lookup(*self.tables, input_ids.cpu(), self.keep, self.ple)
        ie, pl = ie.to(dev, non_blocking=True), pl.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            out = self.trunk(inputs_embeds=ie, per_layer_inputs=pl, attention_mask=attention_mask,
                             output_hidden_states=True, use_cache=False)
        mask = pool_mask.unsqueeze(-1).float()  # echo면 두 번째 사본만, 아니면 attention_mask와 같음
        feats = []
        for depth, norm in zip(self.depths, self.norms):
            pooled = (out.hidden_states[depth].float() * mask).sum(1) / mask.sum(1).clamp(min=1)
            feats.append(norm(pooled))
        return self.head(self.drop(torch.cat(feats, dim=-1)))


def build_classifier(base_dir, device):
    import transformers
    from transformers import AutoTokenizer
    transformers.logging.set_verbosity_error()
    tok = AutoTokenizer.from_pretrained(base_dir, padding_side="right")
    assert tok.pad_token_id == CFG["pad_id"] and tok.bos_token_id == CFG["bos_id"], (tok.pad_token_id, tok.bos_token_id)
    if device.type == "cuda":
        # T4(compute capability 7.5)는 bf16 연산이 에뮬레이션이라 느리므로 fp16을 씁니다. RTX 3060(8.6)은 bf16
        weights = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        amp = weights
    else:
        weights, amp = torch.float32, None
    # v14-H6: s2_feas.py 방식으로 앞 keep층과 잘린 PLE만 읽음 (gemma_trunk.py)
    trunk, emb, emb_ple, info = load_trunk(base_dir, CFG["keep_layers"], weights)
    keep, ple = info["keep"], info["hidden_size_per_layer_input"]
    trunk.norm = nn.Identity()  # 마지막 정규화는 쓰지 않고 은닉 상태를 그대로 사용
    for t in (emb, emb_ple):
        t.requires_grad_(False)
        t.eval()
    torch.manual_seed(CFG["seed"])  # v14-H6: LoRA A·헤드 초기화 난수 고정 (v9에는 없음, 재현용)
    n_lora = add_lora(trunk)
    depths = [d for d in CFG["depths"] if d <= keep]
    model = StyleClassifier(trunk, depths, K, amp, emb, emb_ple, keep, ple).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LoRA 층 {n_lora}개, 학습 파라미터 {trainable:,}개, 깊이 {depths}")
    info.update(n_lora=n_lora, n_trainable=trainable, attn=trunk.config._attn_implementation)
    check_backbone_config(info)
    gpu_w = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**30
    cpu_w = sum(p.numel() * p.element_size() for t in (emb, emb_ple) for p in t.parameters()) / 2**30
    print(f"가중치: {device} {gpu_w:.2f}GiB (몸통 + LoRA + 헤드), CPU 임베딩 두 표 {cpu_w:.2f}GiB ({emb.weight.dtype})"
          + (f" | GPU 할당 {torch.cuda.memory_allocated() / 2**30:.2f}GiB" if device.type == "cuda" else ""), flush=True)
    set_grad_ckpt(model, CFG["lora_grad_ckpt"])
    return model, tok


def check_backbone_config(info):
    """v14-H6 T2: 읽은 백본이 Gemma-4-E4B 앞 18층인지 확인합니다. CPU 점검은 h6_expect를 작은 모델 값으로 바꿉니다."""
    ex = CFG["h6_expect"]
    got = dict(model_type=info["model_type"], hidden_size=info["hidden_size"], num_hidden_layers=info["num_hidden_layers"],
               hidden_size_per_layer_input=info["hidden_size_per_layer_input"], keep=info["keep"],
               last_layer_type=info["last_layer_type"], n_lora=info["n_lora"], n_trainable=info["n_trainable"])
    print(f"T2 백본 config: model_type {got['model_type']} / hidden {got['hidden_size']} / 원래 층 {got['num_hidden_layers']} / "
          f"PLE {got['hidden_size_per_layer_input']} / 남긴 층 {got['keep']} / 마지막 층 {got['last_layer_type']} / LoRA 층 {got['n_lora']} / "
          f"학습 파라미터 {got['n_trainable']:,} / 누락 키 {len(info['missing'])}·남는 키 {len(info['unexpected'])} "
          f"(읽은 텐서 {info['n_loaded']}, 건너뛴 텐서 {info['n_skipped']}) | 기대 {ex}", flush=True)
    assert got == ex, f"T2 실패: {got} != {ex}"
    assert not info["missing"] and not info["unexpected"], (info["missing"][:5], info["unexpected"][:5])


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
    import hashlib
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


ECHO_SEP = "\n\n"
TOK_STATS = {}  # v14-H6: T5·T7 (잘린 지문 수, BOS 첫 토큰)


def tokenize_all(tok, texts, chunk=10000, tag=None):
    """토큰 id 배열(int32) 목록과, 풀링을 시작할 위치(echo면 두 번째 사본의 시작, 아니면 0)를 돌려줍니다.
    v14-H6: 맨 앞에 BOS 하나를 붙입니다. 사본마다 max_len으로 자르고, 잘린 지문 수를 셉니다(T5)."""
    texts = list(texts)
    sep = tok(ECHO_SEP, add_special_tokens=False)["input_ids"] if CFG["echo_input"] else []
    bos = [CFG["bos_id"]]
    out, starts, n_trunc = [], [], 0
    for i in range(0, len(texts), chunk):
        enc = tok(texts[i:i + chunk], add_special_tokens=False)["input_ids"]
        for ids in enc:
            n_trunc += len(ids) > CFG["max_len"]
            ids = ids[:CFG["max_len"]]
            ids = ids if ids else [CFG["pad_id"]]
            if CFG["echo_input"]:
                out.append(np.asarray(bos + ids + sep + ids, dtype=np.int32))
                starts.append(len(bos) + len(ids) + len(sep))
            else:
                out.append(np.asarray(bos + ids, dtype=np.int32))
                starts.append(len(bos))
    bos_ok = all(s[0] == CFG["bos_id"] for s in out)
    if tag is not None:
        TOK_STATS[tag] = dict(rows=len(texts), truncated=int(n_trunc), bos_first=bool(bos_ok), max_tokens=int(max(map(len, out))),
                              sep=list(sep))
        print(f"[tok] {tag}: {len(texts):,}행 | {CFG['max_len']}토큰 넘어 잘린 지문 {n_trunc}개 ({n_trunc / max(1, len(texts)):.4%}) | "
              f"BOS가 모든 입력의 첫 토큰 {bos_ok} | echo 뒤 최대 {max(map(len, out))}토큰 | 구분 토큰 {list(sep)}", flush=True)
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
        pool[row, starts[i]:len(s)] = 1
    return ids, mask.to(device), pool.to(device)  # v14-H6: ids는 CPU에 둠 (CPU 임베딩 조회)


RUN_STATS = {}  # v14-H6: 단계별 스텝·시간·건너뜀 (times 파일)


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
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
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
        resume_epoch, resume_bi = ck["epoch"], ck["bi"]
        step, skipped, running = ck["step"], ck["skipped"], ck["running"]
        step0 = step
        print(f"[{name}] 체크포인트에서 이어 하기: {step}/{n_steps} 스텝 (epoch {resume_epoch}, 마이크로 배치 {resume_bi}부터), "
              f"loss {running:.3f}", flush=True)
    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
    eval_every = n_steps // CFG["lora_stage1_eval_points"] if eval_fn is not None and CFG["lora_stage1_eval_points"] > 0 else 0
    grad_printed = False  # 첫 갱신의 LoRA B grad norm을 한 번 출력
    eval_sec = 0.0

    def save_ckpt(epoch, next_bi):  # 주기 저장과 예산 도달 저장이 함께 씀
        torch.save({"state": trainable_state(model), "optim": optim.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "bi": next_bi, "step": step, "skipped": skipped,
                    "running": float(running), "n_rows": len(texts), "n_steps": n_steps,
                    "batch_size": CFG["batch_size"], "grad_accum": accum}, str(ckpt_path) + ".tmp")
        os.replace(str(ckpt_path) + ".tmp", ckpt_path)
        print(f"[{name}] 체크포인트 저장: {step}/{n_steps} 스텝 | {(time.time() - start) / 60:.1f}분", flush=True)

    def record(done):  # v14-H6
        RUN_STATS[name] = dict(step=step, n_steps=n_steps, rows=len(texts), skipped=skipped, n_micro=n_micro, done=done,
                               minutes=round((time.time() - start) / 60, 2), eval_minutes=round(eval_sec / 60, 2), resumed_from=step0,
                               batch_size=CFG["batch_size"], grad_accum=accum, grad_ckpt=CFG["lora_grad_ckpt"],
                               s_per_step=round((time.time() - start - eval_sec) / max(1, step - step0), 4))
    batch_seed = CFG["seed"]
    if name.startswith("stage2"):  # Stage 2의 배치 순서와 dropout 난수는 lora_stage2_seed로 정함
        batch_seed = CFG["lora_stage2_seed"]
        torch.manual_seed(batch_seed)
        torch.cuda.manual_seed_all(batch_seed)
        print(f"[{name}] 첫 epoch 배치 순서 해시: seed {CFG['seed']} "
              f"{batch_order_hash(make_batches(lengths, CFG['batch_size'], True, seed=CFG['seed']))} / 실행 seed {batch_seed} "
              f"{batch_order_hash(make_batches(lengths, CFG['batch_size'], True, seed=batch_seed))}", flush=True)
    model.train()
    optim.zero_grad(set_to_none=True)
    for epoch in range(resume_epoch, epochs):
        batches = make_batches(lengths, CFG["batch_size"], True, seed=batch_seed + epoch)
        for bi, batch in enumerate(batches):
            if epoch == resume_epoch and bi < resume_bi:
                continue
            if time.time() - start > budget_h * 3600 and (not use_ckpt or bi % accum == 0):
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
                if name == "stage1" and skipped > CFG["stage1_skip_max"] * n_micro:  # v14-H6 T4
                    record(False)
                    raise RuntimeError(f"T4: 비정상 손실로 건너뛴 마이크로 배치 {skipped}개가 Stage 1 전체 {n_micro}개의 "
                                       f"{CFG['stage1_skip_max']:.0%}를 넘었습니다.")
            if (bi + 1) % accum and bi + 1 < len(batches):
                continue
            scaler.unscale_(optim)
            if not grad_printed:
                grad_printed = True
                print(f"[{name}] T7 첫 갱신 LoRA B grad norm {lora_b_grad_norm(model):.3e} (0보다 커야 함) | "
                      f"gradient checkpointing {bool(getattr(model.trunk, 'is_gradient_checkpointing', False))} | "
                      f"마이크로 배치 {CFG['batch_size']} x 누적 {accum} | 어텐션 {model.trunk.config._attn_implementation} | "
                      f"패딩 id {CFG['pad_id']}", flush=True)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optim)
            scaler.update()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | 건너뜀 {skipped} | {(time.time() - start) / 60:.1f}분", flush=True)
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


@torch.no_grad()
def predict_logits(model, tok, device, texts):
    model.eval()
    ids_list, starts = tokenize_all(tok, texts)
    lengths = np.array([len(s) for s in ids_list])
    out = np.zeros((len(texts), K), dtype=np.float32)
    for batch in make_batches(lengths, CFG["batch_size"] * 2, False):
        ids, mask, pool = collate(ids_list, starts, batch, CFG["pad_id"], device)
        out[batch] = model(ids, mask, pool).float().cpu().numpy()
    bad = ~np.isfinite(out).all(1)
    if bad.any():
        print(f"경고: 비정상 로짓 {bad.sum()}개는 0으로 대체합니다(이 지문은 n-gram 쪽 예측을 따릅니다).")
        out[bad] = 0
    return out


def trainable_state(model):
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.cpu() for k, v in model.state_dict().items() if k in keep}


FOLD_FILES = [f"ntl_lora_{CFG['lora_file_tag']}_fold{k}.pt" for k in range(CFG["n_folds"])]
FULL_FILE = f"ntl_lora_{CFG['lora_file_tag']}_full.pt"
STAGE1_FILE = f"ntl_lora_{CFG['lora_file_tag']}_stage1.pt"
STAGE1_CKPT = f"ntl_lora_{CFG['lora_file_tag']}_stage1_ckpt.pt"
LORA_OOF_FILE = f"ntl_lora_{CFG['lora_file_tag']}_oof.npz"
OOF_PIECE_FILES = [f"ntl_lora_{CFG['lora_file_tag']}_oof_fold{k}.npz" for k in range(CFG["n_folds"])]
TEST_FULL_FILE = f"ntl_lora_{CFG['lora_file_tag']}_test_full.npz"
PROBE_FILE = "probe.json"
STAGE1_VAL_FILE = f"ntl_lora_{CFG['lora_file_tag']}_stage1_val.jsonl"
TIMES_FILE = f"ntl_lora_{CFG['lora_file_tag']}_times_{ARGS.stage}.json"  # v14-H6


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


def in_subset(k):
    """fold k(0~4 또는 "full")를 이 실행에서 학습하는지. lora_fold_subset이 None이면 전부."""
    return CFG["lora_fold_subset"] is None or k in CFG["lora_fold_subset"]


def stage2_rows(a):
    """v14-H6: CPU 점검에서만 Stage 2 학습 행을 앞 h6_smoke_limit개로 자름."""
    return a if CFG["h6_smoke_limit"] is None else a[:CFG["h6_smoke_limit"]]


def cv_after_stage1(model, tok, device):
    """Stage 1 가중치에서 시작해 fold마다 Stage 2를 학습하고, OOF 로짓과 fold 평균 테스트 로짓을 돌려줍니다.
    lora_fold_subset에 든 fold만 학습하고, fold마다 OOF 조각 파일을 저장합니다."""
    stage1_state = {k: v.clone() for k, v in trainable_state(model).items()}
    if CFG["lora_fold_subset"] is None:
        torch.save({"state": stage1_state, "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1_FILE)
    if CFG["lora_fold_subset"] is None or len(CFG["lora_fold_subset"]) == 0:
        s1 = predict_logits(model, tok, device, train.text.values[cv_folds[0][1]])
        print(f"stage1 fold 0 BA: {balanced_accuracy_score(y[cv_folds[0][1]], s1.argmax(1)):.4f} | {elapsed()}")
    oof, tests = np.zeros((len(train), K), dtype=np.float32), []
    for k, (a, b) in enumerate(cv_folds):
        if not in_subset(k):
            continue
        if (WORK_DIR / FOLD_FILES[k]).exists():  # 이어 하기. 이 실행 폴더에 이미 저장된 fold는 다시 학습하지 않음
            print(f"fold {k}: 저장된 가중치 {WORK_DIR / FOLD_FILES[k]}를 사용합니다.")
            load_lora(model, WORK_DIR / FOLD_FILES[k])
        else:
            model.load_state_dict(stage1_state, strict=False)
            a = stage2_rows(a)
            train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                        CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], f"stage2-fold{k}")
            assert RUN_STATS[f"stage2-fold{k}"]["done"], f"stage2-fold{k}가 시간 예산 {CFG['stage2_budget_h']}시간 안에 끝나지 않았습니다."
            torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, WORK_DIR / FOLD_FILES[k])
        t = time.time()
        oof[b] = predict_logits(model, tok, device, train.text.values[b])
        tests.append(predict_logits(model, tok, device, test.text.values))
        RUN_STATS.setdefault("predict", {})[f"fold{k}"] = round((time.time() - t) / 60, 2)
        np.savez(WORK_DIR / OOF_PIECE_FILES[k], oof=oof[b], idx=b, fold=k, y=y[b], ids=train.id.astype(str).values[b].astype("U"),
                 test=tests[-1], test_ids=test.id.astype(str).values.astype("U"))  # fold별 OOF 조각
        print(f"fold {k}: LoRA BA {balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f} | 조각 {OOF_PIECE_FILES[k]} | {elapsed()}", flush=True)
    return oof, (np.mean(tests, axis=0) if tests else None)


def full_test_logits(model, tok, device):
    """train 전체로 Stage 2를 학습한 모델의 테스트 로짓. 저장된 FULL_FILE이 있으면 불러오기만 합니다."""
    saved = WORK_DIR / FULL_FILE if (WORK_DIR / FULL_FILE).exists() else None  # 이어 하기
    if saved is not None:
        print("저장된 전체 학습 가중치를 사용합니다:", saved)
        load_lora(model, saved)
    else:
        stage1_path = stage1_source()
        assert stage1_path is not None, f"{STAGE1_FILE}가 없어 전체 학습 모델을 만들 수 없습니다."
        load_lora(model, stage1_path)
        a = stage2_rows(np.arange(len(train)))
        train_stage(model, tok, device, train.text.values[a].tolist(), y[a],
                    CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], "stage2-full")
        assert RUN_STATS["stage2-full"]["done"], "stage2-full이 시간 예산 안에 끝나지 않았습니다."
        torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, WORK_DIR / FULL_FILE)
    return predict_logits(model, tok, device, test.text.values)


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
    print(f"T3 Stage 1 데이터 ({CFG['lora_pool_mode']}): {len(lp):,}행 | 라벨별 최소 {counts.min():,} / 최대 {counts.max():,} | "
          + ", ".join(f"{LABELS[k]} {c:,}" for k, c in enumerate(counts)), flush=True)
    if CFG["h6_expect_stage1_rows"] is not None:
        assert len(lp) == CFG["h6_expect_stage1_rows"], f"T3: Stage 1 행 {len(lp)} != {CFG['h6_expect_stage1_rows']}"
    import hashlib  # v14-H6: Stage 1 표본 지문 md5 (v12-H6 표본 파일과 비교용)
    np.savez(WORK_DIR / f"ntl_lora_{CFG['lora_file_tag']}_stage1_rows.npz",
             md5=np.array([hashlib.md5(t.encode()).hexdigest() for t in lp.text], dtype="U32"), label=yl)
    if CFG["h6_smoke_limit"] is not None:  # CPU 점검 전용
        lp = lp.sample(n=min(len(lp), CFG["h6_smoke_limit"]), random_state=0).reset_index(drop=True)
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


# ---- 메모리 탐침 (설계 3.3절) ----
# v14-H6: 후보 네 개(실효 배치 8), 최대 메모리 10.0GiB 이하, 예상 Stage 1 3.0시간 넘으면 멈춤
PROBE_CANDIDATES = [("P1", 2, 4, False), ("P2", 4, 2, True), ("P3", 1, 8, False), ("P4", 8, 1, True)]  # (이름, 마이크로 배치, 누적, checkpointing)
PROBE_MAX_GIB, PROBE_TIE, PROBE_MAX_STAGE1_H = 10.0, 0.05, 3.0


def find_saved(name):
    """입력이나 실행 폴더에 있는 파일."""
    p = find_optional(name)
    return p if p is not None else (WORK_DIR / name if (WORK_DIR / name).exists() else None)


def stage1_source():
    """v14-H6: Stage 1 가중치 경로. H6s는 lora_stage1_src(out/v14/H6/run의 파일)를 씀."""
    if CFG["lora_stage1_src"]:
        p = Path(CFG["lora_stage1_src"])
        return p if p.is_absolute() else ROOT / p
    return WORK_DIR / STAGE1_FILE if (WORK_DIR / STAGE1_FILE).exists() else None


def probe_source():
    if CFG["lora_probe_src"]:
        p = Path(CFG["lora_probe_src"])
        return p if p.is_absolute() else ROOT / p
    return WORK_DIR / PROBE_FILE if (WORK_DIR / PROBE_FILE).exists() else None


def stage1_n_steps(n_rows, batch_size, accum):
    return CFG["stage1_epochs"] * math.ceil(math.ceil(n_rows / batch_size) / accum)


def choose_probe_config(results, n_rows):
    """3.3절 규칙: OOM 없고 최대 메모리 10.0GiB 이하인 후보 중 s/스텝이 가장 작은 것. 5% 안 동률이면 P1 → P2 → P3 → P4.
    예상 Stage 1 시간(s/스텝 x 스텝 수)이 3.0시간을 넘거나 맞는 후보가 없으면 (None, 사유)."""
    ok = [r for r in results if not r["oom"] and r["peak_gib"] is not None and r["peak_gib"] <= PROBE_MAX_GIB
          and r["s_per_step"] is not None]
    if not ok:
        return None, f"후보 모두 OOM이거나 최대 메모리 {PROBE_MAX_GIB}GiB 초과"
    best = min(r["s_per_step"] for r in ok)
    pick = [r for r in ok if r["s_per_step"] <= best * (1 + PROBE_TIE)][0]  # results는 P1, P2, P3, P4 순서
    est_h = pick["s_per_step"] * stage1_n_steps(n_rows, pick["batch_size"], pick["grad_accum"]) / 3600
    if est_h > PROBE_MAX_STAGE1_H:
        return None, f"{pick['name']}의 예상 Stage 1 {est_h:.2f}시간이 {PROBE_MAX_STAGE1_H}시간을 넘음"
    return pick, f"{pick['name']} (가장 빠른 {best:.3f} s/스텝의 5% 안 후보 중 순서상 처음)"


def probe_reset_peak(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def probe_peak_gib(name, device):
    """후보 name의 지금까지 최대 메모리(GiB). CPU 점검에서는 h6_fake_probe의 가짜 값을 씁니다."""
    if CFG["h6_fake_probe"] is not None:
        return float(CFG["h6_fake_probe"][name])
    return torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0


def _probe_sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def _probe_one(model, tok, device, ids_list, starts, lengths, labels_t, w_t, name, bs, accum, r):
    if CFG["h6_fake_oom"] and name in CFG["h6_fake_oom"]:  # CPU 점검 전용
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
    longest = np.argsort(-lengths, kind="stable")[:bs]  # (1) 가장 긴 지문으로만 채운 마이크로 배치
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
    if CFG["h6_fake_s_per_step"] is not None and name in CFG["h6_fake_s_per_step"]:  # CPU 점검 전용
        r["s_per_step"] = float(CFG["h6_fake_s_per_step"][name])
    r["peak_all_gib"] = probe_peak_gib(name, device)


def mem_probe(model, tok, device, texts, labels, weights):
    """3.3절 탐침. 후보마다 가장 긴 배치 순전파·역전파 3번(최대 메모리)과 갱신 20번(s/스텝)을 재고 규칙대로 고릅니다.
    탐침이 바꾼 LoRA·헤드 가중치, 옵티마이저, torch 난수는 처음 상태로 되돌립니다. 결과는 probe.json. 고른 것이 없으면 None."""
    t0 = time.time()
    init = {k: v.detach().cpu().clone() for k, v in trainable_state(model).items()}
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    ids_list, starts = tokenize_all(tok, texts, tag="probe")
    lengths = np.array([len(s) for s in ids_list])
    labels_t = torch.tensor(np.asarray(labels), dtype=torch.long)
    w_t = None if weights is None else torch.tensor(np.asarray(weights, dtype=np.float32))
    print(f"[probe] Stage 1 데이터 {len(texts):,}행, echo 뒤 최대 {lengths.max()}토큰. 후보 {[c[0] for c in PROBE_CANDIDATES]}", flush=True)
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
               rule=f"OOM 없고 최대 메모리 <= {PROBE_MAX_GIB}GiB 중 s/스텝 최소, {PROBE_TIE:.0%} 안 동률이면 P1 > P2 > P3 > P4, "
                    f"예상 Stage 1 > {PROBE_MAX_STAGE1_H}시간이면 멈춤", minutes=(time.time() - t0) / 60,
               gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else str(device), mem_cap_gib=CFG["gpu_mem_cap_gib"],
               fake=bool(CFG["h6_fake_probe"] or CFG["h6_fake_oom"] or CFG["h6_fake_s_per_step"]))
    if pick:
        n = stage1_n_steps(len(texts), pick["batch_size"], pick["grad_accum"])
        out.update(batch_size=pick["batch_size"], grad_accum=pick["grad_accum"], lora_grad_ckpt=pick["grad_ckpt"],
                   n_steps=n, est_stage1_h=pick["s_per_step"] * n / 3600, s_per_step=pick["s_per_step"], peak_gib=pick["peak_gib"])
        CFG.update(batch_size=pick["batch_size"], grad_accum=pick["grad_accum"])
        set_grad_ckpt(model, pick["grad_ckpt"])
        print(f"[probe] 고른 설정: {reason} | 마이크로 배치 {pick['batch_size']} x 누적 {pick['grad_accum']}, "
              f"checkpointing {pick['grad_ckpt']} | {pick['s_per_step']:.3f} s/스텝 x {n}스텝 = 예상 Stage 1 {out['est_stage1_h']:.2f}시간 "
              f"| T8 고른 후보 최대 메모리 {pick['peak_gib']:.2f}GiB (≤ {PROBE_MAX_GIB}) | 탐침 {out['minutes']:.1f}분", flush=True)
    else:
        set_grad_ckpt(model, False)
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


def run_stage1(model, tok, device, lora_pool, lora_w):
    """(이어 하기면 저장된 탐침 결과, 아니면 탐침) → Stage 1 → 끝까지 돌았을 때만 Stage 1 가중치 저장. 끝까지 돌면 True."""
    texts, labels = lora_pool.text.tolist(), lora_pool.model.map(L2I).values
    if (WORK_DIR / STAGE1_CKPT).exists():
        assert apply_probe(find_saved(PROBE_FILE), model), "이어 하기에는 첫 실행의 probe.json이 필요합니다(같은 배치 설정)."
    elif CFG["lora_mem_probe"]:
        if mem_probe(model, tok, device, texts, labels, lora_w) is None:
            print("STAGE1 시작 안 함: 탐침 멈춤 규칙(설계 3.3절)")
            return False
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    val_idx = cv_folds[0][1]

    def stage1_val(step, n_steps):  # Stage 1 스텝의 10%마다 train fold 0(Stage 1에 쓰지 않은 지문) 검증 손실·BA
        t = time.time()
        logits = predict_logits(model, tok, device, train.text.values[val_idx])
        loss = F.cross_entropy(torch.from_numpy(logits).float(), torch.from_numpy(y[val_idx]).long()).item()
        ba = balanced_accuracy_score(y[val_idx], logits.argmax(1))
        print(f"[stage1-val] {step}/{n_steps} ({step / n_steps:.0%}) | fold 0 검증 손실 {loss:.4f} | BA {ba:.4f} | "
              f"{(time.time() - t) / 60:.1f}분 걸림 | {elapsed()}", flush=True)
        with open(WORK_DIR / STAGE1_VAL_FILE, "a") as f:
            f.write(json.dumps(dict(step=step, n_steps=n_steps, val_loss=loss, val_ba=ba, n_rows=len(val_idx),
                                    minutes=round((time.time() - T0) / 60, 2))) + "\n")

    done = train_stage(model, tok, device, texts, labels, CFG["stage1_epochs"], CFG["stage1_lr"], CFG["stage1_budget_h"], "stage1",
                       weights=lora_w, ckpt_path=WORK_DIR / STAGE1_CKPT, eval_fn=stage1_val)
    if device.type == "cuda":
        RUN_STATS["stage1_gpu_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        print(f"Stage 1 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB")
    if not done:
        print(f"STAGE1 미완료: 시간 예산 {CFG['stage1_budget_h']}시간에 닿았습니다. 체크포인트 {WORK_DIR / STAGE1_CKPT}만 남기고 "
              f"Stage 1 가중치 파일은 쓰지 않습니다(같은 명령으로 이어 함).")
        return False
    st = RUN_STATS["stage1"]
    print(f"T4 Stage 1 스텝 {st['step']}/{st['n_steps']} | 비정상 손실로 건너뜀 {st['skipped']}/{st['n_micro']} "
          f"({st['skipped'] / max(1, st['n_micro']):.4%}, 기준 < {CFG['stage1_skip_max']:.0%}) | 예산 미완료 없음", flush=True)
    torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS}, WORK_DIR / STAGE1_FILE)
    (WORK_DIR / STAGE1_CKPT).unlink(missing_ok=True)  # Stage 1 가중치를 저장했으므로 체크포인트는 지움
    return True


def merge_lora_pieces(src_dir=None):
    """fold별 OOF 조각(과 전체 학습 모델의 테스트 로짓)을 합쳐 LORA_OOF_FILE(v9 OOF 파일과 같은 키)을 만듭니다."""
    src = Path(src_dir) if src_dir is not None else WORK_DIR
    oof = np.full((len(train), K), np.nan, dtype=np.float32)
    fold_of = np.full(len(train), -1, dtype=int)
    tests = []
    for k, (_, b) in enumerate(cv_folds):
        z = np.load(src / OOF_PIECE_FILES[k])
        assert int(z["fold"]) == k and (z["idx"] == b).all(), f"조각 {k}의 행이 fold {k}와 다릅니다."
        assert (z["ids"] == train.id.astype(str).values[b]).all() and (z["y"] == y[b]).all()
        assert (fold_of[b] == -1).all()
        oof[b], fold_of[b] = z["oof"], k
        tests.append(z["test"])
    assert (fold_of >= 0).all() and np.isfinite(oof).all()
    assert (fold_of == FOLD_OF).all()  # v14-H6 T6
    if CFG["lora_test"] == "full":
        t = np.load(src / TEST_FULL_FILE)
        assert (t["test_ids"] == test.id.astype(str).values).all()
        lora_test_m = t["test"]
    else:
        lora_test_m = np.mean(tests, axis=0)
    np.savez(WORK_DIR / LORA_OOF_FILE, oof=oof, test=lora_test_m, y=y, fold=fold_of,
             ids=train.id.astype(str).values.astype("U"), test_ids=test.id.astype(str).values.astype("U"))
    print(f"합친 LoRA OOF BA: {balanced_accuracy_score(y, oof.argmax(1)):.4f} | fold별 "
          + " ".join(f"{balanced_accuracy_score(y[b], oof[b].argmax(1)):.4f}" for _, b in cv_folds)
          + f" | 저장: {WORK_DIR / LORA_OOF_FILE}")
    print(f"T6 OOF fold = oof_v4 fold {bool((fold_of == FOLD_OF).all())}, ids = oof_v10 ids "
          f"{bool((train.id.astype(str).values == _v10['ids'].astype(str)).all())}, y = oof_v10 y {bool((y == _v10['y']).all())}", flush=True)
    return oof, lora_test_m

# ==== 셀 19 ====
holdout_idx = cv_folds[0][1]
lora_oof, lora_test = None, None
lora_stage_ok = True  # Stage 1이 끝나지 않았거나(예산) 탐침이 멈추면 False
base_dir = find_base_model()
device = pick_device()
run_lora = CFG["use_lora"] and base_dir is not None and (device.type == "cuda" or CFG["force_lora"])
print(f"device={device}, base={base_dir}, LoRA 실행={run_lora}")
assert run_lora, "GPU 또는 백본(NTL_BASE_MODEL)이 없습니다."  # v14-H6: 이 스크립트는 LoRA만 돌림
if device.type == "cuda":  # v14-H6 T8: WSL은 GPU 메모리를 넘으면 시스템 메모리로 넘쳐 느려지므로 상한을 걸어 진짜 OOM이 나게 함
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(CFG["gpu_mem_cap_gib"] * 2**30 / total, 0)
    print(f"T8 GPU {torch.cuda.get_device_name(0)} 전체 {total / 2**30:.2f}GiB, 메모리 상한 {CFG['gpu_mem_cap_gib']}GiB 설정 "
          f"(fraction {CFG['gpu_mem_cap_gib'] * 2**30 / total:.4f})", flush=True)

model, tok = build_classifier(base_dir, device)
stage1_saved = stage1_source()
if ARGS.stage != "p0":  # v14-H6: main·h6s는 Stage 1을 새로 학습하지 않음
    assert stage1_saved is not None and stage1_saved.exists(), f"Stage 1 가중치가 없습니다: {stage1_saved}"
if stage1_saved is not None:
    print("저장된 Stage 1 가중치를 사용합니다:", stage1_saved)
    load_lora(model, stage1_saved)
    assert apply_probe(probe_source(), model), "탐침이 고른 설정(probe.json)이 없습니다."
else:
    lora_pool, lora_w = lora_stage1_pool()
    lora_stage_ok = run_stage1(model, tok, device, lora_pool, lora_w)  # 탐침 → Stage 1 → 다 돌았을 때만 저장
    del lora_pool, lora_w
    gc.collect()
if lora_stage_ok:
    lora_oof, lora_test = cv_after_stage1(model, tok, device)
if lora_stage_ok and CFG["lora_test"] == "full" and in_subset("full"):
    lora_test = full_test_logits(model, tok, device)
    np.savez(WORK_DIR / TEST_FULL_FILE, test=lora_test, test_ids=test.id.astype(str).values.astype("U"))  # 합치기용
    print("테스트 로짓: train 전체로 학습한 모델 1개")
elif lora_stage_ok and CFG["lora_test"] != "full":
    print(f"테스트 로짓: fold 모델 {CFG['n_folds']}개 평균")

# v14-H6: 시간·메모리 기록과 합치기
RUN_STATS["total_min"] = round((time.time() - T0) / 60, 2)
RUN_STATS["peak_rss_gb"] = peak_rss_gb()
if device.type == "cuda":
    RUN_STATS["gpu_peak_gib_after_stage1"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
RUN_STATS["tok"] = TOK_STATS
json.dump(RUN_STATS, open(WORK_DIR / TIMES_FILE, "w"), ensure_ascii=False, indent=1)
print("시간 기록:", WORK_DIR / TIMES_FILE, json.dumps(RUN_STATS, ensure_ascii=False))
if not lora_stage_ok:
    print(f"{FAIL_MARK} LoRA 학습을 마치지 못했습니다(STAGE1 미완료 또는 탐침 멈춤). | {elapsed()}", flush=True)
    sys.exit(1)
t5 = {k: v["truncated"] for k, v in TOK_STATS.items()}
print(f"T5 {CFG['max_len']}토큰 넘어 잘린 지문 수 (단계별): {t5}")
if ARGS.stage in ("main", "h6s"):
    merge_lora_pieces()
    if CFG["h6_merge_copy_to"] or ARGS.stage == "main":
        dst = Path(CFG["h6_merge_copy_to"] or ROOT / "out/v14/H6")
        dst = dst if dst.is_absolute() else ROOT / dst
        if dst.resolve() != WORK_DIR.resolve():
            shutil.copy2(WORK_DIR / LORA_OOF_FILE, dst / LORA_OOF_FILE)
            print("복사:", dst / LORA_OOF_FILE)
del model
gc.collect()
print(f"{DONE_MARK} | {elapsed()}", flush=True)
