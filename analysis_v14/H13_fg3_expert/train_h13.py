# 실험 14-H13 학습 스크립트: fable-5 · glm-5.3 · glm-5.3-flash 3라벨 Qwen3-4B-Base(앞 18층) LoRA 전문가.
# name_that_llm_v12_H6.ipynb 셀 8(CFG)·셀 18(LoRA 함수)을 복사해 design.md 1장 표, 3.1절(E1 unit 묶음 스텝·E2), 3.3절(탐침·멈춤)만 바꿨습니다.
# 셀 10·14·19 자리(데이터 읽기, fold, 실행 순서)는 이 가설에 맞게 새로 썼습니다(아래 "새로 씀" 표시).
# 셀과의 줄 단위 diff는 logs/train_h13_diff.log(diff_train_h13.py)에 있습니다.
#
# 사용 (저장소 루트에서):
#   P0 : python analysis_v14/H13_fg3_expert/train_h13.py --seed 42 --work out/v14/H13/run --out out/v14/H13/ntl_fg3_v14h13_oof.npz
#   H13s: python analysis_v14/H13_fg3_expert/train_h13.py --seed 142 --work out/v14/H13/h13s --out out/v14/H13/h13s/ntl_fg3_v14h13s_oof.npz --no-full
# 같은 명령을 다시 돌리면 E1 체크포인트·저장된 E1/fold 가중치에서 이어 합니다.
# 끝 표시 줄: "== H13 P0 DONE ==" (--no-full 없음), "== H13S DONE ==" (--no-full), 실패 "== H13 FAIL ==" (종료 코드 1).
import argparse
import os
import re
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--work", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--no-full", action="store_true", help="전체(train 449행) 모델을 만들지 않음 (H13s). test_z는 fold 모델 평균")
ARGS = ap.parse_args()
DONE_MARK = "== H13S DONE ==" if ARGS.no_full else "== H13 P0 DONE =="
FAIL_MARK = "== H13 FAIL =="
_m = re.fullmatch(r"ntl_fg3_(.+)_oof\.npz", Path(ARGS.out).name)
assert _m, f"--out 파일 이름은 ntl_fg3_<tag>_oof.npz 형식이어야 합니다: {ARGS.out}"
TAG = _m.group(1)


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def _excepthook(tp, val, tb):
    """잡지 못한 예외는 Traceback을 찍고 실패 표시 줄을 남긴 뒤 종료 코드 1로 끝냅니다."""
    traceback.print_exception(tp, val, tb)
    print(f"{FAIL_MARK} {tp.__name__}: {val}", flush=True)
    sys.exit(1)


sys.excepthook = _excepthook
os.environ.setdefault("NTL_INPUT", str(ROOT / "data"))
os.environ["NTL_WORK"] = str(_abs(ARGS.work))
os.environ.setdefault("NTL_BASE_MODEL", "/home/linux/jw/models/Qwen3-4B-Base")
Path(os.environ["NTL_WORK"]).mkdir(parents=True, exist_ok=True)
OUT_PATH = _abs(ARGS.out)
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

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
    seed=42,                     # v14-H13: --seed로 바꿈 (LoRA·머리 초기화, E1 unit 순서, E2 행 순서 seed + epoch, dropout)
    n_folds=5,
    # LoRA 분류기
    use_lora=True,
    force_lora=False,            # GPU가 없어도 실행(동작 점검용)
    keep_layers=18,              # Qwen3 앞쪽 N개 층만 사용
    depths=[2, 4, 6, 9, 12, 15, 18],  # 풀링할 은닉 상태 깊이
    lora_r=16, lora_alpha=32, lora_dropout=0.05,
    head_lr_mult=5,              # 분류 헤드는 LoRA보다 빠르게 학습
    max_len=384, batch_size=1,   # v14-H13: batch_size는 마이크로 배치(탐침이 정함)
    grad_accum=9,                # 마이크로 배치 몇 개마다 가중치를 갱신할지 (실효 배치 = batch_size * grad_accum)
    echo_input=True,             # Qwen에 '지문 + 빈 줄 + 지문'을 넣고 두 번째 사본만 풀링
    lora_pool_balance=True,      # v9: E1 손실에 라벨 균형 가중치 (행 수 / 라벨 수) / (그 라벨의 행 수)를 줌. 평균 1
    stage1_epochs=1, stage1_lr=2e-4, stage1_budget_h=3.2,  # v14-H13: E1 1 epoch, 예산 3.2시간(닿으면 체크포인트만 남김)
    stage1_ckpt_min=30,          # v14-H13: E1 체크포인트 간격 30분
    stage2_epochs=2, stage2_lr=5e-5, stage2_budget_h=1.0,
    lora_stage2_seed=42,         # E2 행 순서(seed + epoch)와 dropout 난수. --seed와 같게 둠
    lora_grad_ckpt=False,        # gradient checkpointing (use_reentrant=False). 탐침이 고른 후보에 따름
    lora_mem_probe=True,         # E1 전에 마이크로 배치 설정 P1~P4를 재고 하나를 고름 (probe.json)
    lora_fold_subset=None,       # E2에서 학습할 fold (예 [0, 1]). None = 전부 (CPU 점검 전용)
    lora_stage1_eval_points=10,  # E1 스텝의 10%마다 train 세 라벨 449행 3칸 손실·정확도 (e1_curve.csv)
    # v14-H13 추가
    labels3=["claude-fable-5", "glm-5.3", "glm-5.3-flash"],  # 머리 3칸 순서
    eff_batch=9,                 # 실효 배치 (3자 짝 3개)
    predict_batch_size=16,       # 예측 배치 (S2 점검 8.2행/초)
    e1_path="out/v14/H13/data/e1_rows.parquet",
    e1_md5="7dcd559cbff7cdcdbeda62e49e1b759d",
    e1_expect=dict(rows=39761, labels=[14566, 11022, 14173], units=30085, triples=4838),  # T3
    e1_expect_steps=4418, e1_steps_tol=50,  # T4
    gpu_mem_cap_gib=10.5,        # set_per_process_memory_fraction 상한 (WSL에서 넘치면 느려지는 대신 OOM이 나게)
    stage1_skip_max=0.01,        # T4: 비정상 손실로 건너뛴 마이크로 배치가 E1의 1%를 넘으면 멈춤
    h13_expect=dict(model_type="qwen3", hidden_size=2560, num_hidden_layers=36, keep=18, n_lora=72, n_trainable=5987843),  # T2
    # CPU 점검(smoke_cpu.py) 전용. 실제 실행에서는 모두 None
    h13_smoke_units=None,        # [3자 짝 unit 수, 짝 없는 unit 수]: E1 행을 앞에서부터 이만큼의 unit으로 자름
    h13_smoke_limit=None,        # E2 학습 행 수를 이만큼으로 자름
    h13_smoke_step_sleep=None,   # 갱신 스텝마다 쉬는 초 (예산 끊기 점검)
    h6_fake_probe=None,          # {후보 이름: 가짜 최대 메모리 GiB}
    h6_fake_oom=None,            # [가짜 OOM 후보 이름]
    h6_fake_s_per_step=None,     # {후보 이름: 가짜 s/스텝}
)
CFG.update(seed=ARGS.seed, lora_stage2_seed=ARGS.seed)
CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기
np.random.seed(CFG["seed"])

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L2I = {name: i for i, name in enumerate(LABELS)}
K = len(LABELS)
LABELS3 = list(CFG["labels3"])  # v14-H13: 머리 3칸
T3 = np.array([L2I[l] for l in LABELS3])
K3 = len(LABELS3)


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

# ==== 데이터 (새로 씀: 셀 10·14 대신) ====
print(f"== H13 시작: seed {CFG['seed']} | tag {TAG} | 작업 폴더 {WORK_DIR} | 산출 {OUT_PATH} | 전체 모델 {not ARGS.no_full} | "
      f"백본 {os.environ['NTL_BASE_MODEL']}", flush=True)
print("CFG", json.dumps(CFG, ensure_ascii=False, default=str), flush=True)
COMP = locate_competition_dir()
train = pd.read_csv(COMP / "train.csv")
test = pd.read_csv(COMP / "test.csv")
train["text"] = train["text"].astype(str)
test["text"] = test["text"].fillna("").astype(str)
assert set(train.model) == set(LABELS), "라벨 집합이 대회 안내와 다릅니다."
y = train.model.map(L2I).values
groups = train.prompt_id.values
IN3 = np.isin(y, T3)                                   # 정답이 세 라벨인 지문 (449행)
Y3 = np.array([LABELS3.index(LABELS[v]) if v in T3 else -1 for v in y])
print(f"train {train.shape}, 프롬프트 {train.prompt_id.nunique()}개, test {test.shape} | 정답 세 라벨 {int(IN3.sum())}행")

# fold: 이 PC의 scikit-learn 1.9.1 StratifiedGroupKFold는 Kaggle 분할과 다르므로 analysis_v4/oof_v4.npz의 fold(Kaggle 분할)를 씁니다.
_v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
_v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
_t1 = dict(ids_v10=bool((_v10["ids"].astype(str) == train.id.astype(str).values).all()), y_v10=bool((_v10["y"] == y).all()),
           y_v4=bool((_v4["y"] == y).all()), pid_v4=bool((_v4["prompt_id"].astype(str) == train.prompt_id.astype(str).values).all()),
           labels_v4=list(_v4["labels"]) == LABELS)
FOLD_OF = _v4["fold"].astype(int)
cv_folds = [(np.where(FOLD_OF != k)[0], np.where(FOLD_OF == k)[0]) for k in range(CFG["n_folds"])]
_t1["group_ok"] = all(len(set(groups[a]) & set(groups[b])) == 0 for a, b in cv_folds)
print(f"T1 fold = analysis_v4/oof_v4.npz fold (로컬 StratifiedGroupKFold로 만들지 않음), ids·y = analysis_v10/oof_v10.npz | 점검 {_t1} | "
      f"fold별 행 {[len(b) for _, b in cv_folds]} | fold별 세 라벨 행 {[int(IN3[b].sum()) for _, b in cv_folds]} -> {all(_t1.values())}",
      flush=True)
assert all(_t1.values()), f"T1 실패: {_t1}"


def load_e1_rows():
    """E1 학습 행 (S2가 build_e1.py로 고정한 파일). md5·행 수·라벨별·3자 짝 unit을 확인합니다(T3)."""
    import hashlib
    p = _abs(CFG["e1_path"])
    md5 = hashlib.md5(p.read_bytes()).hexdigest()
    d = pd.read_parquet(p)
    ex = CFG["e1_expect"]
    cnt = d["y3"].value_counts().reindex(range(K3)).fillna(0).astype(int).tolist()
    tri = d[d["is_triple"]]
    tri_ok = bool(tri.groupby("unit")["y3"].apply(lambda s: sorted(s) == list(range(K3))).all())
    single_ok = bool((d[~d["is_triple"]].groupby("unit").size() == 1).all())
    lab_ok = bool((d["model"].map({l: i for i, l in enumerate(LABELS3)}) == d["y3"]).all())
    got = dict(md5=md5, rows=len(d), labels=cnt, units=int(d["unit"].nunique()), triples=int(tri["unit"].nunique()))
    ok = (md5 == CFG["e1_md5"] and len(d) == ex["rows"] and cnt == ex["labels"] and got["units"] == ex["units"]
          and got["triples"] == ex["triples"] and tri_ok and single_ok and lab_ok)
    print(f"T3 E1 {p} md5 {md5} (기대 {CFG['e1_md5']}) | {len(d):,}행 | 라벨별 {cnt} ({', '.join(LABELS3)}) | unit {got['units']:,}개 "
          f"(3자 짝 {got['triples']:,}) | 3자 짝 unit이 모두 세 라벨 하나씩 {tri_ok} | 짝 없는 unit 1행 {single_ok} | model = y3 {lab_ok} | "
          f"기대 {ex} -> {ok}", flush=True)
    assert ok, f"T3 실패: {got}"
    if CFG["h13_smoke_units"] is not None:  # CPU 점검 전용: 앞에서부터 3자 짝 unit n개 + 짝 없는 unit m개
        n_tri, n_single = CFG["h13_smoke_units"]
        tu = pd.unique(d.loc[d["is_triple"], "unit"])[:n_tri]
        su = pd.unique(d.loc[~d["is_triple"], "unit"])[:n_single]
        d = d[d["unit"].isin(np.concatenate([tu, su]))]
        print(f"(smoke) E1 행을 {len(d)}행(3자 짝 unit {len(tu)}, 짝 없는 unit {len(su)})으로 자름")
    return d.reset_index(drop=True)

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
    # v14-H13: 백본은 NTL_BASE_MODEL(저장소 밖 폴더)로만 받습니다.
    p = os.environ.get("NTL_BASE_MODEL")
    return p if p and Path(p, "config.json").exists() else None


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
    def __init__(self, trunk, depths, n_classes, amp_dtype):
        super().__init__()
        self.trunk, self.depths, self.amp_dtype = trunk, depths, amp_dtype
        hidden = trunk.config.hidden_size
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in depths)
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(hidden * len(depths), n_classes)

    def forward(self, input_ids, attention_mask, pool_mask):
        with torch.autocast("cuda", dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            out = self.trunk(input_ids=input_ids, attention_mask=attention_mask,
                             output_hidden_states=True, use_cache=False)
        mask = pool_mask.unsqueeze(-1).float()  # echo면 두 번째 사본만, 아니면 attention_mask와 같음
        feats = []
        for depth, norm in zip(self.depths, self.norms):
            pooled = (out.hidden_states[depth].float() * mask).sum(1) / mask.sum(1).clamp(min=1)
            feats.append(norm(pooled))
        return self.head(self.drop(torch.cat(feats, dim=-1)))


def build_classifier(base_dir, device):
    import transformers
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    transformers.logging.set_verbosity_error()  # 잘라낸 층에 대한 로드 경고를 숨깁니다.
    tok = AutoTokenizer.from_pretrained(base_dir, padding_side="right")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mc = AutoConfig.from_pretrained(base_dir)
    n_layers_orig = mc.num_hidden_layers
    keep = min(CFG["keep_layers"], mc.num_hidden_layers)
    mc.num_hidden_layers, mc.use_cache = keep, False
    if getattr(mc, "layer_types", None) is not None:
        mc.layer_types = mc.layer_types[:keep]
    if device.type == "cuda":
        # T4(compute capability 7.5)는 bf16 연산이 에뮬레이션이라 느리므로 fp16을 씁니다. RTX 3060(8.6)은 bf16
        weights = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        amp = weights
    else:
        weights, amp = torch.float32, None
    trunk, load_info = AutoModel.from_pretrained(base_dir, config=mc, dtype=weights, attn_implementation="sdpa",
                                                 output_loading_info=True)  # v14-H13: sdpa, 누락 키 확인
    trunk.norm = nn.Identity()  # 마지막 정규화는 쓰지 않고 은닉 상태를 그대로 사용
    torch.manual_seed(CFG["seed"])  # v14-H13: LoRA A·헤드 초기화 난수 고정 (설계 3.1절)
    n_lora = add_lora(trunk)
    depths = [d for d in CFG["depths"] if d <= keep]
    model = StyleClassifier(trunk, depths, K3, amp).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LoRA 층 {n_lora}개, 학습 파라미터 {trainable:,}개, 깊이 {depths}")
    check_backbone_config(dict(model_type=mc.model_type, hidden_size=mc.hidden_size, num_hidden_layers=n_layers_orig, keep=keep,
                               n_lora=n_lora, n_trainable=trainable), load_info, trunk.config._attn_implementation, tok)
    gpu_w = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**30
    print(f"가중치: {device} {gpu_w:.2f}GiB (몸통 + LoRA + 헤드, {weights})"
          + (f" | GPU 할당 {torch.cuda.memory_allocated() / 2**30:.2f}GiB" if device.type == "cuda" else ""), flush=True)
    set_grad_ckpt(model, CFG["lora_grad_ckpt"])
    return model, tok


def check_backbone_config(got, load_info, attn, tok):
    """v14-H13 T2: 읽은 백본이 Qwen3-4B-Base 앞 18층인지 확인합니다. CPU 점검은 h13_expect를 작은 모델 값으로 바꿉니다."""
    ex = CFG["h13_expect"]
    miss, unexp = load_info.get("missing_keys", []), load_info.get("unexpected_keys", [])
    print(f"T2 백본 config: model_type {got['model_type']} / hidden {got['hidden_size']} / 원래 층 {got['num_hidden_layers']} / "
          f"남긴 층 {got['keep']} / LoRA 층 {got['n_lora']} / 학습 파라미터 {got['n_trainable']:,} | 어텐션 {attn} | "
          f"누락 키 {len(miss)} · 남는 키 {len(unexp)}(잘라낸 층) | 패딩 {tok.pad_token!r} {tok.pad_token_id}, BOS {tok.bos_token_id} | "
          f"기대 {ex} -> {got == ex and not miss}", flush=True)
    assert got == ex, f"T2 실패: {got} != {ex}"
    assert not miss, f"T2 실패: 누락 키 {list(miss)[:5]}"
    assert attn == "sdpa", attn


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


def pack_units(unit, eff, seed):
    """v14-H13 E1 갱신 스텝 (설계 3.1절): unit 순서를 default_rng(seed)로 섞고 앞에서부터 eff행씩 채웁니다.
    3자 짝(3행 unit)이 이 스텝 남은 칸보다 크면 다음 스텝 맨 앞으로 미루고, 이 스텝은 뒤 unit으로 계속 채웁니다.
    돌려주는 값: 스텝마다 행 번호 배열의 목록."""
    unit = np.asarray(unit)
    uniq, inv = np.unique(unit, return_inverse=True)
    rows_of = [[] for _ in range(len(uniq))]
    for i, u in enumerate(inv):
        rows_of[u].append(i)
    order = np.random.default_rng(seed).permutation(len(uniq))
    steps, cur, deferred = [], [], []

    def close_and_refill():
        nonlocal cur
        while len(cur) == eff:
            steps.append(np.asarray(cur, dtype=np.int64))
            cur = []
            while deferred and len(cur) + len(deferred[0]) <= eff:
                cur += deferred.pop(0)

    for u in order:
        r = rows_of[u]
        if len(cur) + len(r) > eff:
            deferred.append(r)
            continue
        cur += r
        close_and_refill()
    while deferred:  # 끝에 남은 미룬 unit
        if len(cur) + len(deferred[0]) > eff:
            steps.append(np.asarray(cur, dtype=np.int64))
            cur = []
        cur += deferred.pop(0)
        close_and_refill()
    if cur:
        steps.append(np.asarray(cur, dtype=np.int64))
    return steps


def split_units(steps, unit):
    """스텝 사이에 나뉜 unit 수 (T4, 0이어야 함)."""
    where = {}
    for si, s in enumerate(steps):
        for u in np.unique(np.asarray(unit)[s]):
            where.setdefault(int(u), set()).add(si)
    return sum(len(v) > 1 for v in where.values())


ECHO_SEP = "\n\n"
TOK_STATS = {}  # v14-H13: T7 (잘린 지문 수)


def tokenize_all(tok, texts, chunk=10000, tag=None):
    """토큰 id 배열(int32) 목록과, 풀링을 시작할 위치(echo면 두 번째 사본의 시작, 아니면 0)를 돌려줍니다.
    v14-H13: 자르기 전 길이로 max_len을 넘은 지문 수를 셉니다(T7). 자르는 방식은 truncation=True와 같습니다."""
    texts = list(texts)
    sep = tok(ECHO_SEP, add_special_tokens=False)["input_ids"] if CFG["echo_input"] else []
    out, starts, n_trunc = [], [], 0
    for i in range(0, len(texts), chunk):
        enc = tok(texts[i:i + chunk], add_special_tokens=False)["input_ids"]
        for ids in enc:
            n_trunc += len(ids) > CFG["max_len"]
            ids = ids[:CFG["max_len"]]
            ids = ids if ids else [tok.pad_token_id]
            if CFG["echo_input"]:
                out.append(np.asarray(ids + sep + ids, dtype=np.int32))
                starts.append(len(ids) + len(sep))
            else:
                out.append(np.asarray(ids, dtype=np.int32))
                starts.append(0)
    if tag is not None:
        TOK_STATS[tag] = dict(rows=len(texts), truncated=int(n_trunc), max_tokens=int(max(map(len, out))), sep=list(sep))
        print(f"[tok] {tag}: {len(texts):,}행 | {CFG['max_len']}토큰 넘어 잘린 지문 {n_trunc}개 ({n_trunc / max(1, len(texts)):.4%}) | "
              f"echo 뒤 최대 {max(map(len, out))}토큰 | 구분 토큰 {list(sep)}", flush=True)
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
    return ids.to(device), mask.to(device), pool.to(device)


RUN_STATS = {}  # v14-H13: 단계별 스텝·시간·건너뜀 (times.json)


def train_stage(model, tok, device, texts, labels, epochs, lr, budget_h, name, weights=None, ckpt_path=None, eval_fn=None, unit=None):
    """weights: 행마다 손실 가중치(None이면 모두 1). ckpt_path: 주면 CFG["stage1_ckpt_min"]분마다 저장하고, 파일이 있으면 이어 합니다.
    v14-H13: 갱신 스텝을 행 번호 목록으로 먼저 만들고(unit이 있으면 E1 unit 묶음 pack_units, 없으면 make_batches로 실효 배치 9행),
    스텝 안을 순서대로 마이크로 배치(CFG["batch_size"])로 나눠 누적합니다. 손실은 스텝 행 수로 나눈 가중 합(스텝 평균)입니다.
    끝까지 돌면 True, 시간 예산에 닿으면 False(갱신 경계에서 그 자리를 저장). eval_fn(step, n_steps)은 전체 스텝의 10%마다."""
    params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(model.head.parameters()) + list(model.norms.parameters())
    head_ids = {id(p) for p in head_params}
    optim = torch.optim.AdamW([{"params": [p for p in params if id(p) not in head_ids], "lr": lr},
                               {"params": head_params, "lr": lr * CFG["head_lr_mult"]}], weight_decay=0.01)
    ids_list, starts = tokenize_all(tok, texts, tag=name)
    lengths = np.array([len(s) for s in ids_list])
    eff, mb = CFG["eff_batch"], CFG["batch_size"]
    batch_seed = CFG["seed"]
    if name.startswith("e2"):  # E2의 행 순서와 dropout 난수는 lora_stage2_seed로 정함
        batch_seed = CFG["lora_stage2_seed"]
        torch.manual_seed(batch_seed)
        torch.cuda.manual_seed_all(batch_seed)

    def steps_of(epoch, seed=None):
        s = batch_seed if seed is None else seed
        return pack_units(unit, eff, s + epoch) if unit is not None else make_batches(lengths, eff, True, seed=s + epoch)

    plan = [steps_of(e) for e in range(epochs)]
    n_steps = sum(map(len, plan))  # 가중치 갱신 횟수
    n_micro = sum(math.ceil(len(s) / mb) for p in plan for s in p)
    split = split_units(plan[0], unit) if unit is not None else 0
    print(f"[{name}] {len(texts):,}행, {epochs} epoch, 스텝 {n_steps}개 (실효 배치 {eff}, 마이크로 배치 {mb}, 마이크로 {n_micro}개)"
          + (f" | unit {len(np.unique(unit)):,}개, 스텝 사이에 나뉜 unit {split}개, 9행보다 작은 스텝 {sum(len(s) < eff for s in plan[0])}개"
             if unit is not None else "")
          + f" | 첫 epoch 순서 해시: seed 42 {batch_order_hash(steps_of(0, 42))} / 실행 seed {batch_seed} {batch_order_hash(plan[0])}",
          flush=True)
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
    resume_epoch, resume_si, step0 = 0, 0, 0
    use_ckpt = ckpt_path is not None and CFG["stage1_ckpt_min"] > 0
    if use_ckpt and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert ck["n_rows"] == len(texts) and ck["n_steps"] == n_steps, (
            f"{ckpt_path}는 행 {ck['n_rows']:,}개 / {ck['n_steps']}스텝 학습의 체크포인트인데 지금은 {len(texts):,}개 / {n_steps}스텝입니다.")
        assert (ck["batch_size"], ck["eff_batch"], ck["plan_hash"]) == (mb, eff, batch_order_hash(plan[0])), (
            f"체크포인트의 배치 설정 {ck['batch_size']} / {ck['eff_batch']} / {ck['plan_hash']}이 지금과 다릅니다.")
        missing = model.load_state_dict(ck["state"], strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys
        optim.load_state_dict(ck["optim"])
        sched.load_state_dict(ck["sched"])
        if ck["scaler"] and scaler.is_enabled():  # bf16에서는 스케일러를 쓰지 않아 상태가 비어 있음
            scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["rng_cpu"])  # v14-H13: dropout 난수도 이어 받음 (끊기 전후 결과가 같게)
        if device.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        resume_epoch, resume_si = ck["epoch"], ck["si"]
        step, skipped, running = ck["step"], ck["skipped"], ck["running"]
        step0 = step
        print(f"[{name}] 체크포인트에서 이어 하기: {step}/{n_steps} 스텝 (epoch {resume_epoch}, 스텝 {resume_si}부터), "
              f"loss {running:.3f}", flush=True)
    last_ck = time.time()
    log_every = max(1, n_steps // (50 if use_ckpt else 10))
    eval_every = n_steps // CFG["lora_stage1_eval_points"] if eval_fn is not None and CFG["lora_stage1_eval_points"] > 0 else 0
    grad_printed = False  # 첫 갱신의 LoRA B grad norm을 한 번 출력
    eval_sec = 0.0

    def save_ckpt(epoch, next_si):  # 주기 저장과 예산 도달 저장이 함께 씀
        torch.save({"state": trainable_state(model), "optim": optim.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "si": next_si, "step": step, "skipped": skipped,
                    "running": float(running), "n_rows": len(texts), "n_steps": n_steps,
                    "batch_size": mb, "eff_batch": eff, "plan_hash": batch_order_hash(plan[0]),
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}, str(ckpt_path) + ".tmp")
        os.replace(str(ckpt_path) + ".tmp", ckpt_path)
        print(f"[{name}] 체크포인트 저장: {step}/{n_steps} 스텝 | {(time.time() - start) / 60:.1f}분", flush=True)

    def record(done):
        RUN_STATS[name] = dict(step=step, n_steps=n_steps, rows=len(texts), skipped=skipped, n_micro=n_micro, done=done,
                               minutes=round((time.time() - start) / 60, 2), eval_minutes=round(eval_sec / 60, 2), resumed_from=step0,
                               batch_size=mb, eff_batch=eff, grad_ckpt=CFG["lora_grad_ckpt"], split_units=split,
                               order_hash=batch_order_hash(plan[0]),
                               s_per_step=round((time.time() - start - eval_sec) / max(1, step - step0), 4))
    model.train()
    optim.zero_grad(set_to_none=True)
    for epoch in range(resume_epoch, epochs):
        for si, srows in enumerate(plan[epoch]):
            if epoch == resume_epoch and si < resume_si:
                continue
            if time.time() - start > budget_h * 3600:
                # 갱신 경계에서만 멈추고, 이 자리를 저장해 이어 하기가 여기서 시작하게 함
                print(f"[{name}] 시간 예산 도달, {step}/{n_steps} 스텝에서 중단")
                if use_ckpt:
                    save_ckpt(epoch, si)
                record(False)
                model.eval()
                return False
            for j in range(0, len(srows), mb):  # 스텝 안 순서 그대로 마이크로 배치로 나눔
                batch = srows[j:j + mb]
                ids, mask, pool = collate(ids_list, starts, batch, tok.pad_token_id, device)
                per_row = F.cross_entropy(model(ids, mask, pool), labels[batch].to(device), label_smoothing=0.05, reduction="none")
                if weights is not None:
                    per_row = per_row * weights[batch].to(device)
                loss = per_row.sum() / len(srows)  # 스텝 행 수로 나눔 (스텝 전체 = 가중 평균, v9 식과 같음)
                if torch.isfinite(loss):
                    scaler.scale(loss).backward()
                    lv = loss.item() * len(srows) / len(batch)
                    running = 0.98 * running + 0.02 * lv if running else lv
                else:
                    skipped += 1  # 이 마이크로 배치만 빼고 누적을 이어갑니다.
                    if name == "e1" and skipped > CFG["stage1_skip_max"] * n_micro:  # T4
                        record(False)
                        raise RuntimeError(f"T4: 비정상 손실로 건너뛴 마이크로 배치 {skipped}개가 E1 전체 {n_micro}개의 "
                                           f"{CFG['stage1_skip_max']:.0%}를 넘었습니다.")
            scaler.unscale_(optim)
            if not grad_printed:
                grad_printed = True
                gn = lora_b_grad_norm(model)
                RUN_STATS[f"{name}_first_grad"] = gn
                print(f"[{name}] T7 첫 갱신 LoRA B grad norm {gn:.3e} (0보다 커야 함) -> {gn > 0} | "
                      f"gradient checkpointing {bool(getattr(model.trunk, 'is_gradient_checkpointing', False))} | "
                      f"마이크로 배치 {mb} x 스텝 {len(srows)}행 | 어텐션 {model.trunk.config._attn_implementation} | "
                      f"패딩 id {tok.pad_token_id}", flush=True)
                assert gn > 0, "T7 실패: LoRA B grad norm이 0입니다."
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optim)
            scaler.update()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if CFG["h13_smoke_step_sleep"]:  # CPU 점검 전용
                time.sleep(CFG["h13_smoke_step_sleep"])
            if step % log_every == 0:
                print(f"[{name}] {step}/{n_steps} loss {running:.3f} | 건너뜀 {skipped} | {(time.time() - start) / 60:.1f}분", flush=True)
            if eval_every and step % eval_every == 0 and step // eval_every <= CFG["lora_stage1_eval_points"]:
                te = time.time()
                eval_fn(step, n_steps)
                eval_sec += time.time() - te
                model.train()
            last = epoch == epochs - 1 and si == len(plan[epoch]) - 1
            if use_ckpt and time.time() - last_ck > CFG["stage1_ckpt_min"] * 60 and not last:
                # 가중치 갱신 직후에만 저장하므로 누적 중간에서 끊기지 않습니다. 다음 실행은 스텝 si + 1부터 시작합니다.
                nxt = (epoch, si + 1) if si + 1 < len(plan[epoch]) else (epoch + 1, 0)
                save_ckpt(*nxt)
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
    out = np.zeros((len(texts), K3), dtype=np.float32)
    for batch in make_batches(lengths, CFG["predict_batch_size"], False):
        ids, mask, pool = collate(ids_list, starts, batch, tok.pad_token_id, device)
        out[batch] = model(ids, mask, pool).float().cpu().numpy()
    bad = ~np.isfinite(out).all(1)
    if bad.any():
        print(f"경고: 비정상 로짓 {bad.sum()}개는 0으로 대체합니다.")
        out[bad] = 0
    return out


def trainable_state(model):
    keep = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.cpu() for k, v in model.state_dict().items() if k in keep}


# v14-H13: 파일 이름 ntl_fg3_{tag}_*
FOLD_FILES = [f"ntl_fg3_{TAG}_fold{k}.pt" for k in range(CFG["n_folds"])]
FULL_FILE = f"ntl_fg3_{TAG}_full.pt"
STAGE1_FILE = f"ntl_fg3_{TAG}_e1.pt"
STAGE1_CKPT = f"ntl_fg3_{TAG}_e1_ckpt.pt"
PROBE_FILE = "probe.json"
STAGE1_VAL_FILE = "e1_curve.csv"
TIMES_FILE = "times.json"


def load_lora(model, path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    saved_echo = ckpt["cfg"].get("echo_input", False)
    assert saved_echo == CFG["echo_input"], (
        f"{path}는 echo_input={saved_echo}로 학습된 가중치인데 지금 설정은 {CFG['echo_input']}입니다.")
    assert list(ckpt["labels"]) == LABELS3, (path, ckpt["labels"])
    missing = model.load_state_dict(ckpt["state"], strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys


def in_subset(k):
    """fold k(0~4 또는 "full")를 이 실행에서 학습하는지. lora_fold_subset이 None이면 전부."""
    return CFG["lora_fold_subset"] is None or k in CFG["lora_fold_subset"]


def e2_rows(k):
    """v14-H13: fold k 모델의 E2 학습 행 = 정답이 세 라벨이고 fold ≠ k인 지문 (k == "full"이면 세 라벨 전부). CPU 점검은 앞 h13_smoke_limit개."""
    a = np.where(IN3)[0] if k == "full" else np.where(IN3 & (FOLD_OF != k))[0]
    return a if CFG["h13_smoke_limit"] is None else a[:CFG["h13_smoke_limit"]]


def cv_after_stage1(model, tok, device):
    """E1 가중치에서 시작해 fold마다 E2를 학습하고, fold k 지문 전부(정답이 세 라벨 밖인 지문 포함)의 3칸 로짓과 fold별 테스트 로짓을 돌려줍니다."""
    stage1_state = {k: v.clone() for k, v in trainable_state(model).items()}
    oof, tests = np.full((len(train), K3), np.nan, dtype=np.float32), []
    t5 = {}
    for k, (a, b) in enumerate(cv_folds):
        if not in_subset(k):
            continue
        a = e2_rows(k)
        t5[k] = dict(rows=len(a), leak=int((FOLD_OF[a] == k).sum()), all3=bool(IN3[a].all()))
        print(f"T5 fold {k}: E2 학습 행 {len(a)} (기대 약 359) | fold {k} 지문 {t5[k]['leak']}행 (기대 0) | 정답이 모두 세 라벨 {t5[k]['all3']}",
              flush=True)
        assert t5[k]["leak"] == 0 and t5[k]["all3"], f"T5 실패: {t5[k]}"
        if (WORK_DIR / FOLD_FILES[k]).exists():  # 이어 하기. 이 실행 폴더에 이미 저장된 fold는 다시 학습하지 않음
            print(f"fold {k}: 저장된 가중치 {WORK_DIR / FOLD_FILES[k]}를 사용합니다.")
            load_lora(model, WORK_DIR / FOLD_FILES[k])
        else:
            model.load_state_dict(stage1_state, strict=False)
            train_stage(model, tok, device, train.text.values[a].tolist(), Y3[a],
                        CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], f"e2-fold{k}")
            assert RUN_STATS[f"e2-fold{k}"]["done"], f"e2-fold{k}가 시간 예산 {CFG['stage2_budget_h']}시간 안에 끝나지 않았습니다."
            torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS3}, WORK_DIR / FOLD_FILES[k])
        t = time.time()
        oof[b] = predict_logits(model, tok, device, train.text.values[b])
        tests.append(predict_logits(model, tok, device, test.text.values))
        RUN_STATS.setdefault("predict", {})[f"fold{k}"] = round((time.time() - t) / 60, 2)
        m3 = IN3[b]
        print(f"fold {k}: 3라벨 안 정확도 {(oof[b][m3].argmax(1) == Y3[b][m3]).mean():.4f} ({int(m3.sum())}행) | 예측 {len(b)}행 | {elapsed()}",
              flush=True)
    RUN_STATS["T5"] = t5
    return oof, (np.mean(tests, axis=0) if tests else None)


def full_test_logits(model, tok, device):
    """train 세 라벨 전체(449행)로 E2를 학습한 모델의 테스트 로짓. 저장된 FULL_FILE이 있으면 불러오기만 합니다."""
    saved = WORK_DIR / FULL_FILE if (WORK_DIR / FULL_FILE).exists() else None  # 이어 하기
    if saved is not None:
        print("저장된 전체 학습 가중치를 사용합니다:", saved)
        load_lora(model, saved)
    else:
        load_lora(model, WORK_DIR / STAGE1_FILE)
        a = e2_rows("full")
        print(f"full: E2 학습 행 {len(a)} (기대 449), 정답이 모두 세 라벨 {bool(IN3[a].all())}", flush=True)
        train_stage(model, tok, device, train.text.values[a].tolist(), Y3[a],
                    CFG["stage2_epochs"], CFG["stage2_lr"], CFG["stage2_budget_h"], "e2-full")
        assert RUN_STATS["e2-full"]["done"], "e2-full이 시간 예산 안에 끝나지 않았습니다."
        torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS3}, WORK_DIR / FULL_FILE)
    return predict_logits(model, tok, device, test.text.values)


def lora_stage1_pool():
    """v14-H13: E1 데이터(e1_rows.parquet)와 라벨 균형 행 가중치 (행 수 / 3) / (그 라벨 행 수)."""
    lp = load_e1_rows()
    yl = lp.y3.values
    counts = np.bincount(yl, minlength=K3)
    w = None
    if CFG["lora_pool_balance"]:
        w = (len(yl) / (counts > 0).sum() / np.maximum(counts, 1))[yl]
        sums = np.bincount(yl, weights=w, minlength=K3)
        print(f"E1 행 가중치(라벨 균형): 라벨별 {np.round(len(yl) / K3 / np.maximum(counts, 1), 4).tolist()} (설계 0.9099 / 1.2025 / 0.9351) | "
              f"평균 {w.mean():.3f} | 라벨별 가중치 합 {sums.min():,.1f} ~ {sums.max():,.1f}")
    print(f"E1 데이터: {len(lp):,}행 | " + ", ".join(f"{LABELS3[k]} {c:,}" for k, c in enumerate(counts))
          + " | 출처(짝/단독) " + ", ".join(f"{o}/{'짝' if t else '단독'} {n:,}" for (o, t), n in lp.groupby(["origin", "is_triple"]).size().items()),
          flush=True)
    return lp, w


# ---- 메모리 탐침 (설계 3.3절) ----
# v14-H13: 후보 네 개(실효 배치 9), 최대 메모리 10.0GiB 이하, 예상 E1 3.0시간 넘으면 멈춤
PROBE_CANDIDATES = [("P1", 3, 3, False), ("P2", 9, 1, True), ("P3", 1, 9, False), ("P4", 3, 3, True)]  # (이름, 마이크로 배치, 누적, checkpointing)
PROBE_MAX_GIB, PROBE_TIE, PROBE_MAX_STAGE1_H = 10.0, 0.05, 3.0
PROBE_LONGEST_REPS, PROBE_UPDATES, PROBE_SKIP = 2, 13, 3  # 가장 긴 배치 2번, 실제 갱신 13번(앞 3번 뺌)


def find_saved(name):
    """실행 폴더에 있는 파일."""
    return WORK_DIR / name if (WORK_DIR / name).exists() else None


def choose_probe_config(results, n_steps):
    """3.3절 규칙: OOM 없고 최대 메모리 10.0GiB 이하인 후보 중 s/스텝이 가장 작은 것. 5% 안 동률이면 P1 → P2 → P3 → P4.
    예상 E1 시간(s/스텝 x E1 스텝 수)이 3.0시간을 넘거나 맞는 후보가 없으면 (None, 사유). v14-H13: 스텝 수는 실효 배치로 정해져 후보와 무관."""
    ok = [r for r in results if not r["oom"] and r["peak_gib"] is not None and r["peak_gib"] <= PROBE_MAX_GIB
          and r["s_per_step"] is not None]
    if not ok:
        return None, f"후보 모두 OOM이거나 최대 메모리 {PROBE_MAX_GIB}GiB 초과"
    best = min(r["s_per_step"] for r in ok)
    pick = [r for r in ok if r["s_per_step"] <= best * (1 + PROBE_TIE)][0]  # results는 P1, P2, P3, P4 순서
    est_h = pick["s_per_step"] * n_steps / 3600
    if est_h > PROBE_MAX_STAGE1_H:
        return None, f"{pick['name']}의 예상 E1 {est_h:.2f}시간이 {PROBE_MAX_STAGE1_H}시간을 넘음"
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


def _probe_one(model, tok, device, ids_list, starts, lengths, labels_t, w_t, unit, name, bs, accum, r):
    if CFG["h6_fake_oom"] and name in CFG["h6_fake_oom"]:  # CPU 점검 전용
        raise torch.cuda.OutOfMemoryError(f"(가짜) {name} OOM")
    params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(model.head.parameters()) + list(model.norms.parameters())
    head_ids = {id(p) for p in head_params}
    optim = torch.optim.AdamW([{"params": [p for p in params if id(p) not in head_ids], "lr": CFG["stage1_lr"]},
                               {"params": head_params, "lr": CFG["stage1_lr"] * CFG["head_lr_mult"]}], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and model.amp_dtype == torch.float16)

    def micro(batch, n):
        ids, mask, pool = collate(ids_list, starts, batch, tok.pad_token_id, device)
        per_row = F.cross_entropy(model(ids, mask, pool), labels_t[batch].to(device), label_smoothing=0.05, reduction="none")
        loss = (per_row if w_t is None else per_row * w_t[batch].to(device)).sum() / n
        scaler.scale(loss).backward()

    model.train()
    probe_reset_peak(device)
    longest = np.argsort(-lengths, kind="stable")[:bs]  # (1) 가장 긴 지문으로만 채운 마이크로 배치
    r["longest_tokens"] = int(lengths[longest].min())
    for _ in range(PROBE_LONGEST_REPS):
        micro(longest, bs)
    _probe_sync(device)
    r["peak_gib"] = probe_peak_gib(name, device)
    optim.zero_grad(set_to_none=True)
    steps = pack_units(unit, CFG["eff_batch"], CFG["seed"] + 1000)  # (2) 무작위 unit 순서의 실제 갱신 13번 (스텝 안 순서대로 마이크로 배치)
    times = []
    for si in range(PROBE_UPDATES):
        srows = steps[si % len(steps)]
        _probe_sync(device)
        t = time.time()
        for j in range(0, len(srows), bs):
            micro(srows[j:j + bs], len(srows))
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optim)
        scaler.update()
        optim.zero_grad(set_to_none=True)
        _probe_sync(device)
        times.append(time.time() - t)
    r["s_per_step"] = float(np.mean(times[PROBE_SKIP:]))  # 앞 3번은 시간에서 뺌
    if CFG["h6_fake_s_per_step"] is not None and name in CFG["h6_fake_s_per_step"]:  # CPU 점검 전용
        r["s_per_step"] = float(CFG["h6_fake_s_per_step"][name])
    r["peak_all_gib"] = probe_peak_gib(name, device)


def mem_probe(model, tok, device, texts, labels, weights, unit):
    """3.3절 탐침. 후보마다 가장 긴 배치 순전파·역전파 2번(최대 메모리)과 갱신 13번(s/스텝)을 재고 규칙대로 고릅니다.
    탐침이 바꾼 LoRA·헤드 가중치, 옵티마이저, torch 난수는 처음 상태로 되돌립니다. 결과는 probe.json. 고른 것이 없으면 None."""
    t0 = time.time()
    init = {k: v.detach().cpu().clone() for k, v in trainable_state(model).items()}
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    ids_list, starts = tokenize_all(tok, texts, tag="probe")
    lengths = np.array([len(s) for s in ids_list])
    labels_t = torch.tensor(np.asarray(labels), dtype=torch.long)
    w_t = None if weights is None else torch.tensor(np.asarray(weights, dtype=np.float32))
    n_steps = len(pack_units(unit, CFG["eff_batch"], CFG["seed"])) * CFG["stage1_epochs"]
    print(f"[probe] E1 데이터 {len(texts):,}행, E1 스텝 {n_steps}, echo 뒤 최대 {lengths.max()}토큰. 후보 {[c[0] for c in PROBE_CANDIDATES]}",
          flush=True)
    results = []
    for name, bs, accum, ckpt in PROBE_CANDIDATES:
        r = dict(name=name, batch_size=bs, grad_accum=accum, grad_ckpt=ckpt, oom=False, error=None,
                 peak_gib=None, peak_all_gib=None, s_per_step=None, longest_tokens=None)
        set_grad_ckpt(model, ckpt)
        try:
            _probe_one(model, tok, device, ids_list, starts, lengths, labels_t, w_t, unit, name, bs, accum, r)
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
              + (f" / 갱신 {PROBE_UPDATES}번 뒤 {r['peak_all_gib']:.2f}GiB" if r["peak_all_gib"] is not None else "")
              + (f" | {r['s_per_step']:.3f} s/스텝" if r["s_per_step"] is not None else "")
              + f" | {PROBE_MAX_GIB}GiB 이하 {fit}", flush=True)
        results.append(r)
    pick, reason = choose_probe_config(results, n_steps)
    torch.set_rng_state(rng_cpu)
    if rng_cuda is not None:
        torch.cuda.set_rng_state_all(rng_cuda)
    model.zero_grad(set_to_none=True)
    out = dict(candidates=results, chosen=pick["name"] if pick else None, reason=reason, n_rows=len(texts), n_steps=n_steps,
               rule=f"OOM 없고 최대 메모리 <= {PROBE_MAX_GIB}GiB 중 s/스텝 최소, {PROBE_TIE:.0%} 안 동률이면 P1 > P2 > P3 > P4, "
                    f"예상 E1 > {PROBE_MAX_STAGE1_H}시간이면 멈춤", minutes=(time.time() - t0) / 60,
               gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else str(device), mem_cap_gib=CFG["gpu_mem_cap_gib"],
               fake=bool(CFG["h6_fake_probe"] or CFG["h6_fake_oom"] or CFG["h6_fake_s_per_step"]))
    if pick:
        out.update(batch_size=pick["batch_size"], grad_accum=pick["grad_accum"], lora_grad_ckpt=pick["grad_ckpt"],
                   est_stage1_h=pick["s_per_step"] * n_steps / 3600, s_per_step=pick["s_per_step"], peak_gib=pick["peak_gib"])
        CFG.update(batch_size=pick["batch_size"], grad_accum=pick["grad_accum"])
        set_grad_ckpt(model, pick["grad_ckpt"])
        print(f"[probe] 고른 설정: {reason} | 마이크로 배치 {pick['batch_size']} x 누적 {pick['grad_accum']}, "
              f"checkpointing {pick['grad_ckpt']} | {pick['s_per_step']:.3f} s/스텝 x {n_steps}스텝 = 예상 E1 {out['est_stage1_h']:.2f}시간 "
              f"| T8 고른 후보 최대 메모리 {pick['peak_gib']:.2f}GiB (≤ {PROBE_MAX_GIB}) -> {pick['peak_gib'] <= PROBE_MAX_GIB} "
              f"| 탐침 {out['minutes']:.1f}분", flush=True)
    else:
        set_grad_ckpt(model, False)
        print(f"[probe] 멈춤: {reason}. E1을 시작하지 않습니다(S2에 알림).", flush=True)
    json.dump(out, open(WORK_DIR / PROBE_FILE, "w"), ensure_ascii=False, indent=1)
    print("[probe] 저장:", WORK_DIR / PROBE_FILE)
    RUN_STATS["probe"] = {k: v for k, v in out.items() if k != "candidates"}
    return pick


def apply_probe(path, model):
    """탐침이 고른 설정(probe.json)을 그대로 씁니다(이어 하기, E2). 파일이 없거나 고른 것이 없으면 False."""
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
          f"checkpointing {d['lora_grad_ckpt']} | T8 최대 메모리 {d.get('peak_gib')}GiB")
    RUN_STATS["probe"] = {k: v for k, v in d.items() if k != "candidates"}
    return True


def run_stage1(model, tok, device, lora_pool, lora_w):
    """(이어 하기면 저장된 탐침 결과, 아니면 탐침) → E1 → 끝까지 돌았을 때만 E1 가중치 저장. 끝까지 돌면 True."""
    texts, labels, unit = lora_pool.text.tolist(), lora_pool.y3.values, lora_pool.unit.values
    if (WORK_DIR / STAGE1_CKPT).exists():
        assert apply_probe(find_saved(PROBE_FILE), model), "이어 하기에는 첫 실행의 probe.json이 필요합니다(같은 배치 설정)."
    else:
        (WORK_DIR / STAGE1_VAL_FILE).unlink(missing_ok=True)  # 처음부터 하면 곡선 파일도 새로
        if CFG["lora_mem_probe"] and mem_probe(model, tok, device, texts, labels, lora_w, unit) is None:
            print("E1 시작 안 함: 탐침 멈춤 규칙(설계 3.3절)")
            return False
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    val_idx = np.where(IN3)[0]  # E1은 train을 보지 않으므로 세 라벨 449행 전부

    def stage1_val(step, n_steps):  # E1 스텝의 10%마다 train 세 라벨 지문의 3칸 손실·3라벨 안 정확도 (기록만)
        t = time.time()
        logits = predict_logits(model, tok, device, train.text.values[val_idx])
        loss = F.cross_entropy(torch.from_numpy(logits).float(), torch.from_numpy(Y3[val_idx]).long()).item()
        acc = float((logits.argmax(1) == Y3[val_idx]).mean())
        print(f"[e1-curve] {step}/{n_steps} ({step / n_steps:.0%}) | train 세 라벨 {len(val_idx)}행 3칸 손실 {loss:.4f} | "
              f"3라벨 안 정확도 {acc:.4f} | {(time.time() - t) / 60:.1f}분 걸림 | {elapsed()}", flush=True)
        new = not (WORK_DIR / STAGE1_VAL_FILE).exists()
        with open(WORK_DIR / STAGE1_VAL_FILE, "a") as f:
            if new:
                f.write("step,n_steps,frac,loss3,acc3,n_rows,minutes\n")
            f.write(f"{step},{n_steps},{step / n_steps:.4f},{loss:.6f},{acc:.6f},{len(val_idx)},{(time.time() - T0) / 60:.2f}\n")

    done = train_stage(model, tok, device, texts, labels, CFG["stage1_epochs"], CFG["stage1_lr"], CFG["stage1_budget_h"], "e1",
                       weights=lora_w, ckpt_path=WORK_DIR / STAGE1_CKPT, eval_fn=stage1_val, unit=unit)
    if device.type == "cuda":
        RUN_STATS["e1_gpu_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        print(f"E1 GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB")
    if not done:
        print(f"E1 미완료: 시간 예산 {CFG['stage1_budget_h']}시간에 닿았습니다. 체크포인트 {WORK_DIR / STAGE1_CKPT}만 남기고 "
              f"E1 가중치 파일은 쓰지 않습니다(같은 명령으로 이어 함).")
        return False
    st = RUN_STATS["e1"]
    lo, hi = CFG["e1_expect_steps"] - CFG["e1_steps_tol"], CFG["e1_expect_steps"] + CFG["e1_steps_tol"]
    exp_n = math.ceil(len(texts) / CFG["eff_batch"])
    t4 = (abs(st["n_steps"] - exp_n) <= CFG["e1_steps_tol"] and (CFG["h13_smoke_units"] is not None or lo <= st["n_steps"] <= hi)
          and st["split_units"] == 0 and st["skipped"] <= CFG["stage1_skip_max"] * st["n_micro"])
    print(f"T4 E1 스텝 {st['step']}/{st['n_steps']} (설계 {CFG['e1_expect_steps']} ± {CFG['e1_steps_tol']}, 이 행 수의 ceil(행/9) {exp_n}) | "
          f"3자 짝이 스텝 사이에 나뉜 수 {st['split_units']} (기대 0) | 비정상 손실로 건너뜀 {st['skipped']}/{st['n_micro']} "
          f"({st['skipped'] / max(1, st['n_micro']):.4%}, 기준 < {CFG['stage1_skip_max']:.0%}) -> {t4}", flush=True)
    assert t4, f"T4 실패: {st}"
    torch.save({"state": trainable_state(model), "cfg": CFG, "labels": LABELS3}, WORK_DIR / STAGE1_FILE)
    (WORK_DIR / STAGE1_CKPT).unlink(missing_ok=True)  # E1 가중치를 저장했으므로 체크포인트는 지움
    return True

# ==== 실행 (새로 씀: 셀 19 대신) ====
lora_stage_ok = True  # E1이 끝나지 않았거나(예산) 탐침이 멈추면 False
base_dir = find_base_model()
device = pick_device()
run_lora = CFG["use_lora"] and base_dir is not None and (device.type == "cuda" or CFG["force_lora"])
print(f"device={device}, base={base_dir}, LoRA 실행={run_lora}")
assert run_lora, "GPU 또는 백본(NTL_BASE_MODEL)이 없습니다."
if device.type == "cuda":  # T8: WSL은 GPU 메모리를 넘으면 시스템 메모리로 넘쳐 느려지므로 상한을 걸어 진짜 OOM이 나게 함
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(CFG["gpu_mem_cap_gib"] * 2**30 / total, 0)
    print(f"T8 GPU {torch.cuda.get_device_name(0)} 전체 {total / 2**30:.2f}GiB, 메모리 상한 {CFG['gpu_mem_cap_gib']}GiB 설정 "
          f"(fraction {CFG['gpu_mem_cap_gib'] * 2**30 / total:.4f})", flush=True)
else:
    print(f"T8 (CPU 점검) 메모리 상한 없음", flush=True)
import transformers  # noqa: E402

RUN_STATS["env"] = dict(torch=torch.__version__, transformers=transformers.__version__,
                        gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else str(device), seed=CFG["seed"], tag=TAG)
model, tok = build_classifier(base_dir, device)
tt, _ = tokenize_all(tok, train.text.values, tag="train")
lora_pool, lora_w = lora_stage1_pool()
if (WORK_DIR / STAGE1_FILE).exists():
    print("저장된 E1 가중치를 사용합니다:", WORK_DIR / STAGE1_FILE)
    load_lora(model, WORK_DIR / STAGE1_FILE)
    assert apply_probe(find_saved(PROBE_FILE), model), "탐침이 고른 설정(probe.json)이 없습니다."
else:
    lora_stage_ok = run_stage1(model, tok, device, lora_pool, lora_w)  # 탐침 → E1 → 다 돌았을 때만 저장
del lora_pool, lora_w
gc.collect()
z_e1 = z = test_z = None
if lora_stage_ok:
    t = time.time()
    z_e1 = predict_logits(model, tok, device, train.text.values)  # E1 z: 2,699행 전부 (진단용, E1은 train을 보지 않음)
    RUN_STATS.setdefault("predict", {})["e1_all"] = round((time.time() - t) / 60, 2)
    print(f"E1 z: train {len(z_e1)}행 | 3라벨 안 정확도 {(z_e1[IN3].argmax(1) == Y3[IN3]).mean():.4f} ({int(IN3.sum())}행) | {elapsed()}",
          flush=True)
    z, test_z = cv_after_stage1(model, tok, device)
    if not ARGS.no_full and in_subset("full"):
        test_z = full_test_logits(model, tok, device)
        print("테스트 로짓: train 세 라벨 전체로 학습한 모델 1개")
    else:
        print(f"테스트 로짓: fold 모델 평균")

RUN_STATS["total_min"] = round((time.time() - T0) / 60, 2)
RUN_STATS["peak_rss_gb"] = peak_rss_gb()
if device.type == "cuda":
    RUN_STATS["gpu_peak_gib_all"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
RUN_STATS["tok"] = TOK_STATS
json.dump(RUN_STATS, open(WORK_DIR / TIMES_FILE, "w"), ensure_ascii=False, indent=1, default=str)
print("시간 기록:", WORK_DIR / TIMES_FILE, json.dumps(RUN_STATS, ensure_ascii=False, default=str))
if not lora_stage_ok:
    print(f"{FAIL_MARK} LoRA 학습을 마치지 못했습니다(E1 미완료 또는 탐침 멈춤). | {elapsed()}", flush=True)
    sys.exit(1)

done_rows = np.isin(FOLD_OF, [k for k in range(CFG["n_folds"]) if in_subset(k)])
np.savez(OUT_PATH, z=z, z_e1=z_e1, labels3=np.array(LABELS3, dtype="U"), ids=train.id.astype(str).values.astype("U"), y=y,
         fold=FOLD_OF, test_z=test_z, test_ids=test.id.astype(str).values.astype("U"))
chk = np.load(OUT_PATH)
t6 = dict(ids=bool((chk["ids"] == _v10["ids"].astype(str)).all()), y=bool((chk["y"] == _v10["y"]).all()),
          fold=bool((chk["fold"] == _v4["fold"]).all()), z_finite=bool(np.isfinite(chk["z"][done_rows]).all()),
          z_e1_finite=bool(np.isfinite(chk["z_e1"]).all()), test_finite=bool(np.isfinite(chk["test_z"]).all()),
          shapes=(chk["z"].shape == (len(train), K3) and chk["z_e1"].shape == (len(train), K3)))
print(f"T6 OOF {OUT_PATH} 키 {sorted(chk.files)} | z {chk['z'].shape}, z_e1 {chk['z_e1'].shape}, test_z {chk['test_z'].shape} | "
      f"ids = oof_v10 {t6['ids']}, y = oof_v10 {t6['y']}, fold = oof_v4 {t6['fold']}, z 유한 {t6['z_finite']}"
      f"{'' if done_rows.all() else f' (학습한 fold 행 {int(done_rows.sum())}개만, 부분 실행)'}, z_e1 유한 {t6['z_e1_finite']}, "
      f"test_z 유한 {t6['test_finite']} -> {all(t6.values())}", flush=True)
assert all(t6.values()), f"T6 실패: {t6}"
m3 = IN3 & done_rows
print(f"요약: z 단독 3라벨 안 정확도 {(chk['z'][m3].argmax(1) == Y3[m3]).mean():.4f} ({int(m3.sum())}행) | "
      f"T7 384토큰 넘어 잘린 지문 {({k: v['truncated'] for k, v in TOK_STATS.items()})} | "
      f"T7 첫 갱신 LoRA B grad norm e1 {RUN_STATS.get('e1_first_grad')} | {elapsed()}", flush=True)
del model
gc.collect()
print(f"{DONE_MARK} | {elapsed()}", flush=True)
