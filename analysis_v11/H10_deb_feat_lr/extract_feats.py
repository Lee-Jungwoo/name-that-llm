"""실험 11-H10 피처 추출 (design.md 3.1절, 3.5절 E1~E3). CPU만 씁니다.

v10 DeBERTa Stage 1 체크포인트(풀 230,950행만 학습, train은 보지 않음)를 동결하고 train 2,699행을 한 번 통과시킵니다.
모델 정의·토큰화·길이순 bs 16은 analysis_hard_pairs/deb_stage1_train_logits.py와 같습니다(옮겨 씀, 원본은 고치지 않음).

저장 (out/v11/H10/feats_stage1_train.npz):
  feat        [N, 1024] float32  last_hidden_state의 mask 평균 풀링 (분류 헤드 입력과 같은 벡터, 판정에 씀)
  feat_layers [N, 5, 1024] float16  hidden_states[k] (k = 8, 12, 16, 20, 24; 0은 임베딩)의 mask 평균 풀링 (D-layer)
  head_logits [N, 18] float32  head(feat) (dropout 없음, eval)
  ids, tok_len, depths

사용: out/v11/H4/smoke/venv/bin/python -I -W ignore analysis_v11/H10_deb_feat_lr/extract_feats.py
      옵션(시험용): --limit 32 --out <다른 경로>
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

T0 = time.time()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
W = ROOT / "out/v10/ntl_deb_v10_stage1.pt"
BASE = ROOT / "out/v10/ntl_deb_base"
S1_NPZ = ROOT / "analysis_hard_pairs/out/deb_stage1_train_logits.npz"
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
DEPTHS = (8, 12, 16, 20, 24)
FAIL = "### H10 추출 실패"
DONE = "### H10 추출 끝"

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0, help="시험용: 앞 n행만 (train.csv 순서)")
ap.add_argument("--out", default=str(ROOT / "out/v11/H10/feats_stage1_train.npz"))
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()
torch.set_num_threads(args.threads)


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


class DebertaClassifier(nn.Module):
    """name_that_llm_v10.ipynb·deb_stage1_train_logits.py와 같은 구조 (평균 풀링 → Dropout → Linear)."""

    def __init__(self, backbone, n_classes):
        super().__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(backbone.config.hidden_size, n_classes)


def mean_pool(h, m):
    return (h.float() * m).sum(1) / m.sum(1).clamp(min=1)


def main():
    log(f"### {time.strftime('%F %T')} H10 추출 시작 | torch {torch.__version__}, 스레드 {torch.get_num_threads()}")
    ck = torch.load(W, map_location="cpu", weights_only=True)
    assert ck["labels"] == LABELS
    log("  저장된 설정:", {k: ck["cfg"].get(k) for k in ("deb_pooling", "deb_pool_mode", "deb_max_len", "deb_pool_balance")})
    assert ck["cfg"]["deb_pooling"] == "mean", ck["cfg"]["deb_pooling"]
    max_len = ck["cfg"].get("deb_max_len", 512)
    tok = AutoTokenizer.from_pretrained(BASE)
    cfg = AutoConfig.from_pretrained(BASE)
    cfg.torch_dtype = torch.float32
    model = DebertaClassifier(AutoModel.from_config(cfg), len(LABELS))
    model.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    model.float().eval()
    del ck
    log(f"  모델 올림 (층 {cfg.num_hidden_layers}, hidden {cfg.hidden_size}, max_len {max_len}) {el()}")
    assert cfg.num_hidden_layers == 24 and cfg.hidden_size == 1024

    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    if args.limit:
        train = train.iloc[:args.limit].reset_index(drop=True)
    N = len(train)
    ids_list = tok(train.text.tolist(), truncation=True, max_length=max_len)["input_ids"]
    tok_len = np.array([len(s) for s in ids_list], dtype=np.int32)
    order = np.argsort(tok_len)  # deb_stage1_train_logits.py와 같은 정렬 (np.argsort 기본)
    H = cfg.hidden_size
    feat = np.zeros((N, H), dtype=np.float32)
    feat_layers = np.zeros((N, len(DEPTHS), H), dtype=np.float16)
    head_logits = np.zeros((N, len(LABELS)), dtype=np.float32)
    max_d24 = 0.0  # 같은 배치 안에서 hidden_states[24]와 last_hidden_state 풀링의 최대 차이 (float32, 참고)
    bs = 16
    with torch.inference_mode():
        for i in range(0, N, bs):
            idx = order[i:i + bs]
            width = max(len(ids_list[j]) for j in idx)
            ids = torch.full((len(idx), width), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for r, j in enumerate(idx):
                ids[r, :len(ids_list[j])] = torch.tensor(ids_list[j])
                mask[r, :len(ids_list[j])] = 1
            o = model.backbone(input_ids=ids, attention_mask=mask, output_hidden_states=True)
            m = mask.unsqueeze(-1).float()
            f = mean_pool(o.last_hidden_state, m)
            feat[idx] = f.numpy()
            head_logits[idx] = model.head(f).numpy()  # eval: dropout 없음 (deb_stage1_train_logits.py의 head(drop(·))와 같음)
            for d_i, d in enumerate(DEPTHS):
                fl = mean_pool(o.hidden_states[d], m)
                feat_layers[idx, d_i] = fl.numpy().astype(np.float16)
                if d == 24:
                    max_d24 = max(max_d24, float((fl - f).abs().max()))
            del o
            if (i // bs) % 20 == 0:
                log(f"  {i + len(idx)} / {N} [{(time.time() - T0) / 60:.1f}분]")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, feat=feat, feat_layers=feat_layers, head_logits=head_logits, ids=train.id.values,
             tok_len=tok_len, depths=np.array(DEPTHS))
    log(f"  저장 {out} ({out.stat().st_size / 1e6:.1f}MB) {el()}")

    # ------------------------------------------------------------ 재현 점검 E1~E3 (design 3.5절)
    log(f"\n== 재현 점검 E1~E3 {el()}")
    from sklearn.metrics import balanced_accuracy_score
    s1 = np.load(S1_NPZ, allow_pickle=True)
    ref = s1["logits"][:N]
    n_arg = int((head_logits.argmax(1) != ref.argmax(1)).sum())
    d1 = float(np.abs(head_logits - ref).max())
    y = train.model.map({l: i for i, l in enumerate(LABELS)}).values
    ba = balanced_accuracy_score(y, head_logits.argmax(1))
    ba_s = f"{ba:.4f}"
    full = N == 2699
    ok1 = n_arg == 0 and d1 <= 1e-3 and (ba_s == "0.5572" if full else True)
    log(f"  E1: head_logits vs {S1_NPZ.name} logits: argmax가 다른 지문 {n_arg}개 (기준 0), 최대 절대 차이 {d1:.3g} "
        f"(기준 ≤ 1e-3), Stage 1 헤드 train BA {ba_s} (기대 0.5572{'' if full else ', --limit라 비교 안 함'}) "
        f"-> {'통과' if ok1 else '실패'}")
    d2 = float(np.abs(feat_layers[:, DEPTHS.index(24)].astype(np.float32) - feat).max())
    ok2 = d2 <= 1e-2
    log(f"  E2: feat_layers 깊이 24 (float16) − feat 최대 절대 차이 {d2:.3g} (기준 ≤ 1e-2) -> {'통과' if ok2 else '실패'} "
        f"| 참고: 저장 전 float32 차이 {max_d24:.3g}, |feat| 최대 {float(np.abs(feat).max()):.3g}")
    z10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    csv_ids = pd.read_csv(ROOT / "data/name-that-llm/train.csv").id.values[:N]
    same_csv = bool((train.id.values == csv_ids).all())
    same_oof = bool((train.id.values == z10["ids"][:N]).all()) and (len(z10["ids"]) == N or not full)
    same_s1 = bool((s1["ids"][:N] == train.id.values).all())
    ok3 = same_csv and same_oof and same_s1
    log(f"  E3: ids가 train.csv 순서 {same_csv}, oof_v10.npz ids와 같음 {same_oof}, S1 npz ids와 같음 {same_s1} "
        f"-> {'통과' if ok3 else '실패'}")
    log(f"  참고: 토큰 길이 최소 {tok_len.min()}, 중앙 {int(np.median(tok_len))}, 최대 {tok_len.max()}, 512로 잘린 지문 {int((tok_len == max_len).sum())}개")
    if not (ok1 and ok2 and ok3):
        log(f"{FAIL}: 재현 점검")
        sys.exit(2)
    log(f"\n{DONE} {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
