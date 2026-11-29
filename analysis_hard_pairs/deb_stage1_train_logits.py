"""08_hard_pairs.md 5.7절: DeBERTa v10 Stage 1(풀 230,950행만 학습, train을 보지 않음)으로 train 2,699개의 로짓을 냅니다.
Stage 2(train fold 학습) 전에도 길이 의존이 있는지 보려는 것입니다. CPU만 씁니다(4코어 약 20~40분).

입력: out/v10/ntl_deb_v10_stage1.pt (git 제외), out/v10/ntl_deb_base/ (config·토크나이저), data/name-that-llm/train.csv
출력: analysis_hard_pairs/out/deb_stage1_train_logits.npz (키 logits [2699, 18], ids)
모델 정의는 name_that_llm_v10.ipynb의 DebertaClassifier(평균 풀링 → Linear)와 같고, 토큰화도 같습니다(max_len 512).

사용: <torch가 있는 python> analysis_hard_pairs/deb_stage1_train_logits.py
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

T0 = time.time()
ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "out/v10/ntl_deb_v10_stage1.pt"
BASE = ROOT / "out/v10/ntl_deb_base"
OUT = Path(__file__).resolve().parent / "out" / "deb_stage1_train_logits.npz"
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
torch.set_num_threads(4)


class DebertaClassifier(nn.Module):
    def __init__(self, backbone, n_classes):
        super().__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(backbone.config.hidden_size, n_classes)

    def forward(self, ids, mask):
        h = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        m = mask.unsqueeze(-1).float()
        return self.head(self.drop((h * m).sum(1) / m.sum(1).clamp(min=1)))


ck = torch.load(W, map_location="cpu", weights_only=True)
assert ck["labels"] == LABELS
print("저장된 설정:", {k: ck["cfg"].get(k) for k in ("deb_pooling", "deb_pool_mode", "deb_max_len", "deb_pool_balance")})
assert ck["cfg"]["deb_pooling"] == "mean", ck["cfg"]["deb_pooling"]
tok = AutoTokenizer.from_pretrained(BASE)
cfg = AutoConfig.from_pretrained(BASE)
cfg.torch_dtype = torch.float32
model = DebertaClassifier(AutoModel.from_config(cfg), len(LABELS))
model.load_state_dict({k: v.float() for k, v in ck["state"].items()})
model.float().eval()

train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
ids_list = tok(train.text.tolist(), truncation=True, max_length=ck["cfg"].get("deb_max_len", 512))["input_ids"]
order = np.argsort([len(s) for s in ids_list])
logits = np.zeros((len(train), len(LABELS)), dtype=np.float32)
bs = 16
with torch.inference_mode():
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]
        width = max(len(ids_list[j]) for j in idx)
        ids = torch.full((len(idx), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for r, j in enumerate(idx):
            ids[r, :len(ids_list[j])] = torch.tensor(ids_list[j])
            mask[r, :len(ids_list[j])] = 1
        logits[idx] = model(ids, mask).numpy()
        if (i // bs) % 20 == 0:
            print(f"  {i + len(idx)} / {len(order)} [{(time.time() - T0) / 60:.1f}분]", flush=True)

y = train.model.map({l: i for i, l in enumerate(LABELS)}).values
from sklearn.metrics import balanced_accuracy_score
print(f"Stage 1만 train BA {balanced_accuracy_score(y, logits.argmax(1)):.4f} (참고: deb_curve.csv의 Stage 1 마지막 BA와 비슷해야 함)")
OUT.parent.mkdir(exist_ok=True)
np.savez(OUT, logits=logits, ids=train.id.values)
print(f"저장 {OUT} | 끝 [{(time.time() - T0) / 60:.1f}분]")
