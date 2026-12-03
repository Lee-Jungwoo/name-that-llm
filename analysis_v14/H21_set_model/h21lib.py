"""실험 14-H21 공통 (design.md 3장 모델, 4장 gate_rows). torch venv(out/v11/H4/smoke/venv/bin/python)로 씁니다.

- 피처 행 F (53열) = [f 18 (풀 교차 n-gram lsm, h21_ngram.py), s_z 35 (TRAIN_P 표준화, h21_data.py)].
- 군의 입력 u: SET·IND = [f, f − mean_B f, s, s − mean_B s] (106), IND0 = [f, s] (53). 묶음 크기 1이면 뺀 부분은 0.
- SET: Linear(in→128) → 블록 2개 [h += Drop(MHA(LN(h))) (4 heads, key padding mask); h += Drop(FFN(LN(h)))] → LN → Linear(128→18).
  IND·IND0: 같은 구조에서 attention 부분층만 뺌. Dropout 0.1(잔차 경로), MHA 내부 dropout 0, 위치 정보 없음.
- set_predict(arm, F, clusters): 군의 시드 3개 모델 로짓 평균 → lsm(·, T_arm) (float64). seed=k면 시드 하나짜리(그 시드의 T).
- gate_rows(bl, blend_lp_sub, src): h1lib Blend.gate 복사, 특화 LR 출력은 spec[name][src].
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import log_softmax, logsumexp
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
from h1lib import FAMILIES, GATE_ALPHA, LABELS, lsm  # noqa: E402

K = len(LABELS)
# H21_OUT: 점검(smoke)용 출력 뿌리 바꾸기. 기본 out/v14/H21
OUT = Path(__import__("os").environ.get("H21_OUT", str(ROOT / "out/v14/H21")))
DATA = OUT / "data"
MODELS = OUT / "models"
ARMS = ("SET", "IND", "IND0")
SEEDS = (0, 1, 2)
D_MODEL, N_HEADS, D_FF, N_BLOCKS, DROP = 128, 4, 256, 2, 0.1
W_FIX = 0.2
N_F, N_S = 18, 35


def in_dim(arm):
    return 2 * (N_F + N_S) if arm in ("SET", "IND") else N_F + N_S


class Block(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.attn = attn
        if attn:
            self.ln1 = nn.LayerNorm(D_MODEL)
            self.mha = nn.MultiheadAttention(D_MODEL, N_HEADS, dropout=0.0, batch_first=True)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.ffn = nn.Sequential(nn.Linear(D_MODEL, D_FF), nn.GELU(), nn.Linear(D_FF, D_MODEL))
        self.drop = nn.Dropout(DROP)

    def forward(self, h, pad):
        if self.attn:
            x = self.ln1(h)
            a, _ = self.mha(x, x, x, key_padding_mask=pad, need_weights=False)
            h = h + self.drop(a)
        return h + self.drop(self.ffn(self.ln2(h)))


class SetNet(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.inp = nn.Linear(in_dim(arm), D_MODEL)
        self.blocks = nn.ModuleList([Block(arm == "SET") for _ in range(N_BLOCKS)])
        self.ln = nn.LayerNorm(D_MODEL)
        self.out = nn.Linear(D_MODEL, K)

    def forward(self, X, valid):
        """X: (B, L, 53) 패딩된 지문 피처, valid: (B, L) bool. 반환 (B, L, 18) 로짓."""
        if self.arm in ("SET", "IND"):
            vm = valid.unsqueeze(-1).to(X.dtype)
            mean = (X * vm).sum(1, keepdim=True) / vm.sum(1, keepdim=True).clamp_min(1.0)
            f, s = X[..., :N_F], X[..., N_F:]
            mf, ms = mean[..., :N_F], mean[..., N_F:]
            u = torch.cat([f, f - mf, s, s - ms], -1) * vm
        else:
            u = X
        h = self.inp(u)
        pad = ~valid
        for b in self.blocks:
            h = b(h, pad)
        return self.out(self.ln(h))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def pad_groups(F, groups):
    """groups: 행 번호 배열의 목록 → (X (G, L, d) float32, valid (G, L) bool)."""
    L = max(len(g) for g in groups)
    X = np.zeros((len(groups), L, F.shape[1]), dtype=np.float32)
    V = np.zeros((len(groups), L), dtype=bool)
    for i, g in enumerate(groups):
        X[i, :len(g)] = F[g]
        V[i, :len(g)] = True
    return torch.from_numpy(X), torch.from_numpy(V)


@torch.no_grad()
def logits_groups(model, F, groups, chunk=256):
    """묶음(행 번호 배열) 목록마다 모델 로짓 → 행 순서 (N, 18) float64. 묶음 크기 순으로 chunk개씩 패딩."""
    model.eval()
    out = np.zeros((len(F), K), dtype=np.float64)
    order = sorted(range(len(groups)), key=lambda i: (len(groups[i]), i))
    for s in range(0, len(order), chunk):
        gs = [groups[i] for i in order[s:s + chunk]]
        X, V = pad_groups(F, gs)
        Z = model(X, V).double().numpy()
        for j, g in enumerate(gs):
            out[g] = Z[j, :len(g)]
    return out


def clusters_to_groups(clusters):
    clusters = np.asarray(clusters)
    return [np.where(clusters == c)[0] for c in np.unique(clusters)]


# ---------------------------------------------------------------- 저장된 모델
def load_meta(models_dir=MODELS):
    return json.loads((Path(models_dir) / "meta.json").read_text(encoding="utf-8"))


def load_arm(arm, models_dir=MODELS):
    ms = []
    for sd in SEEDS:
        m = SetNet(arm)
        m.load_state_dict(torch.load(Path(models_dir) / f"{arm}_s{sd}.pt", map_location="cpu", weights_only=True))
        m.eval()
        ms.append(m)
    return ms


class SetModels:
    """군별 모델 3개와 온도를 한 번 읽어 둡니다. predict(arm, F, clusters, seed=None)."""

    def __init__(self, models_dir=MODELS, arms=ARMS):
        torch.set_num_threads(int(__import__("os").environ.get("H21_THREADS", "4")))
        self.meta = load_meta(models_dir)
        self.models = {a: load_arm(a, models_dir) for a in arms}

    def raw(self, arm, F, clusters, seed=None):
        groups = clusters_to_groups(clusters)
        if seed is not None:
            return logits_groups(self.models[arm][SEEDS.index(seed)], F, groups)
        return np.mean([logits_groups(m, F, groups) for m in self.models[arm]], axis=0)

    def predict(self, arm, F, clusters, seed=None):
        T = self.meta["T"][arm] if seed is None else self.meta["T_seed"][arm][str(seed)]
        return lsm(self.raw(arm, F, clusters, seed), T)


_DEFAULT = {}


def set_predict(arm, F, clusters, seed=None, models_dir=MODELS):
    """설계 3·4장 M_arm: F (n, 53) 행, clusters (n,) 묶음 번호 → (n, 18) lsm(시드 3개 평균 로짓, T_arm)."""
    key = str(models_dir)
    if key not in _DEFAULT:
        _DEFAULT[key] = SetModels(models_dir)
    return _DEFAULT[key].predict(arm, F, clusters, seed)


# ---------------------------------------------------------------- 피처 읽기
def load_features():
    """반환 dict: pool(F, y, split, half, canon, ids), train(F, ids), test(F, ids), T_ng, mu, sd."""
    import pandas as pd
    ps = pd.read_parquet(DATA / "pool_set.parquet")
    fs, ff = np.load(DATA / "feat_s.npz", allow_pickle=True), np.load(DATA / "feat_f.npz", allow_pickle=True)
    pid = ps.id.values.astype(str)
    assert (fs["pool_ids"].astype(str) == pid).all() and (ff["pool_ids"].astype(str) == pid).all()
    assert (ff["y_pool"] == ps.y.values).all()
    assert (fs["train_ids"].astype(str) == ff["train_ids"].astype(str)).all()
    assert (fs["test_ids"].astype(str) == ff["test_ids"].astype(str)).all()
    return dict(pool=dict(F=np.hstack([ff["f_pool"], fs["Z_pool"]]), y=ps.y.values.astype(np.int64), split=ps.split.values.astype(str),
                          half=ps.half.values.astype(str), canon=ps.prompt_canon.values.astype(str), ids=pid),
                train=dict(F=np.hstack([ff["f_train"], fs["Z_train"]]), ids=fs["train_ids"].astype(str)),
                test=dict(F=np.hstack([ff["f_test"], fs["Z_test"]]), ids=fs["test_ids"].astype(str)),
                T_ng=float(ff["T_ng"]), mu=fs["mu"], sd=fs["sd"], names=list(fs["names"]))


# ---------------------------------------------------------------- 게이트 (표본 행만)
def gate_rows(bl, blend_lp_sub, src):
    """h1lib Blend.gate 복사: 회사 순서 gpt, gemini, claude, glm, 앞 회사 적용 뒤 argmax로 다음 회사 판정.
    다른 점은 특화 LR 출력을 bl.spec[name][src]로 표본 행에 맞추는 것뿐입니다."""
    out = blend_lp_sub.copy()
    for name, cols in FAMILIES.items():
        spec = bl.spec[name][src]
        sub = out[:, cols]
        mass = logsumexp(sub, axis=1, keepdims=True)
        al = GATE_ALPHA[name]
        out[:, cols] = np.where(np.isin(out.argmax(1), cols)[:, None],
                                log_softmax((1 - al) * (sub - mass) + al * spec, axis=1) + mass, sub)
    return out
