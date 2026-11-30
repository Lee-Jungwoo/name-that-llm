"""실험 12-H5 단위 점검 R4(짝 손실 함수), R6(짝 목록·누수) (CPU, 학습 없음). design.md 5장.

name_that_llm_v12_H5.ipynb의 DeBERTa 함수 셀에서 "# ---- v12-H5 짝 손실 시작" ~ "끝" 묶음만 잘라 exec합니다(노트북과 같은 코드).
- R4: 두 행(z_a, z_b)에 같은 벡터를 더해도, 한 행 전체에 상수를 더해도 s가 같음, (i, j)와 (a, b)를 함께 바꿔도 s가 같음, 손으로 만든 예,
      KL(p_ref ‖ p) = numpy 계산, KL(p ‖ p) = 0. 허용 1e-6.
- R6: train 전체 짝 수(설계 2장: 1,198개, 쌍별 150/150/149/149/150/150/150/150), fold별 학습 짝 수(약 958), 짝의 두 행이 모두 fold 학습 행이고
      같은 프롬프트, 라벨이 (i, j)와 맞음, 짝 중복 0. fold = analysis_v4/oof_v4.npz (= Kaggle 커널 분할, 실행 사본과 같음).
- 참고: 갱신 수(fold 270, 전체 338)와 epoch당 짝 사용 수.
사용: out/v11/H4/smoke/venv/bin/python -I analysis_v12/H5_pair_rank/unit_pair.py > analysis_v12/H5_pair_rank/logs/unit_pair.log 2>&1
"""
import json, math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
nb = json.load(open(ROOT / "name_that_llm_v12_H5.ipynb", encoding="utf-8"))
src = next("".join(c["source"]) for c in nb["cells"] if "".join(c["source"]).startswith("# v11-H4: 파일 이름을 deb_file_tag로"))
a, b = src.index("# ---- v12-H5 짝 손실 시작"), src.index("# ---- v12-H5 짝 손실 끝")
cfg_src = next("".join(c["source"]) for c in nb["cells"] if "".join(c["source"]).startswith("import gc, glob, json"))
import re
LABELS = eval(re.search(r"LABELS = (\[.*?\])\n", cfg_src, re.S).group(1))
L2I = {l: i for i, l in enumerate(LABELS)}
K = len(LABELS)
G = dict(np=np, torch=torch, F=F, L2I=L2I)
exec(compile(src[a:b], "<v12-H5 짝 손실 묶음>", "exec"), G)
loss_fn, kl_fn, pair_list, PAIRS = G["deb_pair_rank_loss"], G["deb_kl_ref"], G["deb_pair_list"], G["DEB_PAIRS"]
ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


# ---------------- R4
print("== R4 짝 손실 함수")
g = torch.Generator().manual_seed(0)
P = 64
za, zb = torch.randn(P, K, generator=g, dtype=torch.float64) * 2, torch.randn(P, K, generator=g, dtype=torch.float64) * 2
ci = torch.randint(0, K, (P,), generator=g)
cj = (ci + torch.randint(1, K, (P,), generator=g)) % K
l0, s0 = loss_fn(za, zb, ci, cj, 1.0)
v = torch.randn(P, K, generator=g, dtype=torch.float64) * 5
_, s1 = loss_fn(za + v, zb + v, ci, cj, 1.0)
check(float((s1.double() - s0.double()).abs().max()) <= 1e-6, f"두 행에 같은 벡터를 더해도 s가 같음 (최대 차이 {float((s1.double() - s0.double()).abs().max()):.2e})")
c = torch.randn(P, 1, generator=g, dtype=torch.float64) * 5
d = torch.randn(P, 1, generator=g, dtype=torch.float64) * 5
_, s2 = loss_fn(za + c, zb + d, ci, cj, 1.0)
check(float((s2.double() - s0.double()).abs().max()) <= 1e-6, f"행마다 상수(bias)를 더해도 s가 같음 (최대 차이 {float((s2.double() - s0.double()).abs().max()):.2e})")
_, s3 = loss_fn(zb, za, cj, ci, 1.0)
check(float((s3.double() - s0.double()).abs().max()) <= 1e-6, f"(i, j)와 (a, b)를 함께 바꿔도 s가 같음 (최대 차이 {float((s3.double() - s0.double()).abs().max()):.2e})")
# 손으로 만든 예: K=3, z_a = [2, 0, 0], z_b = [0, 1, 0], i = 0, j = 1 -> s = (2 − 0) − (0 − 1) = 3, softplus(1 − 3) = log(1 + e^−2)
ha, hb = torch.tensor([[2.0, 0, 0], [0.5, 0.5, 0]]), torch.tensor([[0.0, 1, 0], [0.5, 0.5, 9]])
hl, hs = loss_fn(ha, hb, torch.tensor([0, 0]), torch.tensor([1, 1]), 1.0)
exp_s = [3.0, 0.0]
exp_l = (math.log1p(math.exp(-2.0)) + math.log1p(math.exp(1.0))) / 2
check(abs(hs[0].item() - 3.0) <= 1e-6 and abs(hs[1].item()) <= 1e-6 and abs(hl.item() - exp_l) <= 1e-6,
      f"손으로 만든 예: s = {hs.tolist()} (기대 {exp_s}), 손실 {hl.item():.6f} (기대 {exp_l:.6f} = (log(1+e^−2) + log(1+e^1)) / 2)")
hl2, _ = loss_fn(ha, hb, torch.tensor([0, 0]), torch.tensor([1, 1]), 0.0)
check(abs(hl2.item() - (math.log1p(math.exp(-3.0)) + math.log(2.0)) / 2) <= 1e-6, f"마진 0이면 softplus(−s): {hl2.item():.6f}")
z, zr = torch.randn(8, K, generator=g), torch.randn(8, K, generator=g)
kl = kl_fn(z, zr).item()
pr_, pp = torch.softmax(zr.double(), 1), torch.softmax(z.double(), 1)
kl_np = float((pr_ * (pr_.log() - pp.log())).sum(1).mean())
check(abs(kl - kl_np) <= 1e-6 and abs(kl_fn(z, z).item()) <= 1e-6, f"KL(p_ref ‖ p) {kl:.6f} = 직접 계산 {kl_np:.6f}, KL(p ‖ p) {kl_fn(z, z).item():.2e}")
# gradient가 짝 두 행에만 가고, 공통 이동에는 0인지 (참고)
za_r = za.clone().requires_grad_(True)
zb_r = zb.clone().requires_grad_(True)
loss_fn(za_r, zb_r, ci, cj, 1.0)[0].backward()
check(float(za_r.grad.sum(1).abs().max()) <= 1e-9 and float((za_r.grad + zb_r.grad).abs().max()) <= 1e-9,
      "gradient: 행마다 합 0(bias 방향 없음), z_a와 z_b의 gradient 합 0(공통 성분 없음)")

# ---------------- R6
print("\n== R6 짝 목록·누수 (train, Kaggle 분할)")
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
y = train.model.map(L2I).values
assert (v4["y"] == y).all() and (v4["prompt_id"] == train.prompt_id.values).all()
fold = v4["fold"]
prompts = train.prompt_id.astype(str).values
check(train.groupby(["prompt_id", "model"]).size().max() == 1, "train의 (프롬프트, 라벨)마다 지문 하나 (중복 0)")
ab, cls, kind = pair_list(np.arange(len(train)), y, prompts)
per = [int((kind == q).sum()) for q in range(len(PAIRS))]
print("  train 전체 짝 " + str(len(ab)) + "개 | 쌍별 " + ", ".join(f"{p[0]}·{p[1]} {n}" for p, n in zip(PAIRS, per)))
check(len(ab) == 1198 and per == [150, 150, 149, 149, 150, 150, 150, 150], "train 전체 짝 1,198개, 쌍별 150/150/149/149/150/150/150/150 (설계 2장)")


def valid(rows, ab, cls):
    g0, g1 = rows[ab[:, 0]], rows[ab[:, 1]]
    same_p = (prompts[g0] == prompts[g1]).all()
    lab = (y[g0] == cls[:, 0]).all() and (y[g1] == cls[:, 1]).all()
    uniq = len({(prompts[r0], c0, c1) for r0, c0, c1 in zip(g0, cls[:, 0], cls[:, 1])}) == len(ab)
    return same_p and lab and uniq, g0, g1


okv, _, _ = valid(np.arange(len(train)), ab, cls)
check(okv, "전체: 짝의 두 행이 같은 프롬프트, 라벨 = (i, j), 짝 중복 0")
tot = 0
for k in range(5):
    a_ = np.where(fold != k)[0]
    b_ = np.where(fold == k)[0]
    abk, clsk, kindk = pair_list(a_, y, prompts)
    okk, g0, g1 = valid(a_, abk, clsk)
    leak = int(np.isin(g0, b_).sum() + np.isin(g1, b_).sum())
    perk = [int((kindk == q).sum()) for q in range(len(PAIRS))]
    tot += len(abk)
    upd = 2 * math.ceil(math.ceil(len(a_) / 8) / 2)
    print(f"  fold {k}: 학습 지문 {len(a_)}개 | 학습 짝 {len(abk)}개 (쌍별 {perk}) | 짝 행 중 fold {k} 행 {leak}개 | p_ref 행 = fold 밖 {len(a_)}개 | "
          f"갱신 {upd}회(2 epoch), epoch당 짝 사용 {upd // 2 * 2 * 4}개")
    check(okk and leak == 0 and 900 <= len(abk) <= 1000 and all(115 <= n <= 121 for n in perk),
          f"fold {k}: 누수 0, 같은 프롬프트·라벨 맞음, 짝 {len(abk)}개(약 958), 쌍별 119~120 안팎")
print(f"  fold 5개 학습 짝 합 {tot} (= 전체 짝 × 4 = {len(ab) * 4}: {'예' if tot == len(ab) * 4 else '아니오'}, 짝마다 프롬프트가 한 fold에만 있으므로)")
check(tot == len(ab) * 4, "fold별 학습 짝 합 = 전체 짝 × 4")
upd_full = 2 * math.ceil(math.ceil(len(train) / 8) / 2)
print(f"  전체 학습: 갱신 {upd_full}회 (기대 338), fold 학습 갱신 {2 * math.ceil(math.ceil((fold != 0).sum() / 8) / 2)}회 (기대 270)")
check(upd_full == 338, "전체 학습 갱신 338회")
print(f"\n단위 점검 {sum(ok)}/{len(ok)} 맞음")
print("== UNIT 끝 ==" if all(ok) else "== UNIT 실패 ==")
