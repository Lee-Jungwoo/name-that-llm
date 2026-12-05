#!/usr/bin/env python3
"""공용 평가 도구: 후보 분기 로짓(npz) 하나를 기준 구성(v11 = v15의 OOF)에 넣었을 때의 표준 표를 냅니다.

가설마다 블렌드·게이트·Sinkhorn·bootstrap을 새로 쓰지 않으려고 만든 도구입니다(PROTOCOL.md 저장소 규칙, spec_v15.md 세션 등급).
계산은 analysis_v11/H4_deb_stage1_ep2/h4_eval.py(블렌드·회사 게이트·Sinkhorn·프롬프트 단위 bootstrap)와
analysis_v11/H6_gamma_nc/sim_h6.py(시나리오 표본, G2 γ(n_c) 중심화)와 같은 식입니다.

기준 구성: n-gram v8 + LoRA v9 (analysis_v10/oof_v10.npz) + DeBERTa H4 (out/v11/H4/ntl_deb_v11h4_oof.npz),
  분기별 OOF NLL 최소 온도, 블렌드 lora 0.6 / deb 0.2 / ng 0.2, 회사 게이트, 전체 OOF Sinkhorn rho 0.35.
  재현 점검(로컬 값): 블렌드 0.6342, 게이트 뒤 0.6420, 게이트 + Sinkhorn(SK) 0.6446.

쓰는 법
  # 재현 점검만
  .venv/bin/python -I -W ignore tools/eval/ntl_eval.py
  # 후보를 넷째 분기로 더하기 (몫은 lora에서 떼어 옴, 여러 몫이면 nested도 냄)
  .venv/bin/python -I -W ignore tools/eval/ntl_eval.py --cand v4=analysis_v4/oof_v4.npz:lora_oof --mode add --w 0.1,0.2 --take lora
  # 후보로 한 자리 교체
  .venv/bin/python -I -W ignore tools/eval/ntl_eval.py --cand h12=out/v14/H12/H12/oof.npz:oof --mode replace --slot lora
  # 도구 자체 점검 (v13-H1 값 재현: SK 0.6479, 고침 30 / 망침 21)
  .venv/bin/python -I -W ignore tools/eval/ntl_eval.py --selftest
  # 게이트 뒤 X 슬롯 재분배만 (v14-H22·H51 방식, 짝 점수 표) / 교체와 함께
  .venv/bin/python -I -W ignore tools/eval/ntl_eval.py --xslot h22avg=out/v14/H22/s_avg/xenc_scores_avg.parquet
  .venv/bin/python -I -W ignore tools/eval/ntl_eval.py --cand h12=out/v14/H12/H12/ntl_lora_v14h12_oof.npz --mode replace --slot lora \
      --xslot h22avg=out/v14/H22/s_avg/xenc_scores_avg.parquet
  # 판독기 앙상블 (v15-E1): LoRA 자리를 판독기 여럿의 log 확률(각자 온도) 가중 평균으로 교체. 0.1 격자 nested + 같은 가중(1/k)
  .venv/bin/python -I -W ignore tools/eval/ntl_eval.py --readers 4B=analysis_v10/oof_v10.npz:lora_logits,8B=out/v15/H3/oof.npz:oof \
      [--readers-gate mix|first] [--readers-w 0.5/0.5] [--xslot ...]

후보 npz: 로짓 배열 (2699, 18). `ids`가 있으면 기준 순서로 맞춥니다. 일부 fold만 있는 P0는 그 행만 넣거나(ids 부분집합)
  없는 행을 NaN으로 두면 됩니다. 그때는 그 fold 행에서만 Δ를 재고, 게이트 학습에는 fold 밖 행의 기준 로짓을 씁니다(근사, 출력에 표시).

출력의 "판정 입력" 줄이 판정에 쓰는 값입니다(spec_v15.md "판정"): 채택 후보 = SK Δ ≥ +0.007이고 95% 구간 아래 끝 > 0,
  묶음 후보 = 0 < SK Δ < +0.007, 기각 = SK Δ ≤ 0. 작은 묶음 경로 = 프롬프트당 3·2·1개 시나리오 평균 Δ.
다른 기계(사용자 PC)에서는 BLAS 차이로 재현 점검이 어긋날 수 있습니다. --allow-mismatch를 주면 그 기계의 기준 값으로 paired 비교합니다.
"""
import argparse
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
K = len(LABELS)
FAMILIES = {p: [i for i, l in enumerate(LABELS) if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}
GATE_ALPHA, GATE_C = dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0), 1.0
FIXED = dict(lora=0.6, deb=0.2, ng=0.2)
GATE_ORDER = ("ng", "lora", "deb")
T_GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)
SK = dict(rho=0.35, n_iter=10, damping=0.5)
SK_MIN_ROWS = 200           # 노트북: 지문 200개 이상일 때만 Sinkhorn
CLUSTER_DISTANCE = 0.9
REF = dict(blend=0.6342, gate=0.6420, sk=0.6446)   # v11 로컬 값 (EXPERIMENTS.md 실험 13-H1 부 지표 표)
ADOPT, N_PUB = 0.007, 1600  # 채택 문턱(spec_v15.md), Public 지문 수 추정(workflow_review_v14.md 3.1)
T0 = time.time()


def log(*a):
    print(*a, flush=True)


def lsm(x, t=1.0):
    x = x / t
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def wba(y, pred, w=None):
    """balanced accuracy (가중치 w가 있으면 행 가중). 가중치 합이 0인 라벨은 뺍니다."""
    w = np.ones(len(y)) if w is None else w
    sup = np.bincount(y, weights=w, minlength=K)
    hit = np.bincount(y, weights=w * (pred == y), minlength=K)
    m = sup > 0
    return float(np.mean(hit[m] / sup[m]))


def sinkhorn_balance(lp, rho=0.35, n_iter=10, damping=0.5):
    def softmax(v):
        v = v - v.max(1, keepdims=True)
        e = np.exp(v)
        return e / e.sum(1, keepdims=True)
    target = (1 - rho) * softmax(lp).mean(0) + rho / lp.shape[1]
    bias = np.zeros(lp.shape[1])
    for _ in range(n_iter):
        bias += damping * (np.log(target) - np.log(softmax(lp + bias).mean(0)))
    return lp + bias


def center_g2(lp, clusters):
    """v11 test 후처리 G2: 묶음 크기 n(2~18)마다 γ(n) = 0.5 + 0.5·(n − 2)/16 만큼 묶음 평균을 뺌 (gamma_cell.py와 같은 식)."""
    out = lp.copy()
    for c in np.unique(clusters):
        idx = np.where(clusters == c)[0]
        n = len(idx)
        if 2 <= n <= 18:
            out[idx] = lp[idx] - (0.5 + 0.5 * (n - 2) / 16) * lp[idx].mean(0)
    return out


class Base:
    """기준 OOF와 공통 계산. 한 번만 만듭니다."""

    def __init__(self):
        v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
        self.y, self.fold, self.pid = v4["y"], v4["fold"], v4["prompt_id"]
        assert list(v4["labels"]) == LABELS
        v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
        h4 = np.load(ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz", allow_pickle=True)
        assert (v10["y"] == self.y).all() and (h4["y"] == self.y).all() and (h4["ids"] == v10["ids"]).all()
        self.ids = v10["ids"]
        self.raw = dict(ng=v10["ng_logits"], lora=v10["lora_logits"], deb=h4["oof"])
        self.n = len(self.y)
        self.folds = [(np.where(self.fold != k)[0], np.where(self.fold == k)[0]) for k in range(5)]
        self.prompts = np.unique(self.pid)
        self.pidx = np.searchsorted(self.prompts, self.pid)          # 행 → 프롬프트 번호
        rng = np.random.default_rng(0)
        # 프롬프트 150개 복원 추출 1,000회 → 프롬프트별 뽑힌 횟수 (행 가중치로 씀. h4_eval의 BOOT와 같은 난수 순서)
        self.boot_counts = np.stack([np.bincount(np.searchsorted(self.prompts, rng.choice(self.prompts, len(self.prompts))),
                                                 minlength=len(self.prompts)) for _ in range(1000)])

    def best_t(self, s, rows=None):
        rows = np.arange(self.n) if rows is None else rows
        return T_GRID[int(np.argmin([-lsm(s[rows], t)[np.arange(len(rows)), self.y[rows]].mean() for t in T_GRID]))]

    def gate(self, feats, blend_lp):
        """회사 게이트 (h4_eval.gate와 같은 식). feats: 게이트 특화 LR 입력 분기들의 log 확률 목록."""
        from scipy.special import log_softmax, logsumexp
        from sklearn.linear_model import LogisticRegression
        y, out = self.y, blend_lp.copy()
        for name, cols in FAMILIES.items():
            feat = np.hstack([lp[:, cols] for lp in feats])
            spec = np.zeros((self.n, len(cols)))
            for a, b in self.folds:
                rows = a[np.isin(y[a], cols)]
                m = LogisticRegression(C=GATE_C, max_iter=3000).fit(feat[rows], np.searchsorted(cols, y[rows]))
                spec[b] = m.predict_log_proba(feat[b])
            sub = out[:, cols]
            mass = logsumexp(sub, axis=1, keepdims=True)
            al = GATE_ALPHA[name]
            out[:, cols] = np.where(np.isin(out.argmax(1), cols)[:, None],
                                    log_softmax((1 - al) * (sub - mass) + al * spec, axis=1) + mass, sub)
        return out

    def run(self, L, weights, gate_names=GATE_ORDER):
        """L: 분기 이름 → 온도 적용한 log 확률. 반환: 단계별 log 확률과 예측."""
        blend = sum(w * L[k] for k, w in weights.items() if w)
        g = self.gate([L[k] for k in gate_names], blend)
        sk = sinkhorn_balance(g, **SK)
        return dict(blend=blend.argmax(1), gate=g.argmax(1), sk=sk.argmax(1), gate_lp=g)

    def delta(self, pb, pa, rows=None):
        """BA(pb) − BA(pa), 프롬프트 단위 paired bootstrap 95% 구간, P(Δ > 0). rows를 주면 그 행에서만."""
        y = self.y
        mask = np.ones(self.n) if rows is None else np.isin(np.arange(self.n), rows).astype(float)
        d = np.array([wba(y, pb, c[self.pidx] * mask) - wba(y, pa, c[self.pidx] * mask) for c in self.boot_counts])
        return wba(y, pb, mask) - wba(y, pa, mask), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(np.mean(d > 0))


def load_cand(spec, base):
    name, _, rest = spec.partition("=")
    path, _, key = rest.partition(":")
    z = np.load(ROOT / path if not Path(path).is_absolute() else path, allow_pickle=True)
    key = key or next(k for k in ("oof", "logits", "oof_logits", "lora_logits", "deb_logits") if k in z.files)
    x = np.asarray(z[key], dtype=np.float64)
    full = np.full((base.n, K), np.nan)
    if "ids" in z.files and len(z["ids"]) == len(x):
        pos = {i: j for j, i in enumerate(base.ids)}
        idx = np.array([pos[i] for i in z["ids"]])
        full[idx] = x
        if "y" in z.files:
            assert (np.asarray(z["y"]) == base.y[idx]).all(), "후보 npz의 y가 기준과 다릅니다"
    else:
        assert x.shape == (base.n, K), f"ids가 없으면 ({base.n}, {K}) 배열이어야 합니다: {x.shape}"
        full = x
    have = ~np.isnan(full).any(1)
    fs = sorted(set(base.fold[have].tolist()))
    assert all(have[base.fold == k].all() for k in fs), "후보 로짓은 fold 단위로 다 있어야 합니다"
    return name, full, have, fs, f"{path}:{key}"


def train_text(base):
    """기준 순서(base.ids)의 train 지문."""
    import pandas as pd
    csv = next(p for p in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if p.exists())
    return pd.read_csv(csv).set_index("id").loc[base.ids].reset_index().text.astype(str).values


class XSlot:
    """게이트 뒤 X 슬롯 재분배 (v14-H22·H51 방식). 식은 analysis_v14/H22_pair_xenc/h22lib.py의 함수를 그대로 부릅니다.

    게이트 뒤 G의 1·2순위가 목표 쌍(4쌍)이고 같은 묶음에 짝 상대가 있는 슬롯(X)에서, 짝 점수 표의 c(i, j) 평균 z로
    쌍 안 log-odds만 d′ = (1 − β)·d + β·z / T_{p,k}로 바꿉니다(쌍 질량 보존, β 0.5). T_{p,k}는 그 구성의 OOF 전체 묶음에서 fold 밖으로 고릅니다.
    짝 점수 표는 V11의 G에서 필요한 순서쌍만 담고 있습니다. G가 바뀌면(교체·추가와 함께 쓸 때) 표에 없는 짝이 생깁니다.
      missing="avail" : 점수가 있는 짝 상대만 평균, 하나도 없는 슬롯은 건드리지 않음 (기본, 근사)
      missing="strict": 짝 상대의 점수가 모두 있는 슬롯만 재분배
      missing="error" : 하나라도 없으면 멈춤 (h22lib와 같은 동작)"""

    def __init__(self, base, spec, missing="avail"):
        sys.path.insert(0, str(ROOT / "analysis_v14/H22_pair_xenc"))
        sys.path.insert(0, str(ROOT / "analysis_v11/H1_assign"))
        import h22lib
        from common import fast_clusters
        self.h, self.base, self.missing = h22lib, base, missing
        self.name, _, rest = spec.partition("=")
        path, _, col = rest.partition(":")
        self.src = f"{path}:{col or 's'}"
        self.xs = h22lib.XScores.read(ROOT / path if not Path(path).is_absolute() else path, col or "s", self.name)
        assert not self.xs.missing_rev, "짝 점수 표에 반대 순서가 없는 순서쌍이 있습니다"
        self.cl18 = fast_clusters(train_text(base).tolist(), CLUSTER_DISTANCE)

    def struct(self, Gs, cl, src):
        """h22lib.partner_struct 뒤에 표에 없는 짝을 missing 규칙으로 걸러 냅니다. 돌려주는 값: 구조, 통계."""
        st, _ = self.h.partner_struct(Gs, cl, src)
        out = {}
        stat = dict(x=0, used=0, part=0, none=0, need=0, got=0)
        for n, (slots, srcs, ps) in st.items():
            cp, ks, kr, kp = self.xs.c[n], [], [], []
            for sl, si, js in zip(slots, srcs, ps):
                have = [sj for sj in js if (si, sj) in cp]
                stat["x"] += 1
                stat["need"] += len(js)
                stat["got"] += len(have)
                if len(have) < len(js):
                    if self.missing == "error":
                        raise KeyError(f"짝 점수 표에 없는 순서쌍: {n} ({si}, {[j for j in js if j not in have][0]})")
                    stat["none" if not have else "part"] += 1
                    if not have or self.missing == "strict":
                        continue
                ks.append(sl)
                kr.append(si)
                kp.append(have)
            stat["used"] += len(ks)
            out[n] = (np.array(ks, dtype=int), np.array(kr, dtype=int), kp)
        return out, stat

    def fit(self, G):
        """OOF 전체(슬롯 = 원본 행, 묶음 = train 전체 fast_clusters)에서 nested T_{p,k}와 재분배한 G′."""
        base = self.base
        st, stat = self.struct(G, self.cl18, np.arange(base.n))
        zx = self.h.zvals(st, self.xs)
        TN, _ = self.h.nested_T(zx, base.fold, base.y)
        return TN, self.h.redistribute_slots(G, zx, TN, self.h.BETA, base.fold), stat, {n: len(v[0]) for n, v in st.items()}

    def apply(self, Gs, cl, src, TN):
        """표본 하나(슬롯 점수 Gs = G[src], 표본 묶음 cl)에 재분배. T는 fit에서 정한 nested T."""
        st, stat = self.struct(Gs, cl, src)
        return self.h.redistribute_slots(Gs, self.h.zvals(st, self.xs), TN, self.h.BETA, self.base.fold[src]), stat


def small_bundle_path(base, G_a, G_b, rows_ok, R, post_b=None):
    """작은 묶음 경로: 프롬프트당 3·2·1개 표본(sim_h6.py의 m3·m2·m1, 같은 난수 규칙) → 묶음 G2 중심화 → (200행 이상이면) Sinkhorn.
    기준 G_a와 후보 G_b의 BA 차이를 시나리오마다 R번 평균. 구간은 프롬프트 가중치 bootstrap(행 표본·묶음·Sinkhorn은 그대로).
    post_b(Gs, cl, rows): 후보 쪽 슬롯 점수에 표본마다 먼저 적용할 변환(X 슬롯 재분배). 그때 G_b는 재분배 전 게이트 뒤 값입니다."""
    sys.path.insert(0, str(ROOT / "analysis_v11/H1_assign"))
    from common import fast_clusters  # noqa: E402  (노트북 topic_clusters와 같은 분할을 내는 빠른 판)
    text, y = train_text(base), base.y
    p_rows = {p: np.where((base.pid == p) & rows_ok)[0] for p in base.prompts}
    p_rows = {p: r for p, r in p_rows.items() if len(r)}
    out, store = {}, []
    for name, m in (("m3", 3), ("m2", 2), ("m1", 1)):
        ds, fx, bk = [], [], []
        for seed in range(R):
            rng = np.random.default_rng([zlib.crc32(name.encode()), seed])
            rows = np.sort(np.concatenate([rng.choice(r, min(m, len(r)), replace=False) for r in p_rows.values()]))
            cl = fast_clusters(text[rows].tolist(), CLUSTER_DISTANCE) if m > 1 else np.arange(len(rows))
            preds = []
            for gi, G in enumerate((G_a, G_b)):
                Gs = post_b(G[rows], cl, rows) if gi == 1 and post_b is not None else G[rows]
                lp = center_g2(Gs, cl)
                if len(rows) >= SK_MIN_ROWS:
                    lp = sinkhorn_balance(lp, **SK)
                preds.append(lp.argmax(1))
            pa, pb = preds
            yy = y[rows]
            ds.append(wba(yy, pb) - wba(yy, pa))
            fx.append(int(((pa != yy) & (pb == yy)).sum()))
            bk.append(int(((pa == yy) & (pb != yy)).sum()))
            store.append((name, yy, base.pidx[rows], pa, pb))
        out[name] = (float(np.mean(ds)), float(np.mean(fx)), float(np.mean(bk)), len(rows))
    boots = []
    for c in base.boot_counts:
        per = {}
        for name, yy, px, pa, pb in store:
            w = c[px].astype(float)
            per.setdefault(name, []).append(wba(yy, pb, w) - wba(yy, pa, w))
        boots.append(np.mean([np.mean(v) for v in per.values()]))
    boots = np.array(boots)
    mean = float(np.mean([v[0] for v in out.values()]))
    return out, mean, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), float(np.mean(boots > 0))


def reader_grid(k, step):
    """합 1인 step 단위 가중 전부(0 포함). 순서: 첫 판독기 몫이 큰 것부터(nested에서 같은 값이면 앞쪽을 고름)."""
    n = int(round(1 / step))
    out = []

    def rec(pre, left, m):
        if m == 1:
            out.append(tuple(pre + [left]))
            return
        for c in range(left, -1, -1):
            rec(pre + [c], left - c, m - 1)
    rec([], n, k)
    return [tuple(round(c * step, 4) for c in g) for g in out]


def wtxt(names, w):
    return " / ".join(f"{nm} {x:.2f}" for nm, x in zip(names, w))


def verdict(d, lo):
    if d >= ADOPT and lo > 0:
        return "채택 후보"
    if d > 0:
        return "묶음 후보 (잡음 안: +0.007 미만이거나 구간이 0을 포함)"
    return "기각 (SK Δ ≤ 0)"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand", help="이름=npz경로[:키]")
    ap.add_argument("--mode", choices=("add", "replace"), default="add")
    ap.add_argument("--slot", choices=("lora", "deb", "ng"), default="lora", help="replace: 바꿀 자리")
    ap.add_argument("--w", default="0.2", help="add: 후보 몫(쉼표로 여럿)")
    ap.add_argument("--take", choices=("lora", "deb", "ng"), default="lora", help="add: 몫을 떼어 올 자리")
    ap.add_argument("--gate-feat", choices=("base", "cand"), default="base",
                    help="add: 게이트 특화 LR 입력에 후보를 넣을지 (기본 base = v13-H1과 같음). replace는 항상 바꾼 분기가 들어감")
    ap.add_argument("--cand2", help="둘째 후보 이름=npz경로[:키]. 첫째 후보가 교체(--mode replace)일 때 그 구성에 넷째 분기로 더함(더하기만)")
    ap.add_argument("--w2", default="0.2", help="--cand2의 몫(쉼표로 여럿). 여럿이면 0(첫째 후보만)을 포함해 nested로 고름")
    ap.add_argument("--take2", choices=("lora", "deb", "ng"), default="lora", help="--cand2의 몫을 떼어 올 자리")
    ap.add_argument("--xslot", help="이름=짝 점수 표 parquet[:열]. 후보 구성의 게이트 뒤에 X 슬롯 재분배(v14-H22 방식)를 더함. "
                                    "--cand 없이 주면 기준 + X 슬롯만")
    ap.add_argument("--xslot-missing", choices=("avail", "strict", "error"), default="avail",
                    help="짝 점수 표에 없는 짝 상대: avail = 있는 것만 평균(기본), strict = 모두 있는 슬롯만, error = 멈춤")
    ap.add_argument("--readers", help="판독기 앙상블: 이름=npz[:키],이름=npz[:키],... (하나 이상). LoRA 자리를 판독기 log 확률(각자 OOF 온도)의 "
                                      "가중 평균(다시 정규화)으로 교체. 0.1 격자(합 1) 전부 + 같은 가중을 nested로 고름. 첫 판독기를 4B v9로 두면 격자의 (1, 0, …)이 기준")
    ap.add_argument("--readers-gate", choices=("mix", "first"), default="mix",
                    help="게이트 특화 LR 입력의 lora 자리: mix = 섞은 값(기본), first = 첫 판독기(--mode add --gate-feat base와 같은 식)")
    ap.add_argument("--readers-w", help="가중 하나만 고정해서 잼, 예: 0.5/0.5 (격자 대신)")
    ap.add_argument("--readers-step", type=float, default=0.1, help="격자 단위 (기본 0.1)")
    ap.add_argument("--save", help="판정에 쓰는 구성의 SK 예측을 npz로 저장(sk, sk_base, y, ids, label). 구성끼리 paired 비교할 때 씀")
    ap.add_argument("--no-path", action="store_true", help="작은 묶음 경로를 계산하지 않음")
    ap.add_argument("--R", type=int, default=20, help="작은 묶음 경로 시나리오별 반복 수")
    ap.add_argument("--allow-mismatch", action="store_true", help="재현 점검이 어긋나도 계속 (다른 기계의 paired 비교)")
    ap.add_argument("--selftest", action="store_true", help="v13-H1(v4 4B LoRA 0.2 더하기) 값이 나오는지 확인")
    a = ap.parse_args(argv)
    if a.selftest:
        a.cand, a.mode, a.w, a.take, a.gate_feat = "v4_4B=analysis_v4/oof_v4.npz:lora_oof", "add", "0.2", "lora", "base"

    B = Base()
    y = B.y
    T = {k: B.best_t(v) for k, v in B.raw.items()}
    L = {k: lsm(v, T[k]) for k, v in B.raw.items()}
    r0 = B.run(L, FIXED)
    got = dict(blend=wba(y, r0["blend"]), gate=wba(y, r0["gate"]), sk=wba(y, r0["sk"]))
    log("== 1. 기준 재현 점검 (v11 로컬 값, 허용 ±0.0005)")
    log("  단독 OOF BA: " + ", ".join(f"{k} {wba(y, B.raw[k].argmax(1)):.4f} (온도 {T[k]})" for k in GATE_ORDER))
    ok = True
    for k, lab in (("blend", "블렌드"), ("gate", "게이트 뒤"), ("sk", "게이트 + Sinkhorn(SK)")):
        hit = abs(got[k] - REF[k]) <= 0.0005
        ok &= hit
        log(f"  {lab}: {got[k]:.4f} (기대 {REF[k]}) {'맞음' if hit else '틀림'}")
    if not ok and not a.allow_mismatch:
        log("### NTL_EVAL 실패: 기준 재현이 어긋남 (다른 기계면 --allow-mismatch)")
        return 3
    if not ok:
        log("  ※ 재현이 어긋났지만 --allow-mismatch라 이 기계의 기준 값으로 paired 비교합니다. 판정 보고에 이 줄을 함께 적으세요.")
    if not a.cand and not a.xslot and not a.readers:
        log(f"### NTL_EVAL 끝 (재현 점검만) [{time.time() - T0:.0f}초]")
        return 0
    X = XSlot(B, a.xslot, a.xslot_missing) if a.xslot else None

    def with_xslot(r, lab):
        """구성 r의 게이트 뒤에 X 슬롯 재분배를 더합니다(블렌드는 그대로). 재분배 전 G는 gate_lp_pre에 남깁니다(작은 묶음 경로용)."""
        if X is None:
            return r, lab
        TN, G2, st, nx = X.fit(r["gate_lp"])
        r = dict(r, gate=G2.argmax(1), sk=sinkhorn_balance(G2, **SK).argmax(1), gate_lp=G2, gate_lp_pre=r["gate_lp"], xslot_T=TN)
        log(f"  [X 슬롯 '{X.name}' ({X.src}), 없는 짝 규칙 {X.missing}] 재분배한 슬롯 {st['used']} / X {st['x']} ("
            + ", ".join(f"{k} {v}" for k, v in nx.items()) + f") | 필요한 순서쌍 {st['need']}개 중 표에 있는 것 {st['got']}개"
            + f" | 짝 상대 일부만 있는 슬롯 {st['part']}, 하나도 없는 슬롯 {st['none']}"
            + ("" if st["got"] == st["need"] else "  ※ 표에 없는 짝이 있어 근사입니다(정확한 값은 교차 인코더 순전파 필요)"))
        log("    T_(p,k) nested: " + ", ".join(f"{k} {v}" for k, v in TN.items()))
        return r, lab + f" + X 슬롯 {X.name}"

    if a.readers:  # 판독기 앙상블 (v15-E1)
        assert not a.cand and not a.cand2, "--readers는 --cand·--cand2와 같이 쓰지 않습니다"
        RD = []
        for s in [s for s in a.readers.split(",") if s]:
            nm, raw, hv, _, src = load_cand(s, B)
            assert hv.all(), f"판독기 '{nm}'는 모든 fold의 로짓이 있어야 합니다"
            tr_ = B.best_t(raw)
            # 기준 LoRA와 같은 로짓(4B v9)이면 기준 계산을 그대로 씀(기준은 float32로 저장돼 float64로 다시 계산하면 끝자리가 다름). 나머지는 --cand와 같은 float64
            same = np.array_equal(raw, B.raw["lora"].astype(np.float64))
            RD.append((nm, L["lora"] if same else lsm(raw, tr_), raw.argmax(1), T["lora"] if same else tr_, src + (" = 기준 lora" if same else "")))
        rnames = [r[0] for r in RD]
        name, have, cfolds, partial, rows = "+".join(rnames), np.ones(B.n, bool), [0, 1, 2, 3, 4], False, np.arange(B.n)
        log(f"\n== 2. 판독기 앙상블 {len(RD)}개: LoRA 자리를 판독기 log 확률(각자 OOF 온도)의 가중 평균(다시 정규화)으로 교체, "
            f"게이트 특화 LR 입력의 lora 자리 = {'섞은 값' if a.readers_gate == 'mix' else '첫 판독기 ' + rnames[0]} ({a.readers_gate})")
        wrong = r0["sk"] != y
        pl = B.raw["lora"].argmax(1)
        for nm, _, pi, tr_, src in RD:
            log(f"  판독기 '{nm}' ({src}) | 단독 BA {wba(y, pi):.4f} (온도 {tr_}) | fold별 " + " / ".join(f"{wba(y[b], pi[b]):.4f}" for _, b in B.folds)
                + f" | vs 기준 lora 1순위 다름 {(pi != pl).mean():.4f} | 기준 SK 오답 {int(wrong.sum())}개 중 맞힌 수 {int((pi[wrong] == y[wrong]).sum())}")
        for i in range(len(RD)):
            for j in range(i + 1, len(RD)):
                pi, pj = RD[i][2], RD[j][2]
                log(f"  {RD[i][0]} vs {RD[j][0]}: 1순위 다름 {(pi != pj).mean():.4f} | 둘 다 틀림 {((pi != y) & (pj != y)).mean():.4f}")
    elif not a.cand:
        name, have, cfolds, partial, rows = X.name, np.ones(B.n, bool), [0, 1, 2, 3, 4], False, np.arange(B.n)
        log(f"\n== 2. 후보 없음: 기준 구성의 게이트 뒤에 X 슬롯 재분배만 더합니다")
    else:
        name, cand, have, cfolds, src = load_cand(a.cand, B)
        rows = np.where(have)[0]
        partial = len(cfolds) < 5
        tc = B.best_t(cand, rows)
        Lc = np.where(have[:, None], lsm(np.nan_to_num(cand), tc), 0.0)
        pc = np.nan_to_num(cand, nan=-np.inf).argmax(1)
        log(f"\n== 2. 후보 '{name}' ({src}) | 행 {len(rows)} / {B.n}, fold {cfolds}" + (" ← 일부 fold만: Δ는 그 행에서만, 게이트 학습은 fold 밖 기준 로짓(근사)" if partial else ""))
        log(f"  단독 BA {wba(y[rows], pc[rows]):.4f} (온도 {tc}) | fold별 " + " / ".join(f"{wba(y[b], pc[b]):.4f}" for k, (_, b) in enumerate(B.folds) if k in cfolds))
        for k in GATE_ORDER:
            pk = B.raw[k].argmax(1)
            log(f"  vs {k:4s}: 1순위 다름 {(pk[rows] != pc[rows]).mean():.4f} | 둘 다 틀림 {((pk[rows] != y[rows]) & (pc[rows] != y[rows])).mean():.4f} | {k} 단독 BA(같은 행) {wba(y[rows], pk[rows]):.4f}")
        wrong = (r0["sk"] != y) & have
        nfix = int((pc[wrong] == y[wrong]).sum())
        log(f"  기준 SK 오답 {int(wrong.sum())}개 중 후보 단독이 맞힌 수 {nfix} (±{math.sqrt(max(nfix, 1)):.0f}, 개수 기준은 이 안의 차이면 미결)")

    if a.cand2:  # 둘째 후보: 첫째 후보(교체) 구성에 넷째 분기로 더함
        assert a.cand and a.mode == "replace" and not partial, "--cand2는 --cand ... --mode replace (모든 fold)와 함께 씁니다"
        name2, cand2, have2, cfolds2, src2 = load_cand(a.cand2, B)
        assert have2.all(), "--cand2는 모든 fold의 로짓이 있어야 합니다"
        tc2 = B.best_t(cand2)
        Lc2, pc2 = lsm(cand2, tc2), cand2.argmax(1)
        log(f"  둘째 후보 '{name2}' ({src2}) | 단독 BA {wba(y, pc2):.4f} (온도 {tc2}) | fold별 " + " / ".join(f"{wba(y[b], pc2[b]):.4f}" for _, b in B.folds)
            + f" | 첫째 후보와 1순위 다름 {(pc2 != pc).mean():.4f}, 둘 다 틀림 {((pc2 != y) & (pc != y)).mean():.4f}")

    def config(w):
        Lx = dict(L)
        if a.readers:
            nz = [(wi, r_[1]) for wi, r_ in zip(w, RD) if wi]
            # 판독기 하나만 몫 1이면 그 log 확률 그대로(다시 정규화하면 부동소수 차이로 작은 묶음 표본의 동점이 갈릴 수 있음)
            Lx["lora"] = nz[0][1] if len(nz) == 1 and nz[0][0] == 1 else lsm(sum(wi * Li for wi, Li in nz))
            lab = "판독기 " + wtxt(rnames, w)
            if a.readers_gate == "first":
                Lx["rgate"] = RD[0][1]
                return with_xslot(B.run(Lx, FIXED, ("ng", "rgate", "deb")), lab + f" (게이트 입력 first {rnames[0]})")
            return with_xslot(B.run(Lx, FIXED), lab)
        if not a.cand:
            return with_xslot(dict(r0), "기준")
        if a.mode == "replace":
            Lx[a.slot] = np.where(have[:, None], Lc, L[a.slot])
            lab = f"교체 {a.slot} ← {name}"
            if not a.cand2 or not w:
                return with_xslot(B.run(Lx, FIXED), lab)
            Lx["cand"] = Lc2
            wt = dict(FIXED)
            wt[a.take2] = round(wt[a.take2] - w, 4)
            wt["cand"] = w
            assert wt[a.take2] >= 0, f"--take2 {a.take2}의 몫 {FIXED[a.take2]}보다 큰 w"
            gn = GATE_ORDER + ("cand",) if a.gate_feat == "cand" else GATE_ORDER
            return with_xslot(B.run(Lx, wt, gn), lab + f" + 추가 {name2} w {w} ({a.take2} {FIXED[a.take2]} → {wt[a.take2]}, 게이트 입력 {a.gate_feat})")
        Lx["cand"] = Lc
        wt = dict(FIXED)
        wt[a.take] = round(wt[a.take] - w, 4)
        wt["cand"] = w
        assert wt[a.take] >= 0, f"--take {a.take}의 몫 {FIXED[a.take]}보다 큰 w"
        if partial:  # 후보가 없는 행은 기준 블렌드 그대로
            Lx["cand"] = np.where(have[:, None], Lc, L[a.take])
        gn = GATE_ORDER + ("cand",) if a.gate_feat == "cand" else GATE_ORDER
        return with_xslot(B.run(Lx, wt, gn), f"추가 {name} w {w} ({a.take} {FIXED[a.take]} → {wt[a.take]}, 게이트 입력 {a.gate_feat})")

    ws = [float(x) for x in a.w.split(",")] if a.cand and a.mode == "add" else [None]
    if a.cand2:
        ws = [0.0] + [float(x) for x in a.w2.split(",")]  # 몫 0 = 첫째 후보만
    w_eq = None
    if a.readers:
        if a.readers_w:
            ws = [tuple(float(x) for x in a.readers_w.split("/"))]
            assert len(ws[0]) == len(RD) and abs(sum(ws[0]) - 1) < 1e-6, "--readers-w는 판독기 수만큼, 합 1"
        else:
            ws = reader_grid(len(RD), a.readers_step)
            w_eq = tuple([1 / len(RD)] * len(RD))
            hit = [g for g in ws if np.allclose(g, w_eq)]
            if hit:
                w_eq = hit[0]
            else:
                ws.append(w_eq)
            log(f"\n  가중 후보 {len(ws)}개 (단위 {a.readers_step} 격자 합 1, 0 포함" + (", 같은 가중 1/k 따로 더함" if not hit else ", 같은 가중은 격자 안") + ")")
    compact = bool(a.readers) and len(ws) > 1
    res, judge = {}, None
    log(f"\n== 3. 블렌드에 넣었을 때 (Δ = 후보 구성 − 기준, 프롬프트 150개 paired bootstrap 1,000회" + (f", fold {cfolds} 행만" if partial else "") + ")")
    ev = rows if partial else None
    for w in ws:
        r, lab = config(w)
        res[w] = r
        if not compact:
            log(f"  [{lab}]")
        for k, kl in (() if compact else (("blend", "블렌드"), ("gate", "게이트 뒤"), ("sk", "게이트 + Sinkhorn(SK)"))):
            d, lo, hi, p = B.delta(r[k], r0[k], ev)
            m = have if partial else np.ones(B.n, bool)
            log(f"    {kl:18s} {wba(y[m], r[k][m]):.4f} (기준 {wba(y[m], r0[k][m]):.4f}) Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f}"
                + (" | Δ>0 fold " + f"{sum(wba(y[b], r[k][b]) > wba(y[b], r0[k][b]) for i, (_, b) in enumerate(B.folds) if i in cfolds)}/{len(cfolds)}" if k == "sk" else ""))
        pa, pb = r0["sk"][rows], r["sk"][rows]
        fix, brk = int(((pa != y[rows]) & (pb == y[rows])).sum()), int(((pa == y[rows]) & (pb != y[rows])).sum())
        f = (fix + brk) / len(rows)
        d, lo, hi, p = B.delta(r["sk"], r0["sk"], ev)
        sd_oof, sd_lb = math.sqrt(f / len(rows)), math.sqrt(f / N_PUB)
        if compact:
            log(f"  [{lab}] SK {wba(y, r['sk']):.4f} Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P {p:.3f} | 게이트 뒤 {wba(y, r['gate']):.4f} | 고침 {fix} / 망침 {brk} | f {f:.4f}"
                + f" | Δ>0 fold {sum(wba(y[b], r['sk'][b]) > wba(y[b], r0['sk'][b]) for _, b in B.folds)}/5")
        else:
            log(f"    SK 예측이 다른 지문 {int((pa != pb).sum())}개 | 고침 {fix} / 망침 {brk} | f {f:.4f} | OOF 차이의 SD {sd_oof:.4f} "
                f"(가릴 수 있는 최소 이득 {2.49 * sd_oof:+.4f}) | LB 차이의 예상 SD {sd_lb:.4f} (Public {N_PUB}행 추정, 채택 띠 ≥ {2 * sd_lb:+.4f})")
        if a.readers:
            res.setdefault("_stat", {})[w] = (d, lo, hi, p, fix, brk, f, sd_lb, lab)
        if judge is None or d > judge[1]:
            judge = (lab, d, lo, hi, p, fix, brk, f, sd_lb, r)
    if ((a.cand and a.mode == "add") or a.cand2 or compact) and len(ws) > 1 and not partial:
        if a.cand2 or compact:  # 판독기 격자는 첫 판독기 1.0(4B v9면 기준과 같은 구성)을 이미 포함
            cands = [(w, res[w]) for w in ws]  # 몫 0 = 첫째 후보만(교체 [+ X 슬롯])
        elif X is not None:
            log("  [몫 0: 기준 + X 슬롯]")
            cands = [(0.0, with_xslot(dict(r0), "기준")[0])] + [(w, res[w]) for w in ws]
        else:
            cands = [(0.0, r0)] + [(w, res[w]) for w in ws]
        gk = "gate_lp_pre" if X is not None else "gate_lp"  # 작은 묶음 경로용: fold k의 행에는 그 fold가 고른 몫의 게이트 뒤 G(X 슬롯이면 재분배 전 G와 T_{p,k})
        nested, picks, Gn, Tn = r0["sk"].copy(), [], np.zeros_like(r0["gate_lp"]), {}
        for k, (tr, te) in enumerate(B.folds):
            w, r = max(cands, key=lambda c: wba(y[tr], c[1]["sk"][tr]))
            nested[te] = r["sk"][te]
            Gn[te] = r[gk][te]
            for pn, tl in r.get("xslot_T", {}).items():
                Tn.setdefault(pn, [None] * len(B.folds))[k] = tl[k]
            picks.append(w)
        d, lo, hi, p = B.delta(nested, r0["sk"])
        nf = sum(wba(y[b], nested[b]) > wba(y[b], r0["sk"][b]) for _, b in B.folds)
        if compact:
            log(f"\n  [nested: fold 밖 SK로 판독기 가중을 고름 (격자 {len(ws)}개)] SK {wba(y, nested):.4f} Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | Δ>0 fold {nf}/{len(B.folds)}")
            for k, (tr, te) in enumerate(B.folds):
                log(f"    fold {k}: 고른 가중 {wtxt(rnames, picks[k])} | fold 밖 SK {wba(y[tr], res[picks[k]]['sk'][tr]):.4f} (기준 {wba(y[tr], r0['sk'][tr]):.4f})"
                    + f" | fold 안 SK {wba(y[te], nested[te]):.4f} (기준 {wba(y[te], r0['sk'][te]):.4f})")
            log("    ※ 가중을 여럿 본 경우 판정에는 이 nested 값을 씁니다(가장 좋은 가중의 Δ는 고르기 편향이 있음).")
        else:
            log(f"  [nested: fold 밖 SK로 몫을 고름 (0 포함)] SK {wba(y, nested):.4f} Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | 고른 몫 {picks} | Δ>0 fold {nf}/{len(B.folds)}")
            log("    ※ 몫을 여럿 본 경우 판정에는 이 nested 값을 씁니다(가장 좋은 몫의 Δ는 고르기 편향이 있음).")
        res["nested"] = dict(sk=nested)
        judge = (f"nested 판독기 가중 ({name}, 게이트 입력 {a.readers_gate}" + (f", X 슬롯 {X.name}" if X is not None else "") + ")" if compact else
                 "nested 몫" + (f" (교체 {a.slot} ← {name} + 추가 {name2}" + (f" + X 슬롯 {X.name}" if X is not None else "") + ")" if a.cand2 else ""),
                 d, lo, hi, p, int(((r0["sk"] != y) & (nested == y)).sum()), int(((r0["sk"] == y) & (nested != y)).sum()),
                 float(((r0["sk"] == y) != (nested == y)).mean()), None, dict({gk: Gn, "gate_lp": Gn}, **({"xslot_T": Tn} if X is not None else {})))

    eqs = None
    if compact:  # 판독기: OOF 전체 최고 가중(고르기 편향 있음)과 같은 가중 고정
        st = res["_stat"]
        wb = max(ws, key=lambda w: (wba(y, res[w]["sk"]), -ws.index(w)))  # 같으면 앞쪽(첫 판독기 몫이 큰 쪽)
        db = st[wb]
        log(f"  [OOF 전체 SK 최고 가중 (고르기 편향 있음, 참고)] {wtxt(rnames, wb)} | SK {wba(y, res[wb]['sk']):.4f} Δ {db[0]:+.4f} [{db[1]:+.4f}, {db[2]:+.4f}] | 고침 {db[4]} / 망침 {db[5]}")
        if w_eq is not None:
            eqs = st[w_eq]
            ne = sum(wba(y[b], res[w_eq]["sk"][b]) > wba(y[b], r0["sk"][b]) for _, b in B.folds)
            log(f"  [같은 가중 고정 1/{len(RD)}] {wtxt(rnames, w_eq)} | SK {wba(y, res[w_eq]['sk']):.4f} Δ {eqs[0]:+.4f} [{eqs[1]:+.4f}, {eqs[2]:+.4f}] P(Δ>0) {eqs[3]:.3f}"
                + f" | 고침 {eqs[4]} / 망침 {eqs[5]} | f {eqs[6]:.4f} | Δ>0 fold {ne}/5")
    lab, d, lo, hi, p, fix, brk, f, sd_lb, rbest = judge
    if a.save:
        sk_j = res["nested"]["sk"] if "nested" in res else rbest["sk"]
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        if eqs is not None:
            np.savez(a.save, sk=sk_j, sk_base=r0["sk"], y=y, ids=B.ids, label=lab, sk_eq=res[w_eq]["sk"])
        else:
            np.savez(a.save, sk=sk_j, sk_base=r0["sk"], y=y, ids=B.ids, label=lab)
        log(f"  저장: {a.save} (판정 구성 '{lab}'의 SK 예측, 기준과 다른 지문 {int((sk_j != r0['sk']).sum())}개)")
    path_txt = "계산 안 함"
    if not a.no_path and rbest is not None:
        if lab.startswith("nested"):
            log("\n  (아래 작은 묶음 경로는 nested 값입니다: fold마다 그 fold가 고른 몫의 게이트 뒤 G를 씁니다.)")
        log(f"\n== 4. 작은 묶음 경로 (프롬프트당 3·2·1개, 게이트 뒤 → " + ("표본 묶음에서 X 슬롯 재분배 → " if X is not None else "")
            + f"G2 중심화 → Sinkhorn, 시나리오별 R = {a.R}) [{time.time() - T0:.0f}초]")
        post, pstat = None, dict(x=0, used=0, need=0, got=0)
        if X is not None:  # 표본마다 그 표본의 묶음에서 짝 상대를 다시 정합니다(sim_h22.py와 같은 순서). T는 OOF 전체에서 정한 nested T
            def post(Gs, cl, rws):
                out, st = X.apply(Gs, cl, rws, rbest["xslot_T"])
                for k in pstat:
                    pstat[k] += st[k]
                return out
        per, mean, plo, phi, pp = small_bundle_path(B, r0["gate_lp"], rbest.get("gate_lp_pre", rbest["gate_lp"]), have, a.R, post)
        if X is not None:
            log(f"  X 슬롯(표본 {3 * a.R}개 합): 재분배한 슬롯 {pstat['used']} / X {pstat['x']} | 필요한 순서쌍 {pstat['need']}개 중 표에 있는 것 {pstat['got']}개"
                + " | m1은 지문마다 한 묶음이라 X 슬롯이 없습니다")
        for s, (dm, fx, bk, n) in per.items():
            log(f"  {s}: 평균 Δ {dm:+.4f} | 반복 평균 고침 {fx:.1f} / 망침 {bk:.1f} | 표본 {n}행")
        log(f"  작은 묶음 경로 Δ (세 시나리오 평균) {mean:+.4f} [{plo:+.4f}, {phi:+.4f}] P(Δ>0) {pp:.3f}")
        path_txt = f"{mean:+.4f} [{plo:+.4f}, {phi:+.4f}] P {pp:.3f}"
    eq_path = "계산 안 함"
    if eqs is not None and not a.no_path:
        req = res[w_eq]
        log(f"\n== 4b. 작은 묶음 경로: 같은 가중 고정 {wtxt(rnames, w_eq)} [{time.time() - T0:.0f}초]")
        post = None
        if X is not None:
            def post(Gs, cl, rws):
                return X.apply(Gs, cl, rws, req["xslot_T"])[0]
        per, mean, plo, phi, pp = small_bundle_path(B, r0["gate_lp"], req.get("gate_lp_pre", req["gate_lp"]), have, a.R, post)
        for s, (dm, fx, bk, n) in per.items():
            log(f"  {s}: 평균 Δ {dm:+.4f} | 반복 평균 고침 {fx:.1f} / 망침 {bk:.1f} | 표본 {n}행")
        log(f"  작은 묶음 경로 Δ (세 시나리오 평균) {mean:+.4f} [{plo:+.4f}, {phi:+.4f}] P(Δ>0) {pp:.3f}")
        eq_path = f"{mean:+.4f} [{plo:+.4f}, {phi:+.4f}] P {pp:.3f}"
    log("\n== 판정 입력 (판정은 S1, 기준은 spec_v15.md '판정')")
    log(f"  구성: {lab}" + (f" | fold {cfolds} 행만(P0)" if partial else ""))
    log(f"  SK Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | 고침 {fix} / 망침 {brk} | f {f:.4f}")
    log(f"  작은 묶음 경로 Δ: {path_txt}")
    log(f"  규칙 적용: {verdict(d, lo)}" + (" (일부 fold P0라 참고)" if partial else ""))
    if compact:
        log(f"  고른 가중(fold 0~4): " + " | ".join(wtxt(rnames, w) for w in picks))
    if eqs is not None:
        log(f"  같은 가중 고정 1/{len(RD)}: SK Δ {eqs[0]:+.4f} [{eqs[1]:+.4f}, {eqs[2]:+.4f}] P(Δ>0) {eqs[3]:.3f} | 고침 {eqs[4]} / 망침 {eqs[5]} | f {eqs[6]:.4f}"
            + f" | 작은 묶음 경로 Δ: {eq_path} | 규칙 적용: {verdict(eqs[0], eqs[1])}")

    if a.selftest:
        r = res[0.2]
        chk = [("SK", wba(y, r["sk"]), 0.6479, 0.0005), ("게이트 뒤", wba(y, r["gate"]), 0.6446, 0.0005), ("블렌드", wba(y, r["blend"]), 0.6375, 0.0005),
               ("고침", fix, 30, 0), ("망침", brk, 21, 0), ("P(Δ>0)", p, 0.896, 0.02), ("구간 아래", lo, -0.0022, 0.0006), ("구간 위", hi, 0.0089, 0.0006)]
        log("\n== selftest: v13-H1 값 재현 (EXPERIMENTS.md 실험 13-H1 부 지표 표)")
        bad = 0
        for nm, v, ref, tol in chk:
            hit = abs(v - ref) <= tol
            bad += not hit
            log(f"  {nm}: {v:.4f} (기대 {ref}) {'맞음' if hit else '틀림'}")
        if bad:
            log("### NTL_EVAL 실패: selftest")
            return 4
    log(f"### NTL_EVAL 끝 [{time.time() - T0:.0f}초]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
