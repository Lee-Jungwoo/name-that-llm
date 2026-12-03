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


def small_bundle_path(base, G_a, G_b, rows_ok, R):
    """작은 묶음 경로: 프롬프트당 3·2·1개 표본(sim_h6.py의 m3·m2·m1, 같은 난수 규칙) → 묶음 G2 중심화 → (200행 이상이면) Sinkhorn.
    기준 G_a와 후보 G_b의 BA 차이를 시나리오마다 R번 평균. 구간은 프롬프트 가중치 bootstrap(행 표본·묶음·Sinkhorn은 그대로)."""
    import pandas as pd
    sys.path.insert(0, str(ROOT / "analysis_v11/H1_assign"))
    from common import fast_clusters  # noqa: E402  (노트북 topic_clusters와 같은 분할을 내는 빠른 판)
    csv = next(p for p in (ROOT / "data/train.csv", ROOT / "data/name-that-llm/train.csv") if p.exists())
    train = pd.read_csv(csv).set_index("id").loc[base.ids].reset_index()
    text, y = train.text.astype(str).values, base.y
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
            for G in (G_a, G_b):
                lp = center_g2(G[rows], cl)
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
    if not a.cand:
        log(f"### NTL_EVAL 끝 (재현 점검만) [{time.time() - T0:.0f}초]")
        return 0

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

    def config(w):
        Lx = dict(L)
        if a.mode == "replace":
            Lx[a.slot] = np.where(have[:, None], Lc, L[a.slot])
            return B.run(Lx, FIXED), f"교체 {a.slot} ← {name}"
        Lx["cand"] = Lc
        wt = dict(FIXED)
        wt[a.take] = round(wt[a.take] - w, 4)
        wt["cand"] = w
        assert wt[a.take] >= 0, f"--take {a.take}의 몫 {FIXED[a.take]}보다 큰 w"
        if partial:  # 후보가 없는 행은 기준 블렌드 그대로
            Lx["cand"] = np.where(have[:, None], Lc, L[a.take])
        gn = GATE_ORDER + ("cand",) if a.gate_feat == "cand" else GATE_ORDER
        return B.run(Lx, wt, gn), f"추가 {name} w {w} ({a.take} {FIXED[a.take]} → {wt[a.take]}, 게이트 입력 {a.gate_feat})"

    ws = [float(x) for x in a.w.split(",")] if a.mode == "add" else [None]
    res, judge = {}, None
    log(f"\n== 3. 블렌드에 넣었을 때 (Δ = 후보 구성 − 기준, 프롬프트 150개 paired bootstrap 1,000회" + (f", fold {cfolds} 행만" if partial else "") + ")")
    ev = rows if partial else None
    for w in ws:
        r, lab = config(w)
        res[w] = r
        log(f"  [{lab}]")
        for k, kl in (("blend", "블렌드"), ("gate", "게이트 뒤"), ("sk", "게이트 + Sinkhorn(SK)")):
            d, lo, hi, p = B.delta(r[k], r0[k], ev)
            m = have if partial else np.ones(B.n, bool)
            log(f"    {kl:18s} {wba(y[m], r[k][m]):.4f} (기준 {wba(y[m], r0[k][m]):.4f}) Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f}"
                + (" | Δ>0 fold " + f"{sum(wba(y[b], r[k][b]) > wba(y[b], r0[k][b]) for i, (_, b) in enumerate(B.folds) if i in cfolds)}/{len(cfolds)}" if k == "sk" else ""))
        pa, pb = r0["sk"][rows], r["sk"][rows]
        fix, brk = int(((pa != y[rows]) & (pb == y[rows])).sum()), int(((pa == y[rows]) & (pb != y[rows])).sum())
        f = (fix + brk) / len(rows)
        d, lo, hi, p = B.delta(r["sk"], r0["sk"], ev)
        sd_oof, sd_lb = math.sqrt(f / len(rows)), math.sqrt(f / N_PUB)
        log(f"    SK 예측이 다른 지문 {int((pa != pb).sum())}개 | 고침 {fix} / 망침 {brk} | f {f:.4f} | OOF 차이의 SD {sd_oof:.4f} "
            f"(가릴 수 있는 최소 이득 {2.49 * sd_oof:+.4f}) | LB 차이의 예상 SD {sd_lb:.4f} (Public {N_PUB}행 추정, 채택 띠 ≥ {2 * sd_lb:+.4f})")
        if judge is None or d > judge[1]:
            judge = (lab, d, lo, hi, p, fix, brk, f, sd_lb, r)
    if a.mode == "add" and len(ws) > 1 and not partial:
        cands = [(0.0, r0)] + [(w, res[w]) for w in ws]
        nested, picks = r0["sk"].copy(), []
        for tr, te in B.folds:
            w, r = max(cands, key=lambda c: wba(y[tr], c[1]["sk"][tr]))
            nested[te] = r["sk"][te]
            picks.append(w)
        d, lo, hi, p = B.delta(nested, r0["sk"])
        log(f"  [nested: fold 밖 SK로 몫을 고름 (0 포함)] SK {wba(y, nested):.4f} Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | 고른 몫 {picks}")
        log("    ※ 몫을 여럿 본 경우 판정에는 이 nested 값을 씁니다(가장 좋은 몫의 Δ는 고르기 편향이 있음).")
        judge = ("nested 몫", d, lo, hi, p, int(((r0["sk"] != y) & (nested == y)).sum()), int(((r0["sk"] == y) & (nested != y)).sum()),
                 float(((r0["sk"] == y) != (nested == y)).mean()), None, None)

    lab, d, lo, hi, p, fix, brk, f, sd_lb, rbest = judge
    path_txt = "계산 안 함"
    if not a.no_path and rbest is not None:
        log(f"\n== 4. 작은 묶음 경로 (프롬프트당 3·2·1개, 게이트 뒤 → G2 중심화 → Sinkhorn, 시나리오별 R = {a.R}) [{time.time() - T0:.0f}초]")
        per, mean, plo, phi, pp = small_bundle_path(B, r0["gate_lp"], rbest["gate_lp"], have, a.R)
        for s, (dm, fx, bk, n) in per.items():
            log(f"  {s}: 평균 Δ {dm:+.4f} | 반복 평균 고침 {fx:.1f} / 망침 {bk:.1f} | 표본 {n}행")
        log(f"  작은 묶음 경로 Δ (세 시나리오 평균) {mean:+.4f} [{plo:+.4f}, {phi:+.4f}] P(Δ>0) {pp:.3f}")
        path_txt = f"{mean:+.4f} [{plo:+.4f}, {phi:+.4f}] P {pp:.3f}"
    log("\n== 판정 입력 (판정은 S1, 기준은 spec_v15.md '판정')")
    log(f"  구성: {lab}" + (f" | fold {cfolds} 행만(P0)" if partial else ""))
    log(f"  SK Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | 고침 {fix} / 망침 {brk} | f {f:.4f}")
    log(f"  작은 묶음 경로 Δ: {path_txt}")
    log(f"  규칙 적용: {verdict(d, lo)}" + (" (일부 fold P0라 참고)" if partial else ""))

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
