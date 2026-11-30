"""실험 12-H2 평가 (CPU, 재학습 없음): v11 BASE(블렌드 -> 회사 게이트) 뒤에 GPT 5-way 헤드를 조건부로 섞는 라우팅. 설계 4·5·7장.
(analysis_v11/H4_deb_stage1_ep2/h4_eval.py를 복사해 고침. 블렌드·게이트·Sinkhorn·M3·bootstrap 계산은 그대로)

  - BASE = v11: n-gram v8·LoRA v9 = analysis_v10/oof_v10.npz의 ng_logits·lora_logits, DeBERTa = out/v11/H4/ntl_deb_v11h4_oof.npz,
    블렌드 lora 0.6 / deb 0.2 / ng 0.2(분기별 OOF NLL 최소 온도), 회사 게이트(C 1, gate_alpha gpt 0.75 / gemini 0.25 / claude 0.5 / glm 1.0).
    재현 점검: M0 0.5972, M1 0.6342, M2 0.6420, 게이트 + Sinkhorn 0.6446 (허용 ±0.0005, h4_eval.log H4 줄).
  - 헤드: H2 out/v12/H2/ntl_deb_v12h2_oof.npz, S43 out/v12/H2/s43/ntl_deb_v12h2s43_oof.npz, C1 out/v12/H2/c1/ntl_deb_v12h2c1_oof.npz
    (키 oof [2,699 x 5], ids, y, fold, cols).
  - 라우팅(설계 4장, 고정): g = 게이트 뒤 점수, R = {i : argmax g[i] ∈ GPT}, q_h = softmax(h / T_h)(T_h = 정답 GPT 750행 5-way NLL 최소,
    격자 best_t와 같음), q_g = softmax(g[i, G]), q_new = (1 - β) q_g + β q_h (β 0.5), R의 GPT 5열 = log q_new + logsumexp(g[i, G]).
    다른 13열과 R 밖의 행은 그대로. 판정 지표 M2R = 라우팅 뒤 OOF BA, Δ = M2R - M2(BASE).
  - 판정 입력: Δ [95% 구간] P(Δ>0)(프롬프트 150개 paired bootstrap 1,000회 rng seed 0, h4_eval.py BOOT와 같음), fold 부호(Δ_fold > 0인 fold 수),
    다른 회사 recall 평균 변화(GPT가 아닌 13라벨 recall 변화의 평균), Δ(S43).
  - 참고(판정 안 함): 라우팅 뒤 + Sinkhorn(ρ 0.35), M3(라우팅 뒤 + 점수 중심화 0.5), β 0.25/0.75/1.0, nested β, 로그 공간 혼합,
    질량 기준 라우팅(m_i = Σ_G exp(g) ≥ 0.5), 모든 행 라우팅, C1. H6 시뮬레이션 줄은 생략합니다(설계 5장 "어려우면 생략").
  - 진단(설계 7장), 학습 곡선(deb_curve_v12h2*.csv), Colab 로그의 0스텝 점검 줄.
사용: .venv/bin/python -I -W ignore analysis_v12/H2_gpt_head/h2_eval.py [--selftest] > analysis_v12/H2_gpt_head/logs/h2_eval.log
      --selftest: H2 헤드 = H4 DeBERTa OOF의 GPT 5열(가짜 헤드), S43 = 가짜 헤드 + 잡음(표준편차 0.3). BASE 재현, β = 0이면 Δ 정확히 0,
                  설계 2장 사전 계산(라우팅 행 759 등)을 확인합니다.
"""
import argparse, itertools, re, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bas

ROOT = Path(__file__).resolve().parents[2]
T0 = time.time()
ap = argparse.ArgumentParser()
D = ROOT / "out/v12/H2"
ap.add_argument("--h2", default=str(D / "ntl_deb_v12h2_oof.npz"))
ap.add_argument("--s43", default=str(D / "s43/ntl_deb_v12h2s43_oof.npz"))
ap.add_argument("--c1", default=str(D / "c1/ntl_deb_v12h2c1_oof.npz"))
ap.add_argument("--curves", default=f"{D / 'deb_curve_v12h2.csv'},{D / 's43/deb_curve_v12h2s43.csv'},{D / 'c1/deb_curve_v12h2c1.csv'}")
ap.add_argument("--logs", default=f"{D / 'v12h2.log'},{D / 'v12h2s43.log'},{D / 'v12h2c1.log'}")
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
FAMILIES = {p: [i for i, l in enumerate(LABELS) if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}
G = FAMILIES["gpt"]
GPT_LABELS = [LABELS[j] for j in G]
NON_G = [j for j in range(len(LABELS)) if j not in G]
GATE_ALPHA, GATE_C = dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0), 1.0
FIXED = dict(lora=0.6, deb=0.2, ng=0.2)
BETA = 0.5
REF_BASE = (("M0 DeBERTa 단독", "M0", 0.5972), ("M1 블렌드", "M1", 0.6342), ("M2 게이트 뒤", "M2", 0.6420), ("게이트 + Sinkhorn", "SK", 0.6446))
# 설계 2장 사전 계산 (v11 BASE 게이트 뒤)
PRE = dict(R=759, R_gpt=697, R_ok=498, fixable=199, gpt_out=53, inC=0.705, upper=0.7157, mass_ge=708, top_lowmass=57)

v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
y, fold, pid = v4["y"], v4["fold"], v4["prompt_id"]
assert list(v4["labels"]) == LABELS
folds = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
assert (v10["y"] == y).all()
ng, lora = v10["ng_logits"], v10["lora_logits"]
IDS = v10["ids"]
h4 = np.load(ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz")
assert (h4["ids"] == IDS).all() and (h4["y"] == y).all() and (h4["fold"] == fold).all()
deb = h4["oof"]
print(f"BASE (v11): n-gram·LoRA = analysis_v10/oof_v10.npz ng_logits·lora_logits, DeBERTa = out/v11/H4/ntl_deb_v11h4_oof.npz | "
      f"n = {len(y)} | 프롬프트 {len(np.unique(pid))}개 | fold = analysis_v4/oof_v4.npz")
gm = np.isin(y, G)
y5 = np.searchsorted(G, np.where(gm, y, G[0]))  # 정답 GPT 행만 의미 있음


def load_head(path, name):
    z = np.load(path)
    assert (z["ids"] == IDS).all(), f"{name} 헤드 OOF의 행 순서가 v10 OOF와 다릅니다."
    assert (z["y"] == y).all() and (z["fold"] == fold).all(), f"{name} 헤드 OOF의 y/fold가 Kaggle 커널 분할과 다릅니다."
    assert list(z["cols"]) == GPT_LABELS and z["oof"].shape == (len(y), 5), (list(z["cols"]), z["oof"].shape)
    assert np.isfinite(z["oof"]).all()
    print(f"{name} 헤드 OOF: {path} | 모양 {z['oof'].shape} | cols {list(z['cols'])} | ids·y·fold 같음")
    return z["oof"].astype(np.float64)


HEADS = {}
if args.selftest:
    print("== selftest: H2 헤드 = H4 DeBERTa OOF의 GPT 5열(가짜 헤드), S43 = 가짜 헤드 + 잡음(표준편차 0.3). 라우팅 숫자는 의미 없음")
    HEADS["H2"] = deb[:, G].astype(np.float64)
    HEADS["S43"] = HEADS["H2"] + np.random.default_rng(1).normal(0, 0.3, HEADS["H2"].shape)
else:
    for name, p in (("H2", args.h2), ("S43", args.s43), ("C1", args.c1)):
        if Path(p).exists():
            HEADS[name] = load_head(p, name)
        else:
            print(f"{name} 없음 ({p})")
    assert "H2" in HEADS, "H2 헤드 OOF가 없습니다."


def lsm(x, t=1.0):
    x = x / t
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


TGRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)


def best_t(s, labels=None, rows=None):
    labels = y if labels is None else labels
    rows = np.arange(len(s)) if rows is None else rows
    return TGRID[int(np.argmin([-lsm(s[rows], t)[np.arange(len(rows)), labels[rows]].mean() for t in TGRID]))]


def sinkhorn_balance(lp, rho=0.35, n_iter=10, damping=0.5):
    def sm(v):
        v = v - v.max(1, keepdims=True)
        e = np.exp(v)
        return e / e.sum(1, keepdims=True)
    target = (1 - rho) * sm(lp).mean(0) + rho / lp.shape[1]
    bias = np.zeros(lp.shape[1])
    for _ in range(n_iter):
        bias += damping * (np.log(target) - np.log(sm(lp + bias).mean(0)))
    return lp + bias


def topic_clusters(texts, distance):
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(stop_words="english", sublinear_tf=True, dtype=np.float32).fit_transform(texts).toarray()
    return AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=distance).fit_predict(X)


def center_by_cluster(lp, clusters, strength):
    out = lp.copy()
    for c in np.unique(clusters):
        idx = np.where(clusters == c)[0]
        if 2 <= len(idx) <= 18:
            out[idx] = lp[idx] - strength * lp[idx].mean(0)
    return out


cpath = ROOT / "out/v11/H2/clusters.npy"
if cpath.exists():
    CL = np.load(cpath)
    print(f"M3 군집: {cpath} (v11 H2 산출물, 읽기만) | 군집 {len(np.unique(CL))}개")
else:
    tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    assert (tr.prompt_id.values == pid).all()
    CL = topic_clusters(tr.text.astype(str).tolist(), 0.9)
    print(f"M3 군집: train TF-IDF 군집(거리 0.9)을 다시 만듦 | 군집 {len(np.unique(CL))}개")
assert len(CL) == len(y)

ba = lambda pred, idx=slice(None): bas(y[idx], pred[idx])
per_fold = lambda pred: " / ".join(f"{ba(pred, b):.4f}" for _, b in folds)
prompts = np.unique(pid)
rows_of = {p: np.where(pid == p)[0] for p in prompts}
rng = np.random.default_rng(0)
BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(1000)]


def paired_num(pred_b, pred_a):
    d = np.array([bas(y[i], pred_b[i]) - bas(y[i], pred_a[i]) for i in BOOT])
    return ba(pred_b) - ba(pred_a), np.percentile(d, 2.5), np.percentile(d, 97.5), float(np.mean(d > 0))


def paired(pred_b, pred_a):
    v, lo, hi, p = paired_num(pred_b, pred_a)
    return f"{v:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f}"


def ci(pred):
    d = np.array([bas(y[i], pred[i]) for i in BOOT])
    return f"{ba(pred):.4f} [{np.percentile(d, 2.5):.4f}, {np.percentile(d, 97.5):.4f}]"


def gate(lps, blend_lp):
    """노트북 5-1장과 같은 회사 게이트 (h4_eval.py 그대로). 게이트 뒤 점수를 돌려줍니다."""
    out = blend_lp.copy()
    for name, cols in FAMILIES.items():
        feat = np.hstack([lp[:, cols] for lp in lps])
        spec = np.zeros((len(y), len(cols)))
        for a, b in folds:
            rows = a[np.isin(y[a], cols)]
            m = LogisticRegression(C=GATE_C, max_iter=3000).fit(feat[rows], np.searchsorted(cols, y[rows]))
            spec[b] = m.predict_log_proba(feat[b])
        sub = out[:, cols]
        mass = logsumexp(sub, axis=1, keepdims=True)
        out[:, cols] = np.where(np.isin(out.argmax(1), cols)[:, None],
                                log_softmax((1 - GATE_ALPHA[name]) * (sub - mass) + GATE_ALPHA[name] * spec, axis=1) + mass, sub)
    return out


# ---- BASE (v11) ----
T = {"ng": best_t(ng), "lora": best_t(lora), "deb": best_t(deb)}
L = {"ng": lsm(ng, T["ng"]), "lora": lsm(lora, T["lora"]), "deb": lsm(deb, T["deb"])}
blend_lp = sum(FIXED[k] * L[k] for k in FIXED)
g = gate([L["ng"], L["lora"], L["deb"]], blend_lp)
B = dict(M0=deb.argmax(1), M1=blend_lp.argmax(1), M2=g.argmax(1), SK=sinkhorn_balance(g).argmax(1),
         M3=center_by_cluster(g, CL, 0.5).argmax(1))
print(f"\n== BASE (v11) [{(time.time() - T0) / 60:.1f}분] | 온도 {T}")
print(f"M0 DeBERTa(H4) 단독 {ci(B['M0'])} | fold별 {per_fold(B['M0'])}")
print(f"M1 블렌드(고정 lora 0.6 / deb 0.2 / ng 0.2) {ci(B['M1'])} | fold별 {per_fold(B['M1'])}")
print(f"M2 게이트 뒤 {ci(B['M2'])} | fold별 {per_fold(B['M2'])}")
print(f"게이트 + Sinkhorn(ρ 0.35) {ba(B['SK']):.4f} | M3 게이트 + 점수 중심화 0.5 {ba(B['M3']):.4f}")
print("== 재현 점검 (BASE, analysis_v11/H4_deb_stage1_ep2/logs/h4_eval.log H4 줄, 허용 ±0.0005)")
REPRO_OK = True
for lab, key, ref in REF_BASE:
    v = ba(B[key])
    REPRO_OK &= abs(v - ref) <= 0.0005
    print(f"  {lab}: {v:.4f} (기대 {ref}) {'맞음' if abs(v - ref) <= 0.0005 else '틀림'}")

# 설계 2장 사전 계산 확인
top = B["M2"]
R = np.isin(top, G)
in_ok = (g[:, G].argmax(1) == y5)  # 회사 안 1순위가 정답 (정답 GPT 행에서만 의미)
mass = np.exp(logsumexp(g[:, G], axis=1))  # 설계 4장 m_i = Σ_{j∈G} exp(g[i, j]) (게이트 뒤 점수 그대로, 정규화하지 않음)
upper = top.copy()
fixable = R & gm & ~in_ok
upper[fixable] = y[fixable]
pre = dict(R=int(R.sum()), R_gpt=int((R & gm).sum()), R_ok=int((R & (top == y)).sum()), fixable=int(fixable.sum()),
           gpt_out=int((gm & ~R).sum()), inC=round(float(in_ok[gm].mean()), 3), upper=round(float(ba(upper)), 4),
           mass_ge=int((mass >= 0.5).sum()), top_lowmass=int((R & (mass < 0.5)).sum()))
print("== 설계 2장 사전 계산 확인 (게이트 뒤): " + ", ".join(f"{k} {v} (설계 {PRE[k]})" for k, v in pre.items()))
PRE_OK = pre == PRE
print(f"  사전 계산과 {'같음' if PRE_OK else '다름'}")


def route(h, beta=BETA, rows=None, space="prob", T_h=None):
    """설계 4장 라우팅. rows: 라우팅 행 bool(None = 1순위 GPT). space: 'prob'(확률 공간 선형 혼합, 판정) 또는 'log'(참고)."""
    rows = R if rows is None else rows
    T_h = best_t(h, y5, np.where(gm)[0]) if T_h is None else T_h
    lq_h = lsm(h, T_h)
    sub = g[:, G]
    lse = logsumexp(sub, axis=1, keepdims=True)
    lq_g = sub - lse
    if space == "prob":
        if beta == 0:
            lq_new = lq_g
        else:
            lq_new = np.log((1 - beta) * np.exp(lq_g) + beta * np.exp(lq_h))
    else:
        lq_new = log_softmax((1 - beta) * lq_g + beta * lq_h, axis=1)
    out = g.copy()
    idx = np.where(rows)[0]
    out[np.ix_(idx, G)] = (lq_new + lse)[idx]
    return out, T_h


def recall(pred, k):
    m = y == k
    return float((pred[m] == k).mean())


def other_recall_change(pred):
    return float(np.mean([recall(pred, k) - recall(B["M2"], k) for k in NON_G]))


def fold_deltas(pred):
    return [ba(pred, b) - ba(B["M2"], b) for _, b in folds]


# selftest: β = 0이면 Δ 정확히 0
if args.selftest:
    r0, _ = route(HEADS["H2"], beta=0.0)
    n_ch = int((r0.argmax(1) != B["M2"]).sum())
    d0 = ba(r0.argmax(1)) - ba(B["M2"])
    print(f"\n== selftest β = 0: 예측이 바뀐 행 {n_ch}개, Δ = {d0!r} -> {'맞음 (정확히 0)' if n_ch == 0 and d0 == 0.0 else '틀림'}")
    BETA0_OK = n_ch == 0 and d0 == 0.0

RES = {}
for name, h in HEADS.items():
    r, T_h = route(h)
    pr = r.argmax(1)
    v, lo, hi, p = paired_num(pr, B["M2"])
    fd = fold_deltas(pr)
    RES[name] = dict(r=r, pred=pr, T_h=T_h, d=v, lo=lo, hi=hi, p=p, fd=fd, npos=sum(x > 0 for x in fd), orc=other_recall_change(pr))
    print(f"\n== {name}: 라우팅 (β {BETA}, 1순위 GPT 행 {int(R.sum())}개, T_h {T_h}) [{(time.time() - T0) / 60:.1f}분]")
    print(f"M2R 라우팅 뒤 {ci(pr)} | fold별 {per_fold(pr)}")
    print(f"Δ(M2R - M2) {v:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | fold별 Δ " + " / ".join(f"{x:+.4f}" for x in fd)
          + f" (양수 {RES[name]['npos']}/5) | 다른 회사 13라벨 recall 평균 변화 {RES[name]['orc']:+.4f}")
    sk, m3 = sinkhorn_balance(r).argmax(1), center_by_cluster(r, CL, 0.5).argmax(1)
    print(f"  참고: 라우팅 뒤 + Sinkhorn {ba(sk):.4f} (Δ vs 게이트 + Sinkhorn {paired(sk, B['SK'])}) | "
          f"M3 라우팅 뒤 + 중심화 0.5 {ba(m3):.4f} (Δ vs BASE M3 {paired(m3, B['M3'])})")
    for bb in (0.25, 0.75, 1.0):
        rb = route(h, beta=bb, T_h=T_h)[0].argmax(1)
        print(f"  참고 β {bb}: {ba(rb):.4f} (Δ {paired(rb, B['M2'])})")
    # nested β: fold k를 빼고 나머지 4 fold BA가 가장 높은 β를 골라 fold k에 씀
    BG = (0.25, 0.5, 0.75, 1.0)
    preds_b = {bb: route(h, beta=bb, T_h=T_h)[0].argmax(1) for bb in BG}
    nested, picks = B["M2"].copy(), []
    for a, b in folds:
        bb = BG[int(np.argmax([ba(preds_b[x], a) for x in BG]))]
        picks.append(bb)
        nested[b] = preds_b[bb][b]
    print(f"  참고 nested β (fold마다 {picks}): {ba(nested):.4f} (Δ {paired(nested, B['M2'])})")
    rl = route(h, space="log", T_h=T_h)[0].argmax(1)
    print(f"  참고 로그 공간 혼합 β {BETA}: {ba(rl):.4f} (Δ {paired(rl, B['M2'])})")
    rm = route(h, rows=mass >= 0.5, T_h=T_h)[0].argmax(1)
    print(f"  참고 질량 기준 라우팅(GPT 질량 ≥ 0.5, {int((mass >= 0.5).sum())}행): {ba(rm):.4f} (Δ {paired(rm, B['M2'])})")
    ra = route(h, rows=np.ones(len(y), bool), T_h=T_h)[0].argmax(1)
    print(f"  참고 모든 행 라우팅: {ba(ra):.4f} (Δ {paired(ra, B['M2'])})")

print("\n== 판정 입력 (설계 6장, 판정은 S2. 모두 v11 BASE M2 대비)")
h2 = RES["H2"]
s43 = RES.get("S43")
print(f"  Δ(H2) {h2['d']:+.4f} | 95% 구간 [{h2['lo']:+.4f}, {h2['hi']:+.4f}] | P(Δ>0) {h2['p']:.3f} | fold 부호 양수 {h2['npos']}/5 "
      f"({' / '.join(f'{x:+.4f}' for x in h2['fd'])}) | 다른 회사 recall 평균 변화 {h2['orc']:+.4f} | "
      + (f"Δ(S43) {s43['d']:+.4f} [{s43['lo']:+.4f}, {s43['hi']:+.4f}] P {s43['p']:.3f}" if s43 else "Δ(S43) 없음 (S43 미완료)"))
if "C1" in RES:
    print(f"  참고 Δ(C1) {RES['C1']['d']:+.4f} [{RES['C1']['lo']:+.4f}, {RES['C1']['hi']:+.4f}] P {RES['C1']['p']:.3f}")
if s43:
    print(f"  |Δ(H2) - Δ(S43)| {abs(h2['d'] - s43['d']):.4f}")

print("\n== 진단 (설계 7장, 판정에 안 씀)")
ig = np.where(gm)[0]
print(f"  게이트 뒤 회사 안 정확도 (정답 GPT {gm.sum()}행, GPT 5열만 비교): {in_ok[gm].mean():.3f}")
for name, h in HEADS.items():
    hp = h.argmax(1)
    print(f"  [{name}] 헤드 단독 5-way OOF (정답 GPT {gm.sum()}행): 정확도 {(hp[gm] == y5[gm]).mean():.3f}, BA {bas(y5[gm], hp[gm]):.4f} | "
          f"T_h {RES[name]['T_h']} | 라벨별 recall " + ", ".join(f"{l} {(hp[gm & (y == j)] == i).mean():.3f}" for i, (j, l) in enumerate(zip(G, GPT_LABELS))))
    gt_in = g[:, G].argmax(1)
    pr = RES[name]["pred"]
    RG = R & gm
    print(f"    라우팅 행 {int(R.sum())}개 중: 게이트와 헤드의 GPT 안 1순위가 다른 행 {int((R & (gt_in != hp)).sum())}개 | 정답 GPT {int(RG.sum())}행 중 "
          f"게이트 오답·헤드 정답 {int((RG & (gt_in != y5) & (hp == y5)).sum())}개, 게이트 정답·헤드 오답 {int((RG & (gt_in == y5) & (hp != y5)).sum())}개, "
          f"둘 다 오답 {int((RG & (gt_in != y5) & (hp != y5)).sum())}개")
    ch = pr != B["M2"]
    print(f"    라우팅 뒤 예측이 바뀐 행 {int(ch.sum())}개 | 고침 {int((ch & (pr == y)).sum())}개, 망침 {int((ch & (B['M2'] == y)).sum())}개 | "
          f"1순위가 GPT 밖으로 나간 행 {int((R & ~np.isin(pr, G)).sum())}개")
    print("    GPT 5라벨 recall 게이트 뒤 -> 라우팅 뒤: " + ", ".join(f"{LABELS[j]} {recall(B['M2'], j):.3f} -> {recall(pr, j):.3f}" for j in G))
    print("    다른 13라벨 recall 변화: " + ", ".join(f"{LABELS[j]} {recall(pr, j) - recall(B['M2'], j):+.3f}" for j in NON_G))
if "S43" in HEADS:
    a, b = HEADS["H2"].argmax(1), HEADS["S43"].argmax(1)
    print(f"  H2와 S43 헤드의 OOF 1순위 불일치 (정답 GPT 행): {int((a[gm] != b[gm]).sum())}개 ({(a[gm] != b[gm]).mean():.1%}) | "
          f"라우팅 뒤 예측 불일치(전체) {int((RES['H2']['pred'] != RES['S43']['pred']).sum())}개")
print("  fold별 GPT 5-way BA (정답 GPT 행): " + " | ".join(
    f"{n} " + " / ".join(f"{bas(y5[b][gm[b]], h[b][gm[b]].argmax(1)):.4f}" for _, b in folds) for n, h in HEADS.items()))

# ---- 어려운 쌍 표 (S2 추가 지시 msg_c3a34ac50e04): docs/08의 쌍 8개, PAIRS·pair_stats는 analysis_v12/pair_table/pair_v10_v11.py(feadfb8)에서 복사 ----
from sklearn.metrics import roc_auc_score  # noqa: E402

L2I = {l: i for i, l in enumerate(LABELS)}
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]
PAIR_LP = {"BASE 게이트 뒤": g, **{f"{n} 라우팅 뒤": RES[n]["r"] for n in RES}}


def pair_stats(k, a, b):
    """pair_v10_v11.py의 pair_stats와 같은 식(P, LP 대신 PAIR_LP를 씀): 상호 오답(A→B + B→A), A→B, B→A, recall A, recall B,
    쌍 AUC(A·B 정답 행에서 log p(A) - log p(B))."""
    lp = PAIR_LP[k]
    p = lp.argmax(1)
    ia, ib = L2I[a], L2I[b]
    ab, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
    ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
    m = np.isin(y, [ia, ib])
    auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
    return ab + ba_, ab, ba_, ra, rb, auc


# BASE가 pair_v10_v11.log의 "v10 게이트 뒤 → v11 게이트 뒤" 표에서 → 오른쪽(v11 게이트 뒤) 값과 같은지
plog = ROOT / "analysis_v12/pair_table/logs/pair_v10_v11.log"
ref = {}
if plog.exists():
    sec = open(plog, encoding="utf-8").read().split("== v10 게이트 뒤 → v11 게이트 뒤")[1].split("\n== ")[0]
    for line in sec.splitlines():
        m_ = re.match(r"\| (\S+) · (\S+) \| \d+ → (\d+) .*?\| \d+/\d+ → (\d+)/(\d+) \| [\d.]+ → ([\d.]+) \| [\d.]+ → ([\d.]+) \| [\d.]+ → ([\d.]+) ", line)
        if m_:
            ref[(m_.group(1), m_.group(2))] = (int(m_.group(3)), int(m_.group(4)), int(m_.group(5)), float(m_.group(6)), float(m_.group(7)), float(m_.group(8)))
pair_ok = len(ref) == len(PAIRS)
for a, b in PAIRS:
    s = pair_stats("BASE 게이트 뒤", a, b)
    r_ = ref.get((a, b))
    pair_ok &= r_ is not None and s[:3] == r_[:3] and all(abs(round(x, 3) - v) < 1e-9 for x, v in zip(s[3:], r_[3:]))
print(f"\n== 어려운 쌍 표: BASE 재현 점검 ({plog.name}의 v11 게이트 뒤 줄 {len(ref)}개와 비교): {'같음' if pair_ok else '다름'}")
for name in RES:
    k = f"{name} 라우팅 뒤"
    print(f"\n== 어려운 쌍: BASE 게이트 뒤 → {k} (목표 쌍: luna·sol, sol·terra)")
    print("| 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
    print("|---|---|---|---|---|---|")
    for a, b in PAIRS:
        s0, s1 = pair_stats("BASE 게이트 뒤", a, b), pair_stats(k, a, b)
        print(f"| {a} · {b} | {s0[0]} → {s1[0]} ({s1[0] - s0[0]:+d}) | {s0[1]}/{s0[2]} → {s1[1]}/{s1[2]} | {s0[3]:.3f} → {s1[3]:.3f} | "
              f"{s0[4]:.3f} → {s1[4]:.3f} | {s0[5]:.3f} → {s1[5]:.3f} ({s1[5] - s0[5]:+.3f}) |")
    tot0 = sum(pair_stats("BASE 게이트 뒤", a, b)[0] for a, b in PAIRS)
    tot1 = sum(pair_stats(k, a, b)[0] for a, b in PAIRS)
    print(f"쌍 8개 상호 오답 합 {tot0} → {tot1} | 전체 오답 {int((B['M2'] != y).sum())} → {int((RES[name]['pred'] != y).sum())}")


def curve_report(path, label):
    print(f"\n== 학습 곡선 {label}: {path}")
    if not Path(path).exists():
        print("  파일 없음")
        return
    c = pd.read_csv(path)
    g1 = c[c.stage == "deb-g1"]
    if len(g1):
        v = g1.dropna(subset=["val_loss"])
        print(f"  G1 검증 (train GPT 750행, 5-way) {len(v)}점:")
        print("    step | 검증 손실 | 검증 BA | 학습 손실(이동 평균) | 분 | 건너뜀 | fp16 overflow")
        for _, r in v.iterrows():
            print(f"    {int(r.step):>6} | {r.val_loss:.4f} | {r.val_ba:.4f} | {r.train_loss:.4f} | {r.minutes:7.1f} | {int(r.skipped)} | {int(r.overflow)}")
        e = g1.iloc[-1]
        print(f"  G1 마지막 기록: {int(e.step)}/{int(e.n_steps)}스텝, {e.minutes:.1f}분(이어 한 경우 실행마다 0부터), 건너뜀 {int(e.skipped)}, fp16 overflow {int(e.overflow)}")
    for st in sorted(set(c.stage) - {"deb-g1"}):
        s = c[c.stage == st]
        v = s.dropna(subset=["val_loss"])
        line = (f"  {st}: {int(s.iloc[-1].step)}/{int(s.iloc[-1].n_steps)}스텝, {s.iloc[-1].minutes:.1f}분, 학습 손실 끝 {s.iloc[-1].train_loss:.4f}, "
                f"건너뜀 {int(s.iloc[-1].skipped)}, overflow {int(s.iloc[-1].overflow)}")
        if len(v):
            line += f" | 검증 손실 {v.iloc[0].val_loss:.4f} -> {v.iloc[-1].val_loss:.4f}, BA {v.iloc[0].val_ba:.4f} -> {v.iloc[-1].val_ba:.4f} ({len(v)}점)"
        print(line)


if not args.selftest:
    for path, label in zip(args.curves.split(","), ("H2", "S43", "C1")):
        curve_report(path, label)
    print("\n== Colab 로그의 점검 줄")
    for path in args.logs.split(","):
        if not Path(path).exists():
            print(f"  {path}: 없음")
            continue
        txt = open(path, errors="replace").read()
        keys = ("0스텝 점검", "Stage G1 데이터", "Stage G1: 출처", "[deb-g1] 행", "StratifiedGroupKFold가", "G2 시작 모델", "GPT 헤드 OOF", "GPU 메모리 최대",
                "[deb-g1] 완료", "GPU:", "시작 가중치", "저장된 G1")
        print(f"  {path}:")
        for line in txt.splitlines():
            if any(k in line for k in keys) or re.match(r"fold \d: ", line):
                print("    " + line.strip()[:300])
else:
    ok = REPRO_OK and BETA0_OK and pair_ok  # 사전 계산 확인은 참고(설계 2장 숫자와 다르면 S2에 알림)
    print(f"\n== selftest 결과: BASE 재현 {'맞음' if REPRO_OK else '틀림'}, β = 0 Δ 정확히 0 {'맞음' if BETA0_OK else '틀림'}, "
          f"사전 계산 {'맞음' if PRE_OK else '다름'}, 쌍 표 BASE {'같음' if pair_ok else '다름'} -> {'통과' if ok else '실패'}")
    if not ok:
        print("== H2 평가 실패 ==")
        raise SystemExit(1)
print(f"\n== H2 평가 끝 == [{(time.time() - T0) / 60:.1f}분]")
