"""실험 11-H4 평가 (CPU, 재학습 없음): DeBERTa OOF만 바꾼 v10 블렌드 -> 회사 게이트 -> Sinkhorn. 설계 4.1·4.3절.

계산은 analysis_v10/eval_v10.py와 같습니다(분기별 OOF NLL 최소 온도, blend3 고정 lora 0.6 / deb 0.2 / ng 0.2, 0.1 간격 가중치 표와
fold 하나를 빼고 고르는 nested, 회사 게이트 C = 1·gate_alpha 그대로, OOF 전체 Sinkhorn rho 0.35, 프롬프트 150개 단위 paired bootstrap
1,000회 rng seed 0).
  - BASE: analysis_v10/oof_v10.npz의 deb_logits. n-gram·LoRA는 같은 파일의 ng_logits·lora_logits(모든 비교에서 고정).
  - H4: out/v11/H4/ntl_deb_v11h4_oof.npz, C0(있으면): out/v11/H4/c0/ntl_deb_v11c0_oof.npz (키 oof, ids, y, fold)
  - fold: analysis_v4/oof_v4.npz (= Kaggle 커널 분할). npz의 fold와 같은지 확인.
  - M0 DeBERTa 단독, M1 3분기 블렌드(고정), M2 게이트 뒤(판정 지표), 참고: 게이트 + Sinkhorn, nested, M3 = M2 + 점수 중심화
    (center_by_cluster 강도 0.5, 묶음 크기 2~18, 묶음 = train 지문 TF-IDF 군집 거리 0.9. H2와 같은 정의. 군집은 out/v11/H2/clusters.npy를
    읽고, 없으면 같은 함수로 다시 만듦).
  - 진단(설계 4.3절)과 학습 곡선 표(deb_curve_v11h4.csv, c0/deb_curve_v11c0.csv).
사용: .venv/bin/python -I analysis_v11/H4_deb_stage1_ep2/h4_eval.py [--h4 <npz>] [--c0 <npz>|none] [--selftest] > analysis_v11/H4_deb_stage1_ep2/logs/h4_eval.log
      --selftest: H4 = BASE, C0 = BASE + 작은 잡음으로 코드 경로만 확인(숫자 의미 없음)
"""
import argparse, itertools, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bas

ROOT = Path(__file__).resolve().parents[2]
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--h4", default=str(ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz"))
ap.add_argument("--c0", default=str(ROOT / "out/v11/H4/c0/ntl_deb_v11c0_oof.npz"))
ap.add_argument("--curve-h4", default=str(ROOT / "out/v11/H4/deb_curve_v11h4.csv"))
ap.add_argument("--curve-c0", default=str(ROOT / "out/v11/H4/c0/deb_curve_v11c0.csv"))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
FAMILIES = {p: [i for i, l in enumerate(LABELS) if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}
GATE_ALPHA, GATE_C = dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0), 1.0
FIXED = dict(lora=0.6, deb=0.2, ng=0.2)
V10_S1_END = (1.168, 0.557)  # v10 Stage 1 끝 검증 손실 / BA (out/v10/deb_curve.csv 14,435스텝)
V10_FOLD_BA = (0.5833, 0.5611, 0.6000, 0.5697, 0.5685)

v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
y, fold, pid = v4["y"], v4["fold"], v4["prompt_id"]
assert list(v4["labels"]) == LABELS
folds = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(5)]
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
assert (v10["y"] == y).all()
ng, lora, deb_base = v10["ng_logits"], v10["lora_logits"], v10["deb_logits"]
IDS = v10["ids"]


def load_deb(path, name):
    z = np.load(path)
    assert (z["ids"] == IDS).all(), f"{name} OOF의 행 순서가 v10 OOF와 다릅니다."
    if "y" in z.files:
        assert (z["y"] == y).all()
    if "fold" in z.files:
        assert (z["fold"] == fold).all(), f"{name} OOF의 fold가 Kaggle 커널 분할과 다릅니다."
    print(f"{name} DeBERTa OOF: {path} | n = {len(y)} | fold는 analysis_v4/oof_v4.npz와 {'같음' if 'fold' in z.files else '(npz에 fold 없음)'}")
    return z["oof"] if "oof" in z.files else z["deb_logits"]


DEB = {"BASE": deb_base}
if args.selftest:
    print("== selftest: H4 = BASE, C0 = BASE + 잡음(표준편차 0.3). 숫자는 의미 없음")
    DEB["H4"] = deb_base.copy()
    DEB["C0"] = deb_base + np.random.default_rng(1).normal(0, 0.3, deb_base.shape).astype(np.float32)
else:
    DEB["H4"] = load_deb(args.h4, "H4")
    if args.c0 != "none" and Path(args.c0).exists():
        DEB["C0"] = load_deb(args.c0, "C0")
    else:
        print(f"C0 없음 ({args.c0})")
print(f"BASE DeBERTa OOF: analysis_v10/oof_v10.npz deb_logits | n-gram·LoRA: 같은 파일 ng_logits·lora_logits | 프롬프트 {len(np.unique(pid))}개")


def lsm(x, t=1.0):
    x = x / t
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def best_t(s, grid=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3)):
    return grid[int(np.argmin([-lsm(s, t)[np.arange(len(y)), y].mean() for t in grid]))]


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


# M3: H2와 같은 점수 중심화 (analysis_v11/H2_centered_twins/h2common.py의 center_by_cluster, topic_clusters와 같은 식)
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
    print(f"M3 군집: {cpath} (H2 산출물, 읽기만) | 군집 {len(np.unique(CL))}개")
else:
    tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    assert (tr.prompt_id.values == pid).all()
    CL = topic_clusters(tr.text.astype(str).tolist(), 0.9)
    print(f"M3 군집: train TF-IDF 군집(거리 0.9)을 다시 만듦 | 군집 {len(np.unique(CL))}개")
assert len(CL) == len(y)

ba = lambda pred, idx=slice(None): bas(y[idx], pred[idx])
GRID = [dict(lora=a / 10, deb=b / 10, ng=round(1 - a / 10 - b / 10, 1))
        for a, b in itertools.product(range(11), repeat=2) if a + b <= 10]
fmt = lambda w: f"lora {w['lora']:.1f} / deb {w['deb']:.1f} / ng {abs(w['ng']):.1f}"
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


def gate(lps, blend_lp, verbose=False):
    """노트북 5-1장과 같은 회사 게이트 (eval_v10.py 그대로). 게이트 뒤 log 확률을 돌려줍니다."""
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
        apply = lambda al: np.where(np.isin(out.argmax(1), cols)[:, None],
                                    log_softmax((1 - al) * (sub - mass) + al * spec, axis=1) + mass, sub)
        if verbose:
            grid = {}
            for al in (0, 0.25, 0.5, 0.75, 1.0):
                tmp = out.copy()
                tmp[:, cols] = apply(al)
                grid[al] = round(float(ba(tmp.argmax(1))), 4)
            inC = np.isin(y, cols)
            wa = lambda lp: (lp[inC][:, cols].argmax(1) == np.searchsorted(cols, y[inC])).mean()
            ws = (spec[inC].argmax(1) == np.searchsorted(cols, y[inC])).mean()
            print(f"  [{name}] 회사 안 정확도 블렌드 {wa(blend_lp):.3f}, 특화 분류기 {ws:.3f} | alpha {GATE_ALPHA[name]} 사용, alpha별 OOF BA {grid}")
        out[:, cols] = apply(GATE_ALPHA[name])
    return out


def evaluate(deb, verbose=False):
    T = {"ng": best_t(ng), "lora": best_t(lora), "deb": best_t(deb)}
    L = {"ng": lsm(ng, T["ng"]), "lora": lsm(lora, T["lora"]), "deb": lsm(deb, T["deb"])}
    blend = lambda w: sum(w[k] * L[k] for k in w if w[k])
    preds = np.stack([blend(w).argmax(1) for w in GRID])
    scores = np.array([ba(p) for p in preds])
    nested, picks, nested_lp = np.zeros(len(y), dtype=int), [], np.zeros((len(y), len(LABELS)))
    for a, b in folds:
        i = int(np.argmax([ba(p, a) for p in preds]))
        nested[b] = preds[i][b]
        nested_lp[b] = blend(GRID[i])[b]
        picks.append(GRID[i])
    lps = [L["ng"], L["lora"], L["deb"]]
    g_fixed = gate(lps, blend(FIXED), verbose)
    g_nested = gate(lps, nested_lp)
    return dict(T=T, scores=scores, best_w=GRID[int(scores.argmax())], best=scores.max(), picks=picks,
                M0=deb.argmax(1), M1=blend(FIXED).argmax(1), M2=g_fixed.argmax(1), SK=sinkhorn_balance(g_fixed).argmax(1),
                M3=center_by_cluster(g_fixed, CL, 0.5).argmax(1),
                nested=nested, gate_nested=g_nested.argmax(1), sk_nested=sinkhorn_balance(g_nested).argmax(1))


R = {}
for name, deb in DEB.items():
    print(f"\n== {name}: 3분기 블렌드 [n-gram v8 {ba(ng.argmax(1)):.4f}, LoRA v9 {ba(lora.argmax(1)):.4f}, DeBERTa {ba(deb.argmax(1)):.4f}] [{(time.time() - T0) / 60:.1f}분]", flush=True)
    r = R[name] = evaluate(deb, verbose=True)
    print(f"온도: {r['T']}")
    print(f"M0 DeBERTa 단독 OOF BA {ci(r['M0'])} | fold별 {per_fold(r['M0'])}")
    print(f"M1 3분기 블렌드(고정 {fmt(FIXED)}) {ci(r['M1'])} | fold별 {per_fold(r['M1'])} | OOF 최고 {r['best']:.4f} ({fmt(r['best_w'])})")
    print(f"M2 게이트 뒤 {ci(r['M2'])} | fold별 {per_fold(r['M2'])} | 게이트가 바꾼 지문 {(r['M1'] != r['M2']).sum()}개")
    print(f"게이트 + Sinkhorn(rho 0.35) {ba(r['SK']):.4f} | M3 게이트 + 점수 중심화 0.5 {ba(r['M3']):.4f}")
    print(f"nested: 블렌드 {ba(r['nested']):.4f} -> 게이트 {ba(r['gate_nested']):.4f} -> 게이트 + Sinkhorn {ba(r['sk_nested']):.4f} | "
          f"fold마다 고른 가중치: " + "; ".join(fmt(w) for w in r["picks"]))

print("\n== 재현 점검 (BASE, analysis_v10/logs/eval_v10.log와 같아야 함, 허용 ±0.0005)")
b = R["BASE"]
for lab, v, ref in (("M0 DeBERTa 단독", ba(b["M0"]), 0.5765), ("M1 블렌드", ba(b["M1"]), 0.6320), ("M2 게이트 뒤", ba(b["M2"]), 0.6383),
                    ("게이트 + Sinkhorn", ba(b["SK"]), 0.6390)):
    print(f"  {lab}: {v:.4f} (기대 {ref}) {'맞음' if abs(v - ref) <= 0.0005 else '틀림'}")

names = list(R)
print("\n== 요약 표 (OOF BA)")
print(f"  {'':6s} {'M0 단독':>8s} {'M1 블렌드':>9s} {'M2 게이트':>9s} {'+Sinkhorn':>9s} {'M3 중심화':>9s} {'nested게이트':>11s}")
for n in names:
    r = R[n]
    print(f"  {n:6s} {ba(r['M0']):8.4f} {ba(r['M1']):9.4f} {ba(r['M2']):9.4f} {ba(r['SK']):9.4f} {ba(r['M3']):9.4f} {ba(r['gate_nested']):11.4f}")

print("\n== 차이: 점 추정 [95% 구간] P(Δ>0) (프롬프트 150개 paired bootstrap 1,000회, seed 0)")
PAIRS = [("H4", "BASE")] + ([("C0", "BASE"), ("H4", "C0")] if "C0" in R else [])
NUM = {}
for bn, an in PAIRS:
    print(f"  [{bn} - {an}]")
    for key, lab in (("M0", "M0 DeBERTa 단독"), ("M1", "M1 블렌드"), ("M2", "M2 게이트 뒤"), ("SK", "게이트 + Sinkhorn"), ("M3", "M3 점수 중심화"),
                     ("gate_nested", "nested 게이트 뒤")):
        NUM[(bn, an, key)] = paired_num(R[bn][key], R[an][key])
        print(f"    {lab:16s}: {paired(R[bn][key], R[an][key])}")

v, lo, hi, p = NUM[("H4", "BASE", "M2")]
m0 = NUM[("H4", "BASE", "M0")][0]
c0 = abs(NUM[("C0", "BASE", "M2")][0]) if "C0" in R else None
print("\n== 판정 입력 (설계 4.2절, 판정은 S2)")
print(f"  Δ_M2(H4 - BASE) {v:+.4f}, P(Δ_M2>0) {p:.3f}, Δ_M0(H4 - BASE) {m0:+.4f}, |C0 - BASE의 M2 차이| "
      + (f"{c0:.4f} (Δ_M2 > 이것: {'예' if v > c0 else '아니오'})" if c0 is not None else "C0 없음"))

print("\n== 진단 (설계 4.3절)")
pl = lora.argmax(1)
for n in names:
    pd_ = R[n]["M0"]
    ce = float(-lsm(DEB[n])[np.arange(len(y)), y].mean())
    print(f"  {n}: LoRA(v9)와 1순위가 다른 지문 {(pl != pd_).mean():.1%} | 둘 중 하나라도 맞힘 {((pl == y) | (pd_ == y)).mean():.1%} | "
          f"DeBERTa 정확도 {(pd_ == y).mean():.1%} | OOF CE(온도 1) {ce:.4f} (fold별 " + " / ".join(f"{float(-lsm(DEB[n])[np.arange(len(y)), y][bb].mean()):.4f}" for _, bb in folds) + ")")
for bn, an in PAIRS:
    A, B = R[an], R[bn]
    for key, lab in (("M0", "단독"), ("M2", "게이트 뒤")):
        ch = A[key] != B[key]
        print(f"  {bn} vs {an} {lab}: 예측이 바뀐 지문 {ch.sum()}개 | 고침 {((A[key] != y) & (B[key] == y)).sum()}개, 망침 {((A[key] == y) & (B[key] != y)).sum()}개")
print("  라벨별 recall: DeBERTa 단독 | 게이트 뒤 (" + " / ".join(names) + ")")
for k, lname in enumerate(LABELS):
    m = y == k
    rc = lambda pr: (pr[m] == k).mean()
    print(f"    {lname:<24} " + " / ".join(f"{rc(R[n]['M0']):.3f}" for n in names) + " | " + " / ".join(f"{rc(R[n]['M2']):.3f}" for n in names)
          + f" (H4 - BASE 단독 {rc(R['H4']['M0']) - rc(R['BASE']['M0']):+.3f}, 게이트 뒤 {rc(R['H4']['M2']) - rc(R['BASE']['M2']):+.3f})")


def curve_report(path, label):
    print(f"\n== 학습 곡선 {label}: {path}")
    if not Path(path).exists():
        print("  파일 없음")
        return
    c = pd.read_csv(path)
    s1 = c[c.stage == "deb-stage1"]
    if len(s1):
        v = s1.dropna(subset=["val_loss"])
        print(f"  Stage 1b 검증 (train 2,699개) {len(v)}점:")
        print("    step | 검증 손실 | 검증 BA | 학습 손실(이동 평균) | 분 | 건너뜀 | fp16 overflow")
        for _, r in v.iterrows():
            print(f"    {int(r.step):>6} | {r.val_loss:.4f} | {r.val_ba:.4f} | {r.train_loss:.4f} | {r.minutes:7.1f} | {int(r.skipped)} | {int(r.overflow)}")
        if len(v):
            z, e = v.iloc[0], v.iloc[-1]
            print(f"  0스텝 검증: 손실 {z.val_loss:.4f}, BA {z.val_ba:.4f} (v10 끝 {V10_S1_END[0]} / {V10_S1_END[1]}, 허용 ±0.003: "
                  f"{'맞음' if int(z.step) == 0 and abs(z.val_loss - V10_S1_END[0]) <= 0.003 and abs(z.val_ba - V10_S1_END[1]) <= 0.003 else '틀림'})")
            print(f"  끝 값({int(e.step)}스텝): 손실 {e.val_loss:.4f} ({e.val_loss - V10_S1_END[0]:+.4f}), BA {e.val_ba:.4f} ({e.val_ba - V10_S1_END[1]:+.4f}) vs v10 끝 | "
                  f"최저 손실 {v.val_loss.min():.4f} ({int(v.loc[v.val_loss.idxmin(), 'step'])}스텝), 최고 BA {v.val_ba.max():.4f}")
            print(f"  Stage 1b 마지막 기록: {int(s1.iloc[-1].step)}/{int(s1.iloc[-1].n_steps)}스텝, {s1.iloc[-1].minutes:.1f}분(이어 한 경우 실행마다 0부터), "
                  f"건너뜀 {int(s1.iloc[-1].skipped)}, fp16 overflow {int(s1.iloc[-1].overflow)}")
    for st in sorted(set(c.stage) - {"deb-stage1"}):
        s = c[c.stage == st]
        v = s.dropna(subset=["val_loss"])
        line = f"  {st}: {int(s.iloc[-1].step)}/{int(s.iloc[-1].n_steps)}스텝, {s.iloc[-1].minutes:.1f}분, 학습 손실 끝 {s.iloc[-1].train_loss:.4f}, 건너뜀 {int(s.iloc[-1].skipped)}, overflow {int(s.iloc[-1].overflow)}"
        if len(v):
            line += f" | 검증 손실 {v.iloc[0].val_loss:.4f} -> {v.iloc[-1].val_loss:.4f}, BA {v.iloc[0].val_ba:.4f} -> {v.iloc[-1].val_ba:.4f} ({len(v)}점)"
        print(line)


print("\n== Stage 2 fold별 DeBERTa BA (v10: " + " / ".join(f"{x:.4f}" for x in V10_FOLD_BA) + ")")
for n in names:
    print(f"  {n}: {per_fold(R[n]['M0'])}")
if not args.selftest:
    curve_report(args.curve_h4, "H4")
    curve_report(args.curve_c0, "C0")
print(f"\n== H4 평가 끝 == [{(time.time() - T0) / 60:.1f}분]")
