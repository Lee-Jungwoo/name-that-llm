"""실험 11-H11 평가 (CPU, 재학습 없음): DeBERTa OOF만 바꾼 v10 블렌드 -> 회사 게이트 -> Sinkhorn. 설계 6.1절·6.2절·7장.

analysis_v11/H4_deb_stage1_ep2/h4_eval.py를 복사해 고쳤습니다. 계산은 analysis_v10/eval_v10.py와 같습니다(분기별 OOF NLL 최소 온도,
blend3 고정 lora 0.6 / deb 0.2 / ng 0.2, 0.1 간격 가중치 표와 fold 하나를 빼고 고르는 nested, 회사 게이트 C = 1·gate_alpha 그대로,
OOF 전체 Sinkhorn rho 0.35, 프롬프트 150개 단위 paired bootstrap 1,000회 rng seed 0, M3 = M2 + 점수 중심화 0.5).
  - BASE: analysis_v10/oof_v10.npz의 deb_logits. n-gram·LoRA는 같은 파일의 ng_logits·lora_logits(모든 비교에서 고정).
  - H11: out/v11/H11/ntl_deb_v11h11_oof.npz, C0a: out/v11/H4/c0/ntl_deb_v11c0_oof.npz(읽기만),
    C0b(있으면): out/v11/H11/c0/ntl_deb_v11h11c0_oof.npz (키 oof, ids, y, fold)
  - fold: analysis_v4/oof_v4.npz (= Kaggle 커널 분할). npz의 fold와 같은지 확인.
  - 판정 입력(6.2절 조건 (1)~(6), 기각 조건, 부분 주장)과 7장 진단.
사용: .venv/bin/python -I -W ignore analysis_v11/H11_aug_stage2/h11_eval.py [--h11 <npz>] [--c0b <npz>|none] [--selftest]
      --selftest: H11 = BASE, C0b = BASE + 작은 잡음으로 코드 경로만 확인(숫자 의미 없음). C0a는 실제 파일
"""
import argparse, itertools, re, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bas, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--h11", default=str(ROOT / "out/v11/H11/ntl_deb_v11h11_oof.npz"))
ap.add_argument("--c0a", default=str(ROOT / "out/v11/H4/c0/ntl_deb_v11c0_oof.npz"))
ap.add_argument("--c0b", default=str(ROOT / "out/v11/H11/c0/ntl_deb_v11h11c0_oof.npz"))
ap.add_argument("--curve-h11", default=str(ROOT / "out/v11/H11/deb_curve_v11h11.csv"))
ap.add_argument("--curve-c0a", default=str(ROOT / "out/v11/H4/c0/deb_curve_v11c0.csv"))
ap.add_argument("--curve-c0b", default=str(ROOT / "out/v11/H11/c0/deb_curve_v11h11c0.csv"))
ap.add_argument("--h4-log", default=str(ROOT / "analysis_v11/H4_deb_stage1_ep2/logs/h4_eval.log"))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
L2I = {l: i for i, l in enumerate(LABELS)}
FAMILIES = {p: [i for i, l in enumerate(LABELS) if l.startswith(p)] for p in ("gpt", "gemini", "claude", "glm")}
GATE_ALPHA, GATE_C = dict(gpt=0.75, gemini=0.25, claude=0.5, glm=1.0), 1.0
FIXED = dict(lora=0.6, deb=0.2, ng=0.2)
V10_FOLD_BA = (0.5833, 0.5611, 0.6000, 0.5697, 0.5685)
FOLD0_VAL0 = (1.2071, 0.5296)  # H4 C0 로그 [deb-stage2-fold0] val 0/270 (설계 5.2절)
TARGETS = ["gemini-3.7-flash", "gemini-3.8-flash", "kimi-k3", "qwen3.8-max"]
TGT = [L2I[l] for l in TARGETS]
OTHER = [k for k in range(len(LABELS)) if k not in TGT]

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
    print(f"{name} DeBERTa OOF: {path} (수정 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(Path(path).stat().st_mtime))}) | n = {len(y)} | "
          f"fold는 analysis_v4/oof_v4.npz와 {'같음' if 'fold' in z.files else '(npz에 fold 없음)'}")
    return z["oof"] if "oof" in z.files else z["deb_logits"]


DEB = {"BASE": deb_base}
if args.selftest:
    print("== selftest: H11 = BASE, C0b = BASE + 잡음(표준편차 0.3). C0a는 실제 파일. 숫자는 의미 없음")
    DEB["H11"] = deb_base.copy()
    DEB["C0a"] = load_deb(args.c0a, "C0a")
    DEB["C0b"] = deb_base + np.random.default_rng(1).normal(0, 0.3, deb_base.shape).astype(np.float32)
else:
    DEB["H11"] = load_deb(args.h11, "H11")
    DEB["C0a"] = load_deb(args.c0a, "C0a")
    if args.c0b != "none" and Path(args.c0b).exists():
        DEB["C0b"] = load_deb(args.c0b, "C0b")
    else:
        print(f"C0b 없음 ({args.c0b})")
HAS_C0B = "C0b" in DEB
C0S = ["C0a"] + (["C0b"] if HAS_C0B else [])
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
    return dict(T=T, scores=scores, best_w=GRID[int(scores.argmax())], best=scores.max(), picks=picks, G=g_fixed, Ldeb=L["deb"],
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
repro_ok = True
for lab, v, ref in (("M0 DeBERTa 단독", ba(b["M0"]), 0.5765), ("M1 블렌드", ba(b["M1"]), 0.6320), ("M2 게이트 뒤", ba(b["M2"]), 0.6383),
                    ("게이트 + Sinkhorn", ba(b["SK"]), 0.6390)):
    good = abs(v - ref) <= 0.0005
    repro_ok &= good
    print(f"  {lab}: {v:.4f} (기대 {ref}) {'맞음' if good else '틀림'}")
h4log = Path(args.h4_log)
if h4log.exists():
    m = re.search(r"^\s+C0\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", h4log.read_text(), re.M)
    if m:
        ref = [float(v) for v in m.groups()]
        c = R["C0a"]
        mine = [round(float(ba(c[k])), 4) for k in ("M0", "M1", "M2", "SK", "M3", "gate_nested")]
        print(f"  C0a 대 H4 평가 로그({h4log.relative_to(ROOT)}) C0 줄 [M0, M1, M2, Sinkhorn, M3, nested 게이트]: 여기 {mine}, H4 로그 {ref} -> "
              f"{'같음' if all(abs(a - b) <= 1e-4 for a, b in zip(mine, ref)) else '다름'}")
    else:
        print(f"  C0a: H4 평가 로그 {h4log.relative_to(ROOT)}에 C0 요약 줄이 없음")
else:
    print(f"  C0a: H4 평가 로그 {h4log} 없음 (비교 안 함)")

names = list(R)
print("\n== 요약 표 (OOF BA)")
print(f"  {'':6s} {'M0 단독':>8s} {'M1 블렌드':>9s} {'M2 게이트':>9s} {'+Sinkhorn':>9s} {'M3 중심화':>9s} {'nested게이트':>11s}")
for n in names:
    r = R[n]
    print(f"  {n:6s} {ba(r['M0']):8.4f} {ba(r['M1']):9.4f} {ba(r['M2']):9.4f} {ba(r['SK']):9.4f} {ba(r['M3']):9.4f} {ba(r['gate_nested']):11.4f}")

print("\n== 차이: 점 추정 [95% 구간] P(Δ>0) (프롬프트 150개 paired bootstrap 1,000회, seed 0)")
PAIRS = [("H11", "BASE")] + [("H11", c) for c in C0S] + [(c, "BASE") for c in C0S]
NUM = {}
for bn, an in PAIRS:
    print(f"  [{bn} - {an}]")
    for key, lab in (("M0", "M0 DeBERTa 단독"), ("M1", "M1 블렌드"), ("M2", "M2 게이트 뒤"), ("SK", "게이트 + Sinkhorn"), ("M3", "M3 점수 중심화"),
                     ("gate_nested", "nested 게이트 뒤")):
        NUM[(bn, an, key)] = paired_num(R[bn][key], R[an][key])
        print(f"    {lab:16s}: {paired(R[bn][key], R[an][key])}")

print("\n== fold별 M2 게이트 뒤 BA와 Δ(H11 - BASE)")
fold_d = []
for k, (_, bb) in enumerate(folds):
    vals = {n: ba(R[n]["M2"], bb) for n in names}
    fold_d.append(vals["H11"] - vals["BASE"])
    print(f"  fold {k} ({len(bb)}지문): " + " / ".join(f"{n} {v:.4f}" for n, v in vals.items()) + f" | Δ(H11 - BASE) {fold_d[-1]:+.4f}")
n_pos = sum(d > 0 for d in fold_d)


def recalls(pred):
    return np.array([(pred[y == k] == k).mean() for k in range(len(LABELS))])


rec = {n: (recalls(R[n]["M0"]), recalls(R[n]["M2"])) for n in names}
d_other = rec["H11"][1][OTHER].mean() - rec["BASE"][1][OTHER].mean()
d_tgt = rec["H11"][1][TGT].mean() - rec["BASE"][1][TGT].mean()


def pair_auc(lp, a, b):
    """라벨 a·b 정답 지문(각 150)에서 log p(a) - log p(b)로 줄 세운 AUC (a = 양성)."""
    m = np.isin(y, [a, b])
    return roc_auc_score(y[m] == a, lp[m, a] - lp[m, b])


G37, G38, GPT55, KIMI = L2I["gemini-3.7-flash"], L2I["gemini-3.8-flash"], L2I["gpt-5.5"], L2I["kimi-k3"]
auc = {n: dict(g_deb=pair_auc(R[n]["Ldeb"], G37, G38), g_gate=pair_auc(R[n]["G"], G37, G38),
               k_deb=pair_auc(R[n]["Ldeb"], GPT55, KIMI), k_gate=pair_auc(R[n]["G"], GPT55, KIMI)) for n in names}

dM2, lo, hi, pM2 = NUM[("H11", "BASE", "M2")]
noise = max(abs(NUM[(c, "BASE", "M2")][0]) for c in C0S)
beats = {c: ba(R["H11"]["M2"]) > ba(R[c]["M2"]) for c in C0S}
cond = {
    "(1) Δ_M2(H11 - BASE) ≥ +0.003": dM2 >= 0.003,
    "(2) P(Δ_M2 > 0) ≥ 0.90": pM2 >= 0.90,
    "(3) fold별 Δ_M2가 5개 중 4개 이상 양수": n_pos >= 4,
    "(4) Δ_M2 > N (Stage 2 재실행 잡음)": dM2 > noise,
    "(5) 있는 모든 C0에 대해 M2(H11) > M2(C0)": all(beats.values()),
    "(6) 공개 행이 없는 14개 라벨의 게이트 뒤 recall 평균 Δ ≥ −0.005": d_other >= -0.005,
}
rej = {
    "Δ_M2 ≤ 0": dM2 <= 0,
    "P(Δ_M2 > 0) < 0.70": pM2 < 0.70,
    "있는 모든 C0에 대해 M2(H11) ≤ M2(C0)": all(not v for v in beats.values()),
}
print("\n== 판정 입력 (설계 6.2절, 판정은 S2)")
print(f"  Δ_M2(H11 - BASE) {dM2:+.4f} [{lo:+.4f}, {hi:+.4f}], P(Δ_M2>0) {pM2:.3f} | fold별 Δ_M2 양수 {n_pos}/5 "
      f"({' / '.join(f'{d:+.4f}' for d in fold_d)})")
print(f"  잡음 N = max(" + ", ".join(f"|M2({c}) - M2(BASE)| {abs(NUM[(c, 'BASE', 'M2')][0]):.4f}" for c in C0S) + f") = {noise:.4f}"
      + ("" if HAS_C0B else " (C0b 없음, C0a만)"))
print("  M2: " + ", ".join(f"{n} {ba(R[n]['M2']):.4f}" for n in names) + " | H11 > C0: " + ", ".join(f"{c} {'참' if v else '거짓'}" for c, v in beats.items()))
print(f"  14개 라벨(공개 행 없음) 게이트 뒤 recall 평균: BASE {rec['BASE'][1][OTHER].mean():.4f}, H11 {rec['H11'][1][OTHER].mean():.4f}, Δ {d_other:+.4f}")
for k, v in cond.items():
    print(f"  채택 조건 {k}: {'참' if v else '거짓'}")
for k, v in rej.items():
    print(f"  기각 조건 {k}: {'참' if v else '거짓'}")
verdict = "채택" if all(cond.values()) else "기각" if any(rej.values()) else "보류"
print(f"  -> 6.2절 표에 따른 결론 후보: {verdict} (판정은 S2)")
d_gauc = auc["H11"]["g_gate"] - auc["BASE"]["g_gate"]
part = "지지" if (d_tgt > 0 and d_gauc > 0) else "지지 안 됨" if (d_tgt <= 0 and d_gauc <= 0) else "불분명"
print(f"  부분 주장 '대상 라벨이 나아진다': 대상 4개 라벨 게이트 뒤 recall 평균 Δ {d_tgt:+.4f}, gemini-3.7·3.8 게이트 뒤 쌍 AUC Δ {d_gauc:+.4f} -> {part} (판정에 안 씀)")

print("\n== 진단 (설계 7장, 판정에 안 씀)")
print("  [3] 대상 4개 라벨: recall DeBERTa 단독 | 게이트 뒤, 예측 수 DeBERTa 단독 | 게이트 뒤 (정답 각 150)")
for lab in TARGETS:
    k = L2I[lab]
    cnt = {n: (int((R[n]["M0"] == k).sum()), int((R[n]["M2"] == k).sum())) for n in names}
    warn = cnt["H11"][0] - cnt["BASE"][0] >= 30
    print(f"    {lab:17s} recall " + " / ".join(f"{n} {rec[n][0][k]:.3f}|{rec[n][1][k]:.3f}" for n in names)
          + " || 예측 수 " + " / ".join(f"{n} {cnt[n][0]}|{cnt[n][1]}" for n in names)
          + f" | DeBERTa 단독 예측 수 H11 - BASE {cnt['H11'][0] - cnt['BASE'][0]:+d}" + (" ← 과대 예측 경고" if warn else ""))
for n in names:
    print(f"    {n}: 대상 4개 라벨 recall 평균 단독 {rec[n][0][TGT].mean():.4f} | 게이트 뒤 {rec[n][1][TGT].mean():.4f} || "
          f"14개 라벨 recall 평균 단독 {rec[n][0][OTHER].mean():.4f} | 게이트 뒤 {rec[n][1][OTHER].mean():.4f}")
print(f"    Δ(H11 - BASE): 대상 4개 단독 {rec['H11'][0][TGT].mean() - rec['BASE'][0][TGT].mean():+.4f}, 게이트 뒤 {d_tgt:+.4f} | "
      f"14개 단독 {rec['H11'][0][OTHER].mean() - rec['BASE'][0][OTHER].mean():+.4f}, 게이트 뒤 {d_other:+.4f}")
print("  [4] 쌍 AUC (정답 지문 300개, log p(a) - log p(b)) 와 상호 오답")
for n in names:
    M2 = R[n]["M2"]
    mut = (int(((y == G37) & (M2 == G38)).sum()), int(((y == G38) & (M2 == G37)).sum()))
    print(f"    {n}: gemini-3.7 · 3.8 DeBERTa 단독 {auc[n]['g_deb']:.4f}, 게이트 뒤 {auc[n]['g_gate']:.4f} | 게이트 뒤 상호 오답 3.7→3.8 {mut[0]} + 3.8→3.7 {mut[1]} = "
          f"{sum(mut)} | gpt-5.5 · kimi-k3 단독 {auc[n]['k_deb']:.4f}, 게이트 뒤 {auc[n]['k_gate']:.4f}")
for c in ["H11"] + C0S:
    print(f"    Δ({c} - BASE): gemini 쌍 AUC 단독 {auc[c]['g_deb'] - auc['BASE']['g_deb']:+.4f}, 게이트 뒤 {auc[c]['g_gate'] - auc['BASE']['g_gate']:+.4f} | "
          f"gpt-5.5·kimi-k3 단독 {auc[c]['k_deb'] - auc['BASE']['k_deb']:+.4f}, 게이트 뒤 {auc[c]['k_gate'] - auc['BASE']['k_gate']:+.4f}")
print("  [5] 블렌드 쪽 진단")
pl = lora.argmax(1)
for n in names:
    pd_ = R[n]["M0"]
    ce = float(-lsm(DEB[n])[np.arange(len(y)), y].mean())
    print(f"    {n}: LoRA(v9)와 1순위가 다른 지문 {(pl != pd_).mean():.1%} | 둘 중 하나라도 맞힘 {((pl == y) | (pd_ == y)).mean():.1%} | "
          f"DeBERTa 정확도 {(pd_ == y).mean():.1%} | OOF CE(온도 1) {ce:.4f}")
bw = R["BASE"]["M2"] != y
print(f"    BASE 게이트 뒤 오답 {int(bw.sum())}개 중: H11 DeBERTa 단독 정답 {int((bw & (R['H11']['M0'] == y)).sum())}개, "
      f"BASE DeBERTa 단독 정답 {int((bw & (R['BASE']['M0'] == y)).sum())}개"
      + "".join(f", {c} DeBERTa 단독 정답 {int((bw & (R[c]['M0'] == y)).sum())}개" for c in C0S))
for bn, an in PAIRS:
    A, B = R[an], R[bn]
    for key, lab in (("M0", "단독"), ("M2", "게이트 뒤")):
        ch = A[key] != B[key]
        print(f"    {bn} vs {an} {lab}: 1순위가 다른 지문 {ch.sum()}개 | 고침 {((A[key] != y) & (B[key] == y)).sum()}개, 망침 {((A[key] == y) & (B[key] != y)).sum()}개")
print("  [6] 라벨별 recall: DeBERTa 단독 | 게이트 뒤 (" + " / ".join(names) + ")")
for k, lname in enumerate(LABELS):
    print(f"    {lname:<24} " + " / ".join(f"{rec[n][0][k]:.3f}" for n in names) + " | " + " / ".join(f"{rec[n][1][k]:.3f}" for n in names)
          + f" (H11 - BASE 단독 {rec['H11'][0][k] - rec['BASE'][0][k]:+.3f}, 게이트 뒤 {rec['H11'][1][k] - rec['BASE'][1][k]:+.3f})"
          + (" *대상" if k in TGT else ""))


def curve_report(path, label):
    print(f"\n== [7] Stage 2 학습 곡선 {label}: {path}")
    if not Path(path).exists():
        print("  파일 없음")
        return
    c = pd.read_csv(path)
    tot = 0.0
    for st in sorted(set(c.stage)):
        s = c[c.stage == st]
        v = s.dropna(subset=["val_loss"])
        tot += float(s.iloc[-1].minutes)
        line = (f"  {st}: {int(s.iloc[-1].step)}/{int(s.iloc[-1].n_steps)}스텝, {s.iloc[-1].minutes:.1f}분, 학습 손실 끝 {s.iloc[-1].train_loss:.4f}, "
                f"건너뜀 {int(s.iloc[-1].skipped)}, fp16 overflow {int(s.iloc[-1].overflow)}")
        if len(v):
            line += " | 검증 (step 손실/BA): " + ", ".join(f"{int(r.step)} {r.val_loss:.4f}/{r.val_ba:.4f}" for _, r in v.iterrows())
        print(line)
        if st == "deb-stage2-fold0" and len(v) and int(v.iloc[0].step) == 0:
            z = v.iloc[0]
            good = abs(z.val_loss - FOLD0_VAL0[0]) <= 0.003 and abs(z.val_ba - FOLD0_VAL0[1]) <= 0.003
            print(f"    fold 0 0스텝 검증 손실 {z.val_loss:.4f}, BA {z.val_ba:.4f} (기대 {FOLD0_VAL0[0]} / {FOLD0_VAL0[1]} ± 0.003: {'맞음' if good else '틀림'})")
    print(f"  학습 시간 합(곡선 기록, 검증·예측 일부 제외) {tot:.1f}분")


print("\n== Stage 2 fold별 DeBERTa BA (v10: " + " / ".join(f"{x:.4f}" for x in V10_FOLD_BA) + ")")
for n in names:
    print(f"  {n}: {per_fold(R[n]['M0'])}")
if not args.selftest:
    curve_report(args.curve_h11, "H11")
    curve_report(args.curve_c0a, "C0a")
    curve_report(args.curve_c0b, "C0b")
print(f"\n재현 점검(BASE) {'통과' if repro_ok else '실패'}")
print(f"\n== H11 평가 끝 == [{(time.time() - T0) / 60:.1f}분]")
