"""실험 11-H3 평가 (design.md 4·6장). 네 군(A0, A1, B0, B1)의 n-gram OOF를 v10 블렌드 + 회사 게이트에 넣어 비교합니다.

블렌드·게이트·온도는 analysis_hard_pairs/ngram_source_balance_eval.py의 코드를 그대로 씁니다(그 파일에서 앞부분의 설정·데이터
읽기와 lsm, best_t, gated 함수 정의만 잘라 실행합니다. 그 파일은 고치지 않습니다). bootstrap도 같은 방식입니다(프롬프트 150개 단위,
1,000회, seed 0, rng.choice(프롬프트, 150)). 매 회 같은 표본으로 네 군을 모두 재서 Δ를 계산합니다.

  판 효과 Δ = ½[(B0 − A0) + (B1 − A1)],  시드 잡음 = ½[|A1 − A0| + |B1 − B0|]
  지표: 게이트 뒤 BA(주 지표), n-gram 단독 BA, Claude 5개 평균 recall, 약한 셋(claude-fable-5 · glm-5.3 · glm-5.3-flash) 평균 recall

입력: out/pool/ngram_oof_n5000_bal.npz (A0, 읽기만), out/v11_H3/{A1,B0,B1}/ngram_oof_n5000_bal.npz, out/v11_H3/diag.json,
      (있으면) out/v11_H3/{A0,B0}/ngram_oof_n5000_bal_lk.npz
사용: python -I -W ignore analysis_v11/H3_pool1125/h3_eval.py > analysis_v11/H3_pool1125/logs/h3_eval.log
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SRC = ROOT / "analysis_hard_pairs" / "ngram_source_balance_eval.py"
OUT = ROOT / "out" / "v11_H3"

code = SRC.read_text()
E = {"__file__": str(SRC), "__name__": "ngsb"}
exec(code[:code.index("OOF = {")], E)            # import, LABELS, 게이트 설정, v4·v10 OOF 읽기, folds
exec(code[code.index("def lsm"):code.index("def cluster_loss")], E)  # lsm, best_t, gated
LABELS, IX, y, prompt, gated = E["LABELS"], E["IX"], E["y"], E["prompt"], E["gated"]
K = len(LABELS)
CLAUDE5 = [IX[l] for l in ("claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5")]
WEAK3 = [IX[l] for l in ("claude-fable-5", "glm-5.3", "glm-5.3-flash")]
GEM36 = IX["gemini-3.6-flash"]
GROUPS = ["A0", "A1", "B0", "B1"]
PATHS = {"A0": ROOT / "out/pool/ngram_oof_n5000_bal.npz", **{g: OUT / g / "ngram_oof_n5000_bal.npz" for g in ("A1", "B0", "B1")}}
LK = {g: OUT / g / "ngram_oof_n5000_bal_lk.npz" for g in ("A0", "B0")}


def recalls(p, idx=None):
    """라벨별 recall (지문이 없는 라벨은 nan). BA = nanmean(recalls) = sklearn balanced_accuracy_score."""
    yy, pp = (y, p) if idx is None else (y[idx], p[idx])
    n = np.bincount(yy, minlength=K).astype(float)
    hit = np.bincount(yy[pp == yy], minlength=K).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, hit / n, np.nan)


def metrics(r):
    return dict(BA=np.nanmean(r), claude5=np.nanmean(r[CLAUDE5]), weak3=np.nanmean(r[WEAK3]))


METRICS = {"BA": "BA", "claude5": "Claude 5개 평균 recall", "weak3": "약한 셋 평균 recall"}

preds, rec = {}, {}
for g, p in list(PATHS.items()) + [(f"{g}_lk", p) for g, p in LK.items() if p.exists()]:
    S = np.load(p)["oof_ng"]
    assert S.shape == (len(y), K), (g, S.shape)
    _, out = gated(S)
    preds[(g, "ng")], preds[(g, "gate")] = S.argmax(1), out.argmax(1)
    for kind in ("ng", "gate"):
        rec[(g, kind)] = recalls(preds[(g, kind)])
    print(f"{g}: {p.relative_to(ROOT)} | n-gram 단독 BA {np.nanmean(rec[(g, 'ng')]):.4f}, 게이트 뒤 BA {np.nanmean(rec[(g, 'gate')]):.4f}", flush=True)
assert abs(np.nanmean(rec[("A0", "ng")]) - 0.5012) < 5e-5, "A0 n-gram 단독 BA가 실험 8의 0.5012와 다름"
names = [k[0] for k in preds if k[1] == "ng"]

# bootstrap: 매 회 같은 프롬프트 표본으로 모든 군·지표를 잰다
rng = np.random.default_rng(0)
ups = np.unique(prompt)
rows = {u: np.where(prompt == u)[0] for u in ups}
B = {(g, kind, m): [] for g in names for kind in ("ng", "gate") for m in METRICS}
for _ in range(1000):
    idx = np.concatenate([rows[u] for u in rng.choice(ups, len(ups))])
    for g in names:
        for kind in ("ng", "gate"):
            for m, v in metrics(recalls(preds[(g, kind)], idx)).items():
                B[(g, kind, m)].append(v)
B = {k: np.array(v) for k, v in B.items()}
P = {(g, kind, m): v for g in names for kind in ("ng", "gate") for m, v in metrics(rec[(g, kind)]).items()}


def effect(kind, m, a=("A0", "A1"), b=("B0", "B1")):
    f = lambda D: 0.5 * ((D[(b[0], kind, m)] - D[(a[0], kind, m)]) + (D[(b[1], kind, m)] - D[(a[1], kind, m)]))
    return f(P), f(B)


def noise(kind, m):
    return 0.5 * (abs(P[("A1", kind, m)] - P[("A0", kind, m)]) + abs(P[("B1", kind, m)] - P[("B0", kind, m)]))


def pair(kind, m, a, b):
    return P[(b, kind, m)] - P[(a, kind, m)], B[(b, kind, m)] - B[(a, kind, m)]


def ci(pt, d):
    return f"{pt:+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}] P(>0) {np.mean(d > 0):.3f}"


KIND = {"gate": "게이트 뒤", "ng": "n-gram 단독"}
print("\n== 1. 군별 값 (전체 OOF 2,699개)")
print(f"  {'군':6s} {'n-gram 단독 BA':>14s} {'게이트 뒤 BA':>12s} | 게이트 뒤 Claude 5개 / 약한 셋 / gemini-3.6-flash recall | n-gram 단독 Claude 5개 / 약한 셋")
for g in names:
    print(f"  {g:6s} {P[(g, 'ng', 'BA')]:14.4f} {P[(g, 'gate', 'BA')]:12.4f} | {P[(g, 'gate', 'claude5')]:.4f} / {P[(g, 'gate', 'weak3')]:.4f} / "
          f"{rec[(g, 'gate')][GEM36]:.4f} | {P[(g, 'ng', 'claude5')]:.4f} / {P[(g, 'ng', 'weak3')]:.4f}")

for kind in ("ng", "gate"):
    print(f"\n== 2{'a' if kind == 'ng' else 'b'}. 라벨별 recall ({KIND[kind]}) A0 / A1 / B0 / B1 | 판 효과 Δ | 시드 잡음")
    for i, l in enumerate(LABELS):
        r = [rec[(g, kind)][i] for g in GROUPS]
        d = 0.5 * ((r[2] - r[0]) + (r[3] - r[1]))
        nz = 0.5 * (abs(r[1] - r[0]) + abs(r[3] - r[2]))
        print(f"  {l:24s} {' / '.join(f'{v:.3f}' for v in r)} | {d:+.3f} | {nz:.3f}")

print("\n== 3. 판 효과 Δ = ½[(B0 − A0) + (B1 − A1)], 시드 잡음 = ½[|A1 − A0| + |B1 − B0|]  (구간: 프롬프트 단위 paired bootstrap 1,000회, seed 0)")
for kind in ("gate", "ng"):
    for m, mname in METRICS.items():
        pt, d = effect(kind, m)
        p0, d0 = pair(kind, m, "A0", "B0")
        p1, d1 = pair(kind, m, "A1", "B1")
        print(f"  {KIND[kind]} {mname}: Δ {ci(pt, d)} | 시드 잡음 {noise(kind, m):.4f}")
        print(f"      B0 − A0 {ci(p0, d0)} | B1 − A1 {ci(p1, d1)}")
for kind in ("gate", "ng"):
    pa, da = pair(kind, "BA", "A0", "A1")
    pb, db = pair(kind, "BA", "B0", "B1")
    print(f"  (참고) {KIND[kind]} BA 시드 차이: A1 − A0 {ci(pa, da)} | B1 − B0 {ci(pb, db)}")

ch = (preds[("A0", "gate")] != preds[("B0", "gate")])
print(f"  (참고) 게이트 뒤 예측이 A0와 B0에서 다른 지문 {ch.sum()}개 | B0이 고침 {(ch & (preds[('B0', 'gate')] == y)).sum()}, "
      f"B0이 망침 {(ch & (preds[('A0', 'gate')] == y)).sum()}")

print("\n== 4. 설계 6장 조건 (참/거짓만 적습니다. 판정은 S2가 합니다)")
diag = json.loads((OUT / "diag.json").read_text())
pt, d = effect("gate", "BA")
lo, hi = np.percentile(d, 2.5), np.percentile(d, 97.5)
p0, p1 = pair("gate", "BA", "A0", "B0")[0], pair("gate", "BA", "A1", "B1")[0]
nz = noise("gate", "BA")
w_pt, _ = effect("gate", "weak3")
lk = diag["leak_max_increase"]
cond = {
    "(1) Δ(게이트 뒤 BA) ≥ +0.0020": (pt >= 0.0020, f"Δ {pt:+.4f}"),
    "(2) Δ의 95% 구간 하한 > 0": (lo > 0, f"하한 {lo:+.4f}"),
    "(3) B0 − A0 > 0 이고 B1 − A1 > 0": (p0 > 0 and p1 > 0, f"B0 − A0 {p0:+.4f}, B1 − A1 {p1:+.4f}"),
    "(4) Δ > 시드 잡음": (pt > nz, f"Δ {pt:+.4f}, 시드 잡음 {nz:.4f}"),
    "(5) 약한 셋 게이트 뒤 평균 recall Δ ≥ −0.010": (w_pt >= -0.010, f"Δ {w_pt:+.4f}"),
}
leak_ok = diag["leak_pass"]
leak_txt = f"B0 − A0 τ1(={diag['tau1']:.3f}) 이상 비율 최대 증가 {lk['label']} {lk['value'] * 100:+.2f}%p (기준 ≤ +2.00%p)"
if not leak_ok:
    if ("A0_lk", "gate") in preds and ("B0_lk", "gate") in preds:
        lpt, ld = pair("gate", "BA", "A0_lk", "B0_lk")
        l_lo = np.percentile(ld, 2.5)
        leak_ok = lpt >= 0.0020 and l_lo > 0
        leak_txt += f" → 넘음. 누수 통제 fit B0_lk − A0_lk 게이트 뒤 BA {ci(lpt, ld)}: (1) {lpt >= 0.0020}, (2) {l_lo > 0}"
    else:
        leak_ok = False
        leak_txt += " → 넘음. 누수 통제 fit(_lk) 결과가 없음"
cond["(6) 누수 조건 통과"] = (leak_ok, leak_txt)
for k, (v, txt) in cond.items():
    print(f"  {k}: {v}  ({txt})")
print(f"  (참고) 기각 조건: Δ ≤ 0 {pt <= 0}, Δ의 95% 구간 상한 < +0.0020 {hi < 0.0020} (상한 {hi:+.4f})")
c_pt, c_d = effect("gate", "claude5")
c0, c1 = pair("gate", "claude5", "A0", "B0")[0], pair("gate", "claude5", "A1", "B1")[0]
print(f"  (참고) 부분 주장 'Claude 계열이 나아진다': Claude 5개 게이트 뒤 평균 recall Δ {ci(c_pt, c_d)}, 두 시드 짝 {c0:+.4f} / {c1:+.4f} | "
      f"Δ ≥ +0.010 이고 두 짝 양수 {c_pt >= 0.010 and c0 > 0 and c1 > 0}, Δ ≤ 0 {c_pt <= 0}")
ng_pt, ng_d = effect("ng", "BA")
print(f"  (보고만) n-gram 단독 BA Δ {ci(ng_pt, ng_d)}")
