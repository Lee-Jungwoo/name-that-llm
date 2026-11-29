"""실험 11-H9 평가 (design.md 4.1절 4번, 5~7장). 네 군(A0, A1, B0, B1)의 n-gram OOF를 v10 블렌드 + 회사 게이트에 넣어 비교합니다.

블렌드·게이트·온도는 analysis_hard_pairs/ngram_source_balance_eval.py의 코드를 그대로 씁니다(그 파일에서 앞부분의 설정·데이터 읽기와
lsm, best_t, gated 정의만 잘라 실행합니다. 그 파일은 고치지 않습니다). 쌍 AUC는 그 파일의 pair_aucs와 같은 계산
(정답이 두 라벨인 지문에서 S[:, a] − S[:, b]로 줄 세운 AUC, a = gemini-3.7-flash가 양성)이고, bootstrap은 boot()와 같은 방식
(프롬프트 150개 단위, 1,000회, seed 0, rng.choice(프롬프트, 150))입니다. 매 회 같은 프롬프트 표본으로 네 군을 모두 재서 Δ를 계산합니다.
M3(참고)는 analysis_v11/H1_assign/common.py의 topic_clusters(거리 0.9)와 base_lp(중심화 0.5 → Sinkhorn)를 씁니다.

  판 효과 Δ = ½[(B0 − A0) + (B1 − A1)],  시드 잡음 = ½[|A1 − A0| + |B1 − B0|]

입력: out/pool/ngram_oof_n5000_bal.npz (A0), out/v11_H3/A1/ngram_oof_n5000_bal.npz (A1), out/v11_H9/{B0,B1}/ngram_oof_n5000_bal.npz,
      각 캐시의 meta.json, out/v11_H9/filter.json, analysis_v10/oof_v10.npz, analysis_v4/oof_v4.npz
출력: out/v11_H9/scores.npz (군별 게이트 뒤 점수 gate_<군>, n-gram 로짓 ng_<군>, y, ids)
판정은 S2가 합니다. 이 스크립트는 6장 조건의 숫자·참/거짓과 결론 후보 한 줄만 찍습니다.

사용: .venv/bin/python -I -W ignore analysis_v11/H9_aug_gemini/h9_eval.py [--dir <B0·B1 npz가 있는 폴더, 점검용>]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "analysis_v11" / "H1_assign"))
from common import CLUSTER_DISTANCE, base_lp, topic_clusters  # noqa: E402

T0 = time.time()
SRC = ROOT / "analysis_hard_pairs" / "ngram_source_balance_eval.py"
OUT = ROOT / "out" / "v11_H9"
BDIR = Path(sys.argv[sys.argv.index("--dir") + 1]) if "--dir" in sys.argv else OUT
FAIL = "### H9 실패"

code = SRC.read_text()
E = {"__file__": str(SRC), "__name__": "ngsb"}
exec(code[:code.index("OOF = {")], E)            # import, LABELS, 게이트 설정, v4·v10 OOF 읽기, folds
exec(code[code.index("def lsm"):code.index("def cluster_loss")], E)  # lsm, best_t, gated
LABELS, IX, y, prompt, gated, best_t, z = E["LABELS"], E["IX"], E["y"], E["prompt"], E["gated"], E["best_t"], E["z"]
K = len(LABELS)
G37, G38 = IX["gemini-3.7-flash"], IX["gemini-3.8-flash"]
GEM4 = [IX[l] for l in ("gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash")]
OTHER14 = [k for k in range(K) if not LABELS[k].startswith("gemini")]
assert len(OTHER14) == 14
GROUPS = ["A0", "A1", "B0", "B1"]
PATHS = {"A0": ROOT / "out/pool/ngram_oof_n5000_bal.npz", "A1": ROOT / "out/v11_H3/A1/ngram_oof_n5000_bal.npz",
         "B0": BDIR / "B0" / "ngram_oof_n5000_bal.npz", "B1": BDIR / "B1" / "ngram_oof_n5000_bal.npz"}
METAS = {"A0": ROOT / "out/pool/cache_n5000/meta.json", "A1": ROOT / "out/v11_H3/A1/cache_n5000/meta.json",
         "B0": BDIR / "B0" / "cache_n5000/meta.json", "B1": BDIR / "B1" / "cache_n5000/meta.json"}


def log(*a):
    print(*a, flush=True)


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def tf(v):
    return "참" if v else "거짓"


def recalls(p, idx=None):
    """라벨별 recall (지문이 없는 라벨은 nan). BA = nanmean(recalls) = sklearn balanced_accuracy_score."""
    yy, pp = (y, p) if idx is None else (y[idx], p[idx])
    n = np.bincount(yy, minlength=K).astype(float)
    hit = np.bincount(yy[pp == yy], minlength=K).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, hit / n, np.nan)


def pair_auc(S, idx=None):
    """gemini-3.7 · 3.8 정답 지문에서 S[:, 3.7] − S[:, 3.8]로 줄 세운 AUC (pair_aucs와 같은 계산)."""
    yy, SS = (y, S) if idx is None else (y[idx], S[idx])
    m = np.isin(yy, [G37, G38])
    return roc_auc_score((yy[m] == G37).astype(int), SS[m][:, G37] - SS[m][:, G38])


# ------------------------------------------------------------------ 점수 읽기
SC, PR, T_NG = {}, {}, {}
for g in GROUPS:
    if not PATHS[g].exists():
        log(f"{FAIL}: 평가 입력 없음 {PATHS[g]}")
        sys.exit(2)
    S = np.load(PATHS[g])["oof_ng"]
    assert S.shape == (len(y), K), (g, S.shape)
    _, out = gated(S)
    SC[g] = dict(ng=S, gate=out)
    PR[g] = dict(ng=S.argmax(1), gate=out.argmax(1))
    T_NG[g] = best_t(S)
    log(f"{g}: {PATHS[g].relative_to(ROOT) if PATHS[g].is_relative_to(ROOT) else PATHS[g]} | n-gram 단독 BA {np.nanmean(recalls(PR[g]['ng'])):.4f}, "
        f"게이트 뒤 BA {np.nanmean(recalls(PR[g]['gate'])):.4f} {el()}")

# ------------------------------------------------------------------ 재현 점검 4 (설계 4.1절 4번)
_, out_k = gated(z["ng_logits"])
ba_k = np.nanmean(recalls(out_k.argmax(1)))
chk = {"gated(A0) 게이트 뒤 BA": (np.nanmean(recalls(PR["A0"]["gate"])), 0.6390),
       "A0 n-gram 단독 BA": (np.nanmean(recalls(PR["A0"]["ng"])), 0.5012),
       "gated(v10 커널 n-gram) 게이트 뒤 BA": (ba_k, 0.6387),
       "gated(A1) 게이트 뒤 BA": (np.nanmean(recalls(PR["A1"]["gate"])), 0.6379)}
ok4 = True
for k, (v, want) in chk.items():
    ok = f"{v:.4f}" == f"{want:.4f}"
    ok4 &= ok
    log(f"  점검 4: {k} {v:.4f} (기대 {want:.4f}) {'통과' if ok else '실패'}")
if not ok4:
    log(f"{FAIL}: 재현 점검 4")
    sys.exit(2)

# ------------------------------------------------------------------ M3 (참고)
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
assert (train.prompt_id.values == prompt).all() and (train.model.map(IX).values == y).all()
log(f"  topic_clusters 계산 중 (약 90초) {el()}")
CL = topic_clusters(train.text.astype(str).tolist(), CLUSTER_DISTANCE)
for g in GROUPS:
    PR[g]["m3"] = base_lp(SC[g]["gate"], CL).argmax(1)
m3_k = np.nanmean(recalls(base_lp(out_k, CL).argmax(1)))
log(f"  M3 군집: train TF-IDF 군집(거리 {CLUSTER_DISTANCE}) {len(np.unique(CL))}개 | (참고) v10 커널 n-gram 경로 M3 {m3_k:.4f} (H1 0.6586) {el()}")


# ------------------------------------------------------------------ 지표
def metrics(g, idx=None):
    rg, rn, rm = recalls(PR[g]["gate"], idx), recalls(PR[g]["ng"], idx), recalls(PR[g]["m3"], idx)
    return dict(M2=np.nanmean(rg), pair=pair_auc(SC[g]["gate"], idx), gem4=np.nanmean(rg[GEM4]), other14=np.nanmean(rg[OTHER14]),
                M0=np.nanmean(rn), pair_ng=pair_auc(SC[g]["ng"], idx), M3=np.nanmean(rm))


MNAME = {"M2": "M2 게이트 뒤 BA", "pair": "쌍 AUC 3.7·3.8 (게이트 뒤)", "gem4": "gemini 4개 평균 recall (게이트 뒤)",
         "other14": "다른 회사 14개 평균 recall (게이트 뒤)", "M0": "M0 n-gram 단독 BA", "pair_ng": "n-gram 단독 쌍 AUC 3.7·3.8",
         "M3": "M3 test 경로 BA (참고)"}
P = {g: metrics(g) for g in GROUPS}
REC = {g: recalls(PR[g]["gate"]) for g in GROUPS}
CNT = {}
for g in GROUPS:
    p = PR[g]["gate"]
    CNT[g] = dict(pred37=int((p == G37).sum()), pred38=int((p == G38).sum()),
                  e37_38=int(((y == G37) & (p == G38)).sum()), e38_37=int(((y == G38) & (p == G37)).sum()))
    CNT[g]["mutual"] = CNT[g]["e37_38"] + CNT[g]["e38_37"]

rng = np.random.default_rng(0)
ups = np.unique(prompt)
rows = {u: np.where(prompt == u)[0] for u in ups}
B = {g: {m: [] for m in MNAME} for g in GROUPS}
for _ in range(1000):
    idx = np.concatenate([rows[u] for u in rng.choice(ups, len(ups))])
    for g in GROUPS:
        for m, v in metrics(g, idx).items():
            B[g][m].append(v)
B = {g: {m: np.array(v) for m, v in d.items()} for g, d in B.items()}
log(f"  bootstrap 1,000회 끝 {el()}")


def eff(D, m):
    return 0.5 * ((D["B0"][m] - D["A0"][m]) + (D["B1"][m] - D["A1"][m]))


def noise(m):
    return 0.5 * (abs(P["A1"][m] - P["A0"][m]) + abs(P["B1"][m] - P["B0"][m]))


def ci(pt, d):
    return f"{pt:+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}] P(Δ>0) {np.mean(d > 0):.3f}"


log("\n== 1. 군별 값 (전체 OOF 2,699개, 게이트 = v10 블렌드 lora 0.6 / deb 0.2 / ng 0.2 + 회사 게이트)")
log(f"  {'군':4s} | " + " | ".join(MNAME[m] for m in MNAME))
for g in GROUPS:
    log(f"  {g:4s} | " + " | ".join(f"{P[g][m]:.4f}" for m in MNAME))
log("\n  게이트 뒤 gemini recall (3.1-pro / 3.6 / 3.7 / 3.8) | 예측 수 3.7 / 3.8 (정답 각 150) | 상호 오답 3.7→3.8 + 3.8→3.7 (v10 82)")
for g in GROUPS:
    c = CNT[g]
    log(f"  {g:4s} | {' / '.join(f'{REC[g][k]:.3f}' for k in GEM4)} | {c['pred37']} / {c['pred38']} | "
        f"{c['e37_38']} + {c['e38_37']} = {c['mutual']}")

log("\n== 2. 라벨별 게이트 뒤 recall A0 / A1 / B0 / B1 | 효과 Δ | 시드 잡음")
for i, l in enumerate(LABELS):
    r = [REC[g][i] for g in GROUPS]
    d = 0.5 * ((r[2] - r[0]) + (r[3] - r[1]))
    nz = 0.5 * (abs(r[1] - r[0]) + abs(r[3] - r[2]))
    log(f"  {l:24s} {' / '.join(f'{v:.3f}' for v in r)} | {d:+.3f} | {nz:.3f}")

log("\n== 3. 효과 Δ = ½[(B0 − A0) + (B1 − A1)], 시드 잡음 = ½[|A1 − A0| + |B1 − B0|] (구간: 프롬프트 단위 paired bootstrap 1,000회, seed 0)")
for m, name in MNAME.items():
    log(f"  {name}: Δ {ci(eff(P, m), eff(B, m))} | 시드 잡음 {noise(m):.4f}")
    log(f"      B0 − A0 {ci(P['B0'][m] - P['A0'][m], B['B0'][m] - B['A0'][m])} | B1 − A1 {ci(P['B1'][m] - P['A1'][m], B['B1'][m] - B['A1'][m])}")
for k, name in (("pred37", "gemini-3.7 예측 수"), ("pred38", "gemini-3.8 예측 수"), ("mutual", "3.7 ↔ 3.8 상호 오답")):
    d = 0.5 * ((CNT["B0"][k] - CNT["A0"][k]) + (CNT["B1"][k] - CNT["A1"][k]))
    log(f"  {name}: Δ {d:+.1f} (B0 − A0 {CNT['B0'][k] - CNT['A0'][k]:+d}, B1 − A1 {CNT['B1'][k] - CNT['A1'][k]:+d})")

# ------------------------------------------------------------------ 7장 진단
log("\n== 4. 진단 (설계 7장, 판정에 쓰지 않음)")
fj = OUT / "filter.json"
if fj.exists():
    f = json.loads(fj.read_text())
    log(f"  7.1 더할 행 {f['rows']:,}행 (다시 잰 τ1 {f['tau1_measured']:.4f}, 쓴 τ1 {f['tau1_used']:.4f}): "
        + ", ".join(f"{r['source']} {r['model']} {r['n']:,}" for r in f["by"]) + " (단계별 수는 logs/h9_filter.log)")
log("  7.2 표본: 군 | 행 수 (R0 + 더할 행) | 3.7 / 3.8 행 수 | 행 가중치 3.7 / 3.8 / 다른 라벨(5,000행) | 특성 수 | train 대 표본 AUC")
for g in GROUPS:
    mt = json.loads(METAS[g].read_text())
    cnt = np.array(mt["counts"])
    r0 = mt.get("R0", mt["rows"])
    w = r0 / K / cnt
    log(f"    {g} | {mt['rows']:,} ({r0:,} + {mt['rows'] - r0:,}) | {cnt[G37]:,} / {cnt[G38]:,} | {w[G37]:.4f} / {w[G38]:.4f} / "
        f"{w[IX['gpt-5.5']]:.4f} | {mt['n_features']:,} | {mt['drift_auc']:.3f}")
    if g[0] == "B":
        log(f"       라벨별 행 수 {mt['counts']}")
for a, b in (("A0", "B0"), ("A1", "B1")):
    pa, pb = PR[a]["gate"], PR[b]["gate"]
    ch = pa != pb
    g2 = np.isin(y, [G37, G38])
    log(f"  7.3 {a} 대 {b} 게이트 뒤 예측이 다른 지문 {int(ch.sum())}개 | 고침 {int((ch & (pb == y)).sum())}, 망침 {int((ch & (pa == y)).sum())} | "
        f"그중 정답 3.7·3.8: 바뀜 {int((ch & g2).sum())}, 고침 {int((ch & g2 & (pb == y)).sum())}, 망침 {int((ch & g2 & (pa == y)).sum())}")
log("  7.4 n-gram 온도 T_ng (OOF NLL로 고른 값): " + ", ".join(f"{g} {T_NG[g]}" for g in GROUPS))

np.savez_compressed(BDIR / "scores.npz", y=y, ids=z["ids"], **{f"gate_{g}": SC[g]["gate"] for g in GROUPS}, **{f"ng_{g}": SC[g]["ng"] for g in GROUPS})
log(f"  저장: {BDIR / 'scores.npz'} (gate_<군> = 게이트 뒤 점수, ng_<군> = n-gram 로짓)")

# ------------------------------------------------------------------ 6장 조건
log("\n== 5. 설계 6장 조건 (숫자와 참/거짓만 적습니다. 판정은 S2가 합니다)")
pt, d = eff(P, "M2"), eff(B, "M2")
lo, hi, pp = np.percentile(d, 2.5), np.percentile(d, 97.5), float(np.mean(d > 0))
p0, p1 = P["B0"]["M2"] - P["A0"]["M2"], P["B1"]["M2"] - P["A1"]["M2"]
nz = noise("M2")
pair_pt = eff(P, "pair")
oth_pt = eff(P, "other14")
cond = {
    "(1) M2 Δ ≥ +0.0020": (pt >= 0.0020, f"Δ {pt:+.4f}"),
    "(2) B0 − A0 > 0 이고 B1 − A1 > 0 (M2)": (p0 > 0 and p1 > 0, f"B0 − A0 {p0:+.4f}, B1 − A1 {p1:+.4f}"),
    "(3) M2 Δ > 시드 잡음": (pt > nz, f"Δ {pt:+.4f}, 시드 잡음 {nz:.4f}"),
    "(4) M2 bootstrap P(Δ > 0) ≥ 0.90": (pp >= 0.90, f"P {pp:.3f}, 95% 구간 [{lo:+.4f}, {hi:+.4f}]"),
    "(5) 쌍 AUC (게이트 뒤) Δ > 0": (pair_pt > 0, f"Δ {pair_pt:+.4f}"),
    "(6) 다른 회사 14개 평균 recall Δ ≥ −0.005": (oth_pt >= -0.005, f"Δ {oth_pt:+.4f}"),
}
for k, (v, txt) in cond.items():
    log(f"  {k}: {tf(v)}  ({txt})")
rej = (pt <= 0) or (hi < 0.0020)
log(f"  기각 조건: M2 Δ ≤ 0 {tf(pt <= 0)}, M2 Δ의 95% 구간 상한 < +0.0020 {tf(hi < 0.0020)} (상한 {hi:+.4f}) → 기각 조건 {tf(rej)}")
q0, q1 = P["B0"]["pair"] - P["A0"]["pair"], P["B1"]["pair"] - P["A1"]["pair"]
part = "지지" if (pair_pt > 0 and q0 > 0 and q1 > 0) else "지지 안 됨" if pair_pt <= 0 else "불분명"
log(f"  부분 주장 '이 쌍이 나아진다': 쌍 AUC Δ {pair_pt:+.4f}, 두 짝 {q0:+.4f} / {q1:+.4f} → {part}")
d38 = 0.5 * ((CNT["B0"]["pred38"] - CNT["A0"]["pred38"]) + (CNT["B1"]["pred38"] - CNT["A1"]["pred38"]))
warn = d38 >= 30
log(f"  gemini-3.8 예측 수 Δ {d38:+.1f} (기준 +30 이상이면 과대 예측 경고) → {'과대 예측 경고' if warn else '경고 없음'}")
allc = all(v for v, _ in cond.values())
cand = "채택" if allc else "기각" if rej else "보류"
log(f"  결론 후보: {cand} (조건 (1)~(6) 모두 참 {tf(allc)}, 기각 조건 {tf(rej)}; M2 Δ {ci(pt, d)}{', 과대 예측 경고' if warn else ''}) {el()}")
