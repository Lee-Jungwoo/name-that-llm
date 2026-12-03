"""실험 14-H21 OOF 평가 (design.md 4장, 5.2, 5.4 R1·R5·R6·R7·R8, selftest). torch venv로 실행합니다.

analysis_v14/H1_style_emb/h1se_eval.py의 틀(군별 BA, 프롬프트 150개 paired bootstrap 1,000회 seed 0과 같은 BOOT 생성 순서,
fold별 Δ, pair_stats, selftest)을 옮겨 썼습니다(import하지 않음). 블렌드·게이트·Sinkhorn은 h1lib import.
- 묶음: train 2,699행 text로 fast_clusters(…, 0.9) (H1 common.py, 노트북 topic_clusters와 같은 분할).
- M_arm = h21lib.set_predict(arm, F_train, 묶음) (시드 3개 평균 로짓 → lsm(·, T_arm)). 집합 모델은 train 라벨을 보지 않으므로 fold 무관.
- MIX = (1 − w)·BLEND(v11 0.6/0.2/0.2) + w·M_arm, w = 0.2 → v11 회사 게이트(특화 LR 입력에 M 없음).
- SK = 게이트 + sinkhorn_balance(ρ 0.35, 10회, 0.5, 2,699행 전체) → argmax. M1 = 게이트 전, M2 = 게이트 뒤.
- 군: BASE, SET(판정), IND(C4 대조), IND0(참고). 가드 C0 DeBERTa: BASE·SET.
저장: out/v14/H21/set_oof.npz, out/v14/H21/h21_eval.json (selftest는 out/v14/H21/selftest/).

사용: python -I -W ignore analysis_v14/H21_set_model/h21_eval.py [--selftest] [--nboot 1000]
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h21lib as L  # noqa: E402
from h21lib import ROOT, W_FIX, gate_rows  # noqa: E402

sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(ROOT / "analysis_v11/H1_assign"))
from common import CLUSTER_DISTANCE, fast_clusters, load_oof  # noqa: E402
from h1lib import DEB_PATHS, LABELS, W_BASE, Blend, bas, fmt, load_base, load_deb, sinkhorn_balance  # noqa: E402

DONE, FAIL = "### H21 평가 끝", "### H21 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--nboot", type=int, default=None)
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
SELF = args.selftest
NBOOT = args.nboot if args.nboot is not None else 1000
OUTD = (L.OUT / "selftest") if SELF else L.OUT
W_RUN = 0.0 if SELF else W_FIX
TOL = 0.0005
K = len(LABELS)
ARMS3 = ("SET", "IND", "IND0")
W_TABLE = (0.1, 0.2, 0.3, 0.5)
L2I = {l: i for i, l in enumerate(LABELS)}
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
         ("claude-fable-5", "glm-5.3"), ("gpt-5.6-luna", "gpt-5.6-sol"), ("gemini-3.6-flash", "gemini-3.7-flash"),
         ("gpt-5.6-sol", "gpt-5.6-terra"), ("gpt-5.5", "kimi-k3")]
TARGET = [("claude-fable-5", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3"), ("glm-5.3", "glm-5.3-flash"),
          ("gemini-3.7-flash", "gemini-3.8-flash")]


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def pmark(a, b):
    return "*" if (a, b) in TARGET else ""


def main():
    D = load_base()
    y, pid, folds, fold = D["y"], D["pid"], D["folds"], D["fold"]
    N = len(y)
    ALL = np.arange(N)
    ids = np.asarray(D["ids"]).astype(str)
    ba = lambda pred, idx=slice(None): bas(y[idx], pred[idx])  # noqa: E731
    per_fold = lambda pred: [ba(pred, b) for _, b in folds]  # noqa: E731
    pf_str = lambda v: " / ".join(f"{x:.4f}" for x in v)  # noqa: E731
    prompts = np.unique(pid)
    rows_of = {p: np.where(pid == p)[0] for p in prompts}
    rng = np.random.default_rng(0)
    BOOT = [np.concatenate([rows_of[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(1000)][:NBOOT]

    def paired_num(pred_b, pred_a):
        d = np.array([bas(y[i], pred_b[i]) - bas(y[i], pred_a[i]) for i in BOOT])
        return ba(pred_b) - ba(pred_a), np.percentile(d, 2.5), np.percentile(d, 97.5), float(np.mean(d > 0))

    def ci(pred):
        d = np.array([bas(y[i], pred[i]) for i in BOOT])
        return f"{ba(pred):.4f} [{np.percentile(d, 2.5):.4f}, {np.percentile(d, 97.5):.4f}]"

    tag = " — SELFTEST (w = 0)" if SELF else ""
    log(f"== 0. 입력 {el()}{tag}")
    DEB = {"H4": load_deb(DEB_PATHS["H4"], D), "C0": load_deb(DEB_PATHS["C0"], D)}
    log(f"  H4: {DEB_PATHS['H4']} | C0: {DEB_PATHS['C0']} | n-gram·LoRA: analysis_v10/oof_v10.npz | 지문 {N}, 프롬프트 {len(prompts)} | "
        f"bootstrap {len(BOOT)}회 (seed 0) | 판정 w {W_RUN} | 블렌드 {fmt(W_BASE)} | 출력 {OUTD}")
    _, y2, train = load_oof()
    assert (y2 == y).all() and (train.id.values.astype(str) == ids).all()
    FE = L.load_features()
    F = FE["train"]["F"]
    ok8 = bool((FE["train"]["ids"] == ids).all() and F.shape == (N, L.N_F + L.N_S) and np.isfinite(F).all())

    log(f"\n== 1. 묶음과 집합 모델 점수 {el()}")
    CL = fast_clusters(train.text.tolist(), CLUSTER_DISTANCE)
    cs = np.bincount(CL)
    log(f"  train 묶음 fast_clusters(거리 {CLUSTER_DISTANCE}): {len(cs)}개 (설계 197) | 크기 최소 {cs.min()}, 중앙 {int(np.median(cs))}, 최대 {cs.max()} | "
        f"크기 1 {int((cs == 1).sum())}개, 18 초과 {int((cs > 18).sum())}개")
    SM = L.SetModels()
    log(f"  모델 {L.MODELS}: T {SM.meta['T']}, 시드 T {SM.meta['T_seed']}, 고른 epoch {SM.meta['best_epoch']}")
    MM = {a: SM.predict(a, F, CL) for a in ARMS3}
    for sd in L.SEEDS:
        MM[f"SET_s{sd}"] = SM.predict("SET", F, CL, seed=sd)
    for a in MM:
        log(f"  M_{a}: 단독 argmax BA {ba(MM[a].argmax(1)):.4f} | fold별 {pf_str(per_fold(MM[a].argmax(1)))} | NLL {-MM[a][ALL, y].mean():.4f}")
    log(f"  참고 f argmax(풀 반 A n-gram) BA {ba(F[:, :L.N_F].argmax(1)):.4f}")

    log(f"\n== 2. 재현 점검 R5·R7·R8 {el()}")
    perm = np.random.default_rng(0).permutation(N)
    inv = np.argsort(perm)
    r5 = max(float(np.abs(SM.predict(a, F[perm], CL[perm])[inv] - MM[a]).max()) for a in ARMS3)
    ok5 = r5 <= 1e-5
    log(f"  R5 행 순서를 섞어(seed 0) set_predict → 되돌린 값 − 원래 값 최대 절대 차이(SET·IND·IND0) {r5:.3g} (≤ 1e-5) -> {'맞음' if ok5 else '틀림'}")
    again = max(float(np.abs(SM.predict(a, F, CL) - MM[a]).max()) for a in ARMS3)
    SM2 = L.SetModels()
    reload = max(float(np.abs(SM2.predict(a, F, CL) - MM[a]).max()) for a in ARMS3)
    fn = max(float(np.abs(L.set_predict(a, F, CL) - MM[a]).max()) for a in ARMS3)
    ok7 = again == 0 and reload == 0 and fn == 0
    log(f"  R7 두 번 부른 값 차이 {again:.3g}, 저장 가중치를 다시 읽은 값 차이 {reload:.3g}, set_predict 함수 값 차이 {fn:.3g} (모두 0) -> "
        f"{'맞음' if ok7 else '틀림'}")
    fin = all(np.isfinite(MM[a]).all() for a in MM)
    ok8 = ok8 and fin
    log(f"  R8 피처 행 순서 = oof_v10 ids {tf((FE['train']['ids'] == ids).all())}, F·M 모두 유한 {tf(np.isfinite(F).all() and fin)} -> {'맞음' if ok8 else '틀림'}")
    if not (ok5 and ok7 and ok8):
        log(f"{FAIL}: 재현 점검 R5·R7·R8 어긋남 (R5 {tf(ok5)}, R7 {tf(ok7)}, R8 {tf(ok8)})")
        sys.exit(2)

    log(f"\n== 3. BASE와 재현 점검 R1·R6 (허용 ±{TOL}) {el()}")
    BL = {dn: Blend(D["ng"], D["lora"], DEB[dn], y, folds) for dn in DEB}

    def arm(bl, mix):
        g = bl.gate(mix)
        return dict(LP=g, M1=mix.argmax(1), M2=g.argmax(1), SK=sinkhorn_balance(g).argmax(1))

    PR = {(dn, "BASE"): arm(BL[dn], BL[dn].blend(W_BASE)) for dn in BL}
    ok1 = True
    for lab, key, ref in zip(("M1 블렌드", "게이트 뒤(M2)", "게이트 + Sinkhorn(SK)"), ("M1", "M2", "SK"), (0.6342, 0.6420, 0.6446)):
        v = ba(PR[("H4", "BASE")][key])
        ok = abs(v - ref) <= TOL + 1e-12
        ok1 &= ok
        log(f"  R1 H4 BASE {lab}: {v:.4f} (기대 {ref:.4f}) {'맞음' if ok else '틀림'}")
    log(f"  참고 C0 BASE: M1 {ba(PR[('C0', 'BASE')]['M1']):.4f}, M2 {ba(PR[('C0', 'BASE')]['M2']):.4f}, SK {ba(PR[('C0', 'BASE')]['SK']):.4f}")
    r6 = max(float(np.abs(gate_rows(BL[dn], BL[dn].blend(W_BASE), ALL) - BL[dn].gate(BL[dn].blend(W_BASE))).max()) for dn in BL)
    ok6 = r6 == 0
    log(f"  R6 gate_rows(B, ALL) − Blend.gate(B) 최대 절대 차이(H4·C0) {r6:.3g} (정확히 0) -> {'맞음' if ok6 else '틀림'}")
    if not (ok1 and ok6):
        log(f"{FAIL}: 재현 점검 R1·R6 어긋남")
        sys.exit(2)

    log(f"\n== 4. 군별 OOF BA (MIX = (1 − w)·BLEND + w·M, w {W_RUN} → 회사 게이트) {el()}")
    MIX = lambda dn, M, w=W_RUN: (1 - w) * BL[dn].blend(W_BASE) + w * M  # noqa: E731
    for a in MM:
        PR[("H4", a)] = arm(BL["H4"], MIX("H4", MM[a]))
    PR[("C0", "SET")] = arm(BL["C0"], MIX("C0", MM["SET"]))
    ARMS = {"H4": ["BASE", *ARMS3], "C0": ["BASE", "SET"]}
    log(f"  {'DeBERTa':8s} {'군':5s} {'M1':>7s} {'M2':>7s} {'SK':>7s} | M2 fold별 | SK fold별")
    for dn in ARMS:
        for a in ARMS[dn]:
            p = PR[(dn, a)]
            log(f"  {dn:8s} {a:5s} {ba(p['M1']):7.4f} {ba(p['M2']):7.4f} {ba(p['SK']):7.4f} | {pf_str(per_fold(p['M2']))} | {pf_str(per_fold(p['SK']))}")
    log("  군별 95% 구간 (bootstrap):")
    for dn in ARMS:
        for a in ARMS[dn]:
            log(f"    {dn} {a}: M2 {ci(PR[(dn, a)]['M2'])} | SK {ci(PR[(dn, a)]['SK'])}")

    log(f"\n== 5. 차이 Δ (같은 행 짝 BA 차이): 점 추정 [95% 구간] P(Δ>0) (프롬프트 150개 paired bootstrap {len(BOOT)}회, seed 0) | "
        f"fold별 Δ | Δ>0 fold 수 {el()}")
    NUM, FD = {}, {}
    DIFFS = [("H4", "SET", "BASE"), ("H4", "IND", "BASE"), ("H4", "IND0", "BASE"), ("H4", "SET", "IND"), ("H4", "IND", "IND0"),
             ("C0", "SET", "BASE")]
    for dn, a, b in DIFFS:
        log(f"  [{dn}: {a} − {b}]")
        for key in ("SK", "M2", "M1"):
            pa, pb = PR[(dn, a)][key], PR[(dn, b)][key]
            v, lo, hi, p = NUM[(dn, a, b, key)] = paired_num(pa, pb)
            fd = FD[(dn, a, b, key)] = np.array(per_fold(pa)) - np.array(per_fold(pb))
            log(f"    {key}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | fold별 Δ " + " / ".join(f"{x:+.4f}" for x in fd)
                + f" | Δ>0 fold {int((fd > 0).sum())}/5")

    if SELF:
        log(f"\n== SELFTEST (w = 0): 모든 Δ가 정확히 0인지 {el()}")
        bad = [(k, NUM[k][0]) for k in NUM if NUM[k][0] != 0] + [(k, FD[k].tolist()) for k in FD if (FD[k] != 0).any()]
        same = all((PR[(dn, a)][m] == PR[(dn, "BASE")][m]).all() for dn in ARMS for a in ARMS[dn] for m in ("M1", "M2", "SK"))
        same_s = all((PR[("H4", f"SET_s{sd}")]["SK"] == PR[("H4", "BASE")]["SK"]).all() for sd in L.SEEDS)
        gmax = max(float(np.abs(PR[(dn, a)]["LP"] - PR[(dn, "BASE")]["LP"]).max()) for dn in ARMS for a in ARMS[dn])
        log(f"  Δ 점 추정 {len(NUM)}개·fold별 Δ {len(FD)}줄 중 0 아님 {len(bad)}개 {bad[:5]} | 예측이 BASE와 모두 같음 {tf(same)} "
            f"(시드 하나짜리도 {tf(same_s)}) | 게이트 뒤 log 확률 − BASE 최대 절대 차이 {gmax:.3g}")
        if bad or not same or not same_s:
            log(f"{FAIL}: selftest 어긋남")
            sys.exit(2)
        log("  selftest 통과")

    log(f"\n== 6. 바뀐 지문 (H4, BASE → 군) {el()}")
    CH = {}
    for a in ARMS3:
        for key in ("M2", "SK"):
            pb, pa = PR[("H4", "BASE")][key], PR[("H4", a)][key]
            ch = pa != pb
            okb, oka = pb == y, pa == y
            CH[(a, key)] = (int(ch.sum()), int((ch & ~okb & oka).sum()), int((ch & okb & ~oka).sum()))
            log(f"  [{a} {key}] 바뀐 지문 {CH[(a, key)][0]}개: 고침(BASE 오답 → 정답) {CH[(a, key)][1]}, 망침(BASE 정답 → 오답) "
                f"{CH[(a, key)][2]}, 둘 다 오답 {int((ch & ~okb & ~oka).sum())}")

    def pair_stats(lp, p, a, b):
        ia, ib = L2I[a], L2I[b]
        ab, ba_ = int(((y == ia) & (p == ib)).sum()), int(((y == ib) & (p == ia)).sum())
        ra, rb = (p[y == ia] == ia).mean(), (p[y == ib] == ib).mean()
        m = np.isin(y, [ia, ib])
        auc = roc_auc_score(y[m] == ia, lp[m, ia] - lp[m, ib])
        return ab + ba_, ab, ba_, ra, rb, auc

    log(f"\n== 7. 8쌍 표 (H4, BASE → IND → SET): 상호 오답(A→B + B→A), A→B / B→A, recall A, recall B, 쌍 AUC {el()}")
    PS = {}
    SEQ = ("BASE", "IND", "SET")
    SKLP = {a: sinkhorn_balance(PR[("H4", a)]["LP"]) for a in SEQ}
    for key in ("M2", "SK"):
        log(f"  [{key}: {'게이트 뒤 (Sinkhorn 전)' if key == 'M2' else '게이트 뒤 + Sinkhorn'}]")
        log("  | 쌍 | 상호 오답 | A→B / B→A | recall A | recall B | 쌍 AUC |")
        log("  |---|---|---|---|---|---|")
        for a, b in PAIRS:
            s = [PS.setdefault((key, an, a, b), pair_stats(PR[("H4", an)]["LP"] if key == "M2" else SKLP[an], PR[("H4", an)][key], a, b))
                 for an in SEQ]
            log(f"  | {pmark(a, b)}{a} · {b} | {s[0][0]} → {s[1][0]} → {s[2][0]} ({s[2][0] - s[0][0]:+d}) | "
                + " → ".join(f"{x[1]}/{x[2]}" for x in s) + " | " + " → ".join(f"{x[3]:.3f}" for x in s) + " | "
                + " → ".join(f"{x[4]:.3f}" for x in s) + " | " + " → ".join(f"{x[5]:.3f}" for x in s) + f" ({s[2][5] - s[0][5]:+.3f}) |")
        tot = [sum(PS[(key, an, a, b)][0] for a, b in PAIRS) for an in SEQ]
        wr = [int((PR[("H4", an)][key] != y).sum()) for an in SEQ]
        log(f"  8쌍 상호 오답 합 {' → '.join(map(str, tot))} | 전체 오답 {' → '.join(map(str, wr))}")
        log("  목표 4쌍 상호 오답 (BASE → IND → SET): " + ", ".join(
            f"{a} · {b} {PS[(key, 'BASE', a, b)][0]} → {PS[(key, 'IND', a, b)][0]} → {PS[(key, 'SET', a, b)][0]}" for a, b in TARGET))
    log("\n  라벨별 SK recall (H4, BASE → IND → SET):")
    rec = lambda p, i: float((p[y == i] == i).mean())  # noqa: E731
    for i, l in enumerate(LABELS):
        r = [rec(PR[("H4", a)]["SK"], i) for a in SEQ]
        log(f"    {l:24s} {r[0]:.3f} → {r[1]:.3f} → {r[2]:.3f} (SET − BASE {r[2] - r[0]:+.3f})")

    log(f"\n== 8. 참고 표 (판정에 안 씀) {el()}")
    bh = BL["H4"]
    base_sk = PR[("H4", "BASE")]["SK"]
    log(f"  w 표 (H4 SET): w, M1, M2, SK, Δ_SK(− BASE) | BASE SK {ba(base_sk):.4f}")
    WT = {}
    for w in W_TABLE:
        WT[w] = arm(bh, MIX("H4", MM["SET"], w))
        log(f"    w {w:.1f}: M1 {ba(WT[w]['M1']):.4f}, M2 {ba(WT[w]['M2']):.4f}, SK {ba(WT[w]['SK']):.4f}, Δ_SK {ba(WT[w]['SK']) - ba(base_sk):+.4f} | "
            f"SK fold별 {pf_str(per_fold(WT[w]['SK']))}")
    picks, nlp = [], np.zeros((N, K))
    for a_, b_ in folds:
        i = int(np.argmax([ba(WT[w]["SK"], a_) for w in W_TABLE]))
        picks.append(W_TABLE[i])
        nlp[b_] = WT[W_TABLE[i]]["LP"][b_]
    nsk = sinkhorn_balance(nlp).argmax(1)
    log(f"  nested w (fold k를 뺀 4개 fold의 SK BA가 가장 높은 w, 같으면 작은 w): 고른 w fold별 {picks} | SK {ba(nsk):.4f} "
        f"(Δ {ba(nsk) - ba(base_sk):+.4f})")
    sd_d = [ba(PR[("H4", f"SET_s{sd}")]["SK"]) - ba(base_sk) for sd in L.SEEDS]
    log("  시드 하나짜리 SET의 Δ_SK(− BASE): " + ", ".join(f"시드 {sd} {d:+.4f}" for sd, d in zip(L.SEEDS, sd_d))
        + f" | 범위 [{min(sd_d):+.4f}, {max(sd_d):+.4f}] | 시드 3개 평균 군 {NUM[('H4', 'SET', 'BASE', 'SK')][0]:+.4f}")

    OUTD.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTD / "set_oof.npz", ids=ids, y=y, fold=fold, clusters=CL, w=np.array(W_RUN), selftest=np.array(SELF),
                        **{f"M_{a}": MM[a] for a in MM})
    v1, lo1, hi1, p1 = NUM[("H4", "SET", "BASE", "SK")]
    f1 = int((FD[("H4", "SET", "BASE", "SK")] > 0).sum())
    c1 = v1 >= 0.0040 and p1 >= 0.90 and f1 >= 4
    v4 = NUM[("H4", "SET", "IND", "SK")][0]
    g1 = NUM[("C0", "SET", "BASE", "SK")][0]
    J = dict(selftest=SELF, w=W_RUN, n_clusters=int(len(cs)),
             base=dict(M1=ba(PR[("H4", "BASE")]["M1"]), M2=ba(PR[("H4", "BASE")]["M2"]), SK=ba(base_sk)),
             arms={f"{dn}_{a}": dict(M1=ba(PR[(dn, a)]["M1"]), M2=ba(PR[(dn, a)]["M2"]), SK=ba(PR[(dn, a)]["SK"]),
                                     SK_fold=per_fold(PR[(dn, a)]["SK"])) for dn in ARMS for a in ARMS[dn]},
             diffs={f"{dn}:{a}-{b}:{k}": dict(d=NUM[(dn, a, b, k)][0], lo=NUM[(dn, a, b, k)][1], hi=NUM[(dn, a, b, k)][2],
                                               p=NUM[(dn, a, b, k)][3], fold=FD[(dn, a, b, k)].tolist(),
                                               n_fold_pos=int((FD[(dn, a, b, k)] > 0).sum())) for dn, a, b, k in NUM},
             changed={f"{a}_{k}": dict(changed=v[0], fix=v[1], brk=v[2]) for (a, k), v in CH.items()},
             seed_single_dSK=sd_d, nested_w=picks, nested_dSK=ba(nsk) - ba(base_sk),
             C1=dict(d=v1, lo=lo1, hi=hi1, p=p1, n_fold_pos=f1, ok=bool(c1)), C4=dict(d=v4, ok=bool(v4 > 0)), G1=dict(d=g1, ok=bool(g1 >= 0)),
             reject_dSK_le0=bool(v1 <= 0))
    (OUTD / "h21_eval.json").write_text(json.dumps(J, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"\n== 9. 저장: {OUTD / 'set_oof.npz'}, {OUTD / 'h21_eval.json'} {el()}")

    log(f"\n== 판정 입력 (design 7장, 실행 전 고정. 판정은 S2){tag} {el()}")
    log(f"  C1 H4 Δ_SK(SET − BASE) {v1:+.4f} ({v1:+.6f}) [{lo1:+.4f}, {hi1:+.4f}] (≥ +0.0040), P(Δ>0) {p1:.3f} (≥ 0.90), "
        f"Δ>0 fold {f1}/5 (≥ 4/5) -> {tf(c1)}")
    log(f"  C4 H4 Δ_SK(SET − IND) {v4:+.4f} ({v4:+.6f}) [{NUM[('H4', 'SET', 'IND', 'SK')][1]:+.4f}, {NUM[('H4', 'SET', 'IND', 'SK')][2]:+.4f}] "
        f"P(Δ>0) {NUM[('H4', 'SET', 'IND', 'SK')][3]:.3f} (기준 점 추정 > 0) -> {tf(v4 > 0)}")
    log(f"  G1 C0 DeBERTa Δ_SK(SET − BASE) {g1:+.4f} ({g1:+.6f}) (≥ 0) -> {tf(g1 >= 0)}")
    log(f"  참고 Δ_SK IND − BASE {NUM[('H4', 'IND', 'BASE', 'SK')][0]:+.4f}, IND0 − BASE {NUM[('H4', 'IND0', 'BASE', 'SK')][0]:+.4f} | "
        f"SET SK 고침/망침 {CH[('SET', 'SK')][1]}/{CH[('SET', 'SK')][2]} (바뀐 {CH[('SET', 'SK')][0]})")
    log(f"  (기각 규칙 확인용) Δ_SK(SET − BASE) ≤ 0 -> {tf(v1 <= 0)}. C2·C3은 sim_h21.log")
    log(f"\n{DONE} {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
