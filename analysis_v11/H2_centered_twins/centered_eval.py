"""실험 11-H2 평가 (CPU, 가벼움): M1~M4, 프롬프트 150개 단위 paired bootstrap, 진단.

  --check  재현 점검만 (cent 결과 없이): 기준선 n5000_bal의 n-gram 단독 BA 0.5012 / 게이트 뒤 BA 0.6390,
           커널 n-gram(v8) 게이트 뒤 0.6387, H1 할당(S1 방식) 커널 n-gram 0.7783(정답) / 0.7668(군집)
  (인자 없음)  점검 + 후보 표 (out/v11/H2/oof_cent.npz 필요)

후보: 기준선 n5000_bal / 중심화만(β 1) / Twins β 0.5 (판정) / 참고 β 0.25, 0.75. 검증 방식: 군집(판정) / 정답(참고).
점수 섞기(설계 3.4절): L = log_softmax(S / T), T는 GRID에서 OOF NLL 최소(cent는 cent 점수를 쓰는 지문으로 고름).
  L_tw = (1 − β) L_raw + β L_cent (묶음 크기 n_c >= 6인 지문만, 나머지는 L_raw). L_tw를 v10 블렌드의 n-gram 자리에 넣음.
지표: M1 n-gram 단독 argmax, M2 게이트 뒤 argmax, M3 M2에 center_by_cluster(강도 0.5, 크기 2~18) 뒤 argmax,
      M4 M2(log_softmax)에 H1 할당(묶음마다 직사각 Hungarian, 18 초과 묶음의 남는 행은 argmax). M3·M4의 묶음은 그 검증 방식의 묶음.
사용: .venv/bin/python -I -W ignore analysis_v11/H2_centered_twins/centered_eval.py [--check] > analysis_v11/H2_centered_twins/logs/centered_eval.log
"""
import json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.metrics import balanced_accuracy_score as bas

from h2common import EVAL_LABELS, MIN_GROUP, OUT, ROOT, Eval, assign_s1, center_by_cluster, purity, topic_clusters  # noqa: E402

T0 = time.time()
CHECK = "--check" in sys.argv
E = Eval()
y, prompt = E.y, E.prompt
base = np.load(ROOT / "out/pool/ngram_oof_n5000_bal.npz")["oof_ng"]
kern = E.z["ng_logits"]
cpath = OUT / "clusters.npy"
if cpath.exists():
    cl = np.load(cpath)
else:
    tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    assert (tr.prompt_id.values == prompt).all()
    cl = topic_clusters(tr.text.astype(str).tolist(), 0.9)
GROUPS = {"군집": cl, "정답": prompt}
sz = pd.Series(cl).value_counts()
n_c = {"군집": sz.reindex(cl).values, "정답": pd.Series(prompt).value_counts().reindex(prompt).values}


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def preds(ng, mode, m1=None):
    """반환: M1~M4 예측과 게이트 뒤 log p."""
    _, out = E.gated(ng)
    g = GROUPS[mode]
    return dict(M1=(ng if m1 is None else m1).argmax(1), M2=out.argmax(1),
                M3=center_by_cluster(out, g, 0.5).argmax(1), M4=assign_s1(log_softmax(out, axis=1), g))


def ok(v, ref, tol):
    return f"{'맞음' if abs(v - ref) <= tol else '틀림'} (기대 {ref}, 허용 ±{tol})"


print(f"== 점검 {el()}", flush=True)
print(f"  군집: train 2,699개, 거리 0.9 -> {len(sz)}묶음 {ok(len(sz), 197, 0)}, 순도(행 가중 최빈 프롬프트 비율) "
      f"{purity(cl, prompt):.4f} {ok(round(purity(cl, prompt), 3), 0.983, 0.001)} | 크기 18 {(sz == 18).sum()}개, 18 초과 {(sz > 18).sum()}개", flush=True)
P = {}
for mode in GROUPS:
    P[("기준선", mode)] = preds(base, mode)
pb = P[("기준선", "군집")]
print(f"  기준선 n5000_bal: n-gram 단독 BA {bas(y, pb['M1']):.4f} {ok(round(bas(y, pb['M1']), 4), 0.5012, 0.0001)}, "
      f"게이트 뒤 BA {bas(y, pb['M2']):.4f} {ok(round(bas(y, pb['M2']), 4), 0.6390, 0.0001)}", flush=True)
for mode in GROUPS:
    pk = preds(kern, mode)
    if mode == "군집":
        print(f"  커널 n-gram(v8): 게이트 뒤 BA {bas(y, pk['M2']):.4f} {ok(round(bas(y, pk['M2']), 4), 0.6387, 0.0001)}", flush=True)
    ref = 0.7668 if mode == "군집" else 0.7783
    print(f"  H1 할당 재현 (S1 방식을 직접 구현: 게이트 뒤 log_softmax에 묶음마다 scipy linear_sum_assignment, 18 초과 묶음의 남는 행은 argmax; "
          f"analysis_v11/H1_*/에 할당 함수 없음), 커널 n-gram, {mode} 묶음: BA {bas(y, pk['M4']):.4f} {ok(bas(y, pk['M4']), ref, 0.002)}", flush=True)
print(f"  기준선 n5000_bal M3 / M4: 군집 {bas(y, P[('기준선', '군집')]['M3']):.4f} / {bas(y, P[('기준선', '군집')]['M4']):.4f}, "
      f"정답 {bas(y, P[('기준선', '정답')]['M3']):.4f} / {bas(y, P[('기준선', '정답')]['M4']):.4f} {el()}", flush=True)
if CHECK:
    print("EVAL_CHECK_DONE", flush=True)
    sys.exit(0)

cz = np.load(OUT / "oof_cent.npz")
cm = json.loads((OUT / "canon_meta.json").read_text())
T_raw = E.best_t(base)
L_raw = E.lsm(base, T_raw)
CANDS = [("중심화만 (β 1)", 1.0), ("Twins β 0.5", 0.5), ("참고 β 0.25", 0.25), ("참고 β 0.75", 0.75)]
info = {}
for mode, key in (("군집", "oof_cluster"), ("정답", "oof_oracle")):
    S_c = cz[key]
    mask = n_c[mode] >= MIN_GROUP
    rows = np.where(mask)[0]
    T_c = E.best_t(S_c, rows)
    L_c = E.lsm(S_c, T_c)
    info[mode] = dict(mask=mask, T_c=T_c)
    print(f"\n  {mode}: cent 점수를 쓰는 지문 {mask.sum()} / {len(y)} (raw만 쓴 지문 {(~mask).sum()}), 온도 raw {T_raw} / cent {T_c}", flush=True)
    for name, beta in CANDS:
        L = np.where(mask[:, None], (1 - beta) * L_raw + beta * L_c, L_raw)
        P[(name, mode)] = preds(L, mode)
    print(f"  {mode} 후보 계산 끝 {el()}", flush=True)

print(f"\n== 결과표: BA (Δ = 후보 − 기준선 n5000_bal, 프롬프트 150개 단위 paired bootstrap 1,000회 seed 0: [95% 구간], P(Δ>0)) {el()}")
print("  M1 n-gram 단독 | M2 게이트 뒤 | M3 test 파이프라인(M2 + 점수 중심화 0.5) | M4 H1 할당 뒤")
BOOT = {}
for mode in ("군집", "정답"):
    print(f"\n  [{mode} 방식]")
    print(f"  {'후보':16s} {'M1':>7s} {'M2':>7s} {'M3':>7s} {'M4':>7s}")
    for name in ["기준선"] + [c for c, _ in CANDS]:
        p = P[(name, mode)]
        print(f"  {name:16s} " + " ".join(f"{bas(y, p[m]):7.4f}" for m in ("M1", "M2", "M3", "M4")), flush=True)
    for name, _ in CANDS:
        parts = []
        for m in ("M1", "M2", "M3", "M4"):
            d, lo, hi, pp = E.boot(P[("기준선", mode)][m], P[(name, mode)][m])
            BOOT[(name, mode, m)] = (d, lo, hi, pp)
            parts.append(f"{m} {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P {pp:.3f}")
        print(f"  Δ {name:14s} " + " | ".join(parts), flush=True)

print(f"\n== 판정 대상 (Twins β 0.5, 군집 방식; 판정은 S2가 함)")
for m in ("M2", "M3", "M4"):
    d, lo, hi, pp = BOOT[("Twins β 0.5", "군집", m)]
    print(f"  {m} Δ {d:+.4f} [95% {lo:+.4f}, {hi:+.4f}] P(Δ>0) {pp:.3f}")
print("  보조 후보 (중심화만 β 1, 군집): " + " | ".join(
    f"{m} Δ {BOOT[('중심화만 (β 1)', '군집', m)][0]:+.4f} P {BOOT[('중심화만 (β 1)', '군집', m)][3]:.3f}" for m in ("M2", "M3", "M4")))

print(f"\n== 진단 {el()}")
print(f"  k = {cm['k']} (규칙으로 고른 k {cm['k_rule']}), 포착률 중앙값 {cm['capture_median']} -> 고른 k {cm['capture_k']:.4f}")
print(f"  남은 풀 행 {cm['pool_kept']:,} (묶음 {cm['pool_groups']:,}개), 라벨별 " +
      ", ".join(f"{EVAL_LABELS[i]} {c}" for i, c in enumerate(cm["pool_kept_by_label"])))
print(f"  군집 {cm['n_clusters']}개, 순도 {cm['cluster_purity']:.4f}, raw만 쓴 검증 지문(군집 n_c < 6) {int((~info['군집']['mask']).sum())}")
print(f"  fit: fold별 {np.round(cz['fold_min'], 1).tolist()}분, 합 {cz['fold_min'].sum():.1f}분, 최대 메모리(RssAnon) {float(cz['peak_anon_gb']):.2f}GB "
      f"(예상 {float(cz['need_gb']):.2f}GB), 학습 행렬 nnz {(cz['nnz_fit'] / 1e6).round(1).tolist()}M, liblinear 반복 {cz['n_iter'].tolist()}")
for mode in ("군집", "정답"):
    for name in ("Twins β 0.5", "중심화만 (β 1)"):
        pa, pb2 = P[("기준선", mode)]["M2"], P[(name, mode)]["M2"]
        ch = pa != pb2
        print(f"  {mode} {name}: 게이트 뒤(M2) 예측이 바뀐 지문 {ch.sum()}개 | 고침 {(ch & (pb2 == y)).sum()}, 망침 {(ch & (pa == y)).sum()}")
pa, pb2 = P[("기준선", "군집")]["M2"], P[("Twins β 0.5", "군집")]["M2"]
print("  라벨별 recall 변화 (Twins β 0.5, 군집, M2, |변화| >= 0.01):")
for i in range(18):
    d = (pb2[y == i] == i).mean() - (pa[y == i] == i).mean()
    if abs(d) >= 0.01:
        print(f"    {EVAL_LABELS[i]:24s} {d:+.3f}")
print("  fold별 n-gram 단독 BA (M1):")
for mode in ("군집", "정답"):
    for name in ["기준선", "중심화만 (β 1)", "Twins β 0.5"]:
        p = P[(name, mode)]["M1"]
        print(f"    {mode} {name:14s} " + str([round(float(bas(y[b], p[b])), 3) for _, b in E.folds]))
print("EVAL_DONE", flush=True)
