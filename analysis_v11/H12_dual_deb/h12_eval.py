"""실험 11-H12 평가 (CPU, 재학습 없음): DeBERTa 분기 자리에 DeBERTa 두세 개의 log 확률 평균을 넣은 v10 블렌드 -> 회사 게이트 -> Sinkhorn.

설계: analysis_v11/H12_dual_deb/design.md (2·3·4·5장). 판정은 S2가 합니다. 이 스크립트는 숫자만 냅니다.
  - analysis_v11/H4_deb_stage1_ep2/h4_eval.py를 import만 합니다(고치지 않음). sys.argv = ["h4_eval.py"]로 두어 기본 경로(H4, C0)를
    읽게 하고, import 때 BASE·H4·C0 평가가 한 번 돌아 로그 앞쪽에 찍힙니다(재현 점검).
  - 섞기(설계 3.1절): 모델마다 T_m = best_t(logits_m), L_m = lsm(logits_m, T_m), 구성원 L_m의 산술 평균(같은 가중치).
    그 값을 h4_eval.evaluate에 DeBERTa 로짓으로 넣습니다(evaluate가 DeBERTa 자리 온도를 같은 격자로 다시 맞춤).
  - 조합(설계 2장): D1 = v10 + H4(판정군), D2 = v10 + C0, D3 = H4 + C0, D4 = v10 + H4 + C0, S0 = v10 + v10(코드 점검).
  - 부트스트랩: h4_eval.BOOT (프롬프트 150개 단위 paired bootstrap 1,000회, rng seed 0)를 h4_eval.paired_num으로 그대로 씁니다.
사용: .venv/bin/python -I -W ignore analysis_v11/H12_dual_deb/h12_eval.py >> analysis_v11/H12_dual_deb/logs/h12_eval.log
"""
import sys
import time
from pathlib import Path

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis_v11/H4_deb_stage1_ep2"))  # -I는 스크립트 폴더를 sys.path에 넣지 않으므로 직접 넣음
sys.argv = ["h4_eval.py"]

import numpy as np  # noqa: E402

print("== h4_eval import 시작 (BASE·H4·C0 평가가 여기서 돎, 재현 점검용)", flush=True)
import h4_eval as H  # noqa: E402

print(f"\n== h4_eval import 끝 [{(time.time() - T0) / 60:.1f}분]", flush=True)
assert "C0" in H.DEB, "C0 OOF가 없습니다 (out/v11/H4/c0/ntl_deb_v11c0_oof.npz)."

y, ba, folds, lsm, best_t = H.y, H.ba, H.folds, H.lsm, H.best_t
SINGLE = {"v10": "BASE", "H4": "H4", "C0": "C0"}  # 구성원 이름 -> h4_eval.DEB 키
COMBOS = {"D1": ("v10", "H4"), "D2": ("v10", "C0"), "D3": ("H4", "C0"), "D4": ("v10", "H4", "C0"), "S0": ("v10", "v10")}

# 1. 구성원 온도와 온도 보정 뒤 log 확률 (섞기 전)
T_m = {m: best_t(H.DEB[k]) for m, k in SINGLE.items()}
L_m = {m: lsm(H.DEB[k], T_m[m]) for m, k in SINGLE.items()}
MIX = {c: np.mean([L_m[m] for m in mem], axis=0) for c, mem in COMBOS.items()}

# 2. 섞은 값을 DeBERTa 자리에 넣고 h4_eval.evaluate (블렌드 -> 게이트 -> Sinkhorn, M3, nested)
R = {"BASE": H.R["BASE"], "H4": H.R["H4"], "C0": H.R["C0"]}
for c, mem in COMBOS.items():
    print(f"== {c} = {' + '.join(mem)} 평가 [{(time.time() - T0) / 60:.1f}분]", flush=True)
    R[c] = H.evaluate(MIX[c], verbose=False)
    r = R[c]
    print(f"  다시 맞춘 온도 {r['T']} | M0 {ba(r['M0']):.4f}, M1 {ba(r['M1']):.4f}, M2 {ba(r['M2']):.4f}, +Sinkhorn {ba(r['SK']):.4f}, "
          f"M3 {ba(r['M3']):.4f}, nested 게이트 {ba(r['gate_nested']):.4f} | fold별 M2 {H.per_fold(r['M2'])} | "
          f"게이트가 바꾼 지문 {(r['M1'] != r['M2']).sum()}개 | nested 가중치: " + "; ".join(H.fmt(w) for w in r["picks"]), flush=True)

# 3. 재현 점검 (설계 3.3절)
print("\n== 재현 점검 (설계 3.3절)")
chk = []
for lab, v, ref, tol in (("BASE M0 DeBERTa 단독", ba(R["BASE"]["M0"]), 0.5765, 0.0005),
                         ("BASE M1 블렌드", ba(R["BASE"]["M1"]), 0.6320, 0.0005),
                         ("BASE M2 게이트 뒤", ba(R["BASE"]["M2"]), 0.6383, 0.0005),
                         ("BASE 게이트 + Sinkhorn", ba(R["BASE"]["SK"]), 0.6390, 0.0005),
                         ("H4 M0 DeBERTa 단독", ba(R["H4"]["M0"]), 0.5972, 0.0005),
                         ("H4 M2 게이트 뒤", ba(R["H4"]["M2"]), 0.6420, 0.0005),
                         ("D1 M0 DeBERTa 단독 (S1 예비값)", ba(R["D1"]["M0"]), 0.5913, 0.002)):
    ok = abs(v - ref) <= tol
    chk.append(ok)
    print(f"  {lab}: {v:.4f} (기대 {ref:.4f}, 허용 ±{tol}) {'맞음' if ok else '틀림'}")
d_s0 = ba(R["S0"]["M2"]) - ba(R["BASE"]["M2"])
n_s0 = int((R["S0"]["M2"] != R["BASE"]["M2"]).sum())
ok = d_s0 == 0 and n_s0 == 0
chk.append(ok)
print(f"  S0(v10 + v10) M2 {ba(R['S0']['M2']):.4f} - BASE M2 {ba(R['BASE']['M2']):.4f} = {d_s0:+.4f}, 예측이 다른 지문 {n_s0}개 (기대 차이 0) "
      f"{'맞음' if ok else '틀림'}")
print(f"  재현 점검 전체: {'모두 맞음' if all(chk) else '틀린 항목 있음 (판정하지 말고 원인을 찾아야 함)'}")

# 4. 요약 표
NAMES = ["BASE", "H4", "C0", "D1", "D2", "D3", "D4", "S0"]
KEYS = (("M0", "M0 DeBERTa 단독"), ("M1", "M1 블렌드"), ("M2", "M2 게이트 뒤"), ("SK", "게이트 + Sinkhorn"), ("M3", "M3 점수 중심화"),
        ("gate_nested", "nested 게이트 뒤"))
print("\n== 요약 표 (OOF BA, S0는 코드 점검용)")
print(f"  {'':6s} {'M0 단독':>8s} {'M1 블렌드':>9s} {'M2 게이트':>9s} {'+Sinkhorn':>9s} {'M3 중심화':>9s} {'nested게이트':>11s}")
for n in NAMES:
    r = R[n]
    print(f"  {n:6s} {ba(r['M0']):8.4f} {ba(r['M1']):9.4f} {ba(r['M2']):9.4f} {ba(r['SK']):9.4f} {ba(r['M3']):9.4f} {ba(r['gate_nested']):11.4f}")

# 5. 차이 표
print("\n== 차이: 점 추정 [95% 구간] P(Δ>0) (프롬프트 150개 paired bootstrap 1,000회, seed 0, h4_eval.BOOT)")
PAIRS = [(x, "BASE") for x in ("H4", "C0", "D1", "D2", "D3", "D4")] + [("D1", "H4")]
NUM = {}
for bn, an in PAIRS:
    print(f"  [{bn} - {an}]", flush=True)
    for key, lab in KEYS:
        v, lo, hi, p = NUM[(bn, an, key)] = H.paired_num(R[bn][key], R[an][key])
        print(f"    {lab:16s}: {v:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f}")

# 6. fold별 M2
print("\n== fold별 M2 게이트 뒤 BA (analysis_v4 fold 0 ~ 4)")
for n in NAMES[:-1]:
    print(f"  {n:6s}: {H.per_fold(R[n]['M2'])}")
fd = [ba(R["D1"]["M2"], b) - ba(R["BASE"]["M2"], b) for _, b in folds]
npos = sum(d > 0 for d in fd)
print(f"  fold별 Δ(D1 - BASE): " + " / ".join(f"{d:+.4f}" for d in fd) + f" | 양수 fold {npos} / 5")
fd4 = [ba(R["D1"]["M2"], b) - ba(R["H4"]["M2"], b) for _, b in folds]
print(f"  (참고) fold별 Δ(D1 - H4): " + " / ".join(f"{d:+.4f}" for d in fd4) + f" | 양수 fold {sum(d > 0 for d in fd4)} / 5")

# 7. 판정 입력
v, lo, hi, p = NUM[("D1", "BASE", "M2")]
v4, lo4, hi4, p4 = NUM[("D1", "H4", "M2")]
print("\n== 판정 입력 (설계 4장, 판정은 S2)")
print(f"  Δ_M2(D1 - BASE) {v:+.4f} [{lo:+.4f}, {hi:+.4f}], P(Δ_M2>0) {p:.3f}, 양수 fold {npos} / 5 | "
      f"Δ_M2(D1 - H4) {v4:+.4f} [{lo4:+.4f}, {hi4:+.4f}], P(Δ_M2>0) {p4:.3f}")

# 8. 진단 (설계 5장)
print("\n== 진단 (설계 5장, 판정에 안 씀)")
print("  DeBERTa 자리 온도: 섞기 전 T_m " + ", ".join(f"{m} {T_m[m]}" for m in SINGLE)
      + " | 섞은 뒤 evaluate가 다시 맞춘 T " + ", ".join(f"{c} {R[c]['T']['deb']}" for c in COMBOS))
top = {m: H.DEB[k].argmax(1) for m, k in SINGLE.items()}
for a, b in (("v10", "H4"), ("v10", "C0"), ("H4", "C0")):
    dis = top[a] != top[b]
    print(f"  DeBERTa 1순위 불일치 {a} vs {b}: {dis.mean():.1%} ({dis.sum()}개) | 불일치 지문 중 {a} 맞힘 {(top[a][dis] == y[dis]).mean():.1%}, "
          f"{b} 맞힘 {(top[b][dis] == y[dis]).mean():.1%}")
pl = H.lora.argmax(1)
for n in ("BASE", "H4", "C0", "D1", "D2", "D3", "D4"):
    pd_ = R[n]["M0"]
    print(f"  {n}: LoRA(v9)와 1순위가 다른 지문 {(pl != pd_).mean():.1%} | 둘 중 하나라도 맞힘 {((pl == y) | (pd_ == y)).mean():.1%} | "
          f"DeBERTa 자리 정확도 {(pd_ == y).mean():.1%} | 섞은 log 확률 OOF CE(다시 맞춘 온도) "
          f"{float(-lsm(MIX[n] if n in MIX else H.DEB[n], R[n]['T']['deb'])[np.arange(len(y)), y].mean()):.4f}")
for bn, an in (("D1", "BASE"), ("D1", "H4"), ("D2", "BASE"), ("D2", "C0")):
    A, B = R[an], R[bn]
    for key, lab in (("M0", "단독"), ("M2", "게이트 뒤")):
        ch = A[key] != B[key]
        print(f"  {bn} vs {an} {lab}: 예측이 바뀐 지문 {ch.sum()}개 | 고침 {((A[key] != y) & (B[key] == y)).sum()}개, "
              f"망침 {((A[key] == y) & (B[key] != y)).sum()}개")
m2 = {n: ba(R[n]["M2"]) for n in ("BASE", "C0", "D2")}
lo_, hi_ = min(m2["BASE"], m2["C0"]), max(m2["BASE"], m2["C0"])
pos = "둘보다 높음" if m2["D2"] > hi_ else ("둘보다 낮음" if m2["D2"] < lo_ else "둘 사이")
print(f"  분산 감소 정황(설계 5장 마지막 줄): M2 BASE {m2['BASE']:.4f}, C0 {m2['C0']:.4f}, D2(v10 + C0) {m2['D2']:.4f} -> D2는 {pos}")

print(f"\n== H12 평가 끝 == [{(time.time() - T0) / 60:.1f}분]")
