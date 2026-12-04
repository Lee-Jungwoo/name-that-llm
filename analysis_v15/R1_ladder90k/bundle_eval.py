"""재는 일 v15-R1 (나): 묶음 후보 둘(v14-H50 H12 LoRA 교체, v14-H51 H22avg X 슬롯)을 합쳐 재는 표 (design.md 3장). CPU만, 학습 없음.

블렌드·게이트·Sinkhorn·bootstrap·X 슬롯 재분배는 모두 tools/eval/ntl_eval.py의 것을 불러 씁니다(Base.run, Base.delta, XSlot, wba).
이 파일은 군을 만들고 군 사이 비교 줄을 찍기만 합니다. 판정 입력(①②③의 대 V11 값과 작은 묶음 경로)은 ntl_eval.py를 직접 돌린 로그가 주 값이고,
이 표의 같은 칸은 그 값과 같아야 합니다.

군: V11, C0, ① H12, H12r, H12m(H12·H12r 로짓 평균), ② V11 + X, ③ H12 + X (avail / strict), 참고 C0 + X, H12r + X, H12m + X.
사용: .venv/bin/python -I -W ignore analysis_v15/R1_ladder90k/bundle_eval.py
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/eval"))
import ntl_eval as E  # noqa: E402

T0 = time.time()
LORA = {"C0": "out/v14/H12/C0/ntl_lora_v14h12c0_oof.npz", "H12": "out/v14/H12/H12/ntl_lora_v14h12_oof.npz",
        "H12r": "out/v14/H12/H12r/ntl_lora_v14h12r_oof.npz"}
XS = "H22avg=out/v14/H22/s_avg/xenc_scores_avg.parquet"
ADOPT = E.ADOPT
# 재현 점검 기대값 (design.md 3.3절)
REF = {"R2": (0.002237, 80, 74), "R3": (0.005580, 91, 76), "R4": (0.005928, 37, 21)}
log = E.log


def main():
    B = E.Base()
    y = B.y
    T = {k: B.best_t(v) for k, v in B.raw.items()}
    L = {k: E.lsm(v, T[k]) for k, v in B.raw.items()}
    R = {"V11": B.run(L, E.FIXED)}
    got = {k: E.wba(y, R["V11"][k]) for k in ("blend", "gate", "sk")}
    ok = all(abs(got[k] - E.REF[k]) <= 0.0005 for k in got)
    log(f"== 0. R1 기준 재현: 블렌드 {got['blend']:.4f} / 게이트 뒤 {got['gate']:.4f} / SK {got['sk']:.4f} (기대 {E.REF}) {'맞음' if ok else '틀림'}")
    if not ok:
        log("### BUNDLE 실패: 기준 재현이 어긋남")
        return 3

    raw = {}
    for nm, p in LORA.items():
        _, cand, have, _, src = E.load_cand(f"{nm}={p}", B)
        assert have.all()
        raw[nm] = cand
    raw["H12m"] = (raw["H12"] + raw["H12r"]) / 2
    for nm, cand in raw.items():
        tc = B.best_t(cand)
        Lx = dict(L)
        Lx["lora"] = E.lsm(cand, tc)
        R[nm] = B.run(Lx, E.FIXED)
        log(f"  LoRA 자리 ← {nm}: 단독 BA {E.wba(y, cand.argmax(1)):.4f} (온도 {tc}) | 블렌드 {E.wba(y, R[nm]['blend']):.4f} / 게이트 뒤 "
            f"{E.wba(y, R[nm]['gate']):.4f} / SK {E.wba(y, R[nm]['sk']):.4f}")

    log(f"\n== 1. X 슬롯 재분배 (짝 점수 표 {XS.split('=')[1]}, β 0.5, nested T는 군마다 다시) [{time.time() - T0:.0f}초]")
    XA, XSt = E.XSlot(B, XS, "avail"), E.XSlot(B, XS, "strict")

    def xarm(nm, X, tag):
        TN, G2, st, nx = X.fit(R[nm]["gate_lp"])
        R[f"{nm}+X{tag}"] = dict(blend=R[nm]["blend"], gate=G2.argmax(1), sk=E.sinkhorn_balance(G2, **E.SK).argmax(1), gate_lp=G2)
        log(f"  {nm}+X{tag} ({X.missing}): 재분배한 슬롯 {st['used']} / X {st['x']} (" + ", ".join(f"{k} {v}" for k, v in nx.items())
            + f") | 필요한 순서쌍 {st['need']}개 중 표에 있는 것 {st['got']}개 ({st['got'] / max(st['need'], 1):.3f}) | 일부만 있는 슬롯 {st['part']}, "
            f"하나도 없는 슬롯 {st['none']} | T " + ", ".join(f"{k} {v}" for k, v in TN.items()))

    for nm in ("V11", "H12", "C0", "H12r", "H12m"):
        xarm(nm, XA, "")
    xarm("H12", XSt, "s")
    xarm("V11", XSt, "s")
    same = bool((R["V11+X"]["sk"] == R["V11+Xs"]["sk"]).all())
    log(f"  V11의 G에서는 표에 없는 짝이 없어 avail = strict: SK 예측이 같음 {same}")

    def comp(b, a, note=""):
        pb, pa = R[b]["sk"], R[a]["sk"]
        d, lo, hi, p = B.delta(pb, pa)
        fix, brk = int(((pa != y) & (pb == y)).sum()), int(((pa == y) & (pb != y)).sum())
        nf = sum(E.wba(y[t], pb[t]) > E.wba(y[t], pa[t]) for _, t in B.folds)
        dg = E.wba(y, R[b]["gate"]) - E.wba(y, R[a]["gate"])
        tag = "" if d >= ADOPT else " (잡음 안)"
        log(f"  {b:8s} − {a:6s}: SK {E.wba(y, pb):.4f} − {E.wba(y, pa):.4f} = Δ {d:+.4f} ({d:+.6f}) [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | Δ>0 fold {nf}/5 | "
            f"고침 {fix} / 망침 {brk} | f {(fix + brk) / B.n:.4f} | 1순위 다름 {int((pa != pb).sum())} | 게이트 뒤 Δ {dg:+.4f}{tag}{note}")
        return d, lo, hi, p, fix, brk

    log(f"\n== 2. 표 ①②③ (SK = 게이트 + Sinkhorn OOF BA 2,699행, Δ = 뒤 군 − 앞 군, 프롬프트 150개 paired bootstrap 1,000회) [{time.time() - T0:.0f}초]")
    log("  [대 V11]")
    c1 = comp("H12", "V11", "  ← ① H12 LoRA 교체만")
    c2 = comp("V11+X", "V11", "  ← ② H22avg X 슬롯만")
    c3 = comp("H12+X", "V11", "  ← ③ 둘 다 (주 값, avail)")
    c3s = comp("H12+Xs", "V11", "  ← ③ strict (민감도)")
    log("  [대 C0 (같은 조건 Stage 1b 대조)]")
    r3 = comp("H12", "C0", "  ← ① 대 C0")
    comp("H12+X", "C0", "  ← ③ 대 C0")
    comp("H12+X", "C0+X", "  ← ③ 대 (C0 + X): X 슬롯을 둘 다 넣은 뒤의 데이터 정제 몫")
    comp("C0", "V11", "  ← 이어 학습 몫")
    log("  [겹침]")
    comp("H12+X", "H12", "  ← H12 위에서 X 슬롯의 몫 (② +0.0059와 비교)")
    comp("H12+X", "V11+X", "  ← X 슬롯 위에서 H12의 몫 (① +0.0022와 비교)")
    w = B.boot_counts[:, B.pidx]
    ba = lambda p, ww=None: E.wba(y, p, ww)
    inter = lambda ww=None: (ba(R["H12+X"]["sk"], ww) - ba(R["H12"]["sk"], ww)) - (ba(R["V11+X"]["sk"], ww) - ba(R["V11"]["sk"], ww))
    bs = np.array([inter(c.astype(float)) for c in w])
    log(f"  겹침 = Δ③ − (Δ① + Δ②) = {c3[0]:+.6f} − ({c1[0]:+.6f} + {c2[0]:+.6f}) = {inter():+.4f} ({inter():+.6f}) "
        f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] P(> 0) {np.mean(bs > 0):.3f}  (음수면 겹침)")
    log("  [참고 군, 판정에 쓰지 않음]")
    comp("H12r", "V11")
    comp("H12r+X", "V11")
    comp("H12m", "V11")
    comp("H12m+X", "V11")
    comp("C0+X", "V11")
    comp("H12+X", "H12+Xs", "  ← avail − strict")

    log(f"\n== 3. 재현 점검 (design.md 3.3절, 허용 Δ ±0.000001, 고침·망침 같음)")
    bad = 0
    for key, c, lab in (("R2", c1, "① H12 − V11"), ("R3", r3, "H12 − C0"), ("R4", c2, "② H22avg − V11")):
        got3, e = (c[0], c[4], c[5]), REF[key]
        hit = abs(got3[0] - e[0]) <= 1e-6 and got3[1:] == e[1:]
        bad += not hit
        log(f"  {key} {lab}: Δ {got3[0]:+.6f}, 고침 {got3[1]} / 망침 {got3[2]} (기대 {e[0]:+.6f}, {e[1]} / {e[2]}) {'맞음' if hit else '틀림'}")

    log("\n== 판정 입력 (판정은 S1, design.md 3.4절)")
    d, lo, hi, p, fix, brk = c3
    log(f"  ③ H12 + H22avg (avail) − V11: SK Δ {d:+.4f} [{lo:+.4f}, {hi:+.4f}] P(Δ>0) {p:.3f} | 고침 {fix} / 망침 {brk} | f {(fix + brk) / B.n:.4f}")
    log(f"  ③ strict − V11: SK Δ {c3s[0]:+.4f} [{c3s[1]:+.4f}, {c3s[2]:+.4f}] P(Δ>0) {c3s[3]:.3f} | 고침 {c3s[4]} / 망침 {c3s[5]}")
    side = (d >= ADOPT) != (c3s[0] >= ADOPT)
    log(f"  avail과 strict가 문턱(+{ADOPT})의 서로 다른 쪽: {'예 → 미결(짝 점수 부족)' if side else '아니오'}")
    log(f"  미리 적은 해석: ③ SK Δ ≥ +{ADOPT} 그리고 구간 아래 끝 > 0 → {'참 (묶음 B1 채택 후보)' if d >= ADOPT and lo > 0 else '거짓 (묶음 후보 목록에 값만)'}")
    if bad:
        log("### BUNDLE 실패: 재현 점검 어긋남")
        return 4
    log(f"### BUNDLE 끝 [{time.time() - T0:.0f}초]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
