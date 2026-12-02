"""실험 14-H11 설계 5.1 P0-c: 블렌드 SK 방향 점검 (fold 0). CPU만, 수 분.

ng_mix = C0 OOF(out/pool/ngram_oof_n5000_bal.npz)에서 fold 0 행만 Y0 fold 0 OOF(out/v14/H11/Y0/fold0_oof.npz)로 바꾼 것.
Blend(ng_mix, LoRA v9, DeBERTa H4) → 블렌드 0.6 / 0.2 / 0.2 → 회사 게이트 → Sinkhorn(2,699행 전체, h1lib; h11_eval.py와 같은 계산).
같은 계산을 C0로도 하고, P0-c 값 = fold 0 행에서 SK BA(ng_mix) − SK BA(C0), 참 조건 ≥ 0.
결과(p0c, p0c_ok, 최종 p0 = a·b·c)는 out/v14/H11/p0.json에 더해 적습니다.

  python -I -W ignore analysis_v14/H11_ystsuji_pool/p0c_h11.py              P0-c (p0.json의 P0-a·P0-b가 참일 때만)
  python -I -W ignore analysis_v14/H11_ystsuji_pool/p0c_h11.py --selftest   Y0 fold 0 = C0 → 모든 Δ가 정확히 0이어야 함 (p0.json 안 건드림)
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "analysis_v12" / "H1_blend_w"))
from h1lib import DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, fmt, load_base, load_deb, sinkhorn_balance  # noqa: E402

DONE, FAIL = "### H11 P0-c 끝", "### H11 실패 (P0-c)"
ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
OUT = ROOT / "out/v14/H11"
P0_FILE = OUT / "p0.json"
FOLD0_FILE = OUT / "Y0/fold0_oof.npz"
C0_OOF = ROOT / "out/pool/ngram_oof_n5000_bal.npz"
K = len(LABELS)
L2I = {l: i for i, l in enumerate(LABELS)}
FABLE = "claude-fable-5"
TARGETS = [FABLE, "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "glm-5.3", "glm-5.3-flash"]
TPAIRS = [("glm-5.3", "glm-5.3-flash"), (FABLE, "glm-5.3"), (FABLE, "glm-5.3-flash"), ("claude-opus-4-8", "claude-sonnet-5"),
          (FABLE, "claude-opus-4-8"), (FABLE, "claude-sonnet-5")]  # 설계 5장 6쌍
T0 = time.time()


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def rel(p):
    p = Path(p)
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


def main():
    D = load_base()
    y, folds = D["y"], D["folds"]
    N = len(y)
    b0 = folds[0][1]
    deb = load_deb(DEB_PATHS["H4"], D)
    c0 = np.load(C0_OOF)["oof_ng"]
    assert c0.shape == (N, K)
    p0 = None
    if args.selftest:
        log("== selftest: Y0 fold 0 = C0 fold 0 (모든 Δ가 정확히 0이어야 함, p0.json 안 건드림)")
        y0f = c0.copy()
    else:
        p0 = json.loads(P0_FILE.read_text())
        if p0.get("p0_ab") is not True:
            log(f"{FAIL}: p0.json의 P0-a·P0-b가 참이 아님 ({p0.get('p0_ab')}) — P0-c는 a·b가 참일 때만 (5.1)")
            sys.exit(2)
        z = np.load(FOLD0_FILE)
        assert int(z["fold"]) == 0 and str(z["fable_variant"]) == p0["fable_variant"], (int(z["fold"]), str(z["fable_variant"]))
        rows = np.sort(np.asarray(z["fold_rows"]))
        assert np.array_equal(rows, np.sort(b0)), "fold0_oof.npz의 fold 0 행이 h1lib fold 0과 다름"
        y0f = z["oof_ng"]
        log(f"Y0 fold 0 OOF: {rel(FOLD0_FILE)} | fable 판 {str(z['fable_variant'])}, 풀 {int(z['rows']):,}행 (R0 {int(z['R0']):,}), "
            f"fit {float(z['fit_min']):.1f}분, 반복 수 {int(z['n_iter'])}, 최대 메모리 {float(z['peak_anon_gb']):.1f}GB")
    mix = c0.copy()
    mix[b0] = y0f[b0]
    assert np.isfinite(mix).all()
    log(f"C0 n-gram: {rel(C0_OOF)} | ng_mix = C0에서 fold 0 행 {len(b0)}개만 Y0 fold 0으로 바꿈 | DeBERTa {rel(DEB_PATHS['H4'])} | "
        f"LoRA analysis_v10/oof_v10.npz | 블렌드 {fmt(W_BASE)} → 회사 게이트 → Sinkhorn (2,699행 전체)")

    P, T = {}, {}
    for a, ng in (("C0", c0), ("mix", mix)):
        bl = Blend(ng, D["lora"], deb, y, folds)
        bw = bl.blend(W_BASE)
        G = bl.gate(bw)
        P[a] = dict(M0=ng.argmax(1), M1=bw.argmax(1), M2=G.argmax(1), SK=sinkhorn_balance(G).argmax(1))
        T[a] = bl.T
    log(f"온도: C0 {T['C0']} | ng_mix {T['mix']} (T_ng는 ng_mix 전체로 다시 맞춤)")

    def fba(idx, pred):
        yy, pp = y[idx], pred[idx]
        return float(np.mean([(pp[yy == k] == k).mean() for k in np.unique(yy)]))

    allr = np.arange(N)
    assert abs(fba(allr, P["C0"]["SK"]) - bas(y, P["C0"]["SK"])) < 1e-12
    log(f"\n== P0-c 지표 (fold 0 행 {len(b0)}개; 참고로 2,699행 전체)")
    log("| 지표 | C0 fold 0 | ng_mix fold 0 | Δ fold 0 | C0 전체 | ng_mix 전체 | Δ 전체 |")
    log("|---|---:|---:|---:|---:|---:|---:|")
    V = {}
    for key, nm in (("M0", "M0 n-gram 단독"), ("M1", "M1 블렌드"), ("M2", "M2 게이트 뒤"), ("SK", "SK 게이트 뒤 + Sinkhorn")):
        c_f, m_f = fba(b0, P["C0"][key]), fba(b0, P["mix"][key])
        c_a, m_a = fba(allr, P["C0"][key]), fba(allr, P["mix"][key])
        V[key] = (c_f, m_f, m_f - c_f, c_a, m_a, m_a - c_a)
        log(f"| {nm} | {c_f:.4f} | {m_f:.4f} | {m_f - c_f:+.4f} | {c_a:.4f} | {m_a:.4f} | {m_a - c_a:+.4f} |")

    pc, pm = P["C0"]["SK"], P["mix"]["SK"]
    in0 = np.zeros(N, bool)
    in0[b0] = True
    ch = pc != pm
    log(f"\n바뀐 지문 (SK): fold 0 {int((ch & in0).sum())}개 (고침 {int((ch & in0 & (pm == y)).sum())}, 망침 {int((ch & in0 & (pc == y)).sum())}) | "
        f"fold 1~4 {int((ch & ~in0).sum())}개 (고침 {int((ch & ~in0 & (pm == y)).sum())}, 망침 {int((ch & ~in0 & (pc == y)).sum())}; "
        f"T_ng·Sinkhorn 편향이 바뀐 몫, 기록만)")
    tm = np.isin(y, [L2I[l] for l in TARGETS])
    log(f"  그중 정답 7개 라벨 (fold 0): 바뀜 {int((ch & in0 & tm).sum())}, 고침 {int((ch & in0 & tm & (pm == y)).sum())}, "
        f"망침 {int((ch & in0 & tm & (pc == y)).sum())}")

    log(f"\n== 6쌍 SK 상호 오답 (fold 0 행; A→B + B→A) C0 → ng_mix")
    mut = {}
    for a, b in TPAIRS:
        ia, ib = L2I[a], L2I[b]
        yy = y[b0]
        r = {}
        for arm in ("C0", "mix"):
            pp = P[arm]["SK"][b0]
            r[arm] = (int(((yy == ia) & (pp == ib)).sum()), int(((yy == ib) & (pp == ia)).sum()))
        mut[(a, b)] = r
        log(f"  {a} · {b}: {sum(r['C0'])} ({r['C0'][0]} + {r['C0'][1]}) → {sum(r['mix'])} ({r['mix'][0]} + {r['mix'][1]}) | "
            f"Δ {sum(r['mix']) - sum(r['C0']):+d} (A→B {r['mix'][0] - r['C0'][0]:+d}, B→A {r['mix'][1] - r['C0'][1]:+d})")
    s6 = {arm: sum(sum(mut[p][arm]) for p in TPAIRS) for arm in ("C0", "mix")}
    log(f"  6쌍 합 {s6['C0']} → {s6['mix']} (Δ {s6['mix'] - s6['C0']:+d})")

    log(f"\n== 7개 라벨 SK recall (fold 0 행) C0 → ng_mix")
    rd = {}
    for l in TARGETS:
        k = L2I[l]
        m = in0 & (y == k)
        rc_, rm_ = float((pc[m] == k).mean()), float((pm[m] == k).mean())
        rd[l] = rm_ - rc_
        log(f"  {l:<20} (fold 0 {int(m.sum())}행) {rc_:.3f} → {rm_:.3f} (Δ {rm_ - rc_:+.3f})")
    up = sum(v > 0 for v in rd.values())
    dn = [v for v in rd.values() if v < 0]
    log(f"  recall 오른 라벨 {up}개 / 내린 라벨 {len(dn)}개 (7개 중), 내린 라벨 Δ 합 {sum(dn):+.3f}")
    oth = [k for k in range(K) if LABELS[k] not in TARGETS]
    mo = lambda pred: float(np.mean([(pred[in0 & (y == k)] == k).mean() for k in oth]))
    log(f"  (기록) 손대지 않은 11개 라벨 fold 0 SK recall 평균 {mo(pc):.4f} → {mo(pm):.4f} (Δ {mo(pm) - mo(pc):+.4f})")

    p0c_v = V["SK"][2]
    p0c_ok = p0c_v >= 0
    log(f"\n== P0 판정 입력 (최종) (design 5장·5.1, 실행 전 고정. 판정은 S2){' — selftest' if args.selftest else ''}")
    if args.selftest:
        zero = all(abs(V[k][2]) == 0 and abs(V[k][5]) == 0 for k in V) and int(ch.sum()) == 0 and T["C0"] == T["mix"]
        log(f"  selftest: P0-c 값 {p0c_v:+.6f}, 모든 지표 Δ·바뀐 지문이 정확히 0 -> {'맞음' if zero else '틀림'}")
        if not zero:
            log(f"{FAIL}: selftest 어긋남")
            sys.exit(2)
        log(f"\n{DONE} (selftest) [{(time.time() - T0) / 60:.1f}분]")
        return
    final = bool(p0["p0a_ok"] and p0["p0b_ok"] and p0c_ok)
    log(f"  P0-a 6쌍 · 2시드 평균 쌍 AUC Δ(Y* − C) {p0['p0a']:+.4f} ({p0['p0a']:+.6f}) > 0 -> {tf(p0['p0a_ok'])} (h11_p0.log)")
    log(f"  P0-b 6쌍 · 2시드 평균 쌍 AUC Δ(R − N) {p0['p0b']:+.4f} ({p0['p0b']:+.6f}) > 0 -> {tf(p0['p0b_ok'])} (h11_p0.log)")
    log(f"  P0-c fold 0 행 SK BA(ng_mix) − SK BA(C0) = {V['SK'][1]:.4f} − {V['SK'][0]:.4f} = {p0c_v:+.4f} ({p0c_v:+.6f}) ≥ 0 -> {tf(p0c_ok)} "
        f"(fable 판 {p0['fable_variant']})")
    log(f"  (함께 적음) fold 0 M0 Δ {V['M0'][2]:+.4f}, M2 Δ {V['M2'][2]:+.4f} | 6쌍 SK 상호 오답 Δ {s6['mix'] - s6['C0']:+d} | "
        f"7개 라벨 recall 오른 {up} / 내린 {len(dn)}, 내린 Δ 합 {sum(dn):+.3f} | 전체 2,699행 SK Δ {V['SK'][5]:+.4f} (참고)")
    log(f"  최종 P0 = P0-a 그리고 P0-b 그리고 P0-c -> {tf(final)}")
    p0.update(p0c=p0c_v, p0c_ok=bool(p0c_ok), p0=final,
              p0c_detail=dict(fold0_rows=int(len(b0)), sk_c0=V["SK"][0], sk_mix=V["SK"][1], m0_d=V["M0"][2], m1_d=V["M1"][2], m2_d=V["M2"][2],
                              sk_all_d=V["SK"][5], m2_all_d=V["M2"][5], mut6_c0=s6["C0"], mut6_mix=s6["mix"],
                              mut={f"{a}|{b}": dict(C0=list(mut[(a, b)]["C0"]), mix=list(mut[(a, b)]["mix"])) for a, b in TPAIRS},
                              recall_d=rd, changed_fold0=int((ch & in0).sum()), fixed_fold0=int((ch & in0 & (pm == y)).sum()),
                              broken_fold0=int((ch & in0 & (pc == y)).sum()), changed_other=int((ch & ~in0).sum()),
                              T_c0=T["C0"], T_mix=T["mix"]))
    P0_FILE.write_text(json.dumps(p0, indent=1, ensure_ascii=False))
    log(f"저장: {rel(P0_FILE)} (p0c, p0c_ok, p0 = 최종, p0c_detail)")
    log(f"\n{DONE} [{(time.time() - T0) / 60:.1f}분]")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
