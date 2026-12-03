"""실험 14-H22 P0 평가 (design.md 5.2절, 실행 전 고정). CPU만, 재학습 없음.

행 = OOF m18의 X ∩ S (4쌍 합 291행, 설계 2.2절). z = 4.2절(OOF m18 묶음 = train fast_clusters 0.9), V11 d = G_a − G_b.
  P0-1  X ∩ S 291행 교차 인코더 z 단독 쌍 안 정확도 sign(z_i) ≥ 0.6279 (= V11 0.5979 + 0.03, 183행 이상)
  P0-2  H22 군(β 0.5, nested T) OOF SK argmax, 2,699행, V11 대비 고침 > 망침
함께 보고(판정 안 함): fold 0 값, 쌍별 X ∩ S 정확도(z 단독·섞은 d′·V11·D4P, 학습 전 S1H-X), 짝 단위 정확도(진짜 짝 598개),
  gem H9 E1 대조, S1 추가 문턱(gem S 215행 섞은 정확도 vs 0.6765), 검증 짝(풀) 정확도 학습 전·후, m18 짝 상대 같은 프롬프트 비율,
  T_{p,k}, |s| 분포, 순서 일관성, 학습 기록(times). m18·m6·m3 시뮬레이션은 sim_h22.py --scen m18,m6,m3 (run_h22.sh p0).
(틀: analysis_v14/H10_pair_ngram/p0_eval.py. 군·z 계산은 h22lib, D4P는 h19lib(H19 C4).)
사용: .venv/bin/python -I -W ignore analysis_v14/H22_pair_xenc/p0_eval.py [--scores ...] [--val ...] [--times ...]
      --selftest: s 자리에 가짜 s(i, j) = d_i − d_j (d = v9 4B 로짓 a − b)
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(HERE.parent.parent / "analysis_v11/H1_assign"))
sys.path.insert(0, str(HERE))
from h1lib import DEB_PATHS, ROOT, W_BASE, Blend, bas, load_base, load_deb, sinkhorn_balance  # noqa: E402
from common import CLUSTER_DISTANCE, fast_clusters, load_oof  # noqa: E402
from h22lib import (BETA, NAMES, SCORES, TIMES, VAL_SCORES, XScores, ab, d4p_lists, fake_scores, inference_pairs, nested_T,  # noqa: E402
                    partner_struct, redistribute_nested, redistribute_slots, true_pairs, zvals)

DONE = "### H22 P0 평가 끝"
FAIL = "### H22 P0 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--scores", default=str(SCORES[42]))
ap.add_argument("--val", default=str(VAL_SCORES[42]))
ap.add_argument("--times", default=str(TIMES[42]))
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--json_out", default="", help="P0 JSON 경로(기본: out/v14/H22/p0_eval[_selftest].json). H51용 선택 인자")
ap.add_argument("--show_f", action="store_true", help="H51용 선택 인자: SK argmax가 V11과 다른 지문 비율 f(v15 보고)도 출력")
args = ap.parse_args()
P01_REF, P01_MIN_ROWS, XS_ROWS = 0.6279, 183, 291
S1_GEM_REF, C4_GEM = 0.6765, 0.6698
H9_E1 = ROOT / "out/v14/H9/p0/ntl_pairexp_v14h9_gem_oof.npz"
JSON_OUT = ROOT / ("out/v14/H22/p0_eval_selftest.json" if args.selftest else "out/v14/H22/p0_eval.json")
if args.json_out:
    JSON_OUT = Path(args.json_out).resolve()


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    D = load_base()
    y, fold, pid = D["y"], D["fold"], D["pid"]
    N = len(y)
    _, _, train = load_oof()
    ids = train.id.astype(str).values
    deb = load_deb(DEB_PATHS["H4"], D)
    v4f = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4f["y"] == y).all() and (v4f["fold"] == fold).all()
    v4 = v4f["lora_oof"]
    b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
    G = b.gate(b.blend(W_BASE))
    SK0 = sinkhorn_balance(G).argmax(1)
    log(f"== 0. 입력 {el()}")
    log(f"  V11 게이트 뒤 BA {bas(y, G.argmax(1)):.4f}, SK BA {bas(y, SK0):.4f} (기대 0.6420 / 0.6446)")
    if args.selftest:
        df = fake_scores(D["lora"], inference_pairs(pid, y))
        log(f"  selftest: s 자리 = 가짜 s(i, j) = d_i − d_j (d = v9 4B 로짓 a − b), 순서쌍 {len(df):,}개")
    else:
        df = pd.read_parquet(args.scores)
        assert (df.id_i.astype(str).values == ids[df.i.values]).all() and (df.id_j.astype(str).values == ids[df.j.values]).all()
        log(f"  점수: {args.scores} ({len(df):,}행, 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(Path(args.scores).stat().st_mtime))})")
    XS = {"H22": XScores(df, "s"), "S1H": XScores(df, "s_s1h")}
    for a, x in XS.items():
        log(f"  {a}: c(i, j) + c(j, i) 최대 {x.antisym_max():.3g}, 반대 순서 없는 순서쌍 {len(x.missing_rev)}개 (R6, 기대 0 / 0)")
    cl = fast_clusters(train.text.values.tolist(), CLUSTER_DISTANCE)
    ST, nA = partner_struct(G, cl, np.arange(N))
    ZX = {a: zvals(ST, XS[a]) for a in XS}
    TN = {a: nested_T(ZX[a], fold, y)[0] for a in XS}
    GH = redistribute_slots(G, ZX["H22"], TN["H22"], BETA, fold)
    GS1 = redistribute_slots(G, ZX["S1H"], TN["S1H"], BETA, fold)
    GD = redistribute_nested(G, v4, fold, d4p_lists(G, v4, y, fold, sinkhorn_balance), BETA)
    SKH = sinkhorn_balance(GH).argmax(1)
    log("  T_(p,k) nested (fold 0~4): " + " | ".join(f"{a} " + ", ".join(f"{n} {TN[a][n]}" for n in NAMES) for a in XS))

    # ------------------------------------------------------------ X ∩ S
    tot = dict(xs=0, z=0, v11=0, mix=0, d4p=0, s1h=0, s1hmix=0, xs0=0, z0=0, v110=0)
    PER = {}
    log(f"\n== 1. 쌍별 X ∩ S 쌍 안 정확도 (A = G 1·2순위가 쌍, S = A 중 정답 쌍 안, X = A 중 같은 묶음에 짝 상대) {el()}")
    for n in NAMES:
        a, bb = ab(n)
        t2 = np.sort(np.argsort(-G, 1)[:, :2], 1)
        A = (t2 == np.sort([a, bb])).all(1)
        S = A & np.isin(y, [a, bb])
        X = np.zeros(N, bool)
        X[ZX["H22"][n][0]] = True
        XSm = X & S
        ya = y == a
        z = np.full(N, np.nan)
        z[ZX["H22"][n][0]] = ZX["H22"][n][1]
        zs = np.full(N, np.nan)
        zs[ZX["S1H"][n][0]] = ZX["S1H"][n][1]
        d = G[:, a] - G[:, bb]
        cnt = lambda v, m: int(((v[m] > 0) == ya[m]).sum())
        r = dict(xs=int(XSm.sum()), z=cnt(z, XSm), v11=cnt(d, XSm), mix=cnt(GH[:, a] - GH[:, bb], XSm), d4p=cnt(GD[:, a] - GD[:, bb], XSm),
                 s1h=cnt(zs, XSm), s1hmix=cnt(GS1[:, a] - GS1[:, bb], XSm))
        f0 = XSm & (fold == 0)
        r.update(xs0=int(f0.sum()), z0=cnt(z, f0), v110=cnt(d, f0))
        PER[n] = r
        for k in tot:
            tot[k] += r[k]
        q = lambda k: r[k] / r["xs"] if r["xs"] else float("nan")
        log(f"  {n}: X ∩ S {r['xs']}행 | z 단독 {q('z'):.4f} ({r['z']}) | 섞은 d′ {q('mix'):.4f} | V11 {q('v11'):.4f} | D4P(nested T) {q('d4p'):.4f} | "
            f"학습 전 S1H-X z 단독 {q('s1h'):.4f}, 섞은 {q('s1hmix'):.4f} | fold 0 {r['xs0']}행 z {r['z0']} / V11 {r['v110']} 맞음 | "
            f"A {int(A.sum())}, X {int(X.sum())}, T {TN['H22'][n]}")
    acc = lambda k: tot[k] / tot["xs"]
    p01 = tot["z"] >= P01_MIN_ROWS and tot["xs"] == XS_ROWS
    log(f"  4쌍 합 X ∩ S {tot['xs']}행 (기대 {XS_ROWS}) | z 단독 {acc('z'):.4f} ({tot['z']}행) | 섞은 d′ {acc('mix'):.4f} ({tot['mix']}) | "
        f"V11 {acc('v11'):.4f} ({tot['v11']}) | D4P {acc('d4p'):.4f} ({tot['d4p']}) | S1H-X z 단독 {acc('s1h'):.4f} ({tot['s1h']}), 섞은 {acc('s1hmix'):.4f}")
    log(f"  fold 0: X ∩ S {tot['xs0']}행, z 단독 {tot['z0'] / max(1, tot['xs0']):.4f} ({tot['z0']}), V11 {tot['v110'] / max(1, tot['xs0']):.4f} ({tot['v110']})")

    # ------------------------------------------------------------ SK 고침/망침
    fix = int(((SK0 != y) & (SKH == y)).sum())
    brk = int(((SK0 == y) & (SKH != y)).sum())
    f0 = fold == 0
    fix0 = int((f0 & (SK0 != y) & (SKH == y)).sum())
    brk0 = int((f0 & (SK0 == y) & (SKH != y)).sum())
    p02 = fix > brk
    log(f"\n== 2. H22 군(β {BETA}, nested T) OOF SK, {N}행: BA {bas(y, SKH):.4f} (V11 {bas(y, SK0):.4f}, Δ {bas(y, SKH) - bas(y, SK0):+.4f}) | "
        f"V11 대비 고침 {fix} / 망침 {brk} | fold 0 고침 {fix0} / 망침 {brk0} | 게이트 뒤 BA {bas(y, GH.argmax(1)):.4f} | "
        f"S1H-X 군 SK {bas(y, sinkhorn_balance(GS1).argmax(1)):.4f}, D4P SK {bas(y, sinkhorn_balance(GD).argmax(1)):.4f} {el()}")
    if args.show_f:
        nch = int((SKH != SK0).sum())
        log(f"  (H51 v15 보고) SK argmax가 V11과 다른 지문 {nch} / {N} -> 바뀌는 예측 비율 f {nch / N:.4f} | 고침 {fix} / 망침 {brk} / 둘 다 틀림인데 바뀜 {nch - fix - brk}")

    # ------------------------------------------------------------ 짝 단위 정확도
    log(f"\n== 3. 짝 단위 정확도 (진짜 짝: 같은 프롬프트의 a 지문 i, b 지문 j; 맞음 = sign(c(i, j)) > 0, V11 = sign(d_i − d_j)) {el()}")
    TPd = true_pairs(pid, y)
    TPR = {}
    for n in NAMES:
        a, bb = ab(n)
        t = TPd[TPd.pair == n]
        d = G[:, a] - G[:, bb]
        z4 = v4[:, a] - v4[:, bb]
        c = np.array([XS["H22"].c[n][(i, j)] for i, j in zip(t.i, t.j)])
        c1 = np.array([XS["S1H"].c[n][(i, j)] for i, j in zip(t.i, t.j)])
        inX = set(ZX["H22"][n][0].tolist())
        mx = np.array([(i in inX) and (j in inX) and cl[i] == cl[j] for i, j in zip(t.i, t.j)])
        r = dict(n=len(t), xenc=float(np.mean(c > 0)), s1h=float(np.mean(c1 > 0)), v11=float(np.mean(d[t.i.values] - d[t.j.values] > 0)),
                 v4=float(np.mean(z4[t.i.values] - z4[t.j.values] > 0)), nx=int(mx.sum()),
                 xenc_x=float(np.mean(c[mx] > 0)) if mx.any() else float("nan"), v11_x=float(np.mean((d[t.i.values] - d[t.j.values])[mx] > 0)) if mx.any() else float("nan"))
        TPR[n] = r
        log(f"  {n}: 프롬프트 {r['n']}개 | 교차 인코더 {r['xenc']:.4f} | 학습 전 S1H-X {r['s1h']:.4f} | V11 {r['v11']:.4f} | v4 {r['v4']:.4f} || "
            f"둘 다 X·같은 묶음 짝 {r['nx']}개: 교차 인코더 {r['xenc_x']:.4f}, V11 {r['v11_x']:.4f}")
    ntp = sum(r["n"] for r in TPR.values())
    log(f"  진짜 짝 합 {ntp}개 (기대 598) | 교차 인코더 {sum(r['xenc'] * r['n'] for r in TPR.values()) / ntp:.4f}, "
        f"V11 {sum(r['v11'] * r['n'] for r in TPR.values()) / ntp:.4f}")

    # ------------------------------------------------------------ gem H9 E1 대조, S1 추가 문턱
    log(f"\n== 4. gem 대조: H9 E1(지문 하나씩, 같은 시작·같은 짝 파일)과 S1 추가 문턱 {el()}")
    a, bb = ab("gem")
    if H9_E1.exists():
        h9 = np.load(H9_E1)
        assert (h9["ids"].astype(str) == ids).all()
        ze1 = h9["z_e1"].astype(np.float64)
        ya = y == a
        X = np.zeros(N, bool)
        X[ZX["H22"]["gem"][0]] = True
        S = (np.sort(np.argsort(-G, 1)[:, :2], 1) == np.sort([a, bb])).all(1) & np.isin(y, [a, bb])
        m = X & S
        t = TPd[TPd.pair == "gem"]
        log(f"  gem X ∩ S {int(m.sum())}행 sign(z) 정확도: H9 E1 {np.mean((ze1[m] > 0) == ya[m]):.4f} vs 교차 인코더 {PER['gem']['z'] / PER['gem']['xs']:.4f} | "
            f"진짜 짝 {len(t)}개 sign(z_i − z_j): H9 E1 {np.mean(ze1[t.i.values] - ze1[t.j.values] > 0):.4f} vs 교차 인코더 {TPR['gem']['xenc']:.4f}")
    else:
        log(f"  {H9_E1} 없음")
    S = (np.sort(np.argsort(-G, 1)[:, :2], 1) == np.sort([a, bb])).all(1) & np.isin(y, [a, bb])
    dm = GH[:, a] - GH[:, bb]  # X 슬롯은 섞은 d′, 나머지는 V11 d (재분배하지 않은 행은 G 그대로)
    s1v = float(((dm[S] > 0) == (y[S] == a)).mean())
    log(f"  S1 추가 문턱: gem S {int(S.sum())}행 섞은 쌍 안 정확도(X 밖은 V11) {s1v:.4f} (기준 {S1_GEM_REF}) -> {tf(s1v >= S1_GEM_REF)} | C4 {C4_GEM} "
        f"| 판정에 쓰지 않음")

    # ------------------------------------------------------------ 검증 짝, 짝 상대, s 분포, 학습 기록
    log(f"\n== 5. 그 밖의 진단 {el()}")
    if not args.selftest and Path(args.val).exists():
        vd = pd.read_parquet(args.val)
        c, c0 = (vd.s_ab - vd.s_ba) / 2, (vd.s1h_ab - vd.s1h_ba) / 2
        log(f"  검증 짝(풀, crc32 % 20 == 0) {len(vd)}개 대칭화 정확도 학습 후 / 학습 전: 전체 {np.mean(c > 0):.4f} / {np.mean(c0 > 0):.4f} | "
            + ", ".join(f"{n} {np.mean(c[vd.pair == n] > 0):.4f} / {np.mean(c0[vd.pair == n] > 0):.4f} ({int((vd.pair == n).sum())}개)" for n in NAMES))
    else:
        log(f"  검증 짝: {'selftest라 없음' if args.selftest else args.val + ' 없음'}")
    pr = pid
    sp = [(pr[si] == pr[sj]) for n in NAMES for si, js in zip(ST[n][1], ST[n][2]) for sj in js]
    log(f"  m18 짝 상대 순서쌍 {len(sp)}개 중 같은 프롬프트 비율 {np.mean(sp):.4f} | X 행 짝 상대 수 평균 "
        + ", ".join(f"{n} {np.mean([len(js) for js in ST[n][2]]):.2f}" for n in NAMES))
    for a_, x in XS.items():
        v = np.abs(np.array(list(x.s.values())))
        log(f"  |s| {a_}: 중앙값 {np.median(v):.3f}, 90% {np.percentile(v, 90):.3f}, 99% {np.percentile(v, 99):.3f}, 최대 {v.max():.3f} | "
            f"순서 일관성 sign(s(i, j)) = −sign(s(j, i)) {x.order_consistency():.4f}")
    if not args.selftest and Path(args.times).exists():
        tm = json.loads(Path(args.times).read_text(encoding="utf-8"))
        trn = tm.get("train", {})
        log(f"  학습 기록 ({args.times}): GPU {tm.get('gpu')} | 짝 {trn.get('n_pairs')}개, {trn.get('steps')}/{trn.get('n_steps')}스텝, "
            f"시간 점검 {trn.get('probe_s_per_step', float('nan')):.3f} s/스텝, 평균 {trn.get('s_per_step', float('nan')):.3f} s/스텝, 학습 {trn.get('minutes', float('nan')):.1f}분 | "
            f"단계(분) {json.dumps({k: round(v, 1) for k, v in tm.get('stages_min', {}).items()}, ensure_ascii=False)} | 노트북 {tm.get('total_min', float('nan')):.1f}분 | "
            f"GPU 메모리 최대 학습 {tm.get('gpu_peak_gib_train', float('nan')):.2f} / 전체 {tm.get('gpu_peak_gib', float('nan')):.2f}GiB | "
            f"잘린 짝(640 넘음) {tm.get('checks', {}).get('T5', {}).get('trunc_rate')} | 건너뜀 {trn.get('skipped')}/{trn.get('micro_batches')}, "
            f"fp16 overflow {trn.get('overflow')} | 점검 " + ", ".join(f"{k} {v.get('ok')}" for k, v in tm.get("checks", {}).items()))
    else:
        log(f"  학습 기록: {'selftest라 없음' if args.selftest else args.times + ' 없음'}")

    # ------------------------------------------------------------ 판정 입력
    log(f"\n== 판정 입력 (design 5.2절, 실행 전 고정. 판정은 S2){' — selftest(가짜 s)' if args.selftest else ''} {el()}")
    log(f"  P0-1 X ∩ S {tot['xs']}행 교차 인코더 z 단독 쌍 안 정확도 {acc('z'):.4f} ({tot['z']}행) (기준 ≥ {P01_REF}, {P01_MIN_ROWS}행 이상) -> {tf(p01)}")
    log(f"  P0-2 H22 군 OOF SK {N}행 V11 대비 고침 {fix} / 망침 {brk} (기준 고침 > 망침) -> {tf(p02)}")
    log(f"  P0 (모두 참) -> {tf(p01 and p02)}")
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(dict(selftest=args.selftest, P01=dict(acc=acc("z"), rows=tot["z"], n=tot["xs"], ok=bool(p01)),
                                        P02=dict(fix=fix, brk=brk, ok=bool(p02)), P0=bool(p01 and p02), per_pair=PER, true_pairs=TPR,
                                        fold0=dict(xs=tot["xs0"], z=tot["z0"], v11=tot["v110"], fix=fix0, brk=brk0), s1_gem=s1v,
                                        sk=dict(H22=bas(y, SKH), V11=bas(y, SK0)), T=TN), ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"  저장: {JSON_OUT}")
    log("P0 통과" if p01 and p02 else "P0 거짓")
    log(f"{DONE} {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
