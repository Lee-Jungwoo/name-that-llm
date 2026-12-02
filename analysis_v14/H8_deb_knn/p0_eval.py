"""실험 14-H8 P0 평가 (design.md 3.5절 P0-1 ~ P0-6, 함께 보고 항목, 5.3절 R5). CPU만, 재학습 없음.
(analysis_v14/H4_modernbert/p0_eval.py를 복사해 입력(kNN·S1H OOF, fold 0 = 2,699행 중 fold 0), P0-5 기준(0.25), P0-6(vs S1H),
 R5 여섯 번째 숫자(C0 vs H4 불일치 0.1574), 함께 보고 항목(이웃 유사도·순도·KNN+T), 임베딩 점검 표만 바꿨습니다.)

입력: out/v14/H8/knn/ntl_knn_v14h8_oof.npz (oof = kNN log p [2,699 x 18]), ntl_s1h_v14h8_oof.npz (Stage 1b 머리 로짓),
      knn_nbrs.npz (상위 200 이웃), knn_variants.npz (KNN+T), out/v14/H8/emb/emb_times.json (E1~E6, 시간), smoke E7 값.
기준 분기: ng·4B(v9) = analysis_v10/oof_v10.npz, DeBERTa = out/v11/H4/ntl_deb_v11h4_oof.npz, C0 = out/v11/H4/c0/ntl_deb_v11c0_oof.npz,
      v4 4B = analysis_v4/oof_v4.npz lora_oof. V11 SK = h1lib.Blend(ng, 4B, deb H4) 게이트 + Sinkhorn(rho 0.35, OOF 2,699행 전체) argmax.
fold 0 = analysis_v4/oof_v4.npz fold == 0 (540행). 이 행에서 V11 SK 오답 200개.

사용: .venv/bin/python -I -W ignore analysis_v14/H8_deb_knn/p0_eval.py [--knn-dir out/v14/H8/knn] [--selftest]
      --selftest: kNN 자리에 v4 4B, S1H 자리에 v9 4B 로짓 (P0-1~P0-5 값 = R5 기준 숫자, P0-6 = v4 vs v9 불일치)
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis_v12/H1_blend_w"))
from h1lib import DEB_PATHS, LABELS, ROOT, W_BASE, Blend, bas, best_t, load_base, load_deb, lsm, sinkhorn_balance  # noqa: E402

DONE, FAIL = "### H8 P0 평가 끝", "### H8 P0 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--knn-dir", default=str(ROOT / "out/v14/H8/knn"))
ap.add_argument("--emb-dir", default=str(ROOT / "out/v14/H8/emb"))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
KD, ED = Path(args.knn_dir), Path(args.emb_dir)
L2I = {l: i for i, l in enumerate(LABELS)}
TARGET = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
          ("claude-fable-5", "glm-5.3")]
# 설계 3.5절 (실행 전 고정)
CRIT = dict(P01=0.4926, P02=0.3167, P03=40, P04=0.40, P05=0.25, P06=0.1574)
R5_REF = dict(ba=0.5426, dis4b=0.3167, disng=0.5056, sk_right=40, disdeb=0.4278, c0deb=0.1574)
V11_SK_REF = 0.6446


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def load_oof(p, D, name):
    z = np.load(p)
    same = dict(ids=bool((z["ids"].astype(str) == D["ids"].astype(str)).all()), y=bool((z["y"] == D["y"]).all()),
                fold=bool((z["fold"] == D["fold"]).all()))
    log(f"  {name}: {p} | 모양 {z['oof'].shape} | 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(Path(p).stat().st_mtime))} "
        f"| ids·y·fold가 oof_v10·oof_v4와 같음 {same}")
    assert all(same.values()) and np.isfinite(z["oof"]).all()
    return z["oof"].astype(np.float64)


def main():
    D = load_base()
    y, fold = D["y"], D["fold"]
    f0 = np.where(fold == 0)[0]
    deb = load_deb(DEB_PATHS["H4"], D)
    c0 = load_deb(DEB_PATHS["C0"], D)
    b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
    sk = sinkhorn_balance(b.gate(b.blend(W_BASE))).argmax(1)
    sk_ba = bas(y, sk)
    log(f"== 0. 기준 {'(selftest: kNN 자리 = v4 4B, S1H 자리 = v9 4B)' if args.selftest else ''}")
    log(f"  V11 SK(게이트 뒤 + Sinkhorn) OOF BA {sk_ba:.4f} (기대 {V11_SK_REF} ± 0.0005) -> {'맞음' if abs(sk_ba - V11_SK_REF) <= 5e-4 else '틀림'}")
    wrong0 = f0[sk[f0] != y[f0]]
    log(f"  fold 0 {len(f0)}행, V11 SK 오답 {len(wrong0)}개")
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4["y"] == y).all() and (v4["fold"] == fold).all()

    if args.selftest:
        KN, S1 = v4["lora_oof"].astype(np.float64), D["lora"].astype(np.float64)
        KT = None
    else:
        KN = load_oof(KD / "ntl_knn_v14h8_oof.npz", D, "kNN (k 50, τ 0.05)")
        S1 = load_oof(KD / "ntl_s1h_v14h8_oof.npz", D, "S1H (Stage 1b 머리)")
        KT = np.load(KD / "knn_variants.npz")["knnT_k50_t0.05"].astype(np.float64)

    s1p = S1.argmax(1)

    def stats(zz):
        pr = zz[f0].argmax(1)
        return dict(ba=bas(y[f0], pr), dis4b=float((pr != D["lora"][f0].argmax(1)).mean()), disng=float((pr != D["ng"][f0].argmax(1)).mean()),
                    disdeb=float((pr != deb[f0].argmax(1)).mean()), diss1h=float((pr != s1p[f0]).mean()),
                    sk_right=int((pr[np.searchsorted(f0, wrong0)] == y[wrong0]).sum()))

    # ------------------------------------------------------------ R5
    r = stats(v4["lora_oof"])
    c0d = float((c0[f0].argmax(1) != deb[f0].argmax(1)).mean())
    mine = (round(r["ba"], 4), round(r["dis4b"], 4), round(r["disng"], 4), r["sk_right"], round(r["disdeb"], 4), round(c0d, 4))
    r5 = mine == tuple(R5_REF.values())
    log(f"\n== 1. 재현 점검 R5 (설계 2장 표): v4 4B fold 0 단독 BA {r['ba']:.4f} / 불일치 vs v9 4B {r['dis4b']:.4f} / vs ng {r['disng']:.4f} / "
        f"SK 오답 중 정답 {r['sk_right']} / vs DeBERTa H4 {r['disdeb']:.4f} | DeBERTa C0 vs H4 불일치 {c0d:.4f} "
        f"(기대 {' / '.join(str(v) for v in R5_REF.values())}) -> {'맞음' if r5 else '틀림'}")

    # ------------------------------------------------------------ P0 값
    s, h = stats(KN), stats(S1)
    log(f"\n== 2. fold 0 값 (kNN, 함께 보고 S1H)")
    for name, v in (("kNN", s), ("S1H", h)):
        log(f"  {name:4s} 단독 BA {v['ba']:.4f} | 1순위 불일치율 vs v9 4B {v['dis4b']:.4f}, vs n-gram {v['disng']:.4f}, vs DeBERTa H4 {v['disdeb']:.4f}, "
            f"vs S1H {v['diss1h']:.4f} | V11 SK 오답 {len(wrong0)}개 중 단독 정답 {v['sk_right']}개")
    tk, ts = best_t(KN[f0], y[f0]), best_t(S1[f0], y[f0])
    LK, LS = lsm(KN[f0], tk), lsm(S1[f0], ts)
    ii, yy = np.arange(len(f0)), y[f0]
    refs = (("v9 4B", b.L["lora"][f0]), ("DeBERTa H4", b.L["deb"][f0]), ("n-gram", b.L["ng"][f0]), ("S1H", LS))
    log(f"  정답 클래스 log 확률 Spearman (kNN 온도 {tk}, S1H 온도 {ts}, fold 0에서 고름; 기준 분기는 V11 온도 {b.T}): "
        + ", ".join(f"kNN vs {n} {spearmanr(LK[ii, yy], L[ii, yy]).correlation:.4f}" for n, L in refs)
        + " | " + ", ".join(f"S1H vs {n} {spearmanr(LS[ii, yy], L[ii, yy]).correlation:.4f}" for n, L in refs[:3]))
    log("  목표 4쌍 fold 0 단독 쌍 AUC (log p(A) − log p(B)로 줄 세운 AUC, 두 라벨 행만):")
    lp4 = {"kNN": LK, "S1H": LS, "v9 4B": b.L["lora"][f0], "DeBERTa H4": b.L["deb"][f0], "n-gram": b.L["ng"][f0]}
    for a_, b_ in TARGET:
        ia, ib = L2I[a_], L2I[b_]
        m = np.isin(yy, [ia, ib])
        log(f"    {a_} · {b_} ({int(m.sum())}행): " + ", ".join(f"{n} {roc_auc_score(yy[m] == ia, L[m, ia] - L[m, ib]):.3f}" for n, L in lp4.items()))

    # ------------------------------------------------------------ 이웃 통계, KNN+T
    if not args.selftest:
        nb = np.load(KD / "knn_nbrs.npz")
        SIM, LAB = nb["sim"], nb["pool_y"][nb["idx"]].astype(int)
        log(f"\n== 3. 이웃 통계 (색인 = 풀만, 코사인 = 풀 평균을 뺀 정규화 벡터의 내적)")
        for nm, rows in (("전체 2,699행", np.arange(len(y))), ("fold 0 540행", f0)):
            q = np.percentile(SIM[rows, 0], [5, 25, 50, 75, 95])
            log(f"  {nm}: 1위 유사도 분위(5/25/50/75/95%) " + " / ".join(f"{v:.4f}" for v in q)
                + f" | 1위 이웃 라벨 정답률 {np.mean(LAB[rows, 0] == y[rows]):.4f} | 1위 유사도 ≥ 0.99인 행 {int((SIM[rows, 0] >= 0.99).sum())}개 "
                f"| 상위 50 이웃 정답 라벨 몫 평균 {np.mean(LAB[rows, :50] == y[rows, None]):.4f} | 50위 유사도 중앙값 {np.median(SIM[rows, 49]):.4f}")
        t = stats(KT)
        log(f"  KNN+T (색인 = 풀 + 같은 fold 밖 train, 참고): P0-1 단독 BA {t['ba']:.4f}, P0-3 SK 오답 중 정답 {t['sk_right']}개, "
            f"P0-5 불일치 vs DeBERTa H4 {t['disdeb']:.4f} | 불일치 vs v9 4B {t['dis4b']:.4f}, vs ng {t['disng']:.4f}, vs S1H {t['diss1h']:.4f}")

        log("\n== 4. 임베딩 점검 (out/v14/H8/emb/emb_times.json, E7은 knn.log와 같은 계산)")
        tj = ED / "emb_times.json"
        if tj.exists():
            T = json.load(open(tj))
            for k, v in T.get("checks", {}).items():
                log(f"  {k}: " + json.dumps(v, ensure_ascii=False, default=float))
            log(f"  GPU {T.get('gpu')} | torch {T.get('torch')} | transformers {T.get('transformers')} | 배치 {T.get('batch')} | "
                f"처음 행 시간 점검 {json.dumps(T.get('rate_first_rows'), default=float)}")
            log(f"  단계 시간(분) {json.dumps(T.get('stages_min'), default=float)} | 노트북 전체 {T.get('total_min')}분 | 풀 이번 실행 "
                f"{T.get('pool_rows_this_run')}행 {T.get('pool_secs_this_run')}초 ({T.get('pool_rows_per_s')}행/초) | GPU 메모리 최대 {T.get('gpu_peak_gib')}GiB "
                f"| 풀 머리 BA {T.get('pool_head_ba')}")
        p7 = ROOT / "out/v14/H8/smoke/train32_cpu_logits.npy"
        if p7.exists():
            c = np.load(p7)
            d = float(np.abs(S1[:len(c)] - c).max())
            log(f"  E7 GPU train 머리 로짓 앞 {len(c)}행 vs CPU fp32 최대 절대 차이 {d:.5f} (허용 < 0.05) -> {'맞음' if d < 0.05 else '틀림'}")

    # ------------------------------------------------------------ 판정 입력
    c = dict(P01=s["ba"] >= CRIT["P01"], P02=s["dis4b"] >= CRIT["P02"], P03=s["sk_right"] >= CRIT["P03"], P04=s["disng"] >= CRIT["P04"],
             P05=s["disdeb"] >= CRIT["P05"], P06=s["diss1h"] >= CRIT["P06"])
    n0 = len(f0)
    log(f"\n== 판정 입력 (design 3.5절, 실행 전 고정. 판정은 S2){' — selftest(kNN = v4 4B, S1H = v9 4B)' if args.selftest else ''}")
    log(f"  P0-1 kNN 단독 fold 0 BA {s['ba']:.4f} (기준 ≥ {CRIT['P01']}) -> {tf(c['P01'])}")
    log(f"  P0-2 1순위 불일치율 vs v9 4B {s['dis4b']:.4f} ({round(s['dis4b'] * n0)}/{n0} = {s['dis4b']:.6f}) (기준 ≥ {CRIT['P02']}; v4 4B 값 171/540 = 0.316667) "
        f"-> {tf(c['P02'])}" + (" | 주의: 171/540 경계(기준 0.3167은 v4 값을 반올림한 것) -> S2 판단" if round(s['dis4b'] * n0) == 171 else ""))
    log(f"  P0-3 V11 SK 오답 {len(wrong0)}개 중 kNN 단독 정답 {s['sk_right']}개 (기준 ≥ {CRIT['P03']}) -> {tf(c['P03'])}")
    log(f"  P0-4 1순위 불일치율 vs n-gram {s['disng']:.4f} ({round(s['disng'] * n0)}/{n0}) (기준 ≥ {CRIT['P04']}) -> {tf(c['P04'])}")
    log(f"  P0-5 1순위 불일치율 vs DeBERTa H4 {s['disdeb']:.4f} ({round(s['disdeb'] * n0)}/{n0}) (기준 ≥ {CRIT['P05']}) -> {tf(c['P05'])}")
    log(f"  P0-6 1순위 불일치율 vs S1H {s['diss1h']:.4f} ({round(s['diss1h'] * n0)}/{n0} = {s['diss1h']:.6f}) (기준 ≥ {CRIT['P06']}; C0 vs H4 85/540 = 0.157407) "
        f"-> {tf(c['P06'])}" + (" | 주의: 85/540 경계(기준 0.1574는 반올림한 것) -> S2 판단" if round(s['diss1h'] * n0) == 85 else ""))
    log(f"  P0 (모두 참) -> {tf(all(c.values()))} | 재현 점검 R5 {'맞음' if r5 else '틀림'}")
    if not r5 or abs(sk_ba - V11_SK_REF) > 5e-4:
        log(f"{FAIL}: 재현 점검 어긋남")
        sys.exit(2)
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
