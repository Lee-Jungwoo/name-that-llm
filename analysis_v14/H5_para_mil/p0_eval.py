"""실험 14-H5 P0 평가 (design.md 5.3절 P0-1 ~ P0-4와 함께 보고할 값; 6.3절 R1·R4). CPU만, 재학습 없음.
(analysis_v14/H15_charlm/p0_eval.py의 주 셀 부분을 복사해 입력(MIL OOF), P0 문턱(설계 5.3절, P0-3 불일치율 추가), T를 fold 0 행으로 맞춤(설계 3.3),
 창 수별 표(H5doc1), fit 정보 줄만 바꿨습니다. 부 셀(쌍 재분배) 코드는 가져오지 않았습니다. 원본은 고치지 않았습니다.)

fold 0 행(540행)만 출력합니다. P0에서는 MIL OOF가 fold 0만 있으므로 τ(창)·T_H5(글)를 fold 0 행으로 맞춥니다(설계 3.3).
  P0-1 H5 단독 fold 0 BA (z argmax) ≥ 0.45
  P0-2 V11 SK 오답 200개(fold 0) 중 H5 단독 정답 ≥ 40
  P0-3 1순위 불일치율 vs n-gram v8 (fold 0) ≥ 0.30
  P0-4 fold 0 행만 w 0.1로 섞은 SK(H15 s2_ref.py (a) 계산)에서 V11 대비 고침 > 망침 (fold 0 행)
마지막 줄: "P0 통과|거짓". 판정 숫자는 out/v14/H5/p0[_selftest].json에도 씁니다.

사용: .venv/bin/python -I -W ignore analysis_v14/H5_para_mil/p0_eval.py [--oof <npz>] [--json <json>]
      --selftest: MIL 자리에 v9 4B 로짓 사본을 넣은 가짜 입력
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
sys.path.insert(0, str(HERE))
from h1lib import DEB_PATHS, W_BASE, Blend, bas, load_base, load_deb, sinkhorn_balance  # noqa: E402
from h5common import L2I, OOF_PATH, OUT, ROOT, TARGET, load_mil, mix_stats, r4_check, train_m  # noqa: E402

DONE, FAIL = "### H5 P0 평가 끝", "### H5 실패"
ap = argparse.ArgumentParser()
ap.add_argument("--oof", default=str(OOF_PATH))
ap.add_argument("--json", default="")
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
JSON_OUT = Path(args.json) if args.json else OUT / ("p0_selftest.json" if args.selftest else "p0.json")
T0 = time.time()
CRIT = dict(P01=0.45, P02=40, P03=0.30)  # 설계 5.3절 (실행 전 고정), P0-4는 고침 > 망침
V11_SK_REF = 0.6446
TOL = 0.0005
VARS = [("oof", "H5"), ("oof_mean", "H5mean"), ("oof_max", "H5max")]


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    D = load_base()
    y, fold = D["y"], D["fold"]
    f0 = fold == 0
    deb = load_deb(DEB_PATHS["H4"], D)
    b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
    BL = b.blend(W_BASE)
    G = b.gate(BL)
    SK = sinkhorn_balance(G)
    sk = SK.argmax(1)
    sk_ba = bas(y, sk)
    log(f"== 0. 기준{' (selftest: MIL 자리 = v9 4B)' if args.selftest else ''}")
    r1 = abs(sk_ba - V11_SK_REF) <= TOL
    log(f"  R1 V11 SK(게이트 뒤 + Sinkhorn) OOF BA {sk_ba:.4f} (기대 {V11_SK_REF} ± {TOL}) -> {'맞음' if r1 else '틀림'} | "
        f"V11 게이트 뒤 BA {bas(y, G.argmax(1)):.4f}")
    w0 = f0 & (sk != y)
    log(f"  fold 0 {int(f0.sum())}행, V11 SK 오답 {int(w0.sum())}개, fold 0 SK BA {bas(y[f0], sk[f0]):.4f} (설계 0.6296)")
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4["y"] == y).all() and (v4["fold"] == fold).all()
    Z, ZF = load_mil(D, args.oof, args.selftest, log=log)
    m = train_m()
    if ZF is not None:
        assert (ZF["m"] == m).all(), "npz 창 수가 seg.split_windows와 다릅니다"
        assert ZF["rows"][f0].all(), "fold 0 행이 MIL OOF에 없습니다"
    log(f"  train 창 수 (seg.py): 합 {int(m.sum()):,}, 창 1개 지문 {int((m == 1).sum())} | fold 0: 창 1개 {int((f0 & (m == 1)).sum())}, 2개 이상 {int((f0 & (m >= 2)).sum())}")

    # ------------------------------------------------------------ R4
    log("\n== 1. 재현 점검 R4 (설계 2.2절 표: H15 s2_ref.py와 같은 계산, T는 전체 OOF)")
    r4 = r4_check(b, BL, sk, y, f0, {"D10": v4["lora_oof"], "NG10": D["ng"]}, log, TOL)

    # ------------------------------------------------------------ fold 0
    log("\n== 2. fold 0 (540행). T = best_t(fold 0 행) (설계 3.3 P0). (a) = fold 0 행만 0.9 · V11 블렌드 + 0.1 · lsm(z / T) -> 게이트 -> SK")
    p_ng, p9, pdb = D["ng"].argmax(1), D["lora"].argmax(1), deb.argmax(1)
    ii = np.where(f0)[0]
    yy = y[ii]
    vals = {}
    for key, name in VARS:
        r = mix_stats(b, BL, sk, y, f0, Z[key], full=False, T_rows=f0)
        p1 = r["L"].argmax(1)
        r.update(dis_ng=float((p1[f0] != p_ng[f0]).mean()), dis9=float((p1[f0] != p9[f0]).mean()), dis_deb=float((p1[f0] != pdb[f0]).mean()))
        r["sp"] = {n: float(spearmanr(r["L"][ii, yy], L[ii, yy]).correlation) for n, L in
                   (("n-gram v8", b.L["ng"]), ("v9 4B", b.L["lora"]), ("DeBERTa H4", b.L["deb"]))}
        vals[name] = r
        log(f"  [{name}] T {r['T']} | 단독 BA {r['single']:.4f} | V11 SK 오답 {int(w0.sum())}개 중 단독 정답 {r['fix']} | 1순위 불일치율 vs n-gram v8 "
            f"{r['dis_ng']:.4f}, vs v9 4B {r['dis9']:.4f}, vs DeBERTa H4 {r['dis_deb']:.4f}")
        log(f"      정답 클래스 log 확률 Spearman: " + ", ".join(f"vs {n} {v:.4f}" for n, v in r["sp"].items())
            + f" | (a) fold 0 SK BA Δ {r['a_d']:+.4f}, 바뀐 / 고침 / 망침 {r['a_fb'][0]} / {r['a_fb'][1]} / {r['a_fb'][2]}")
    log("  참고 fold 0 단독 BA: " + ", ".join(f"{n} {bas(yy, p[ii]):.4f}" for n, p in (("n-gram v8", p_ng), ("v9 4B", p9), ("DeBERTa H4", pdb))))
    log("  목표 4쌍 fold 0 단독 쌍 AUC (두 라벨 행만): H5 = lsm(z / T)_a − _b vs n-gram v8 같은 값")
    LH = vals["H5"]["L"]
    pair_auc = {}
    for a_, b_ in TARGET:
        ia, ib = L2I[a_], L2I[b_]
        mm = np.isin(yy, [ia, ib])
        rows = ii[mm]
        auc = lambda d: roc_auc_score(y[rows] == ia, d[rows])
        pair_auc[f"{a_}·{b_}"] = dict(n=int(mm.sum()), h5=auc(LH[:, ia] - LH[:, ib]), ng=auc(b.L["ng"][:, ia] - b.L["ng"][:, ib]))
        log(f"    {a_} · {b_} ({int(mm.sum())}행): H5 {pair_auc[f'{a_}·{b_}']['h5']:.3f} | "
            + ", ".join(f"{n} {auc(L[:, ia] - L[:, ib]):.3f}" for n, L in (("n-gram v8", b.L["ng"]), ("v9 4B", b.L["lora"]), ("DeBERTa H4", b.L["deb"]))))
    log("  창 수로 나눈 fold 0 (H5doc1, 판정 안 함): 단독 BA / V11 SK 오답 중 단독 정답 / 1순위 불일치율 vs n-gram v8 / (a) 고침·망침")
    pH = LH.argmax(1)
    p_a = vals["H5"]
    doc1 = {}
    for nm, msk in (("창 1개", m == 1), ("창 2개 이상", m >= 2)):
        rr = f0 & msk
        doc1[nm] = dict(n=int(rr.sum()), single=bas(y[rr], pH[rr]), fix=int((w0 & msk & (pH == y)).sum()), dis_ng=float((pH[rr] != p_ng[rr]).mean()),
                        ng_single=bas(y[rr], p_ng[rr]))
        log(f"    {nm} ({int(rr.sum())}행): H5 단독 BA {doc1[nm]['single']:.4f} (n-gram v8 {doc1[nm]['ng_single']:.4f}) | 고침 {doc1[nm]['fix']} | "
            f"불일치 vs n-gram v8 {doc1[nm]['dis_ng']:.4f}")
    # fit 정보
    od = Path(args.oof).parent
    fit_info = {}
    if not args.selftest:
        log(f"  창 단위 OOF BA (fold 0 창, argmax decision) {float(ZF['win_ba']):.4f} | τ (창 best_t, fold 0 창) {float(ZF['tau'])} | "
            f"T_H5 (npz, fold 0 행) {float(ZF['T'])} (위 T와 같아야 함: {float(ZF['T']) == p_a['T']})")
        for fn in ("cache_s0/meta.json", "fit_s0.json"):
            p = od / fn
            if p.exists():
                fit_info[fn] = json.loads(p.read_text())
        mt = fit_info.get("cache_s0/meta.json", {})
        if mt:
            log(f"  prepare: 풀 창 {mt['n_win_pool']:,}개 (글 {mt['rows']:,}), train 창 {mt['n_win_train']:,}, 특성 {mt['n_features']:,}, nnz 풀 {mt['nnz_pool']:,} | "
                f"{mt['prepare_min']:.1f}분, 최대 메모리 RssAnon {mt['prepare_peak_anon_gb']:.1f}GB / VmRSS {mt['prepare_peak_rss_gb']:.1f}GB")
        for k, v in fit_info.get("fit_s0.json", {}).get("folds", {}).items():
            log(f"  fit fold {k}: {v['fit_min']:.1f}분, liblinear 반복 {v['n_iter']}, 학습 행 {v['rows_fit']:,}, nnz {v['nnz_fit']:,}, "
                f"최대 메모리 RssAnon {v['peak_anon_gb']:.1f}GB / VmRSS {v['peak_rss_gb']:.1f}GB, 검증 창 단독 BA {v.get('win_ba', float('nan')):.4f}")

    # ------------------------------------------------------------ 판정 입력
    h = vals["H5"]
    c1, c2, c3, c4 = (h["single"] >= CRIT["P01"] - 1e-12, h["fix"] >= CRIT["P02"], h["dis_ng"] >= CRIT["P03"] - 1e-12,
                      h["a_fb"][1] > h["a_fb"][2])
    ok = c1 and c2 and c3 and c4
    log(f"\n== 판정 입력 (design 5.3절, 실행 전 고정. 판정은 S2){' — selftest(v9 4B 가짜 입력)' if args.selftest else ''}")
    log(f"  P0-1 H5 단독 fold 0 BA {h['single']:.4f} (기준 ≥ {CRIT['P01']}) -> {tf(c1)}")
    log(f"  P0-2 V11 SK 오답 {int(w0.sum())}개 중 H5 단독 정답 {h['fix']}개 (기준 ≥ {CRIT['P02']}) -> {tf(c2)}")
    log(f"  P0-3 1순위 불일치율 vs n-gram v8 (fold 0) {h['dis_ng']:.4f} (기준 ≥ {CRIT['P03']}) -> {tf(c3)}")
    log(f"  P0-4 fold 0 행만 w 0.1로 섞은 SK: 고침 {h['a_fb'][1]} / 망침 {h['a_fb'][2]} (바뀐 {h['a_fb'][0]}, fold 0 SK BA Δ {h['a_d']:+.4f}) "
        f"(기준 고침 > 망침) -> {tf(c4)}")
    log(f"  P0 (모두 참) -> {tf(ok)} | 재현 점검 R1 {'맞음' if r1 else '틀림'}, R4 {'맞음' if r4 else '틀림'} | T_H5 {h['T']}")
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    clean = {n: {k: v for k, v in r.items() if k != "L"} for n, r in vals.items()}
    JSON_OUT.write_text(json.dumps(dict(selftest=args.selftest, oof=str(args.oof),
                                        P0=dict(P01=h["single"], P02=h["fix"], P03=h["dis_ng"], P04=list(h["a_fb"]), a_d=h["a_d"]),
                                        ok=dict(P01=bool(c1), P02=bool(c2), P03=bool(c3), P04=bool(c4), all=bool(ok)),
                                        variants=clean, pair_auc=pair_auc, doc1=doc1, R1=bool(r1), R4=bool(r4),
                                        tau=None if ZF is None else float(ZF["tau"]), win_ba=None if ZF is None else float(ZF["win_ba"])),
                                   ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"  판정 숫자 저장: {JSON_OUT}")
    if not (r1 and r4):
        log(f"{FAIL}: 재현 점검 어긋남")
        sys.exit(2)
    log(f"{DONE} [{(time.time() - T0) / 60:.1f}분]")
    log(f"P0 {'통과' if ok else '거짓'}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
