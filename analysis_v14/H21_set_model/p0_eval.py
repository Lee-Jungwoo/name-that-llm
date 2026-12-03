"""실험 14-H21 사전 점검 P0 (design.md 5.1). torch venv로 실행합니다.

행: analysis_v4/oof_v4.npz fold 0 (540행, 프롬프트 30개). 시나리오: m18(fold 0 전체, R = 1), m6·m3(fold 0 프롬프트마다 m개,
R = 20, 난수 default_rng([crc32("p0_m6"), seed])). 표본마다 그 행들의 text로 fast_clusters(…, 0.9).
(a) 집합 모델 단독: 표본마다 M_SET·M_IND·M_IND0(그 표본 묶음으로 set_predict)의 argmax BA. Δa(m) = BA(SET) − BA(IND) 반복 평균.
(b) v11 + 집합 모델: 군 점수 = gate_rows((1 − w)·B[rows] + w·M_arm, rows) (BASE = gate_rows(B[rows], rows)) →
    center_by_cluster_gamma(G2) → Sinkhorn(표본 크기와 상관없이 항상, ρ 0.35, 10회, 0.5) → argmax.
    B = Blend(H4 DeBERTa, lsm_fn = H1 common._lsm, sim_h1se.py와 같음).blend(W_BASE). w = 0.2 (selftest 0).
P0-1: (Δa(18) + Δa(6) + Δa(3)) / 3 > 0. P0-2: Σ_m 평균 고침(SET) > Σ_m 평균 망침(SET).
로그 끝: "P0 통과" 또는 "P0 거짓" 줄과 P0-1·P0-2 숫자.

사용: python -I -W ignore analysis_v14/H21_set_model/p0_eval.py [--selftest]
      --selftest: w = 0, (b)의 모든 Δ·바뀐 지문이 정확히 0인지 확인 (P0 판정 줄은 쓰지 않음)
"""
import argparse
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h21lib as L  # noqa: E402
from h21lib import ROOT, W_FIX, gate_rows  # noqa: E402

sys.path.insert(0, str(ROOT / "analysis_v12/H1_blend_w"))
sys.path.insert(0, str(ROOT / "analysis_v11/H1_assign"))
from common import CLUSTER_DISTANCE, SINKHORN, _lsm, bas, fast_clusters, load_oof  # noqa: E402
from h1lib import DEB_PATHS, W_BASE, Blend, load_base, load_deb, sinkhorn_balance  # noqa: E402

DONE, FAIL = "### H21 P0 끝", "### H21 P0 실패"
ap = argparse.ArgumentParser()
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
SELF = args.selftest
W_RUN = 0.0 if SELF else W_FIX
T0 = time.time()
_ns = dict(np=np)
exec(compile((ROOT / "analysis_v11/H6_gamma_nc/gamma_cell.py").read_text(encoding="utf-8"), "gamma_cell.py", "exec"), _ns)
G2, center_by_cluster_gamma = _ns["GAMMA_FNS"]["G2"], _ns["center_by_cluster_gamma"]
ARMS = ("SET", "IND", "IND0")


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def path_pred(G):
    lp = center_by_cluster_gamma(G, CL, G2)
    return sinkhorn_balance(lp, SINKHORN["rho"], SINKHORN["n_iter"], SINKHORN["damping"]).argmax(1)


CL = None


def main():
    global CL
    log(f"== 0. 입력 {el()}{' — SELFTEST (w = 0)' if SELF else ''}")
    _, y, train = load_oof()
    D = load_base()
    assert (D["y"] == y).all() and (np.asarray(D["ids"]).astype(str) == train.id.values.astype(str)).all()
    FE = L.load_features()
    assert (FE["train"]["ids"] == train.id.values.astype(str)).all(), "피처 행 순서가 oof_v10 ids와 다릅니다."
    F = FE["train"]["F"]
    TEXT, PROMPT = train.text.values, train.prompt_id.values
    fold = D["fold"]
    F0 = np.where(fold == 0)[0]
    bh = Blend(D["ng"], D["lora"], load_deb(DEB_PATHS["H4"], D), y, D["folds"], lsm_fn=_lsm)
    B = bh.blend(W_BASE)
    SM = L.SetModels()
    log(f"  fold 0: {len(F0)}행, 프롬프트 {len(np.unique(PROMPT[F0]))}개 | 군 T {SM.meta['T']} | w {W_RUN} | 거리 {CLUSTER_DISTANCE}")
    vt = SM.meta.get("val_table", {})
    if vt:
        log("  참고 VAL_P(h21_train) SET − IND BA: " + ", ".join(f"{k} {v['SET'] - v['IND']:+.4f}" for k, v in vt.items()))

    P_ROWS = {p: F0[PROMPT[F0] == p] for p in np.unique(PROMPT[F0])}

    def sample(name, seed, m):
        if m == 18:
            return F0.copy()
        rng = np.random.default_rng([zlib.crc32(f"p0_m{m}".encode()), seed])
        return np.sort(np.concatenate([rng.choice(r, min(m, len(r)), replace=False) for r in P_ROWS.values()]))

    RES = {}
    for m, R in ((18, 1), (6, 20), (3, 20)):
        recs = []
        for seed in range(R):
            rows = sample(f"m{m}", seed, m)
            CL = fast_clusters(TEXT[rows].tolist(), CLUSTER_DISTANCE)
            yy = y[rows]
            M = {a: SM.predict(a, F[rows], CL) for a in ARMS}
            rec = dict(n=len(rows), n_cl=len(np.unique(CL)), **{f"a_{a}": bas(yy, M[a].argmax(1)) for a in ARMS},
                       a_f=bas(yy, F[rows, :L.N_F].argmax(1)))
            pb = path_pred(gate_rows(bh, B[rows], rows))
            rec["b_BASE"] = bas(yy, pb)
            okb = pb == yy
            for a in ARMS:
                pa = path_pred(gate_rows(bh, (1 - W_RUN) * B[rows] + W_RUN * M[a], rows))
                oka = pa == yy
                ch = pa != pb
                rec[f"b_{a}"] = bas(yy, pa)
                rec[f"d_{a}"] = rec[f"b_{a}"] - rec["b_BASE"]
                rec[f"chg_{a}"], rec[f"fix_{a}"], rec[f"brk_{a}"] = int(ch.sum()), int((ch & oka & ~okb).sum()), int((ch & okb & ~oka).sum())
            recs.append(rec)
        RES[m] = recs
        log(f"  m{m} 끝 (R = {R}, 표본 지문 {recs[0]['n']}, 묶음 수 평균 {np.mean([r['n_cl'] for r in recs]):.1f}) {el()}")

    mean = lambda m, k: float(np.mean([r[k] for r in RES[m]]))  # noqa: E731
    log(f"\n== (a) 집합 모델 단독 argmax BA (반복 평균) {el()}")
    log("  | m | SET | IND | IND0 | f argmax | Δa = SET − IND (반복 최소, 최대) | SET − IND0 |")
    log("  |---|---|---|---|---|---|---|")
    DA = {}
    for m in RES:
        da = [r["a_SET"] - r["a_IND"] for r in RES[m]]
        DA[m] = float(np.mean(da))
        log(f"  | m{m} | {mean(m, 'a_SET'):.4f} | {mean(m, 'a_IND'):.4f} | {mean(m, 'a_IND0'):.4f} | {mean(m, 'a_f'):.4f} | "
            f"{DA[m]:+.4f} ({min(da):+.4f}, {max(da):+.4f}) | {mean(m, 'a_SET') - mean(m, 'a_IND0'):+.4f} |")
    log(f"\n== (b) v11 + 집합 모델 (w {W_RUN}): 경로 BA, Δ(군 − BASE), 바뀐 지문 / 고침 / 망침 (반복 평균) {el()}")
    log("  | m | BASE | 군 | 군 BA | Δ | 바뀐 | 고침 | 망침 |")
    log("  |---|---|---|---|---|---|---|---|")
    for m in RES:
        for a in ARMS:
            log(f"  | m{m} | {mean(m, 'b_BASE'):.4f} | {a} | {mean(m, f'b_{a}'):.4f} | {mean(m, f'd_{a}'):+.4f} | "
                f"{mean(m, f'chg_{a}'):.2f} | {mean(m, f'fix_{a}'):.2f} | {mean(m, f'brk_{a}'):.2f} |")

    if SELF:
        nz = sum(1 for m in RES for r in RES[m] for a in ARMS if r[f"d_{a}"] != 0 or r[f"chg_{a}"] != 0)
        log(f"\n  SELFTEST (w = 0): (b) Δ·바뀐 지문 중 0 아닌 값 {nz}개 (기준 0) -> {'통과' if nz == 0 else '어긋남'}")
        if nz:
            log(f"{FAIL}: selftest 어긋남")
            sys.exit(2)
        log(f"{DONE} {el()}")
        return

    p01v = (DA[18] + DA[6] + DA[3]) / 3
    fx = sum(mean(m, "fix_SET") for m in RES)
    bk = sum(mean(m, "brk_SET") for m in RES)
    p01, p02 = p01v > 0, fx > bk
    log(f"\n== 판정 입력 P0 (design 5.1, 실행 전 고정) {el()}")
    log(f"P0-1 (Δa(18) + Δa(6) + Δa(3)) / 3 = ({DA[18]:+.4f} + {DA[6]:+.4f} + {DA[3]:+.4f}) / 3 = {p01v:+.4f} ({p01v:+.6f}) "
        f"(기준 > 0) -> {tf(p01)}")
    log(f"P0-2 Σ_m 평균 고침(SET) {fx:.2f} vs Σ_m 평균 망침(SET) {bk:.2f} (m18 {mean(18, 'fix_SET'):.2f}/{mean(18, 'brk_SET'):.2f}, "
        f"m6 {mean(6, 'fix_SET'):.2f}/{mean(6, 'brk_SET'):.2f}, m3 {mean(3, 'fix_SET'):.2f}/{mean(3, 'brk_SET'):.2f}) (기준 고침 > 망침) -> {tf(p02)}")
    log(f"P0 {'통과' if p01 and p02 else '거짓'} (P0-1 {p01v:+.4f}, P0-2 고침 {fx:.2f} / 망침 {bk:.2f})")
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
