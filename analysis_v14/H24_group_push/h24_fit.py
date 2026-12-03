"""실험 14-H24 학습 (design.md 3.4 학습 표본 → 3.5 nested 선택, 8장 R4·R5). CPU만.

학습 설정:
  draw 0: G2   (v11 G, γ 있음)  → SEL·S·B·F (바깥 nested) + A_full(SEL, 커널용)
          N    (v11 G, γ 없음)  → H24n = SEL
          C4   (D4P G′, γ 있음) → C4+SEL = SEL
  draw 1·2: G2 → SEL만 (잡음)
산출물: out/v14/H24/fits_d{0,1,2}.npz. 로그 끝에 끝 표시.

사용: .venv/bin/python -I -W ignore analysis_v14/H24_group_push/h24_fit.py
"""
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from h24lib import (CANDS, COMPANIES, K, LABELS, OUT, PLATES, ROOT, TRAIN_SCEN, Nested, Sampler, Trainer,  # noqa: E402
                    build_trainer, cname, load_all)

DONE, FAIL = "### H24 학습 끝", "### H24 학습 실패"
T0 = time.time()


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def fit_summary(nest, tag):
    inf = list(nest.info.values())
    nz = [i for i in inf if i["msg"] != "ZERO"]
    msgs = {}
    for i in nz:
        msgs[i["msg"]] = msgs.get(i["msg"], 0) + 1
    log(f"  [{tag}] 학습 {len(nz)}번 (ZERO 제외) | 수렴 표시 아님 {sum(not i['ok'] for i in nz)}번 | 반복 수 최대 "
        f"{max(i['nit'] for i in nz)} | 끝 기울기 최대 절대 성분 최대 {max(i['gnorm'] for i in nz):.3g} | 끝 사유: "
        + "; ".join(f"{k} {v}번" for k, v in msgs.items()))


def table_log(tabs, res, tag):
    log(f"  [{tag}] fold별 안쪽 NLL (fold ≠ k에서 안쪽 4 fold 평균, 가중 CE, λ 항 제외). * = SEL이 고른 후보")
    log("  | 후보 | " + " | ".join(f"fold {k}" for k in range(5)) + " |")
    log("  |---|" + "---|" * 5)
    for ci, c in enumerate(CANDS):
        log(f"  | {cname(c)} | " + " | ".join(f"{tabs[k][ci]:.6f}{'*' if res['SEL'][1][k] == ci else ''}" for k in range(5)) + " |")
    for g, (A, picks) in res.items():
        log(f"  [{tag}] {g}: 고른 후보 " + ", ".join(f"fold {k} {cname(CANDS[i])}" for k, i in enumerate(picks))
            + " | a (A 대각 평균) " + " / ".join(f"{np.trace(A[k]) / K:.4f}" for k in range(5))
            + " | ‖A − aI‖_F " + " / ".join(f"{np.linalg.norm(A[k] - np.trace(A[k]) / K * np.eye(K)):.4f}" for k in range(5)))


def grad_check(tr, log):
    """R5: 무작위 A 3개(θ ~ N(0, 0.5²), seed 0), λ 1e-2, 중앙 차분 h 1e-6, 상대 오차 ‖g − fd‖ / ‖fd‖."""
    worst = 0.0
    mask = tr.fold != 0
    H, U, y, w = tr.subset(mask)
    rng = np.random.default_rng(0)
    for name, plate in PLATES.items():
        for r in range(3):
            th = rng.normal(0, 0.5, plate.p)
            f0, g = Trainer.fg(th, plate, 1e-2, H, U, y, w)
            fd = np.zeros(plate.p)
            for i in range(plate.p):
                e = np.zeros(plate.p)
                e[i] = 1e-6
                fd[i] = (Trainer.fg(th + e, plate, 1e-2, H, U, y, w)[0] - Trainer.fg(th - e, plate, 1e-2, H, U, y, w)[0]) / 2e-6
            rel = float(np.linalg.norm(g - fd) / max(np.linalg.norm(fd), 1e-300))
            worst = max(worst, rel)
            log(f"    판 {name} A {r}: 파라미터 {plate.p}개, 손실 {f0:.6f}, 상대 오차 {rel:.3g}")
    return worst


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"== 0. 입력 {el()}")
    X = load_all()
    G, GC4, y, fold, PROMPT, TEXT = X["G"], X["GC4"], X["y"], X["fold"], X["PROMPT"], X["TEXT"]
    N = len(y)
    js = json.loads((ROOT / "out/v14/H19/h19_eval.json").read_text(encoding="utf-8"))
    ref = [[(int(a), int(b), float(T)) for a, b, T in x] for x in js["lists"]["nested"]["C4"]]
    mine = [[(int(p[0]), int(p[1]), float(T)) for p, T in x] for x in X["c4_lists"]]
    log(f"  지문 {N}개, fold 크기 {np.bincount(fold).tolist()} | D4P C4 목록·T (_lsm G로 nested 고르기) = h19_eval.json C4 목록: "
        f"{'같음' if mine == ref else '다름'}")
    log(f"  C4 목록 fold별: {mine}")
    log(f"  후보 {len(CANDS)}개: " + ", ".join(cname(c) for c in CANDS))
    log(f"  판 B 회사: {COMPANIES} (gpt 5, gemini 4, claude 5, glm 2, 기타 2) | 파라미터 수 S {PLATES['S'].p}, B {PLATES['B'].p}, "
        f"F {PLATES['F'].p}")
    sm = Sampler(y, PROMPT, TEXT)

    # ------------------------------------------------------------ 학습 표본
    SAMPLES = {}
    for d in range(3):
        SAMPLES[d] = sm.train_samples(d)
        s = SAMPLES[d]
        log(f"  draw {d}: 표본 {len(s)}개, 지문 합 {sum(len(x['rows']) for x in s)} | 시나리오별 지문 수(표본 평균) "
            + ", ".join(f"{nm} {np.mean([len(x['rows']) for x in s if x['name'] == nm]):.0f}" for nm in TRAIN_SCEN)
            + f" {el()}")
    same_m18 = all((SAMPLES[d][0]["rows"] == SAMPLES[0][0]["rows"]).all() for d in (1, 2))
    log(f"  m18 표본은 draw 0·1·2 모두 전체 2,699행: {same_m18}")

    # ------------------------------------------------------------ R5
    log(f"\n== 1. 재현 점검 R5: 해석적 기울기 vs 중앙 차분 (기준 상대 오차 ≤ 1e-5) {el()}")
    tr_g = build_trainer(SAMPLES[0], G, y, fold, True)
    tr_n = build_trainer(SAMPLES[0], G, y, fold, False)
    log("  γ 있음 (G2):")
    w1 = grad_check(tr_g, log)
    log("  γ 없음 (H24n):")
    w2 = grad_check(tr_n, log)
    r5 = max(w1, w2) <= 1e-5
    log(f"  R5 최대 상대 오차 {max(w1, w2):.3g} (기준 ≤ 1e-5) -> {'맞음' if r5 else '틀림'}")
    if not r5:
        log(f"{FAIL}: 재현 점검 R5 어긋남")
        sys.exit(2)

    # ------------------------------------------------------------ nested
    SAVE = {}
    NEST = {}
    for d in range(3):
        settings = [("G2", G, True)] + ([("N", G, False), ("C4", GC4, True)] if d == 0 else [])
        for tag, Gx, gam in settings:
            log(f"\n== 2. nested 선택: draw {d}, 설정 {tag} ({'D4P G′' if tag == 'C4' else 'v11 G'}, γ {'있음' if gam else '없음'}) {el()}")
            tr = tr_g if (d == 0 and tag == "G2") else tr_n if (d == 0 and tag == "N") else build_trainer(SAMPLES[d], Gx, y, fold, gam)
            nest = Nested(tr, log)
            groups = ("SEL", "S", "B", "F") if (d == 0 and tag == "G2") else ("SEL",)
            res, tabs = nest.outer(groups)
            table_log(tabs, res, f"d{d} {tag}")
            name = {"G2": "", "N": "H24n_", "C4": "C4SEL_"}[tag]
            for g, (A, picks) in res.items():
                key = f"{name}{g}" if tag == "G2" else name.rstrip("_")
                SAVE.setdefault(d, {})[f"A_{key}"] = A
                SAVE[d][f"pick_{key}"] = np.array(picks)
            SAVE[d][f"inner_{tag}"] = np.array(tabs)
            if d == 0 and tag == "G2":
                full, mean = nest.full(("SEL",))
                A_full, i_full = full["SEL"]
                SAVE[d]["A_full_SEL"] = A_full
                SAVE[d]["pick_full_SEL"] = np.array(i_full)
                SAVE[d]["inner_full"] = mean
                log(f"  [A_full] 5 fold 안쪽 CV NLL: " + ", ".join(f"{cname(c)} {mean[i]:.6f}" for i, c in enumerate(CANDS)))
                log(f"  [A_full] 고른 후보 {cname(CANDS[i_full])}, a (대각 평균) {np.trace(A_full) / K:.4f}, 전체 2,699행 학습")
                off = [(A_full[l, k], l, k) for l in range(K) for k in range(K) if l != k]
                allv = [(A_full[l, k], l, k) for l in range(K) for k in range(K)]
                log("  [A_full] 원소 상위 15개 (값 큰 순, 대각 포함, l → k: 이웃 l이 i의 k를 깎는 양): "
                    + "; ".join(f"{LABELS[l]} → {LABELS[k]} {v:+.4f}" for v, l, k in sorted(allv, reverse=True)[:15]))
                log("  [A_full] 비대각 원소 상위 15개 (값 큰 순): "
                    + "; ".join(f"{LABELS[l]} → {LABELS[k]} {v:+.4f}" for v, l, k in sorted(off, reverse=True)[:15]))
                log("  [A_full] 비대각 원소 하위 5개 (값 작은 순): "
                    + "; ".join(f"{LABELS[l]} → {LABELS[k]} {v:+.4f}" for v, l, k in sorted(off)[:5]))
                log("  [A_full] 대각: " + ", ".join(f"{LABELS[k]} {A_full[k, k]:+.4f}" for k in range(K)))
            fit_summary(nest, f"d{d} {tag}")
            NEST[(d, tag)] = nest
            log(f"  {el()}")

    # ------------------------------------------------------------ R4
    log(f"\n== 3. 재현 점검 R4: fold k 지문의 y를 섞어(seed 100 + k) 다시 학습한 A_k·고른 후보가 같음 (SEL·S·F, draw 0 G2) {el()}")
    r4 = True
    worst = 0.0
    for k in range(5):
        yk = y.copy()
        m = np.where(fold == k)[0]
        yk[m] = np.random.default_rng(100 + k).permutation(y[m])
        assert (yk[m] != y[m]).any()
        trk = build_trainer(SAMPLES[0], G, y, fold, True, y_override=yk)
        nk = Nested(trk, log)
        mean, _ = nk.inner_table([k])
        line = []
        for g in ("SEL", "S", "F"):
            i = nk.pick(mean, Nested.GROUPS[g])
            Ak = nk.fitx(CANDS[i], {k})
            i0 = int(SAVE[0][f"pick_{g}"][k])
            dd = float(np.abs(Ak - SAVE[0][f"A_{g}"][k]).max())
            worst = max(worst, dd)
            ok = i == i0 and dd <= 1e-8
            r4 &= ok
            line.append(f"{g} 후보 {cname(CANDS[i])} vs {cname(CANDS[i0])}, A 최대 절대 차이 {dd:.3g}")
        log(f"  fold {k}: " + " | ".join(line))
    log(f"  R4 최대 절대 차이 {worst:.3g} (기준 ≤ 1e-8), 고른 후보 같음 -> {'맞음' if r4 else '틀림'}")
    if not r4:
        log(f"{FAIL}: 재현 점검 R4 어긋남")
        sys.exit(2)

    for d in range(3):
        p = OUT / f"fits_d{d}.npz"
        np.savez(p, draw=d, cands=np.array([cname(c) for c in CANDS]), **SAVE[d])
        log(f"  저장: {p} (키 {sorted(SAVE[d])})")
    log(f"\n재현 점검: R4 맞음, R5 맞음")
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
