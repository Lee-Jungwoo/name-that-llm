"""실험 14-H4 P0 평가 (design.md 3.4절 P0-1 ~ P0-5, 함께 보고 항목, 5.3절 R5). CPU만, 재학습 없음.
(analysis_v14/H2_canine/p0_eval.py를 복사해 파일 이름, P0-5(불일치율 vs DeBERTa H4), R5 다섯 번째 숫자, 탐침 표(백본·checkpointing)만 바꿨습니다.)

입력: out/v14/H4/p0/ntl_mbert_v14h4p0_oof_fold0.npz (키 oof [540 x 18], idx, ids, y), probe.json, mbert_curve_v14h4p0.csv,
      ntl_mbert_v14h4p0_times.json, p0.log(있으면).
기준 분기: ng·4B(v9) = analysis_v10/oof_v10.npz, DeBERTa = out/v11/H4/ntl_deb_v11h4_oof.npz, v4 4B = analysis_v4/oof_v4.npz lora_oof.
V11 SK = h1lib.Blend(ng, 4B, deb H4) 게이트 + Sinkhorn(rho 0.35, OOF 2,699행 전체) argmax (0.6446 재현 확인).
fold 0 = analysis_v4/oof_v4.npz fold == 0 (540행). 이 행에서 V11 SK 오답 200개.

사용: .venv/bin/python -I -W ignore analysis_v14/H4_modernbert/p0_eval.py [--p0-dir out/v14/H4/p0] [--selftest]
      --selftest: ModernBERT 자리에 v4 4B fold 0 로짓을 넣음 (P0 값 = R5 기준 숫자가 나와야 함)
"""
import argparse
import json
import math
import re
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

DONE, FAIL = "### H4 P0 평가 끝", "### H4 P0 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--p0-dir", default=str(ROOT / "out/v14/H4/p0"))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
P0 = Path(args.p0_dir)
L2I = {l: i for i, l in enumerate(LABELS)}
TARGET = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
          ("claude-fable-5", "glm-5.3")]
# 설계 3.4절 (실행 전 고정)
CRIT = dict(P01=0.4926, P02=0.3167, P03=40, P04=0.40, P05=0.4278)
R5_REF = dict(ba=0.5426, dis4b=0.3167, disng=0.5056, sk_right=40, disdeb=0.4278)
V11_SK_REF = 0.6446
MAIN_STAGE1_ROWS = 230950


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def main():
    D = load_base()
    y, fold = D["y"], D["fold"]
    f0 = np.where(fold == 0)[0]
    deb = load_deb(DEB_PATHS["H4"], D)
    b = Blend(D["ng"], D["lora"], deb, y, D["folds"])
    sk = sinkhorn_balance(b.gate(b.blend(W_BASE))).argmax(1)
    sk_ba = bas(y, sk)
    log(f"== 0. 기준 {'(selftest: ModernBERT 자리 = v4 4B)' if args.selftest else ''}")
    log(f"  V11 SK(게이트 뒤 + Sinkhorn) OOF BA {sk_ba:.4f} (기대 {V11_SK_REF} ± 0.0005) -> {'맞음' if abs(sk_ba - V11_SK_REF) <= 5e-4 else '틀림'}")
    wrong0 = f0[sk[f0] != y[f0]]
    log(f"  fold 0 {len(f0)}행, V11 SK 오답 {len(wrong0)}개")
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4["y"] == y).all() and (v4["fold"] == fold).all()

    if args.selftest:
        zc, src = v4["lora_oof"][f0].astype(np.float32), "analysis_v4/oof_v4.npz lora_oof (selftest)"
    else:
        p = P0 / "ntl_mbert_v14h4p0_oof_fold0.npz"
        z = np.load(p)
        assert sorted(z.files) == ["ids", "idx", "oof", "y"], z.files
        same = dict(idx=bool(np.array_equal(z["idx"], f0)), y=bool((z["y"] == y[f0]).all()),
                    ids=bool((z["ids"] == D["ids"].astype(str)[f0]).all()))
        log(f"  ModernBERT fold 0: {p} | 모양 {z['oof'].shape} | 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(p.stat().st_mtime))} "
            f"| idx·y·ids가 Kaggle fold 0과 같음 {same}")
        assert all(same.values()) and z["oof"].shape == (len(f0), len(LABELS)) and np.isfinite(z["oof"]).all()
        zc, src = z["oof"], str(p)

    def stats(zz):
        pr = zz.argmax(1)
        return dict(ba=bas(y[f0], pr), dis4b=float((pr != D["lora"][f0].argmax(1)).mean()), disng=float((pr != D["ng"][f0].argmax(1)).mean()),
                    disdeb=float((pr != deb[f0].argmax(1)).mean()), sk_right=int((pr[np.searchsorted(f0, wrong0)] == y[wrong0]).sum()))

    # ------------------------------------------------------------ R5
    r = stats(v4["lora_oof"][f0])
    r5 = (round(r["ba"], 4), round(r["dis4b"], 4), round(r["disng"], 4), r["sk_right"], round(r["disdeb"], 4)) == tuple(R5_REF.values())
    log(f"\n== 1. 재현 점검 R5 (설계 2장 표 v4 4B fold 0 행): 단독 BA {r['ba']:.4f} / 불일치 vs v9 4B {r['dis4b']:.4f} / vs ng {r['disng']:.4f} / "
        f"SK 오답 중 정답 {r['sk_right']} / vs DeBERTa H4 {r['disdeb']:.4f} (기대 {R5_REF['ba']} / {R5_REF['dis4b']} / {R5_REF['disng']} / "
        f"{R5_REF['sk_right']} / {R5_REF['disdeb']}) -> {'맞음' if r5 else '틀림'}")

    # ------------------------------------------------------------ P0 값
    s = stats(zc)
    log(f"\n== 2. ModernBERT fold 0 ({src})")
    log(f"  단독 BA {s['ba']:.4f} | 1순위 불일치율 vs v9 4B {s['dis4b']:.4f}, vs n-gram {s['disng']:.4f}, vs DeBERTa H4 {s['disdeb']:.4f} | "
        f"V11 SK 오답 {len(wrong0)}개 중 단독 정답 {s['sk_right']}개")
    t = best_t(zc, y[f0])
    Lc = lsm(zc, t)
    ii = np.arange(len(f0))
    sp = {n: spearmanr(Lc[ii, y[f0]], b.L[k][f0][ii, y[f0]]).correlation for n, k in (("v9 4B", "lora"), ("DeBERTa H4", "deb"), ("n-gram", "ng"))}
    log(f"  정답 클래스 log 확률 Spearman (ModernBERT 온도 {t}, fold 0에서 고름; 기준 분기는 V11 온도 {b.T}): "
        + ", ".join(f"vs {n} {v:.4f}" for n, v in sp.items()))
    log("  목표 4쌍 fold 0 단독 쌍 AUC (log p(A) − log p(B)로 줄 세운 AUC, 두 라벨 행만):")
    lp4 = {"ModernBERT": Lc, "v9 4B": b.L["lora"][f0], "DeBERTa H4": b.L["deb"][f0], "n-gram": b.L["ng"][f0]}
    for a_, b_ in TARGET:
        ia, ib = L2I[a_], L2I[b_]
        m = np.isin(y[f0], [ia, ib])
        aucs = {n: roc_auc_score(y[f0][m] == ia, L[m, ia] - L[m, ib]) for n, L in lp4.items()}
        log(f"    {a_} · {b_} ({int(m.sum())}행): " + ", ".join(f"{n} {v:.3f}" for n, v in aucs.items()))

    # ------------------------------------------------------------ 학습 기록
    probe = times = None
    if not args.selftest:
        log("\n== 3. 학습 기록 (Colab T4)")
        pj = P0 / "probe.json"
        if pj.exists():
            probe = json.load(open(pj))
            log(f"  탐침: GPU {probe.get('gpu')} | 백본 {probe['deb_backbone']} (처음 {probe['first_backbone']}) | 채운 입력 {probe['longest_tokens']}토큰 | "
                f"고른 설정 {probe['chosen']} | gradient checkpointing {probe['grad_ckpt']} | deb_amp {probe['deb_amp']} | "
                f"{probe['s_per_step']}초/스텝 | P0 Stage 1 {probe['stage1_steps']}스텝 예상 {probe['est_stage1_h']}시간")
            log(f"  대체 백본: {probe['fallback'] or '없음'}")
            log("  | 백본 | 정밀도 | 마이크로 배치 × 누적 | checkpointing | OOM | 최대 메모리(GiB, 512토큰 3번) | s/스텝(실제 배치) | 비정상 손실 | 최대 메모리(GiB, 속도 측정) |")
            log("  |---|---|---|---|---|---|---|---|---|")
            for tr in probe["tries"]:
                for mm in tr["memory"]:
                    sel = mm["batch"] == tr["chosen"]
                    log(f"  | {tr['backbone'].split('/')[-1]} | {tr['amp']} | {mm['micro_batch']} × {mm['grad_accum']}{' (고름)' if sel else ''} | "
                        f"{'켬' if mm['grad_ckpt'] else '끔'} | {mm['oom']} | {mm['peak_gib']}{' (가짜)' if mm.get('fake') else ''} | "
                        f"{tr['s_per_step'] if sel else '—'} | {tr['nonfinite'] if sel else '—'} | {tr['peak_gib_speed'] if sel else '—'} |")
        else:
            log(f"  탐침 파일 없음: {pj}")
        cv = P0 / "mbert_curve_v14h4p0.csv"
        if cv.exists():
            import pandas as pd
            c = pd.read_csv(cv)
            c1 = c[c.stage == "deb-stage1"]
            log(f"  Stage 1 곡선 (fold 0 540행, 기록만): {len(c1)}점")
            for _, rw in c1.iterrows():
                log(f"    스텝 {int(rw.step)}/{int(rw.n_steps)}: 검증 손실 {rw.val_loss:.4f}, BA {rw.val_ba:.4f}, train loss {rw.train_loss:.4f}, "
                    f"{rw.minutes:.1f}분, 건너뜀 {int(rw.skipped)}, overflow {int(rw.overflow)}")
            c2 = c[c.stage == "deb-stage2-fold0"].dropna(subset=["val_loss"])
            if len(c2):
                log("  Stage 2 fold 0 곡선: " + ", ".join(f"{int(rw.step)} {rw.val_loss:.4f}/{rw.val_ba:.4f}" for _, rw in c2.iterrows()))
        tj = P0 / "ntl_mbert_v14h4p0_times.json"
        if tj.exists():
            times = json.load(open(tj))
            log(f"  시간 ({times.get('deb_backbone')}): Stage 1 + 준비 {times['stage1_and_prep_min']}분, Stage 2 fold 0 {times['stage2_min']}분, ModernBERT 구간 {times['total_min']}분, "
                f"노트북 전체 {times['notebook_min']}분 | GPU 메모리 최대 {times['gpu_peak_gib']}GiB | 배치 {times['batch']} | deb_amp {times['deb_amp']}")
            for k, v in times["stats"].items():
                log(f"    {k}: {v['step']}/{v['n_steps']}스텝, 행 {v['rows']:,}, 건너뜀 {v['skipped']}, overflow {v['overflow']}, 끝 {v['done']}, {v['minutes']}분")
        if probe and times:
            st1 = times["stats"].get("deb-stage1", {})
            rate1 = st1["minutes"] * 60 / max(1, st1["step"]) if st1 else probe["s_per_step"]
            st2 = times["stats"].get("deb-stage2-fold0", {})
            rate2 = st2["minutes"] * 60 / max(1, st2["step"]) if st2 else rate1
            bs, ac = probe["batch_size"], probe["grad_accum"]
            steps1 = math.ceil(math.ceil(MAIN_STAGE1_ROWS / bs) / ac)
            n_tr = [int((D["fold"] != k).sum()) for k in range(5)]
            fold_steps = sum(2 * math.ceil(math.ceil(n / bs) / ac) for n in n_tr)
            full_steps = 2 * math.ceil(math.ceil(len(y) / bs) / ac)
            prep = times["stage1_and_prep_min"] - st1.get("minutes", 0)
            h1 = steps1 * rate1 / 3600
            h2 = (fold_steps + full_steps) * rate2 / 3600
            h2s = fold_steps * rate2 / 3600
            over = (prep * 4 + 15) / 60  # 풀 전체 읽기·변환(표본의 약 4배 추정) + 모델 받기·업로드 15분 (추정)
            log(f"\n== 4. 본 학습 예상 GPU 시간 (실측 s/스텝으로 다시 계산, 추정)")
            log(f"  실측: Stage 1 {rate1:.3f}초/스텝 (검증 포함, {st1.get('step')}스텝 {st1.get('minutes')}분), Stage 2 {rate2:.3f}초/스텝, "
                f"Stage 1 앞 준비 {prep:.1f}분 | 탐침 {probe['s_per_step']}초/스텝")
            log(f"  H4 Stage 1 ({MAIN_STAGE1_ROWS:,}행, {steps1:,}스텝) {h1:.2f}시간 + Stage 2 fold 5개 + 전체 ({fold_steps + full_steps:,}스텝) "
                f"{h2:.2f}시간 + H4s fold 5개 ({fold_steps:,}스텝) {h2s:.2f}시간 + 준비·예측 약 {over:.2f}시간 "
                f"= 약 {h1 + h2 + h2s + over:.2f}시간 (추정)")

    # ------------------------------------------------------------ 판정 입력
    c = dict(P01=s["ba"] >= CRIT["P01"], P02=s["dis4b"] >= CRIT["P02"], P03=s["sk_right"] >= CRIT["P03"], P04=s["disng"] >= CRIT["P04"],
             P05=s["disdeb"] >= CRIT["P05"])
    log(f"\n== 판정 입력 (design 3.4절, 실행 전 고정. 판정은 S2){' — selftest(ModernBERT 자리 = v4 4B)' if args.selftest else ''}")
    log(f"  P0-1 단독 fold 0 BA {s['ba']:.4f} (기준 ≥ {CRIT['P01']}) -> {tf(c['P01'])}")
    log(f"  P0-2 fold 0 1순위 불일치율 vs v9 4B {s['dis4b']:.4f} ({round(s['dis4b'] * len(f0))}/{len(f0)} = {s['dis4b']:.6f}) "
        f"(기준 ≥ {CRIT['P02']}; v4 4B 값은 171/540 = 0.316667) -> {tf(c['P02'])}"
        + (" | 주의: 171/540 경계(기준 0.3167은 v4 값을 반올림한 것) -> S2 판단" if round(s['dis4b'] * len(f0)) == 171 else ""))
    log(f"  P0-3 fold 0 V11 SK 오답 {len(wrong0)}개 중 단독 정답 {s['sk_right']}개 (기준 ≥ {CRIT['P03']}) -> {tf(c['P03'])}")
    log(f"  P0-4 fold 0 1순위 불일치율 vs n-gram {s['disng']:.4f} ({round(s['disng'] * len(f0))}/{len(f0)}) (기준 ≥ {CRIT['P04']}) -> {tf(c['P04'])}")
    log(f"  P0-5 fold 0 1순위 불일치율 vs DeBERTa H4 {s['disdeb']:.4f} ({round(s['disdeb'] * len(f0))}/{len(f0)} = {s['disdeb']:.6f}) "
        f"(기준 ≥ {CRIT['P05']}; v4 4B 값은 231/540 = 0.427778) -> {tf(c['P05'])}"
        + (" | 주의: 231/540 경계(기준 0.4278은 v4 값을 반올림한 것) -> S2 판단" if round(s['disdeb'] * len(f0)) == 231 else ""))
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
