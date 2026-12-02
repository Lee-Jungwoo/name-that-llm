"""실험 14-H6 P0 평가 (design.md 3.4절 P0-1 ~ P0-5, P0-6 참고와 함께 보고 항목, 5.3절 R5). CPU만, 재학습 없음.
(analysis_v14/H4_modernbert/p0_eval.py를 복사해 파일 이름, P0-6 참고(불일치율 vs v4 4B와 8B 값 0.3148), 목표 4쌍 쌍 AUC 열(v4 4B·8B),
 Spearman 열(v4 4B), 학습 기록(이 PC 탐침·곡선·시간 파일), 본 학습 시간 추정(Stage 2만)을 바꿨습니다. 원본은 고치지 않았습니다.)

입력: out/v14/H6/run/ntl_lora_v14h6_oof_fold0.npz (키 oof [540 x 18], idx, fold, ids, y, test, test_ids), probe.json,
      ntl_lora_v14h6_stage1_val.jsonl, ntl_lora_v14h6_times_p0.json.
기준 분기: ng·4B(v9) = analysis_v10/oof_v10.npz, DeBERTa = out/v11/H4/ntl_deb_v11h4_oof.npz, v4 4B = analysis_v4/oof_v4.npz lora_oof,
           8B = out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz (P0-6 참고).
V11 SK = h1lib.Blend(ng, 4B, deb H4) 게이트 + Sinkhorn(rho 0.35, OOF 2,699행 전체) argmax (0.6446 재현 확인).
fold 0 = analysis_v4/oof_v4.npz fold == 0 (540행). 이 행에서 V11 SK 오답 200개.

사용: /home/linux/jw/venv-ntl/bin/python -I -W ignore analysis_v14/H6_gemma_lora/p0_eval.py [--p0-dir out/v14/H6/run] [--selftest]
      --selftest: Gemma 자리에 v4 4B fold 0 로짓을 넣음 (P0 값 = R5 기준 숫자가 나와야 함)
"""
import argparse
import json
import math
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

DONE, FAIL = "### H6 P0 평가 끝", "### H6 P0 평가 실패"
T0 = time.time()
ap = argparse.ArgumentParser()
ap.add_argument("--p0-dir", default=str(ROOT / "out/v14/H6/run"))
ap.add_argument("--selftest", action="store_true")
args = ap.parse_args()
P0 = Path(args.p0_dir)
L2I = {l: i for i, l in enumerate(LABELS)}
TARGET = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-fable-5", "glm-5.3-flash"),
          ("claude-fable-5", "glm-5.3")]
# 설계 3.4절 (실행 전 고정)
CRIT = dict(P01=0.4926, P02=0.3167, P03=40, P04=0.40, P05=0.4278)
R5_REF = dict(ba=0.5426, dis4b=0.3167, disng=0.5056, sk_right=40, disdeb=0.4278)
P06_8B = 0.3148  # 설계 2장: 8B fold 0 1순위 불일치율 vs v4 4B (참고, 판정 안 함)
V11_SK_REF = 0.6446
H8B = ROOT / "out/v12/H6/stage2/ntl_lora_v12h6_8b_oof.npz"
TAG = "v14h6"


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
    log(f"== 0. 기준 {'(selftest: Gemma 자리 = v4 4B)' if args.selftest else ''}")
    log(f"  V11 SK(게이트 뒤 + Sinkhorn) OOF BA {sk_ba:.4f} (기대 {V11_SK_REF} ± 0.0005) -> {'맞음' if abs(sk_ba - V11_SK_REF) <= 5e-4 else '틀림'}")
    wrong0 = f0[sk[f0] != y[f0]]
    log(f"  fold 0 {len(f0)}행, V11 SK 오답 {len(wrong0)}개")
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    assert (v4["y"] == y).all() and (v4["fold"] == fold).all()
    z8 = np.load(H8B) if H8B.exists() else None
    if z8 is not None:
        assert (z8["ids"] == D["ids"]).all() and (z8["y"] == y).all()
    log(f"  8B (v12-H6, 같은 표본 Qwen): {H8B if z8 is not None else '없음'}")

    if args.selftest:
        zc, src = v4["lora_oof"][f0].astype(np.float32), "analysis_v4/oof_v4.npz lora_oof (selftest)"
    else:
        p = P0 / f"ntl_lora_{TAG}_oof_fold0.npz"
        z = np.load(p)
        assert sorted(z.files) == ["fold", "ids", "idx", "oof", "test", "test_ids", "y"], z.files
        same = dict(idx=bool(np.array_equal(z["idx"], f0)), y=bool((z["y"] == y[f0]).all()),
                    ids=bool((z["ids"] == D["ids"].astype(str)[f0]).all()), fold=int(z["fold"]) == 0)
        log(f"  Gemma fold 0: {p} | 모양 {z['oof'].shape} | 수정 시각 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(p.stat().st_mtime))} "
            f"| idx·y·ids·fold가 Kaggle fold 0과 같음 {same} | 비정상 값 {int((~np.isfinite(z['oof'])).sum())}개")
        assert all(same.values()) and z["oof"].shape == (len(f0), len(LABELS)) and np.isfinite(z["oof"]).all()
        zc, src = z["oof"], str(p)

    def stats(zz):
        pr = zz.argmax(1)
        out = dict(ba=bas(y[f0], pr), dis4b=float((pr != D["lora"][f0].argmax(1)).mean()), disng=float((pr != D["ng"][f0].argmax(1)).mean()),
                   disdeb=float((pr != deb[f0].argmax(1)).mean()), sk_right=int((pr[np.searchsorted(f0, wrong0)] == y[wrong0]).sum()),
                   disv4=float((pr != v4["lora_oof"][f0].argmax(1)).mean()))
        if z8 is not None:
            out["dis8b"] = float((pr != z8["oof"][f0].argmax(1)).mean())
        return out

    # ------------------------------------------------------------ R5
    r = stats(v4["lora_oof"][f0])
    r5 = (round(r["ba"], 4), round(r["dis4b"], 4), round(r["disng"], 4), r["sk_right"], round(r["disdeb"], 4)) == tuple(R5_REF.values())
    log(f"\n== 1. 재현 점검 R5 (설계 2장 표 v4 4B fold 0 행): 단독 BA {r['ba']:.4f} / 불일치 vs v9 4B {r['dis4b']:.4f} / vs ng {r['disng']:.4f} / "
        f"SK 오답 중 정답 {r['sk_right']} / vs DeBERTa H4 {r['disdeb']:.4f} (기대 {R5_REF['ba']} / {R5_REF['dis4b']} / {R5_REF['disng']} / "
        f"{R5_REF['sk_right']} / {R5_REF['disdeb']}) -> {'맞음' if r5 else '틀림'}")
    r8 = stats(z8["oof"][f0]) if z8 is not None else None
    if r8 is not None:
        log(f"  참고 8B fold 0: 단독 BA {r8['ba']:.4f} / 불일치 vs v9 4B {r8['dis4b']:.4f} / vs v4 4B {r8['disv4']:.4f} (설계 2장 {P06_8B}) / "
            f"vs ng {r8['disng']:.4f} / vs DeBERTa H4 {r8['disdeb']:.4f} / SK 오답 중 정답 {r8['sk_right']}")

    # ------------------------------------------------------------ P0 값
    s = stats(zc)
    log(f"\n== 2. Gemma fold 0 ({src})")
    log(f"  단독 BA {s['ba']:.4f} | 1순위 불일치율 vs v9 4B {s['dis4b']:.4f}, vs n-gram {s['disng']:.4f}, vs DeBERTa H4 {s['disdeb']:.4f}, "
        f"vs v4 4B {s['disv4']:.4f}" + (f", vs 8B {s['dis8b']:.4f}" if "dis8b" in s else "")
        + f" | V11 SK 오답 {len(wrong0)}개 중 단독 정답 {s['sk_right']}개")
    t = best_t(zc, y[f0])
    Lc = lsm(zc, t)
    ii = np.arange(len(f0))
    Lv4 = lsm(v4["lora_oof"][f0], best_t(v4["lora_oof"][f0], y[f0]))
    sp = {n: spearmanr(Lc[ii, y[f0]], L[ii, y[f0]]).correlation for n, L in
          (("v9 4B", b.L["lora"][f0]), ("v4 4B", Lv4), ("DeBERTa H4", b.L["deb"][f0]), ("n-gram", b.L["ng"][f0]))}
    log(f"  정답 클래스 log 확률 Spearman (Gemma 온도 {t}, fold 0에서 고름; v4 4B도 fold 0에서 고름; 나머지는 V11 온도 {b.T}): "
        + ", ".join(f"vs {n} {v:.4f}" for n, v in sp.items()))
    log("  목표 4쌍 fold 0 단독 쌍 AUC (log p(A) − log p(B)로 줄 세운 AUC, 두 라벨 행만):")
    lp4 = {"Gemma": Lc, "v4 4B": Lv4}
    if z8 is not None:
        lp4["8B"] = lsm(z8["oof"][f0], best_t(z8["oof"][f0], y[f0]))
    lp4.update({"v9 4B": b.L["lora"][f0], "DeBERTa H4": b.L["deb"][f0], "n-gram": b.L["ng"][f0]})
    for a_, b_ in TARGET:
        ia, ib = L2I[a_], L2I[b_]
        m = np.isin(y[f0], [ia, ib])
        aucs = {n: roc_auc_score(y[f0][m] == ia, L[m, ia] - L[m, ib]) for n, L in lp4.items()}
        log(f"    {a_} · {b_} ({int(m.sum())}행): " + ", ".join(f"{n} {v:.3f}" for n, v in aucs.items()))

    # ------------------------------------------------------------ 학습 기록
    if not args.selftest:
        log("\n== 3. 학습 기록 (이 PC RTX 3060)")
        pj = P0 / "probe.json"
        probe = json.load(open(pj)) if pj.exists() else None
        if probe:
            log(f"  탐침: GPU {probe.get('gpu')} | 메모리 상한 {probe.get('mem_cap_gib')}GiB | 고른 설정 {probe['chosen']} ({probe['reason']}) | "
                f"Stage 1 {probe.get('n_steps')}스텝 예상 {probe.get('est_stage1_h', float('nan')):.2f}시간 | 탐침 {probe['minutes']:.1f}분 | 가짜 값 {probe.get('fake')}")
            log("  | 후보 | 마이크로 배치 × 누적 | checkpointing | OOM | 최대 메모리(GiB, 가장 긴 배치 3번) | 가장 긴 배치 토큰 | 최대 메모리(GiB, 갱신 20번 뒤) | s/스텝 |")
            log("  |---|---|---|---|---|---|---|---|")
            for c in probe["candidates"]:
                f2 = lambda v, d=3: "—" if v is None else f"{v:.{d}f}"
                log(f"  | {c['name']}{' (고름)' if c['name'] == probe['chosen'] else ''} | {c['batch_size']} × {c['grad_accum']} | "
                    f"{'켬' if c['grad_ckpt'] else '끔'} | {c['oom']} | {f2(c['peak_gib'], 2)} | {c['longest_tokens']} | {f2(c['peak_all_gib'], 2)} | "
                    f"{f2(c['s_per_step'])} |")
        else:
            log(f"  탐침 파일 없음: {pj}")
        vj = P0 / f"ntl_lora_{TAG}_stage1_val.jsonl"
        if vj.exists():
            pts = [json.loads(l) for l in open(vj)]
            log(f"  Stage 1 곡선 (fold 0 540행, 기록만, 선택에 안 씀): {len(pts)}점")
            for q in pts:
                log(f"    스텝 {q['step']}/{q['n_steps']} ({q['step'] / q['n_steps']:.0%}): 검증 손실 {q['val_loss']:.4f}, BA {q['val_ba']:.4f}"
                    + (f", 시작부터 {q['minutes']:.1f}분" if "minutes" in q else ""))
        tj = P0 / f"ntl_lora_{TAG}_times_p0.json"
        times = json.load(open(tj)) if tj.exists() else None
        if times:
            for k in ("stage1", "stage2-fold0"):
                v = times.get(k)
                if v:
                    log(f"  {k}: {v['step']}/{v['n_steps']}스텝, 행 {v['rows']:,}, 건너뜀 {v['skipped']}/{v['n_micro']}, 끝 {v['done']}, "
                        f"{v['minutes']}분 (그중 검증 {v['eval_minutes']}분), 이어 한 시작 스텝 {v['resumed_from']}, "
                        f"{v['s_per_step']}초/스텝(검증 뺌), 배치 {v['batch_size']} × {v['grad_accum']}, checkpointing {v['grad_ckpt']}")
            log(f"  예측(fold 0 OOF 540행 + test): {times.get('predict')}분 | Stage 1 GPU 메모리 최대 {times.get('stage1_gpu_peak_gib')}GiB | "
                f"실행 전체 {times.get('total_min')}분 | 최대 RSS {times.get('peak_rss_gb')}GB")
            log(f"  T5 잘린 지문: " + ", ".join(f"{k} {v['truncated']}/{v['rows']}" for k, v in times.get("tok", {}).items())
                + " | BOS 첫 토큰: " + ", ".join(f"{k} {v['bos_first']}" for k, v in times.get("tok", {}).items()))
        if probe and times and times.get("stage2-fold0"):
            st2 = times["stage2-fold0"]
            rate2 = st2["s_per_step"]
            bs, ac = probe["batch_size"], probe["grad_accum"]
            n_tr = [int((fold != k).sum()) for k in range(5)]
            st = lambda n: 2 * math.ceil(math.ceil(n / bs) / ac)
            main_steps = sum(st(n) for n in n_tr[1:]) + st(len(y))
            h6s_steps = sum(st(n) for n in n_tr)
            pred_min = float(times["predict"]["fold0"])
            h_main = main_steps * rate2 / 3600 + (4 * pred_min + pred_min * 0.1) / 60
            h_h6s = h6s_steps * rate2 / 3600 + 5 * pred_min / 60
            load_min = 3.0  # 몸통 읽기·토크나이즈 (추정)
            log(f"\n== 4. 본 학습 예상 GPU 시간 (Stage 2 실측 {rate2:.3f}초/스텝, 예측 fold당 {pred_min:.2f}분으로 다시 계산, 추정)")
            log(f"  H6 본 학습 Stage 2 fold 1~4 + 전체 ({main_steps:,}스텝) + 예측 = {h_main:.2f}시간 | H6s fold 0~4 ({h6s_steps:,}스텝) + 예측 = "
                f"{h_h6s:.2f}시간 | 실행 두 번 읽기 약 {2 * load_min:.0f}분 | 합계 약 {h_main + h_h6s + 2 * load_min / 60:.2f}시간 (추정, 설계 4.2절 약 2.4시간)")

    # ------------------------------------------------------------ 판정 입력
    c = dict(P01=s["ba"] >= CRIT["P01"], P02=s["dis4b"] >= CRIT["P02"], P03=s["sk_right"] >= CRIT["P03"], P04=s["disng"] >= CRIT["P04"],
             P05=s["disdeb"] >= CRIT["P05"])
    log(f"\n== 판정 입력 (design 3.4절, 실행 전 고정. 판정은 S2){' — selftest(Gemma 자리 = v4 4B)' if args.selftest else ''}")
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
    log(f"  P0-6 참고 (판정 안 함): fold 0 1순위 불일치율 vs v4 4B(같은 표본 Qwen 4B) Gemma {s['disv4']:.4f} ({round(s['disv4'] * len(f0))}/{len(f0)}) "
        f"vs 8B {r8['disv4'] if r8 else float('nan'):.4f} (설계 2장 {P06_8B}) -> Gemma가 {'큼' if s['disv4'] > P06_8B else '크지 않음'}")
    js = dict(selftest=args.selftest, **{k: (float(v) if isinstance(v, float) else v) for k, v in s.items()}, crit=CRIT,
              ok={k: bool(v) for k, v in c.items()}, P0=bool(all(c.values())), R5=bool(r5), sk_v11=sk_ba, spearman=sp)
    out = ROOT / ("out/v14/H6/p0_eval_selftest.json" if args.selftest else "out/v14/H6/p0_eval.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  저장: {out}")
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
