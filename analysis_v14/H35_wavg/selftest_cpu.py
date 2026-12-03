"""실험 14-H35 CPU selftest (design.md 3.4 T1~T5). GPU를 쓰지 않습니다(CUDA_VISIBLE_DEVICES="").

작은 DeBERTa(out/v11/H4/smoke/tiny_base: 2층·hidden 32, 무작위 초기화, fp32, CPU)로 노트북 deb_train_stage(훅 치환된 것)를 그대로 돌립니다.
학습: fold 0 학습 쪽 앞 40행, epoch 4, lr 1e-3(가중치가 눈에 띄게 움직이게), 배치·누적은 CFG 그대로 -> T = 4 × ⌈⌈40/8⌉/2⌉ = 12스텝.
T1 fold 분할 = analysis_v4/oof_v4.npz fold, fold 0 540행, V11 OOF(ntl_deb_v11h4_oof.npz)의 ids·y·fold와 같음.
T2 EMA d = 0 -> 마지막 가중치와 같음, SWA s₀ = T -> 마지막 가중치와 같음, 그 가중치로 낸 로짓 = C0 로짓 (최대 절대 차이 0).
T3 훅의 재귀식 EMA(d 0.99·0.98·0.995·0.8)·SWA(⌊T/2⌋+1, ⌊3T/4⌋+1) = 스텝마다 저장한 θ_t로 직접 계산한 가중 합(float64) (상대 차이 < 1e-6).
T4 훅을 켠 학습과 끈 학습(같은 시드)의 마지막 가중치 최대 절대 차이 0 (참고: 끈 학습 두 번의 차이도 적음).
T5 훅 호출 횟수 = T, SWA 누적 개수 = T − s₀ + 1, EMA 가중치 합 Σ w_t = 1 (±1e-6) (h35_gpu.r5_check와 같은 점검).
덧: 노트북 치환 4개(amp, 풀, matplotlib, 훅) 각 1곳, 평평함 대리 함수(B7)가 끝나면 모델 = 기준 가중치이고 두 번 부르면 같은 값.
끝 표시: "== H35 selftest 통과 ==", 실패는 "== H35 selftest 실패 ==" (종료 코드 1).
사용: PY=/home/linux/jw/venv-ntl/bin/python; $PY -I analysis_v14/H35_wavg/selftest_cpu.py
"""
import math
import os
import sys
import time
import traceback
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
os.environ.setdefault("NTL_DEB_MODEL", str(ROOT / "out/v11/H4/smoke/tiny_base"))
os.environ.setdefault("NTL_WORK", str(ROOT / "out/v14/H35/selftest"))
import h35_gpu as H  # noqa: E402

T0 = time.time()
RES = []


def check(name, ok, txt):
    RES.append((name, bool(ok)))
    print(f"[{time.time() - T0:5.1f}초] {name}: {txt} -> {'통과' if ok else '실패'}", flush=True)


def main():
    import numpy as np
    import torch
    H.set_env_defaults()
    g = H.run_cells()
    g["np"], g["torch"] = np, torch
    assert g["device"].type == "cpu"
    CFG, train, y, cv = g["CFG"], g["train"], g["y"], g["cv_folds"]
    # T1
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    zv = np.load(ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz")
    f = np.zeros(len(y), dtype=int)
    for k, (_, b) in enumerate(cv):
        f[b] = k
    t1 = (f == v4["fold"]).all() and len(cv[0][1]) == 540 and (zv["ids"] == train.id.astype(str).values).all() and (zv["y"] == y).all() \
        and (zv["fold"] == f).all()
    check("T1 fold = oof_v4 fold, fold 0 540행, V11 OOF ids·y·fold 같음", t1, f"fold별 {[len(b) for _, b in cv]}")
    # 노트북 치환
    cells = H.load_cells()
    hook_in = "_h35_hook" in g["deb_train_stage"].__code__.co_names
    check("치환 amp/풀/matplotlib/훅", cells["deb_defs"].count(H.AMP_OLD) == 1 and cells["data"].count(H.POOL_OLD) == 1
          and cells["setup"].count(H.PLT_OLD) == 1 and cells["deb_defs"].count(H.STEP_OLD) == 1 and hook_in and g["pool"] is None
          and g["CFG"]["deb_grad_ckpt"] and g["CFG"]["deb_stage2_budget_h"] == 2.0 and g["DEB_CURVE_FILE"] == "deb_curve_v14h35.csv"
          and g["_h35_hook"] is H._noop_hook and CFG["seed"] == 42,
          f"각 1곳, deb_train_stage가 _h35_hook을 부름 {hook_in}, pool None, CFG 덮어쓰기, 곡선 파일 {g['DEB_CURVE_FILE']}, 기본 훅 = 아무것도 안 함")
    # 작은 DeBERTa
    model, tok = g["build_deberta"](os.environ["NTL_DEB_MODEL"], g["device"])
    g["_pad_id"], g["_dtok"] = tok.pad_token_id, tok
    assert model.amp_dtype is None
    stage1 = g["deb_state"](model, half=False)
    a_idx, b_idx = cv[0]
    tr, va = a_idx[:40], b_idx[:16]
    texts, labels = train.text.values[tr].tolist(), y[tr]
    ids_val = g["deb_tokenize"](tok, train.text.values[va])
    yv = y[va]
    epochs, lr = 4, 1e-3
    bs, acc = CFG["deb_batch_size"], CFG["deb_grad_accum"]
    T_exp = epochs * math.ceil(math.ceil(len(texts) / bs) / acc)
    specs = dict(H.MAIN_SPECS, **H.VAR_SPECS, EMA80=("ema", 0.8), EMA0=("ema", 0.0), SWAT=("swa", "last"))

    def run(hook, name):
        model.load_state_dict(stage1)
        g["_h35_hook"] = hook if hook is not None else H._noop_hook
        H.set_all_seeds(42, torch, np)
        try:
            fin = g["deb_train_stage"](model, tok, g["device"], texts, labels, epochs, lr, 1.0, name, val=None, seed_offset=0)
        finally:
            g["_h35_hook"] = H._noop_hook
        assert fin
        return {n: p.detach().clone() for n, p in model.named_parameters()}

    avg = H.WAvg(model, specs, "cpu", keep_history=True)
    w_on = run(avg, "selftest-hook-on")
    c0 = g["deb_predict"](model, tok, g["device"], None, ids_list=ids_val)
    moved = max(float((w_on[n] - stage1[n]).abs().max()) for n in w_on)
    # T5
    r5, summ = H.r5_check(avg, T_exp)
    check("T5 훅 호출 = T, SWA 개수 = T − s₀ + 1, EMA Σw = 1", r5 and avg.calls == T_exp and len(avg.history) == T_exp,
          f"T 기대 {T_exp}, 호출 {avg.calls}, 스텝 {summ['steps_first_last']} 연속 {summ['steps_consecutive']} | "
          + ", ".join(f"{n} n {v['n']}" + (f" Σw {v['wsum']:.12f}" if v["kind"] == "ema" else f" s₀ {v['s0']}") for n, v in summ["specs"].items())
          + f" | Stage 1b 대비 가중치 최대 이동 {moved:.3g}")
    # buf = θ_T
    dbuf = avg.equals_model(avg.buf)
    check("훅 버퍼(마지막 호출) = 모델 파라미터 θ_T", dbuf == 0.0 and torch.equal(avg.history[-1], avg.buf), f"최대 절대 차이 {dbuf}")
    # T3
    hist = torch.stack([h.double() for h in avg.history])  # [T, n]
    T = hist.shape[0]
    t3 = []
    for name, (kind, v) in specs.items():
        if name in ("EMA0", "SWAT"):
            continue
        got = avg.finalize(name).double()
        if kind == "ema":
            w = torch.tensor([(1 - v) * v ** (T - t) for t in range(1, T + 1)], dtype=torch.float64) / (1 - v ** T)
            direct = (w[:, None] * hist).sum(0)
            extra = f"Σw {float(w.sum()):.12f}"
        else:
            s0 = H.SWA_RULES[v](T)
            direct = hist[s0 - 1:].mean(0)
            extra = f"s₀ {s0}, 개수 {T - s0 + 1}"
        rel = float((got - direct).norm() / direct.norm())
        dlast = float((direct - hist[-1]).norm() / hist[-1].norm())
        t3.append(rel < 1e-6)
        check(f"T3 {name} 재귀식 = 직접 가중 합", rel < 1e-6, f"상대 차이 {rel:.2e} | {extra} | 참고 ‖θ_X − θ_T‖/‖θ_T‖ {dlast:.4f}")
    # T2
    e0, sT = avg.finalize("EMA0"), avg.finalize("SWAT")
    de, ds = float((e0 - avg.buf).abs().max()), float((sT - avg.buf).abs().max())
    avg.load_into(model, e0)
    le = g["deb_predict"](model, tok, g["device"], None, ids_list=ids_val)
    avg.load_into(model, sT)
    ls = g["deb_predict"](model, tok, g["device"], None, ids_list=ids_val)
    dle, dls = float(np.abs(le - c0).max()), float(np.abs(ls - c0).max())
    check("T2 EMA d = 0 = θ_T, SWA s₀ = T = θ_T, 그 로짓 = C0 로짓", de == ds == dle == dls == 0.0,
          f"가중치 최대 절대 차이 EMA0 {de}, SWAT {ds} | 로짓 최대 절대 차이 EMA0 {dle}, SWAT {dls} | SWAT 개수 {avg.count['SWAT']}")
    # 덧: 평평함 대리 (복원, 재현)
    base = avg.buf
    ce0 = H.ce_of(c0, yv, np)
    f1 = H.flatness(g, model, avg, base, ids_val, yv, ce0)
    d_restore = avg.equals_model(base)
    f2 = H.flatness(g, model, avg, base, ids_val, yv, ce0)
    same = all(f1[s]["inc"] == f2[s]["inc"] for s in f1)
    check("평평함 대리: 끝나면 모델 = 기준 가중치, 두 번 같은 값, 잡음이 CE를 바꿈", d_restore == 0.0 and same
          and all(abs(x) > 0 for s in f1 for x in f1[s]["inc"]),
          f"복원 최대 절대 차이 {d_restore} | CE 증가 " + ", ".join(f"σ {s}: {[round(x, 6) for x in f1[s]['inc']]}" for s in f1))
    # T4
    w_off = run(None, "selftest-hook-off")
    w_off2 = run(None, "selftest-hook-off2")
    d4 = max(float((w_on[n] - w_off[n]).abs().max()) for n in w_on)
    d_ref = max(float((w_off2[n] - w_off[n]).abs().max()) for n in w_on)
    check("T4 훅 켬/끔 마지막 가중치 같음", d4 == 0.0, f"최대 절대 차이 켬 vs 끔 {d4} | 참고: 끔 vs 끔 {d_ref}")
    if all(o for _, o in RES):
        print(f"== H35 selftest 통과 == ({len(RES)}개 점검, {time.time() - T0:.1f}초)", flush=True)
    else:
        print(f"== H35 selftest 실패 == {[n for n, o in RES if not o]}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print("== H35 selftest 실패 ==", flush=True)
        sys.exit(1)
