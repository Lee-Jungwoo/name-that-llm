"""실험 14-H20 CPU 점검 (spec_S3.md 1단계 2): h20_gpu.py의 학습 루프가 v9 train_stage와 같은지 등.

(a) 작은 무작위 Qwen3 (config만, 2층·hidden 64, CPU fp32)로, 같은 시작 가중치·입력·시드에서
    name_that_llm_v9.ipynb 셀 18을 exec한 v9 train_stage와 h20_gpu.train_stage를 돌려 마지막 학습 가중치 차이가 정확히 0인지.
    gradient checkpointing 끔·켬 둘 다, 가중 없음(C0)·가중 있음(H20: train 1.0 / E 0.5) 둘 다.
    행 수 58 = 마이크로 배치 15개(홀수)라 v9의 "마지막 남은 마이크로 배치 갱신" 경로를 지납니다.
(b) 스텝 수 식 2 × ⌈⌈N/4⌉/2⌉: v9 루프의 갱신 조건을 그대로 센 값 = h20_gpu.n_steps_of = 식, warmup = 스텝 // 20
    (C0 fold 0 540 / 27, H20 fold 0 804 / 40, fold별·full 값).
(c) 가중 벡터: H20 fold 0 = train 2,159행 1.0 + E 1,050행 0.5 (합 2,684), C0는 None (v9 mean).
(d) 사전 보정 b(k) (설계 3.3절 값, ±1e-4, E 밖 11라벨 0).
(e) fold k 학습 행에 fold k 지문 0개 (모든 fold·군), E와 train 지문 정확히 같은 행 0.
대회 지문 원문은 출력하지 않습니다. 사용: /home/linux/jw/venv-ntl/bin/python analysis_v14/H20_lora_s2_aug/selftest_cpu.py
끝 표시: "== H20 SELFTEST 통과 ==" / "== H20 SELFTEST 실패 ==".
"""
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import h20_gpu as H  # noqa: E402

torch.set_num_threads(4)
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"  [{'통과' if ok else '실패'}] {name} {detail}", flush=True)


def tiny_model(tok):
    from transformers import AutoConfig, Qwen3Model
    cfg = AutoConfig.from_pretrained(H.BASE_DIR)
    cfg.update(dict(num_hidden_layers=2, hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                    max_window_layers=2, use_cache=False))
    if getattr(cfg, "layer_types", None) is not None:
        cfg.layer_types = cfg.layer_types[:2]
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    trunk = Qwen3Model(cfg).float()
    model, n_lora, depths = H.wrap_trunk(trunk, 2, None, torch.device("cpu"))
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():  # B가 0이면 첫 스텝 LoRA A grad가 0이라 B에 작은 값을 넣어 모든 학습 파라미터가 움직이게 함
        for m in model.modules():
            if isinstance(m, H.LoRALinear):
                m.B.weight.copy_(torch.randn(m.B.weight.shape, generator=g) * 0.02)
    return model, n_lora, depths


def v9_namespace(seed):
    nb = json.load(open(ROOT / "name_that_llm_v9.ipynb", encoding="utf-8"))
    src = "".join(nb["cells"][18]["source"])
    assert "def train_stage(" in src and "def make_batches(" in src
    cfg = dict(H.CFG)
    cfg.update(seed=seed, stage1_ckpt_min=10, n_folds=5)  # v9 CFG 값 (stage1_ckpt_min은 ckpt_path가 없어 쓰이지 않음)
    ns = dict(np=np, math=math, time=time, os=os, Path=Path, glob=glob, json=json, CFG=cfg, K=H.K, LABELS=H.LABELS,
              WORK_DIR=Path("/nonexistent"), INPUT_ROOT=Path("/nonexistent"))
    exec(compile(src, "name_that_llm_v9.ipynb#cell18", "exec"), ns)
    return ns


def max_diff(a, b):
    return max(float((a[k] - b[k]).abs().max()) for k in a)


def main():
    t0 = time.time()
    print("== H20 selftest (CPU) ==", flush=True)
    H.CFG.update(keep_layers=2, depths=[1, 2], max_len=24)  # 작은 모델 (학습 루프 값 batch 4 · accum 2 · head ×5는 그대로)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(H.BASE_DIR, padding_side="right")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train, y, fold, E, yE, t1, t3, em = H.load_data()
    check("T1 (fold = oof_v4, ids·y = oof_v10)", all(t1.values()), str(t1))
    check("T3 (E md5·행·라벨·3자 짝)", all(t3.values()), f"md5 {em} {t3}")

    # ---- (a)
    print("(a) v9 train_stage(exec) vs h20 train_stage: 마지막 학습 가중치 차이", flush=True)
    a0 = np.where(fold != 0)[0][:40]
    texts = train.text.values[a0].tolist() + E.text.tolist()[:18]
    labels = np.concatenate([y[a0], yE[:18]])
    w = np.concatenate([np.ones(40, np.float32), np.full(18, 0.5, np.float32)])
    assert len(texts) == 58 and math.ceil(58 / 4) % 2 == 1
    model, n_lora, depths = tiny_model(tok)
    S0 = {k: v.clone() for k, v in H.trainable_state(model).items()}
    n_tr = sum(v.numel() for v in S0.values())
    print(f"  작은 모델: 층 2, hidden 64, LoRA 층 {n_lora}, 깊이 {depths}, 학습 파라미터 {n_tr:,} ({len(S0)}개 텐서), 행 {len(texts)} "
          f"(마이크로 배치 {math.ceil(58 / 4)}개)", flush=True)
    cpu = torch.device("cpu")
    seed, lr = 42, 1e-3
    finals = {}
    for gc_on in (False, True):
        H.set_grad_ckpt(model, gc_on)
        for wn, wv in (("C0", None), ("H20", w)):
            ns = v9_namespace(seed)
            model.load_state_dict(S0, strict=False)
            H.set_seed(seed)
            ns["train_stage"](model, tok, cpu, texts, labels, 2, lr, 1.0, "v9", weights=wv)
            sa = {k: v.clone() for k, v in H.trainable_state(model).items()}
            model.load_state_dict(S0, strict=False)
            H.set_seed(seed)
            rec = {}
            ok = H.train_stage(model, tok, cpu, texts, labels, 2, lr, 1.0, "h20", seed, weights=wv, info=rec)
            sb = {k: v.clone() for k, v in H.trainable_state(model).items()}
            d = max_diff(sa, sb)
            moved = max_diff(sa, S0)
            n_moved = sum(bool((sa[k] != S0[k]).any()) for k in sa)
            finals[(gc_on, wn)] = sb
            check(f"(a) checkpointing {gc_on}, {wn}: 최대 |v9 − h20|", d == 0.0 and ok and moved > 0 and n_moved == len(sa),
                  f"{d:.3g} (기대 0) | 시작에서 움직인 최대 {moved:.3g}, 움직인 텐서 {n_moved}/{len(sa)} | h20 스텝 {rec['step']}/{rec['n_steps']} "
                  f"checkpointing 기록 {rec['grad_ckpt']}")
    for wn in ("C0", "H20"):
        d = max_diff(finals[(False, wn)], finals[(True, wn)])
        print(f"  참고 {wn}: checkpointing 끔 vs 켬 h20 최대 차이 {d:.3g}", flush=True)

    # ---- (b)
    print("(b) 스텝 수·warmup", flush=True)

    def v9_count(n, epochs=2, bs=4, accum=2):
        steps = 0
        for _ in range(epochs):
            nb = math.ceil(n / bs)
            for bi in range(nb):
                if (bi + 1) % accum and bi + 1 < nb:
                    continue
                steps += 1
        return steps

    exp = {}
    for k in (0, 1, 2, 3, 4, "full"):
        for g in ("C0", "H20"):
            a, tx, lb, wt = H.rows_for(k, g, train, y, fold, E, yE)
            n = len(tx)
            st = H.n_steps_of(n)
            exp[(k, g)] = (n, st, st // 20)
            ok = st == v9_count(n) == 2 * math.ceil(math.ceil(n / 4) / 2)
            check(f"(b) fold {k} {g}: N {n} 스텝 {st} warmup {st // 20}", ok, f"(v9 루프 셈 {v9_count(n)}, 식 {2 * math.ceil(math.ceil(n / 4) / 2)})")
    check("(b) 설계 숫자: C0 fold 0 2,159행 540스텝 warmup 27, H20 fold 0 3,209행 804스텝 warmup 40, H20 fold 3 3,210행 804, full H20 938 / C0 676",
          exp[(0, "C0")] == (2159, 540, 27) and exp[(0, "H20")] == (3209, 804, 40) and exp[(3, "H20")][:2] == (3210, 804)
          and all(exp[(k, "H20")][1] == 804 for k in range(5)) and all(exp[(k, "C0")][1] == 540 for k in range(5))
          and exp[("full", "H20")][1] == 938 and exp[("full", "C0")][1] == 676)

    # ---- (c)
    a, tx, lb, wt = H.rows_for(0, "H20", train, y, fold, E, yE)
    _, _, _, wc = H.rows_for(0, "C0", train, y, fold, E, yE)
    okc = (wc is None and len(a) == 2159 and (wt[:2159] == 1.0).all() and (wt[2159:] == 0.5).all() and len(wt) == 3209 and float(wt.sum()) == 2684.0
           and (lb[2159:] == yE).all() and tx[2159:] == E.text.tolist())
    check("(c) 가중 벡터 H20 fold 0: train 2,159 × 1.0 + E 1,050 × 0.5, 합 2,684 | C0 None", okc, f"합 {wt.sum():,.1f}")

    # ---- (d)
    for k in (0, 1, 2, 3, 4, "full"):
        b = H.prior_b(k, y, fold, yE)
        vals = {l: round(float(b[H.L2I[l]]), 4) for l in H.E_LABELS}
        out = float(np.abs(np.delete(b, [H.L2I[l] for l in H.E_LABELS])).max())
        check(f"(d) b({k})", H.b_matches(k, b), f"{vals} | E 밖 11라벨 최대 |b| {out} | 기대 {H.B_EXPECT[k]}")

    # ---- (e)
    leaks = {}
    for k in range(5):
        for g in ("C0", "H20"):
            a, tx, _, _ = H.rows_for(k, g, train, y, fold, E, yE)
            leaks[(k, g)] = int((fold[a] == k).sum())
    f0_txt = set(train.text.values[fold == 0])
    a, tx, _, _ = H.rows_for(0, "H20", train, y, fold, E, yE)
    same_txt = sum(t in f0_txt for t in tx)
    check("(e) fold k 학습 행에 fold k 지문 0 (모든 fold·군)", all(v == 0 for v in leaks.values()), str({f"{k}{g}": v for (k, g), v in leaks.items()}))
    check("(e) fold 0 H20 학습 지문 중 fold 0 지문과 글자까지 같은 것 0 (train 중복 + E)", same_txt == 0, f"{same_txt}개")
    check("(e) E와 train 지문 정확히 같은 행 0", t3["exact_dup_train"])

    n_ok = sum(o for _, o in RESULTS)
    print(f"결과 {n_ok}/{len(RESULTS)} 통과 | {time.time() - t0:.0f}초", flush=True)
    print("== H20 SELFTEST 통과 ==" if n_ok == len(RESULTS) else "== H20 SELFTEST 실패 ==", flush=True)
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
