"""실험 15-H3 train_h3.py 동작 점검 (CPU, 작은 무작위 Qwen3). 숫자(BA 등)는 의미 없고 코드 경로만 봅니다.
(analysis_v14/H46_llama_l24/smoke_cpu.py 틀을 Qwen3·두 구조·본 학습용으로 바꿈.)

작은 모델: 실제 config(/home/linux/jw/models/Qwen3-8B-Base/config.json)를 층 4·은닉 64·FFN 128·헤드 4(KV 2)·head_dim 16으로 줄인
무작위 Qwen3ForCausalLM을 save_pretrained로 저장합니다(out/v15/H3/smoke/tiny, lm_head 포함). 토크나이저는 실제 것을 복사합니다.
CPU fp32, 양자화 없이 nn.Linear. 앞 3층을 잘라 씁니다(keep = 3 -> 깊이가 [2]로 자동 축소).
산출 폴더는 out/v15/H3/smoke/ 아래(run_*, out_*)라 실제 산출물(out/v15/H3/h3_p0_*.npz, oof.npz 등)을 건드리지 않습니다.

- U1 층 자르기: AutoModel = Qwen3Model, layer_types도 앞 3개, 누락 키 0, 남는 키 = 층 3의 11개 + lm_head = 12,
     잘린 몸통(norm = Identity) 은닉 상태 깊이 0~3 = 4층 전체 모델의 같은 깊이
- U2 탐침 규칙·스텝 수·시간 추정(train_h3.py의 choose_probe_config·stage1_n_steps·time_estimate를 AST로 꺼내 가짜 값으로):
     p0 예상 Stage 1 > 6.0시간이면 멈춤, main 예상 본 학습 > 40시간이면 멈춤(stage1_frac 0.6이면 통과), 스텝 수 식, stage1_frac 식
     (H3m 10.1) main 40시간 점검에 실측 비 h3_speed_ratio를 곱함
- U3 풀링 마스크(collate·pool_mask_check를 AST로 꺼냄): echo 없음 = 접두·패딩 0, 지문 전체 1 / echo = 두 번째 사본만 1
- U4 LoRA 개수: L24M 7종 x 3층 = 21, L18A 4종 x 3층 = 12 (실제 8B: 168 / 72), T2 학습 파라미터 식 (실제 29,753,362 / 8,241,170)
- A  p0 1회 (Stage 1을 스텝 30에서 끊음): T1·T2·T3(44,984행, H6 표본 md5 같음)·T5, 탐침(가짜 값으로 P3), 체크포인트, "== H3 FAIL =="
- B  p0 2회: 이어 하기 → Stage 1 끝(곡선 8점, 마지막 = 끝 스텝) → S1 → Stage 2 fold 0 시드 42 → 1042 (epoch별 BA) →
     h3_p0_fold0_logits.npz·h3_p0_L42/L1042/mean.npz 키·모양, fold 0 학습 행에 fold 0 지문 0개, "== H3 P0 GPU DONE =="
- C  main L24M 1회(끊음) + 2회(이어 하기): 풀 전체 T3(설계 2.3절 행 수), 라벨 균형 가중치, fold 0~4 학습 행에 그 fold 지문 0개,
     oof.npz 키·모양·fold·ids·labels, test = fold 5개 평균, "== H3 MAIN GPU DONE =="
     (H3m 10.2) Stage 1이 끝나도 체크포인트가 남음. C3: 남은 체크포인트가 있어도 다시 돌리면 Stage 1 가중치 파일을 먼저 읽고 아무것도 다시 학습하지 않음
- D  main L18A, stage1_frac 0.6: echo T5, LoRA 12, Stage 1 스텝 = ⌈0.6 x 80⌉ = 48, 곡선 8점(마지막 48), oof.npz
- E  p0 모든 후보 가짜 OOM → 탐침 멈춤 / F main 예상 본 학습 > 40시간 → 탐침 멈춤(6.1-4(a))
사용: /home/linux/jw/venv-ntl/bin/python analysis_v15/H3_qwen8b_l24/smoke_cpu.py > analysis_v15/H3_qwen8b_l24/logs/smoke_cpu_h3m.log 2>&1
끝 표시: "### H3 SMOKE 통과" / "### H3 SMOKE 실패"
"""
import ast
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PY = "/home/linux/jw/venv-ntl/bin/python"
REAL = Path("/home/linux/jw/models/Qwen3-8B-Base")
SM = ROOT / "out/v15/H3/smoke"
TINY = SM / "tiny"
KEEP = 3
T0 = time.time()
RESULTS = []
TARGETS = {"L24M": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"), "L18A": ("q_proj", "k_proj", "v_proj", "o_proj")}


def log(*a):
    print(*a, flush=True)


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    log(f"  [{'통과' if ok else '실패'}] {name} {detail}")


def make_tiny():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    d = json.load(open(REAL / "config.json"))
    d.update(num_hidden_layers=4, hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
             max_window_layers=4)
    for k in ("architectures", "torch_dtype", "transformers_version"):
        d.pop(k, None)
    cfg = Qwen3Config(**d)
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(cfg).eval()
    TINY.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(TINY, safe_serialization=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        shutil.copy2(REAL / f, TINY / f)
    log(f"  작은 모델 저장: {TINY} | 층 {cfg.num_hidden_layers} | 은닉 {cfg.hidden_size} | 어휘 {cfg.vocab_size} | "
        f"layer_types {getattr(cfg, 'layer_types', None)} | 파일 {sorted(p.name for p in TINY.iterdir())}")
    return m, cfg


def extract(names, consts=(), g=None):
    """train_h3.py에서 이름이 names인 함수와 consts에 든 이름을 대입하는 줄만 꺼내 실행합니다."""
    tree = ast.parse((HERE / "train_h3.py").read_text(encoding="utf-8"))
    g = g if g is not None else {}
    g.setdefault("math", math), g.setdefault("np", np), g.setdefault("torch", torch), g.setdefault("json", json)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), "train_h3.py", "exec"), g)
        if isinstance(node, ast.Assign):
            tg = node.targets[0]
            ids = [t.id for t in tg.elts] if isinstance(tg, ast.Tuple) else [getattr(tg, "id", None)]
            if any(i in consts for i in ids):
                exec(compile(ast.Module([node], []), "train_h3.py", "exec"), g)
    return g


def u1(full_lm):
    log("\n== U1 층 자르기 (keep = 3, AutoModel + layer_types)")
    from transformers import AutoConfig, AutoModel
    c3 = AutoConfig.from_pretrained(TINY)
    c3.num_hidden_layers = KEEP
    if getattr(c3, "layer_types", None):
        c3.layer_types = c3.layer_types[:KEEP]
    trunk, li = AutoModel.from_pretrained(TINY, config=c3, dtype=torch.float32, attn_implementation="sdpa", output_loading_info=True)
    trunk.norm = torch.nn.Identity()
    un = sorted(li["unexpected_keys"])
    check("몸통 Qwen3Model, layer_types 3개", type(trunk).__name__ == "Qwen3Model" and len(trunk.config.layer_types) == KEEP,
          f"{type(trunk).__name__} {trunk.config.layer_types}")
    check("누락 키 0, 남는 키 12 (층 3의 11개 + lm_head)", len(li["missing_keys"]) == 0 and len(un) == 12
          and all(k.startswith("lm_head") or re.search(r"(^|\.)layers\.3\.", k) for k in un), un)
    check("남긴 층 3", len(trunk.layers) == KEEP)
    ids = torch.tensor([[151643, 9707, 1879, 13, 576, 3974, 374, 6437]])
    am = torch.ones_like(ids)
    with torch.no_grad():
        ref = full_lm.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
        got = trunk.eval()(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
    mx = [float((ref[d] - got[d]).abs().max()) for d in range(KEEP + 1)]
    check("잘린 몸통 은닉 상태 깊이 0~3 = 4층 전체 모델 (최대 차이 ≤ 1e-5)", len(got) == KEEP + 1 and max(mx) <= 1e-5, f"은닉 상태 {len(got)}개, 최대 차이 {mx}")
    g = extract([], consts=("STRUCTS",), g={"__name__": "x"})
    S = g["STRUCTS"]
    check("구조 표: L24M 24층·깊이 8개·7종·echo 없음 / L18A 18층·깊이 7개·4종·echo",
          S["L24M"]["keep_layers"] == 24 and S["L24M"]["depths"] == [2, 4, 6, 8, 12, 16, 20, 24] and tuple(S["L24M"]["lora_targets"]) == TARGETS["L24M"]
          and S["L24M"]["echo_input"] is False and S["L18A"]["keep_layers"] == 18 and S["L18A"]["depths"] == [2, 4, 6, 9, 12, 15, 18]
          and tuple(S["L18A"]["lora_targets"]) == TARGETS["L18A"] and S["L18A"]["echo_input"] is True)
    # T2 기대값 식 (실제 8B): 층당 LoRA x 층 + LayerNorm 8,192 x 깊이 + 머리 4,096 x 깊이 x 18 + 18
    real = json.load(open(REAL / "config.json"))
    h, inter, nh, nkv, hd = real["hidden_size"], real["intermediate_size"], real["num_attention_heads"], real["num_key_value_heads"], real["head_dim"]
    io = dict(q_proj=(h, nh * hd), k_proj=(h, nkv * hd), v_proj=(h, nkv * hd), o_proj=(nh * hd, h), gate_proj=(h, inter), up_proj=(h, inter), down_proj=(inter, h))
    for st in ("L24M", "L18A"):
        per = sum(16 * (io[t][0] + io[t][1]) for t in TARGETS[st])
        nd = len(S[st]["depths"])
        tot = per * S[st]["keep_layers"] + 2 * h * nd + h * nd * 18 + 18
        ex = S[st]["h3_expect"]
        check(f"T2 기대값 {st}: 층당 LoRA {per:,}, 학습 파라미터 {tot:,} = 설계 값, LoRA {len(TARGETS[st]) * S[st]['keep_layers']}, Linear4bit {7 * S[st]['keep_layers']}, "
              f"남는 키 {(36 - S[st]['keep_layers']) * 11 + 1}",
              tot == ex["n_trainable"] == {"L24M": 29753362, "L18A": 8241170}[st] and per == {"L24M": 1212416, "L18A": 425984}[st]
              and ex["n_lora"] == len(TARGETS[st]) * S[st]["keep_layers"] and ex["n_linear4bit"] == 7 * S[st]["keep_layers"]
              and ex["unexpected"] == (36 - S[st]["keep_layers"]) * 11 + 1, ex)


def u2():
    log("\n== U2 탐침 규칙·스텝 수·시간 추정 (train_h3.py의 choose_probe_config·time_estimate, 가짜 값)")
    names = ["choose_probe_config", "stage1_n_steps", "time_estimate", "infer_rows_per_s"]
    consts = ("PROBE_CANDIDATES", "PROBE_TIE_ORDER", "PROBE_MAX_GIB", "STAGE2_ROWS_EST", "PREDICT_ROWS_EST")

    def G(stage, frac=1.0):
        cfg = dict(stage1_epochs=1, probe_max_stage1_h=6.0 if stage == "p0" else None, main_budget_h=40.0, stage1_frac=frac,
                   stage2_epochs=2, lora_stage2_seeds=[42, 1042] if stage == "p0" else [42], lora_fold_subset=[0] if stage == "p0" else [0, 1, 2, 3, 4],
                   struct="L24M")
        return extract(names, consts, g={"CFG": cfg, "ARGS": SimpleNamespace(stage=stage), "ROOT": SM / "no_such_root"})
    g = G("p0")
    check("후보 순서·설정 (모두 checkpointing 켬)", g["PROBE_CANDIDATES"] == [("P1", 2, 4, True), ("P2", 4, 2, True), ("P3", 8, 1, True), ("P4", 1, 8, True)])
    check("동률 순서 P2 → P3 → P1 → P4, 상수 10.0GiB / 5%", g["PROBE_TIE_ORDER"] == ["P2", "P3", "P1", "P4"] and (g["PROBE_MAX_GIB"], g["PROBE_TIE"]) == (10.0, 0.05))

    def R(cands, peaks, sps, ooms=()):
        return [dict(name=n, batch_size=bs, grad_accum=ac, grad_ckpt=ck, oom=n in ooms, peak_gib=None if n in ooms else peaks[i],
                     s_per_step=None if n in ooms else sps[i]) for i, (n, bs, ac, ck) in enumerate(cands)]
    C = g["PROBE_CANDIDATES"]
    n = 44984
    cases = [
        ("P3 가장 빠름 -> P3", R(C, [4.06, 4.50, 5.20, 3.96], [2.718, 2.116, 1.838, 3.441]), "P3"),
        ("P2 1.92가 P3 1.838의 5% 안 -> P2", R(C, [4.06, 4.50, 5.20, 3.96], [2.718, 1.92, 1.838, 3.441]), "P2"),
        ("P3 10.5GiB 제외 -> P2", R(C, [4.06, 4.50, 10.5, 3.96], [2.718, 2.116, 1.838, 3.441]), "P2"),
        ("P3 정확히 10.0GiB는 통과 -> P3", R(C, [4.06, 4.50, 10.0, 3.96], [2.718, 2.116, 1.838, 3.441]), "P3"),
        ("모두 OOM -> 멈춤", R(C, [0] * 4, [0] * 4, ooms=("P1", "P2", "P3", "P4")), None),
        ("p0 예상 Stage 1 = 3.85 x 5,623 = 6.01시간 > 6.0 -> 멈춤 (4.1-4(a))", R(C, [4, 4, 5, 4], [9, 9, 3.85, 9]), None),
        ("p0 예상 Stage 1 = 3.84 x 5,623 = 5.998시간 -> P3", R(C, [4, 4, 5, 4], [9, 9, 3.84, 9]), "P3"),
    ]
    for name, res, want in cases:
        pick, reason = g["choose_probe_config"](res, n)
        check(name, (pick["name"] if pick else None) == want, f"-> {pick['name'] if pick else None} ({reason})")
    st = g["stage1_n_steps"]
    check("Stage 1 스텝 수: 모든 후보 5,623 = ⌈44,984 / 8⌉", {st(n, bs, ac) for _, bs, ac, _ in C} == {5623})
    s2 = {2 * math.ceil(math.ceil(2159 / bs) / ac) for _, bs, ac, _ in C}
    check("Stage 2 fold 0 2,159행 2 epoch 스텝 540, warmup 27 (모든 후보)", s2 == {540} and 540 // 20 == 27, s2)
    nb = 230950
    gm = G("main")
    e = gm["time_estimate"](dict(name="P3", batch_size=8, grad_accum=1, s_per_step=4.8), nb)
    check("main 시간 추정: Stage 1 ⌈230,950/8⌉ = 28,869스텝, Stage 2 5번 x 540스텝, 예측 9,735행",
          e["stage1_steps"] == 28869 and e["stage2_runs"] == 5 and e["stage2_steps"] == 540 and e["predict_rows"] == 9735, e)
    pick, reason = gm["choose_probe_config"](R(C, [4, 4, 5, 4], [9, 9, 4.8, 9]), nb)
    check("main 4.8 s/스텝: 38.5 + 3.6 + 예측 > 40시간 -> 멈춤 (6.1-4(a))", pick is None and "6.1-4(a)" in reason, reason)
    # H3m 10.1: 실측 비 r (h3_speed_ratio)를 곱한 40시간 점검. 3.9 s/스텝 = 31.3 + 2.9 + 0.2 = 34.4시간 -> r 1.0 통과, r 1.2 = 41.3 멈춤
    gr = G("main")
    pick, reason = gr["choose_probe_config"](R(C, [4, 4, 5, 4], [9, 9, 3.9, 9]), nb)
    gr["CFG"]["h3_speed_ratio"] = 1.2
    pick2, reason2 = gr["choose_probe_config"](R(C, [4, 4, 5, 4], [9, 9, 3.9, 9]), nb)
    check("main h3_speed_ratio: 3.9 s/스텝 r 1.0 통과, r 1.2면 멈춤 (6.1-4(a))", pick is not None and pick2 is None and "실측 비 1.2" in reason2, f"{reason} | {reason2}")
    gf = G("main", 0.6)
    pick, reason = gf["choose_probe_config"](R(C, [4, 4, 5, 4], [9, 9, 4.8, 9]), nb)
    e6 = gf["time_estimate"](dict(name="P3", batch_size=8, grad_accum=1, s_per_step=4.8), nb)
    check("main stage1_frac 0.6: Stage 1 ⌈0.6 x 28,869⌉ = 17,322스텝 -> 통과 (P3)", pick is not None and pick["name"] == "P3"
          and e6["stage1_steps_run"] == 17322 and e6["total_h"] < 40, f"{reason} | 전체 {e6['total_h']:.2f}시간")


def u3():
    log("\n== U3 풀링 마스크 (train_h3.py의 collate·pool_mask_check)")
    for echo in (False, True):
        g = extract(["collate", "make_batches", "pool_mask_check"], g={"CFG": dict(echo_input=echo, pad_id=151643, bos_id=151643)})
        if not echo:
            seqs = [np.array([151643, 5, 6, 7], dtype=np.int32), np.array([151643, 9], dtype=np.int32), np.array([151643, 1, 2, 3, 4, 151643], dtype=np.int32)]
            starts = np.array([1, 1, 1])
            want = torch.tensor([[0, 1, 1, 1, 0, 0], [0, 1, 0, 0, 0, 0], [0, 1, 1, 1, 1, 1]])
        else:  # 접두 + 지문 + 구분(271) + 지문
            seqs = [np.array([151643, 5, 6, 271, 5, 6], dtype=np.int32), np.array([151643, 9, 271, 9], dtype=np.int32)]
            starts = np.array([4, 3])
            want = torch.tensor([[0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 0, 0]])
        ids, mask, pool = g["collate"](seqs, starts, list(range(len(seqs))), 151643, torch.device("cpu"))
        ok_chk = g["pool_mask_check"](seqs, starts, sep_len=1 if echo else 0)
        check(f"풀링 마스크 echo {echo}: {'두 번째 사본만' if echo else '접두 뒤 지문 전체 (지문 안 151643도 풀링)'}, 패딩 0, pool_mask_check True",
              torch.equal(pool, want) and ok_chk and bool((ids[mask == 0] == 151643).all()), f"pool {pool.tolist()} | check {ok_chk}")
        bad = [s.copy() for s in seqs]
        st_bad = starts - 1 if echo else starts + 0
        if not echo:
            st_bad = np.array([0, 1, 1])  # 접두를 풀링에 넣은 잘못된 시작
        check(f"pool_mask_check echo {echo}가 잘못된 시작을 잡음", g["pool_mask_check"](bad, st_bad, sep_len=1 if echo else 0) is False)


def run(stage, struct, work, out, cfg, tag, expect_rc):
    env = dict(os.environ, NTL_BASE_MODEL=str(TINY), NTL_WORK=str(work), NTL_OUT=str(out), NTL_CFG=json.dumps(cfg), CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="8", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    lp = SM / f"{tag}.log"
    t = time.time()
    cmd = [PY, "-W", "ignore", str(HERE / "train_h3.py"), "--stage", stage] + (["--struct", struct] if struct else [])
    with open(lp, "w") as f:
        rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    txt = lp.read_text(encoding="utf-8")
    log(f"\n== {tag}: stage {stage} {struct or ''}, 작업 폴더 {work.relative_to(ROOT)}, 종료 코드 {rc} (기대 {expect_rc}), {time.time() - t:.0f}초, 로그 {lp.relative_to(ROOT)}")
    for line in txt.splitlines():
        if re.match(r"(T\d|\[probe\]|\[tok\]|\[stage1|\[stage2|stage2-|Stage-1만|Stage 1 곡선|fold \d|합친|== H3|STAGE1|Stage 1|저장|테스트 로짓|Open Pool 파일|시드 |OOF fold|LoRA 층)", line) \
                or "배치 순서 해시" in line or "체크포인트" in line or "Traceback" in line or "Error" in line:
            log("   | " + line[:400])
    check(f"{tag} 종료 코드 {expect_rc}", rc == expect_rc)
    if expect_rc == 0:
        check(f"{tag} Traceback 없음", "Traceback" not in txt)
    return txt


def expect_t2(full_lm, struct):
    n_tr = 0
    for li in range(KEEP):
        lay = full_lm.model.layers[li]
        for nm in TARGETS[struct]:
            lin = getattr(lay.self_attn, nm, None) or getattr(lay.mlp, nm)
            n_tr += 16 * lin.in_features + lin.out_features * 16
    n_tr += 1 * (64 * 2) + (64 * 1 * 18 + 18)  # 깊이 [2] 하나: LayerNorm 1개, 머리 64 -> 18
    return dict(model_type="qwen3", hidden_size=64, num_hidden_layers=4, keep=KEEP, n_linear4bit=0, n_lora=KEEP * len(TARGETS[struct]),
                n_trainable=n_tr, missing=0, unexpected=12)


def t_all_ok(gj):
    need = {"T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"}
    return need <= set(gj["checks"]) and all(
        gj["checks"][k].get("ok", all(v.get("ok", True) for v in gj["checks"][k].values() if isinstance(v, dict))) for k in need), \
        {k: gj["checks"].get(k, {}).get("ok") for k in sorted(need)}


def main():
    if SM.exists():
        shutil.rmtree(SM)  # 이 점검이 만든 폴더만 지움 (out/v15/H3/smoke)
    SM.mkdir(parents=True)
    log("== 0. 작은 모델 만들기")
    full_lm, cfg = make_tiny()
    u1(full_lm)
    u2()
    u3()
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    f0 = np.where(v4["fold"] == 0)[0]
    fake = dict(h3_fake_probe={"P1": 3.0, "P2": 11.0, "P3": 3.0, "P4": 5.0}, h3_fake_s_per_step={"P1": 1.50, "P2": 1.0, "P3": 1.52, "P4": 1.45})
    base = dict(force_lora=True, keep_layers=KEEP, h3_smoke_limit=640, **fake)

    # A·B: p0 (L24M)
    RUN, OUT = SM / "run_p0", SM / "out_p0"
    b24 = dict(base, h3_expect=expect_t2(full_lm, "L24M"))
    txt = run("p0", None, RUN, OUT, dict(b24, h3_smoke_stop_step=30), "A_p0_cut", 1)
    check("A: T1 줄 True", re.search(r"^T1 .* -> True$", txt, re.M) is not None)
    check("A: T2 줄 (Qwen3Model, layer_types 3, LoRA 층 21, 깊이 [2]) True",
          re.search(r"^T2 백본 config: 몸통 Qwen3Model / layer_types 3개 / model_type qwen3 .* LoRA 층 21 .* -> True$", txt, re.M) is not None
          and "깊이 [2]" in txt)
    m = re.search(r"LoRA 층 21개 \(종류별 (\{.*?\})\)", txt)
    check("A: LoRA 종류별 3개씩 7종", m is not None and all(f"'{t}': 3" in m.group(1) for t in TARGETS["L24M"]), m.group(1) if m else None)
    m = re.search(r"^T3 Stage 1 데이터 \(sample\): ([\d,]+)행 .* -> (\w+)", txt, re.M)
    check("A: T3 44,984행, 라벨별 2,496~2,500, H6 표본 md5 같음", m is not None and m.group(1) == "44,984" and m.group(2) == "True", m.groups() if m else None)
    check("A: T5 train 잘림 0·접두 첫 토큰·풀링 마스크 True", re.search(r"^T5 train 2,699행: 접두 포함 384토큰 넘어 잘린 지문 0개 .* -> True$", txt, re.M) is not None)
    check("A: T5 Stage 1 데이터 줄", re.search(r"^T5 Stage 1 데이터 [\d,]+행: 잘린 지문 \d+개", txt, re.M) is not None)
    pj = json.load(open(RUN / "probe.json"))
    check("A: 탐침이 P3을 고름 (P2 가짜 11.0GiB 제외, P4 1.45의 5% 안 P1·P3 중 순서상 P3)", pj["chosen"] == "P3" and pj["batch_size"] == 8
          and pj["grad_accum"] == 1, f"{pj['chosen']} {pj['reason']}")
    ckp = RUN / "ntl_lora_v15h3_stage1_ckpt.pt"
    check("A: 체크포인트 있음·Stage 1 가중치 없음·FAIL 표시", ckp.exists() and not (RUN / "ntl_lora_v15h3_stage1.pt").exists()
          and "== H3 FAIL ==" in txt and "시간 예산 도달" in txt)
    ck = torch.load(ckp, map_location="cpu", weights_only=False) if ckp.exists() else dict(step=-1, n_steps=-1, frac=None, train_sec=None)
    check("A: 스텝 30에서 끊김 (n_steps = ⌈640/8⌉ = 80), frac 1.0, 학습 시간 저장", ck["step"] == 30 and ck["n_steps"] == 80 and ck.get("frac") == 1.0
          and ck.get("train_sec") is not None, f"{ck['step']}/{ck['n_steps']} frac {ck.get('frac')}")
    check("A: T6 줄 (checkpointing True, grad norm > 0, attention·MLP 따로 > 0)",
          re.search(r"\[stage1\] T6 .*gradient checkpointing True \| 첫 갱신 LoRA B grad norm [1-9].*attention [1-9].*MLP [1-9].* -> True", txt) is not None)
    txt = run("p0", None, RUN, OUT, b24, "B_p0_resume", 0)
    check("B: 체크포인트에서 이어 하기·탐침 결과 재사용·이어 한 시각", "체크포인트에서 이어 하기" in txt and "탐침 결과를 씁니다" in txt and "이어 한 시각" in txt)
    check("B: Stage 1 가중치 저장·체크포인트 남음(H3m 10.2)·P0 DONE", (RUN / "ntl_lora_v15h3_stage1.pt").exists() and ckp.exists()
          and "Stage 1 체크포인트를 남김" in txt and "== H3 P0 GPU DONE ==" in txt)
    check("B: T4 Stage 1 줄 True", re.search(r"^T4 Stage 1 스텝 80/80 .* -> True$", txt, re.M) is not None)
    check("B: fold 0 학습 행에 fold 0 지문 0개 (시드 두 번)",
          len(re.findall(r"\[stage2-fold0-s(?:42|1042)\] 학습 행 640개 \| fold 0 행과 겹치는 행 번호 0개 \| fold 0 지문\(md5\)과 같은 학습 지문 0개 -> True", txt)) == 2)
    check("B: Stage 2 epoch별 fold 0 BA (시드마다 epoch 1 줄 + 최종 epoch 2)",
          len(re.findall(r"\[stage2-fold0-s(?:42|1042)\] epoch 1/2 끝: fold 0 BA", txt)) == 2 and len(re.findall(r"fold 0 단독 BA [\d.]+ \(epoch 2\)", txt)) == 2)
    z = np.load(OUT / "h3_p0_fold0_logits.npz")
    check("B: h3_p0_fold0_logits.npz 키·모양", sorted(z.files) == ["L_1042", "L_42", "S1", "ids", "labels", "rows", "y"]
          and all(z[k].shape == (540, 18) and z[k].dtype == np.float32 for k in ("S1", "L_42", "L_1042")), sorted(z.files))
    check("B: rows = oof_v4 fold 0, ids·y = oof_v10, labels = oof_v4", (z["rows"] == f0).all() and (z["ids"] == v10["ids"].astype(str)[f0]).all()
          and (z["y"] == v10["y"][f0]).all() and list(z["labels"]) == list(v4["labels"]))
    ev = {k: np.load(OUT / f"h3_p0_{k}.npz") for k in ("L42", "L1042", "mean")}
    check("B: h3_p0_L42/L1042/mean.npz = (oof [540 x 18], ids, y), mean = 두 시드 평균",
          all(sorted(e.files) == ["ids", "oof", "y"] and e["oof"].shape == (540, 18) for e in ev.values())
          and np.array_equal(ev["L42"]["oof"], z["L_42"]) and np.array_equal(ev["L1042"]["oof"], z["L_1042"])
          and np.allclose(ev["mean"]["oof"], (z["L_42"] + z["L_1042"]) / 2))
    check("B: L_42 != L_1042 != S1, 모두 유한", not np.array_equal(z["L_42"], z["L_1042"]) and not np.array_equal(z["L_42"], z["S1"])
          and all(np.isfinite(z[k]).all() for k in ("S1", "L_42", "L_1042")))
    gj = json.load(open(OUT / "h3_gpu_p0.json"))
    ok, d = t_all_ok(gj)
    check("B: h3_gpu_p0.json 점검 T1~T8 모두 있음·ok", ok, d)
    cv = gj["stage1_curve"]
    check("B: Stage 1 곡선 8점, 스텝 10·20·…·80 (마지막 = 끝 스텝), 이어 하기 누적 시간", [q["step"] for q in cv] == [10, 20, 30, 40, 50, 60, 70, 80]
          and gj["run"]["stage1"]["resumed_from"] == 30 and gj["run"]["stage1"]["prev_minutes"] > 0, [(q["step"], round(q["val_ba"], 4)) for q in cv])
    check("B: 산출물은 점검 폴더에 씀", f"저장: {OUT / 'h3_p0_fold0_logits.npz'}" in txt)

    # C: main L24M (끊고 이어 하기)
    RUNM, OUTM = SM / "run_main24", SM / "out_main24"
    txt = run("main", "L24M", RUNM, OUTM, dict(b24, h3_smoke_stop_step=30), "C1_main24_cut", 1)
    m = re.search(r"^T3 Stage 1 데이터 \(full\): ([\d,]+)행 \(기대 ([\d,]+)\) .* -> (\w+)", txt, re.M)
    check("C1: T3 풀 전체 행 수 = 설계 2.3절 (230,950)", m is not None and m.group(1) == m.group(2) == "230,950" and m.group(3) == "True", m.groups() if m else None)
    check("C1: 라벨 균형 가중치 줄", re.search(r"Stage 1 행 가중치\(라벨 균형\): .* 평균 1\.000", txt) is not None)
    check("C1: 탐침·시간 추정 줄, 체크포인트·FAIL", "= 전체" in txt and "Stage 1 시간 예산" in txt and (RUNM / "ntl_lora_v15h3_stage1_ckpt.pt").exists()
          and "== H3 FAIL ==" in txt)
    txt = run("main", "L24M", RUNM, OUTM, b24, "C2_main24_resume", 0)
    check("C2: 이어 하기·MAIN DONE", "체크포인트에서 이어 하기" in txt and "== H3 MAIN GPU DONE ==" in txt)
    check("C2: Stage 1 끝난 뒤 체크포인트 남음(H3m 10.2)", (RUNM / "ntl_lora_v15h3_stage1_ckpt.pt").exists() and "Stage 1 체크포인트를 남김" in txt)
    check("C2: fold 0~4 학습 행에 그 fold 지문 0개",
          all(re.search(rf"\[stage2-fold{k}-s42\] 학습 행 640개 \| fold {k} 행과 겹치는 행 번호 0개 \| fold {k} 지문\(md5\)과 같은 학습 지문 0개 -> True", txt)
              for k in range(5)))
    check("C2: fold 0~4 가중치·조각 (시드 42)", all((RUNM / f"ntl_lora_v15h3_fold{k}_s42.pt").exists() and (RUNM / f"ntl_lora_v15h3_oof_fold{k}_s42.npz").exists()
                                                for k in range(5)))
    zm = np.load(OUTM / "oof.npz")
    check("C2: oof.npz 키·모양", sorted(zm.files) == ["fold", "ids", "labels", "oof", "test", "test_ids", "y"] and zm["oof"].shape == (2699, 18)
          and zm["oof"].dtype == np.float32 and zm["test"].shape[1] == 18, {k: zm[k].shape for k in zm.files})
    check("C2: fold = oof_v4, ids·y = oof_v10, labels = oof_v4", (zm["fold"] == v4["fold"]).all() and (zm["ids"] == v10["ids"].astype(str)).all()
          and (zm["y"] == v10["y"]).all() and list(zm["labels"]) == list(v4["labels"]))
    tests = [np.load(RUNM / f"ntl_lora_v15h3_oof_fold{k}_s42.npz")["test"] for k in range(5)]
    check("C2: test = fold 5개 평균", np.allclose(zm["test"], np.mean(tests, axis=0)))
    gj = json.load(open(OUTM / "h3_gpu_main.json"))
    ok, d = t_all_ok(gj)
    check("C2: h3_gpu_main.json T1~T8 ok, 곡선 8점, 이어 한 시각", ok and len(gj["stage1_curve"]) == 8 and len(gj["run"].get("resumes", [])) >= 1, d)
    # C3: 체크포인트가 남아 있어도 다시 돌리면 Stage 1 가중치 파일을 먼저 읽음 (stage1_source), Stage 1·Stage 2를 다시 돌리지 않음
    oof_before = np.load(OUTM / "oof.npz")["oof"].copy()
    txt = run("main", "L24M", RUNM, OUTM, b24, "C3_main24_rerun", 0)
    check("C3: 남은 체크포인트가 있어도 저장된 Stage 1 가중치를 씀, Stage 1·탐침·Stage 2 다시 안 돎",
          "저장된 Stage 1 가중치를 사용합니다" in txt and "체크포인트에서 이어 하기" not in txt and "[probe]" not in txt
          and len(re.findall(r"stage2-fold\d-s42: 저장된 가중치·조각", txt)) == 5 and "== H3 MAIN GPU DONE ==" in txt)
    check("C3: oof.npz 같음", np.array_equal(np.load(OUTM / "oof.npz")["oof"], oof_before))
    # ntl_eval 형식: 작은 모델 OOF로 도구가 읽히는지 (값은 의미 없음)
    r = subprocess.run([PY, "-I", "-W", "ignore", str(ROOT / "tools/eval/ntl_eval.py"), "--allow-mismatch", "--cand", f"SM={OUTM / 'oof.npz'}:oof",
                        "--mode", "replace", "--slot", "lora", "--no-path"], cwd=str(ROOT), capture_output=True, text=True)
    check("C2: ntl_eval.py가 oof.npz를 읽음 (판정 입력 줄)", r.returncode == 0 and "판정 입력" in r.stdout, r.stdout[-300:] + r.stderr[-300:])
    r = subprocess.run([PY, "-I", "-W", "ignore", str(ROOT / "tools/eval/ntl_eval.py"), "--allow-mismatch", "--cand", f"SM={OUT / 'h3_p0_L42.npz'}:oof",
                        "--mode", "replace", "--slot", "lora", "--no-path"], cwd=str(ROOT), capture_output=True, text=True)
    check("C2: ntl_eval.py가 h3_p0_L42.npz(fold 0 행만)를 읽음", r.returncode == 0 and "판정 입력" in r.stdout and "fold [0]" in r.stdout, r.stdout[-300:] + r.stderr[-300:])

    # D: main L18A, stage1_frac 0.6
    RUND, OUTD = SM / "run_main18", SM / "out_main18"
    b18 = dict(base, h3_expect=expect_t2(full_lm, "L18A"), stage1_frac=0.6)
    txt = run("main", "L18A", RUND, OUTD, b18, "D_main18_frac", 0)
    check("D: T2 LoRA 12, echo T5 (사본당, 두 번째 사본만) True", re.search(r"^T2 .* LoRA 층 12 .* -> True$", txt, re.M) is not None
          and re.search(r"^T5 train 2,699행: 사본당 383토큰 넘어 잘린 지문 0개 .*두 번째 사본만 True .* -> True$", txt, re.M) is not None)
    check("D: T4 Stage 1 스텝 48/48 (⌈0.6 x 80⌉) True", re.search(r"^T4 Stage 1 스텝 48/48 .*stage1_frac 0\.6 -> ⌈0\.6 x 80⌉ = 48.* -> True$", txt, re.M) is not None)
    gj = json.load(open(OUTD / "h3_gpu_main.json"))
    check("D: 곡선 8점 스텝 6·12·…·48, frac 기록", [q["step"] for q in gj["stage1_curve"]] == [6, 12, 18, 24, 30, 36, 42, 48]
          and gj["run"]["stage1"]["frac"] == 0.6 and gj["run"]["stage1"]["n_steps_full"] == 80, [q["step"] for q in gj["stage1_curve"]])
    zd = np.load(OUTD / "oof.npz")
    check("D: oof.npz 모양, L24M과 다름", zd["oof"].shape == (2699, 18) and not np.array_equal(zd["oof"], zm["oof"]) and "== H3 MAIN GPU DONE ==" in txt)

    # E: p0 모두 OOM / F: main 예상 > 40시간
    txt = run("p0", None, SM / "run_oom", SM / "out_oom", dict(b24, h3_fake_oom=["P1", "P2", "P3", "P4"]), "E_p0_oom", 1)
    pj = json.load(open(SM / "run_oom/probe.json"))
    check("E: 탐침 멈춤·Stage 1 없음·FAIL", pj["chosen"] is None and "[probe] 멈춤" in txt and "4.1-4(a)" in txt
          and not (SM / "run_oom/ntl_lora_v15h3_stage1.pt").exists() and "== H3 FAIL ==" in txt, pj["reason"])
    txt = run("main", "L24M", SM / "run_slow", SM / "out_slow", dict(b24, h3_fake_s_per_step={"P1": 2000, "P2": 2000, "P3": 2000, "P4": 2000}), "F_main_slow", 1)
    pj = json.load(open(SM / "run_slow/probe.json"))
    check("F: main 예상 본 학습 > 40시간 -> 탐침 멈춤 (6.1-4(a))", pj["chosen"] is None and "6.1-4(a)" in pj["reason"] and "== H3 FAIL ==" in txt, pj["reason"])

    bad = [n for n, ok in RESULTS if not ok]
    log(f"\n== 요약: 점검 {len(RESULTS)}개, 실패 {len(bad)}개 {bad} | {(time.time() - T0) / 60:.1f}분")
    log("### H3 SMOKE 통과" if not bad else "### H3 SMOKE 실패")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print("### H3 SMOKE 실패", flush=True)
        sys.exit(1)
