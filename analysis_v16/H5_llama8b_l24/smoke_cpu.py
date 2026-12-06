"""실험 16-H5 train_h5.py 동작 점검 (CPU, 작은 무작위 Llama). 숫자(BA 등)는 의미 없고 코드 경로만 봅니다 (설계 8장).
(analysis_v15/H3_qwen8b_l24/smoke_cpu.py와 analysis_v14/H46_llama_l24/smoke_cpu.py 틀을 H5용으로 바꿈.)

작은 모델: 실제 config(/home/linux/jw/models/Llama-3.1-8B/config.json)를 층 32 그대로·은닉 64·FFN 128·헤드 4(KV 2)·head_dim 16으로 줄인
무작위 LlamaForCausalLM을 이 점검 안에서 seed 0으로 새로 만들어 save_pretrained로 저장합니다(out/v16/H5/smoke/tiny, lm_head 포함, 남의 가중치 아님).
토크나이저는 실제 Llama-3.1-8B 것을 복사합니다. CPU fp32, 양자화 없이 nn.Linear. 앞 24층을 잘라 씁니다(깊이 8개, LoRA 96개 = 실제와 같은 개수).
산출 폴더는 out/v16/H5/smoke/ 아래라 실제 산출물(out/v16/H5/oof.npz, run_main 등)을 건드리지 않습니다.

- U1 층 자르기: AutoModel = LlamaModel, 누락 키 0, 남는 키 = 층 24~31 x 9 + lm_head = 73, 잘린 몸통 은닉 상태 깊이 0~24 = 32층 전체 모델의 같은 깊이,
     T2 기대값 식 (실제 8B: 층당 LoRA 425,984, 학습 파라미터 10,878,994, LoRA 96, Linear4bit 168, 남는 키 73)
- U2 탐침 규칙·40시간 규칙 (train_h5.py의 choose_probe_config·time_estimate를 AST로 꺼내 가짜 s/스텝으로, 풀 전체 230,950행):
     (a) 3.8 s/스텝 -> frac 1.0, (b) 4.5 -> "H5 BUDGET 0.75" frac 0.75, (c) 5.2 -> 멈춤
- U3 풀링 마스크 (collate·pool_mask_check): BOS 128000 + 지문 + 구분 271 + 지문, 두 번째 사본만 1, 패딩 128001
- A  1회 (Stage 1을 스텝 30에서 끊음): 설정 줄(lr 1e-4·머리 5e-4, warmup int(n x 0.10)), T1·T2(LlamaModel, LoRA 96, 깊이 8개)·
     T3(230,950행, H3m 행 md5·라벨 같음, 묶음 md5 58d29eed…)·T5(첫 토큰 128000, 두 번째 사본만, 구분 [271]), 탐침(가짜 값으로 P3),
     40시간 규칙 (a), 체크포인트(스텝 30, 옵티마이저 lr 1e-4 / 5e-4), "== H5 FAIL =="
- A0 T3 대조 실패 (H3m 행 파일에서 라벨 하나를 바꾼 사본을 기준으로) -> 탐침·학습 전에 멈춤
- B  2회: 이어 하기 -> Stage 1 끝(80스텝, warmup 8, 곡선 8점, 체크포인트 남음, Stage-1만 fold 0 로짓) -> Stage 2 fold 0~4 ->
     oof.npz 키·모양·dtype·ids·y·fold·labels = H3m out/v15/H3/oof.npz, "== H5 MAIN GPU DONE ==". B2: 다시 돌리면 아무것도 다시 학습하지 않음
- C  40시간 규칙 실제 경로: (b) 가짜 38.9 s/스텝 -> "H5 BUDGET 0.75", Stage 1 ⌈0.75 x 80⌉ = 60스텝, warmup int(60 x 0.1) = 6,
     곡선 8점(마지막 60), 끊고 이어 해도 같은 frac / (c) 가짜 2000 s/스텝 -> 시작 안 함 "== H5 FAIL =="
- D0 가짜 검증 손실 한 번 오르고 내림(H3m 모양) -> 멈추지 않음
- D1 두 점 연속 오름 -> "== H5 DIVERGE STOP ==" 종료 코드 6, 멈춘 자리는 체크포인트에 안 씀, 다시 돌려도 이어 하지 않음(종료 코드 6)
- D2 50% 점 > 25% 점(한 번만 오름) -> 멈춤 / D3 검증 손실 NaN -> 멈춤 / D4 학습 손실 연속 20개 NaN -> 멈춤 / D5 1% 초과 -> 멈춤
- W  run_h5_gpu.sh: 종료 코드 6 + DIVERGE 줄이면 FAIL 줄을 덧붙이지 않음, 그 밖의 0 아닌 종료 코드면 덧붙임 (가짜 PY, 점검용 로그)
사용: /home/linux/jw/venv-ntl/bin/python analysis_v16/H5_llama8b_l24/smoke_cpu.py > analysis_v16/H5_llama8b_l24/logs/smoke_cpu.log 2>&1
끝 표시: "### H5 SMOKE 통과" / "### H5 SMOKE 실패"
"""
import ast
import contextlib
import io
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
REAL = Path("/home/linux/jw/models/Llama-3.1-8B")
H3M_ROWS = ROOT / "out/v15/H3/run_main/ntl_lora_v15h3_stage1_rows.npz"
H3M_OOF = ROOT / "out/v15/H3/oof.npz"
SM = ROOT / "out/v16/H5/smoke"
TINY = SM / "tiny"
KEEP = 24
THREADS = "4"
T0 = time.time()
RESULTS = []
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
torch.set_num_threads(int(THREADS))


def log(*a):
    print(*a, flush=True)


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    log(f"  [{'통과' if ok else '실패'}] {name} {detail}")


def make_tiny():
    from transformers import LlamaConfig, LlamaForCausalLM
    d = json.load(open(REAL / "config.json"))
    d.update(num_hidden_layers=32, hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    for k in ("architectures", "torch_dtype", "transformers_version"):
        d.pop(k, None)
    cfg = LlamaConfig(**d)
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg).eval()
    TINY.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(TINY, safe_serialization=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy2(REAL / f, TINY / f)
    log(f"  작은 모델 저장(seed 0, 새로 만듦): {TINY} | 층 {cfg.num_hidden_layers} | 은닉 {cfg.hidden_size} | 어휘 {cfg.vocab_size} | "
        f"layer_types {getattr(cfg, 'layer_types', None)} | 파일 {sorted(p.name for p in TINY.iterdir())}")
    return m, cfg


def extract(names, consts=(), g=None):
    """train_h5.py에서 이름이 names인 함수와 consts에 든 이름을 대입하는 줄만 꺼내 실행합니다."""
    tree = ast.parse((HERE / "train_h5.py").read_text(encoding="utf-8"))
    g = g if g is not None else {}
    g.setdefault("math", math), g.setdefault("np", np), g.setdefault("torch", torch), g.setdefault("json", json)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), "train_h5.py", "exec"), g)
        if isinstance(node, ast.Assign):
            tg = node.targets[0]
            ids = [t.id for t in tg.elts] if isinstance(tg, ast.Tuple) else [getattr(tg, "id", None)]
            if any(i in consts for i in ids):
                exec(compile(ast.Module([node], []), "train_h5.py", "exec"), g)
    return g


def u1(full_lm):
    log("\n== U1 층 자르기 (keep = 24, AutoModel = LlamaModel)")
    from transformers import AutoConfig, AutoModel
    c = AutoConfig.from_pretrained(TINY)
    c.num_hidden_layers = KEEP
    if getattr(c, "layer_types", None):
        c.layer_types = c.layer_types[:KEEP]
    trunk, li = AutoModel.from_pretrained(TINY, config=c, dtype=torch.float32, attn_implementation="sdpa", output_loading_info=True)
    trunk.norm = torch.nn.Identity()
    un = sorted(li["unexpected_keys"])
    check("몸통 LlamaModel, 남긴 층 24", type(trunk).__name__ == "LlamaModel" and len(trunk.layers) == KEEP, type(trunk).__name__)
    check("누락 키 0, 남는 키 73 (층 24~31 x 9 + lm_head)", len(li["missing_keys"]) == 0 and len(un) == 73
          and all(k.startswith("lm_head") or int(re.search(r"layers\.(\d+)\.", k).group(1)) >= KEEP for k in un), f"{len(un)}개 {un[:2]}")
    ids = torch.tensor([[128000, 9707, 1879, 13, 271, 9707, 1879, 13]])
    am = torch.ones_like(ids)
    with torch.no_grad():
        ref = full_lm.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
        got = trunk.eval()(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
    mx = max(float((ref[d] - got[d]).abs().max()) for d in range(KEEP + 1))
    check("잘린 몸통 은닉 상태 깊이 0~24 = 32층 전체 모델 (최대 차이 ≤ 1e-5)", len(got) == KEEP + 1 and mx <= 1e-5, f"은닉 상태 {len(got)}개, 최대 차이 {mx:.2e}")
    g = extract([], consts=("STRUCTS",), g={"__name__": "x"})
    S = g["STRUCTS"]["L24A-Llama"]
    check("구조 표: 24층·깊이 [2,4,6,8,12,16,20,24]·q·k·v·o·echo", S["keep_layers"] == 24 and S["depths"] == [2, 4, 6, 8, 12, 16, 20, 24]
          and tuple(S["lora_targets"]) == TARGETS and S["echo_input"] is True)
    real = json.load(open(REAL / "config.json"))
    h, nh, nkv = real["hidden_size"], real["num_attention_heads"], real["num_key_value_heads"]
    hd = real.get("head_dim") or h // nh
    io_ = dict(q_proj=(h, nh * hd), k_proj=(h, nkv * hd), v_proj=(h, nkv * hd), o_proj=(nh * hd, h))
    per = sum(16 * (io_[t][0] + io_[t][1]) for t in TARGETS)
    nd = len(S["depths"])
    tot = per * 24 + 2 * h * nd + h * nd * 18 + 18
    ex = S["h5_expect"]
    check(f"T2 기대값 (실제 8B): 층당 LoRA {per:,}, 학습 파라미터 {tot:,} = 10,878,994, LoRA 96, Linear4bit 168, 남는 키 73, 원래 층 32",
          per == 425984 and tot == ex["n_trainable"] == 10878994 and ex["n_lora"] == 96 and ex["n_linear4bit"] == 168 and ex["unexpected"] == 73
          and ex["num_hidden_layers"] == real["num_hidden_layers"] == 32 and ex["model_type"] == "llama" and ex["hidden_size"] == 4096, ex)


def u2():
    log("\n== U2 탐침 규칙·40시간 규칙 (train_h5.py의 choose_probe_config·time_estimate, 가짜 값, 풀 전체 230,950행)")
    names = ["choose_probe_config", "stage1_n_steps", "time_estimate", "infer_rows_per_s"]
    consts = ("PROBE_CANDIDATES", "PROBE_TIE_ORDER", "PROBE_MAX_GIB", "STAGE2_ROWS_EST", "PREDICT_ROWS_EST")

    def G():
        cfg = dict(stage1_epochs=1, main_budget_h=40.0, stage1_frac=1.0, h5_frac_fallback=0.75, h5_speed_ratio=1.166,
                   stage2_epochs=2, lora_fold_subset=[0, 1, 2, 3, 4], struct="L24A-Llama")
        return extract(names, consts, g={"CFG": cfg, "ARGS": SimpleNamespace(stage="main"), "ROOT": SM / "no_such_root"})
    g = G()
    check("후보 순서·설정 (모두 checkpointing 켬), 동률 순서 P2 → P3 → P1 → P4, 10.0GiB / 5%",
          g["PROBE_CANDIDATES"] == [("P1", 2, 4, True), ("P2", 4, 2, True), ("P3", 8, 1, True), ("P4", 1, 8, True)]
          and g["PROBE_TIE_ORDER"] == ["P2", "P3", "P1", "P4"] and (g["PROBE_MAX_GIB"], g["PROBE_TIE"]) == (10.0, 0.05))

    def R(sp):
        return [dict(name=n, batch_size=bs, grad_accum=ac, grad_ckpt=ck, oom=False, peak_gib=[4, 4, 5, 4][i], s_per_step=[9, 9, sp, 9][i])
                for i, (n, bs, ac, ck) in enumerate(g["PROBE_CANDIDATES"])]
    nb = 230950
    e = g["time_estimate"](dict(name="P3", batch_size=8, grad_accum=1, s_per_step=3.8), nb)
    check("시간 추정: Stage 1 ⌈230,950/8⌉ = 28,869스텝, Stage 2 5번 x 540스텝, 예측 9,735행", e["stage1_steps"] == 28869 and e["stage2_runs"] == 5
          and e["stage2_steps"] == 540 and e["predict_rows"] == 9735, {k: e[k] for k in ("stage1_steps", "stage2_runs", "stage2_steps", "predict_rows")})
    for sp, want_frac, want_pick, tag in ((3.8, 1.0, True, "(a)"), (4.5, 0.75, True, "(b)"), (5.2, 0.75, False, "(c)")):
        gx = G()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pick, reason = gx["choose_probe_config"](R(sp), nb)
        out = buf.getvalue()
        e1 = gx["time_estimate"](dict(name="P3", batch_size=8, grad_accum=1, s_per_step=sp), nb, frac=1.0)
        ef = gx["time_estimate"](dict(name="P3", batch_size=8, grad_accum=1, s_per_step=sp), nb, frac=0.75)
        ok = (pick is not None) == want_pick and gx["CFG"]["stage1_frac"] == want_frac and (("H5 BUDGET 0.75" in out) == (tag != "(a)"))
        if tag == "(b)":
            ok &= ef["stage1_steps_run"] == 21652 and gx["CFG"].get("h5_budget_rule") == "(b)"
        if tag == "(c)":
            ok &= "(c)" in reason
        check(f"40시간 규칙 {tag}: {sp} s/스텝 -> frac 1.0 합계 {e1['total_h']:.2f} x 1.166 = {e1['total_h'] * 1.166:.2f}시간, "
              f"frac 0.75 {ef['total_h'] * 1.166:.2f}시간 -> frac {gx['CFG']['stage1_frac']} / {'시작' if pick else '멈춤'}", ok,
              f"| {reason[:160]} | 출력 {out.strip()[:120]}")


def u3():
    log("\n== U3 풀링 마스크 (train_h5.py의 collate·pool_mask_check, echo)")
    g = extract(["collate", "make_batches", "pool_mask_check"], g={"CFG": dict(echo_input=True, pad_id=128001, bos_id=128000)})
    seqs = [np.array([128000, 5, 6, 271, 5, 6], dtype=np.int32), np.array([128000, 9, 271, 9], dtype=np.int32)]
    starts = np.array([4, 3])
    want = torch.tensor([[0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 0, 0]])
    ids, mask, pool = g["collate"](seqs, starts, [0, 1], 128001, torch.device("cpu"))
    ok_chk = g["pool_mask_check"](seqs, starts, sep_len=1)
    check("풀링 마스크: BOS·첫 사본·구분·패딩 0, 두 번째 사본만 1, 패딩 128001, pool_mask_check True",
          torch.equal(pool, want) and ok_chk and bool((ids[mask == 0] == 128001).all()), f"pool {pool.tolist()} | check {ok_chk}")
    check("pool_mask_check가 잘못된 시작(첫 사본 포함)을 잡음", g["pool_mask_check"](seqs, starts - 1, sep_len=1) is False)


def run(work, out, cfg, tag, expect_rc):
    env = dict(os.environ, NTL_BASE_MODEL=str(TINY), NTL_WORK=str(work), NTL_OUT=str(out), NTL_CFG=json.dumps(cfg), CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    lp = SM / f"{tag}.log"
    t = time.time()
    cmd = [PY, "-W", "ignore", str(HERE / "train_h5.py"), "--stage", "main"]
    with open(lp, "w") as f:
        rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    txt = lp.read_text(encoding="utf-8")
    log(f"\n== {tag}: 작업 폴더 {work.relative_to(ROOT)}, 종료 코드 {rc} (기대 {expect_rc}), {time.time() - t:.0f}초, 로그 {lp.relative_to(ROOT)}")
    for line in txt.splitlines():
        if re.match(r"(T\d|H5 |\[probe\]|\[tok\]|\[stage1|\[stage2|\[H5 곡선\]|stage2-|Stage-1만|Stage 1 곡선|합친|== H5|STAGE1|Stage 1|저장|테스트 로짓|OOF fold|LoRA 층)", line) \
                or "체크포인트" in line or "Traceback" in line or "Error" in line:
            log("   | " + line[:420])
    check(f"{tag} 종료 코드 {expect_rc}", rc == expect_rc)
    if expect_rc == 0:
        check(f"{tag} Traceback 없음", "Traceback" not in txt)
    return txt


def expect_t2(full_lm):
    n_tr = 0
    for li in range(KEEP):
        at = full_lm.model.layers[li].self_attn
        for nm in TARGETS:
            lin = getattr(at, nm)
            n_tr += 16 * lin.in_features + lin.out_features * 16
    n_tr += 8 * (64 * 2) + (64 * 8 * 18 + 18)  # 깊이 8개: LayerNorm 8개, 머리 64 x 8 -> 18
    return dict(model_type="llama", hidden_size=64, num_hidden_layers=32, keep=KEEP, n_linear4bit=0, n_lora=KEEP * len(TARGETS),
                n_trainable=n_tr, missing=0, unexpected=73)


def t_all_ok(gj):
    need = {"T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"}
    return need <= set(gj["checks"]) and all(
        gj["checks"][k].get("ok", all(v.get("ok", True) for v in gj["checks"][k].values() if isinstance(v, dict))) for k in need), \
        {k: gj["checks"].get(k, {}).get("ok") for k in sorted(need)}


def curve_line(txt, j):
    m = re.search(rf"^\[H5 곡선\] 점 {j}/8 .*멈춤 규칙: (.*)$", txt, re.M)
    return m.group(1) if m else None


def diverge_case(full, cfg, tag, want_reason, want_point=None):
    RUN_, OUT_ = SM / f"run_{tag}", SM / f"out_{tag}"
    txt = run(RUN_, OUT_, cfg, tag, 6)
    m = re.search(r"^== H5 DIVERGE STOP == 사유: (.*?) \| 남은 체크포인트", txt, re.M)
    ok = m is not None and want_reason in m.group(1) and (RUN_ / "H5_DIVERGED.json").exists() and not (RUN_ / "ntl_lora_v16h5_stage1.pt").exists() \
        and "== H5 FAIL ==" not in txt and "Traceback" not in txt and not (OUT_ / "oof.npz").exists()
    if want_point is not None:
        ok &= (curve_line(txt, want_point) or "").startswith("멈춤") and all((curve_line(txt, j) or "") == "계속" for j in range(1, want_point))
    check(f"{tag}: '{want_reason}'로 발산 멈춤, 종료 코드 6, 표시 파일, Stage 1 가중치·OOF 없음, FAIL 줄 없음", ok, m.group(1) if m else None)
    return RUN_, OUT_, txt


def main():
    if SM.exists():
        shutil.rmtree(SM)  # 이 점검이 만든 폴더만 지움 (out/v16/H5/smoke)
    SM.mkdir(parents=True)
    log(f"== 0. 작은 모델 만들기 | 스레드 {THREADS}")
    full_lm, cfg = make_tiny()
    u1(full_lm)
    u2()
    u3()
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    fake = dict(h5_fake_probe={"P1": 3.0, "P2": 11.0, "P3": 3.0, "P4": 5.0}, h5_fake_s_per_step={"P1": 1.50, "P2": 1.0, "P3": 1.52, "P4": 1.45})
    base = dict(force_lora=True, h5_smoke_limit=640, h5_expect=expect_t2(full_lm), **fake)

    # A: 끊음
    RUN, OUT = SM / "run_main", SM / "out_main"
    txt = run(RUN, OUT, dict(base, h5_smoke_stop_step=30), "A_cut", 1)
    check("A: 설정 줄 Stage 1 lr 1e-4 (머리 5e-4), warmup int(n x 0.1), Stage 2 lr 5e-5, r 1.166",
          re.search(r"^H5 설정: Stage 1 lr 0\.0001 \(머리 0\.0005\) \| Stage 1 warmup = max\(1, int\(n_steps x 0\.1\)\) \| Stage 2 lr 5e-05 warmup n_steps // 20 \| 실측 비 r 1\.166", txt, re.M) is not None)
    check("A: T1 줄 True", re.search(r"^T1 .* -> True$", txt, re.M) is not None)
    check("A: T2 줄 (LlamaModel, 원래 층 32, 남긴 층 24, LoRA 96, 남는 키 73) True, 깊이 8개",
          re.search(r"^T2 백본 config: 몸통 LlamaModel / layer_types None개 / model_type llama / hidden 64 / 원래 층 32 / 남긴 층 24 / .*LoRA 층 96 .*남는 키 73 .* -> True$", txt, re.M) is not None
          and "깊이 [2, 4, 6, 8, 12, 16, 20, 24]" in txt, re.search(r"^T2 .*$", txt, re.M).group(0)[:200] if re.search(r"^T2 .*$", txt, re.M) else None)
    m = re.search(r"LoRA 층 96개 \(종류별 (\{.*?\})\)", txt)
    check("A: LoRA 종류별 24개씩 q·k·v·o", m is not None and all(f"'{t}': 24" in m.group(1) for t in TARGETS), m.group(1) if m else None)
    m = re.search(r"^T3 Stage 1 데이터 \(full\): ([\d,]+)행 \(기대 ([\d,]+)\) .*H3m .* 같음 (\w+) \| 묶음 md5 (\w+) = 58d29eeda2a767fca6fe003c90a3df50 (\w+) -> (\w+)", txt, re.M)
    check("A: T3 230,950행, H3m 행 md5·라벨·순서 같음, 묶음 md5 58d29eed…", m is not None and m.group(1) == m.group(2) == "230,950"
          and m.group(3) == "True" and m.group(4) == "58d29eeda2a767fca6fe003c90a3df50" and m.group(5) == "True" and m.group(6) == "True", m.groups() if m else None)
    m = re.search(r'^T5 train 2,699행: 사본당 383토큰 넘어 잘린 지문 (\d+)개 \| 첫 토큰 128000 True \| 풀링 마스크에 접두·패딩 없음, 두 번째 사본만 True \| 지문 안 128000 (\d+)개 .* 128001 (\d+)개 .*구분 토큰 id \[271\] \(기록\) -> True$', txt, re.M)
    check("A: T5 train 잘림 0, 첫 토큰 128000, 두 번째 사본만, 128000·128001 개수 기록, 구분 [271]", m is not None and m.group(1) == "0", m.groups() if m else None)
    check("A: T5 Stage 1 데이터 줄", re.search(r"^T5 Stage 1 데이터 [\d,]+행: 잘린 지문 \d+개 .* 128001 \d+개", txt, re.M) is not None)
    pj = json.load(open(RUN / "probe.json"))
    check("A: 탐침이 P3을 고름, 40시간 규칙 (a) frac 1.0", pj["chosen"] == "P3" and pj["batch_size"] == 8 and pj["grad_accum"] == 1
          and pj["stage1_frac"] == 1.0 and pj["h5_budget_rule"] == "(a)" and "H5 BUDGET" not in txt, f"{pj['chosen']} {pj['reason'][:200]}")
    ckp = RUN / "ntl_lora_v16h5_stage1_ckpt.pt"
    check("A: 체크포인트 있음·Stage 1 가중치 없음·FAIL 표시", ckp.exists() and not (RUN / "ntl_lora_v16h5_stage1.pt").exists()
          and "== H5 FAIL ==" in txt and "시간 예산 도달" in txt)
    ck = torch.load(ckp, map_location="cpu", weights_only=False) if ckp.exists() else None
    pg = ck["optim"]["param_groups"] if ck else []
    check("A: 스텝 30에서 끊김 (⌈640/8⌉ = 80스텝), frac 1.0, 옵티마이저 초기 lr LoRA 1e-4 / 머리·norm 5e-4, warmup 8 (lr 일정)",
          ck is not None and ck["step"] == 30 and ck["n_steps"] == 80 and ck.get("frac") == 1.0
          and [round(p["initial_lr"], 10) for p in pg] == [1e-4, 5e-4], f"{ck and ck['step']}/{ck and ck['n_steps']} lr {[p.get('initial_lr') for p in pg]}")
    if ck:  # warmup 8: 스텝 s의 lr 배수 = min(1, (s+1)/8) x cosine
        lr_now = pg[0]["lr"]
        want = 1e-4 * min(1, 31 / 8) * 0.5 * (1 + math.cos(math.pi * 30 / 80))
        check("A: 저장된 lr = 1e-4 x warmup(8) x cosine(30/80)", abs(lr_now - want) < 1e-12, f"{lr_now:.6e} vs {want:.6e}")
    check("A: T6 줄 (checkpointing True, grad norm > 0, attention > 0, MLP 없음)",
          re.search(r"\[stage1\] T6 .*gradient checkpointing True \| 첫 갱신 LoRA B grad norm [1-9].*attention [1-9].*MLP 없음.* -> True", txt) is not None)
    check("A: 곡선 점 1~3 '계속' 한 줄 (H3m 같은 점 값 포함)", all((curve_line(txt, j) or "") == "계속" for j in (1, 2, 3))
          and "H3m 같은 점 손실 1.5186 / BA 0.4537" in txt)

    # A0: T3 대조 실패
    ref = np.load(H3M_ROWS)
    lab = ref["label"].copy()
    lab[0] = (lab[0] + 1) % 18
    bad_ref = SM / "bad_rows.npz"
    np.savez(bad_ref, md5=ref["md5"], label=lab)
    txt = run(SM / "run_t3bad", SM / "out_t3bad", dict(base, h5_ref_rows=str(bad_ref.relative_to(ROOT))), "A0_t3_mismatch", 1)
    check("A0: H3m 행과 다르면(라벨 하나) T3 실패로 탐침·학습 전에 멈춤", re.search(r"^T3 .*같음 False .* -> False", txt, re.M) is not None
          and "T3 실패" in txt and "[probe]" not in txt and not (SM / "run_t3bad/ntl_lora_v16h5_stage1_ckpt.pt").exists() and "== H5 FAIL ==" in txt)

    # B: 이어 하기
    txt = run(RUN, OUT, base, "B_resume", 0)
    check("B: 체크포인트에서 이어 하기·탐침 결과 재사용(frac 1.0)·이어 한 시각", "체크포인트에서 이어 하기" in txt and "탐침 결과를 씁니다" in txt
          and "stage1_frac 1.0" in txt and "이어 한 시각" in txt)
    check("B: Stage 1 가중치 저장·체크포인트 남음·MAIN DONE", (RUN / "ntl_lora_v16h5_stage1.pt").exists() and ckp.exists()
          and "Stage 1 체크포인트를 남김" in txt and "== H5 MAIN GPU DONE ==" in txt)
    check("B: T4 Stage 1 80/80, warmup 8 (= int(80 x 0.1)) True", re.search(r"^T4 Stage 1 스텝 80/80 .*warmup 8 \(= int\(80 x 0\.1\)\) .* -> True$", txt, re.M) is not None)
    check("B: fold 0~4 학습 행에 그 fold 지문 0개, Stage 2 warmup 27·540스텝 식 (smoke 640행 -> 160스텝, warmup 8)",
          all(re.search(rf"\[stage2-fold{k}-s42\] 학습 행 640개 \| fold {k} 행과 겹치는 행 번호 0개 \| fold {k} 지문\(md5\)과 같은 학습 지문 0개 -> True", txt) for k in range(5))
          and len(re.findall(r"^T4 stage2-fold\d-s42: 행 640 \| 스텝 160/160 \(식 160\) \| warmup 8 .* -> True$", txt, re.M)) == 5)
    zs = np.load(RUN / "ntl_lora_v16h5_stage1only_fold0.npz")
    f0 = np.where(v4["fold"] == 0)[0]
    gj = json.load(open(OUT / "h5_gpu_main.json"))
    check("B: Stage-1만 fold 0 로짓 (540, 18), rows = fold 0, 곡선 마지막 점 BA와 같음", zs["S1"].shape == (540, 18) and (zs["rows"] == f0).all()
          and abs(gj["run"]["ba"]["S1"] - gj["stage1_curve"][-1]["val_ba"]) < 1e-12 and "Stage-1만 fold 0 단독 BA" in txt)
    check("B: 곡선 8점 스텝 10·20·…·80, 점 8개 모두 '계속'", [q["step"] for q in gj["stage1_curve"]] == [10, 20, 30, 40, 50, 60, 70, 80]
          and all((curve_line(txt, j) or "") == "계속" for j in range(4, 9)))
    zm = np.load(OUT / "oof.npz")
    zh = np.load(H3M_OOF)
    check("B: oof.npz 키·모양·dtype = H3m out/v15/H3/oof.npz", sorted(zm.files) == sorted(zh.files)
          and all(zm[k].shape == zh[k].shape and zm[k].dtype == zh[k].dtype for k in zh.files),
          {k: (zm[k].shape, str(zm[k].dtype), str(zh[k].dtype)) for k in zh.files})
    check("B: ids·y·fold·labels·test_ids = H3m oof.npz, fold = oof_v4, ids·y = oof_v10",
          all((zm[k] == zh[k]).all() for k in ("ids", "y", "fold", "labels", "test_ids")) and (zm["fold"] == v4["fold"]).all()
          and (zm["ids"] == v10["ids"].astype(str)).all() and (zm["y"] == v10["y"]).all())
    tests = [np.load(RUN / f"ntl_lora_v16h5_oof_fold{k}_s42.npz")["test"] for k in range(5)]
    check("B: test = fold 5개 평균, NaN 0", np.allclose(zm["test"], np.mean(tests, axis=0)) and np.isfinite(zm["oof"]).all())
    ok, d = t_all_ok(gj)
    check("B: h5_gpu_main.json T1~T8 ok, 이어 한 시각 기록", ok and len(gj["run"].get("resumes", [])) >= 1, d)
    oof_before = zm["oof"].copy()
    txt = run(RUN, OUT, base, "B2_rerun", 0)
    check("B2: 남은 체크포인트가 있어도 저장된 Stage 1 가중치를 씀, Stage 1·탐침·Stage 2 다시 안 돎, oof 같음",
          "저장된 Stage 1 가중치를 사용합니다" in txt and "체크포인트에서 이어 하기" not in txt and "[probe]" not in txt
          and len(re.findall(r"stage2-fold\d-s42: 저장된 가중치·조각", txt)) == 5 and "== H5 MAIN GPU DONE ==" in txt
          and np.array_equal(np.load(OUT / "oof.npz")["oof"], oof_before))
    r = subprocess.run([PY, "-I", "-W", "ignore", str(ROOT / "tools/eval/ntl_eval.py"), "--allow-mismatch", "--cand", f"SM={OUT / 'oof.npz'}:oof",
                        "--mode", "replace", "--slot", "lora", "--no-path"], cwd=str(ROOT), capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
    check("B: ntl_eval.py가 oof.npz를 읽음 (판정 입력 줄)", r.returncode == 0 and "판정 입력" in r.stdout, r.stdout[-200:] + r.stderr[-300:])

    # C (b): frac 0.75, 끊고 이어 하기
    slow_b = {"P1": 38.9, "P2": 38.9, "P3": 38.9, "P4": 38.9}
    RUNC, OUTC = SM / "run_frac", SM / "out_frac"
    txt = run(RUNC, OUTC, dict(base, h5_fake_s_per_step=slow_b, h5_smoke_stop_step=20), "C1_frac075_cut", 1)
    pj = json.load(open(RUNC / "probe.json"))
    check("C1: 'H5 BUDGET 0.75' 줄, probe.json stage1_frac 0.75·규칙 (b), P3", re.search(r"^H5 BUDGET 0\.75 \| P3: frac 1\.0의 .*설계 5장 \(b\)", txt, re.M) is not None
          and pj["stage1_frac"] == 0.75 and pj["h5_budget_rule"] == "(b)" and pj["chosen"] == "P3", pj.get("reason", "")[:200])
    ck = torch.load(RUNC / "ntl_lora_v16h5_stage1_ckpt.pt", map_location="cpu", weights_only=False)
    check("C1: 체크포인트 frac 0.75, n_steps ⌈0.75 x 80⌉ = 60, 스텝 20", ck["frac"] == 0.75 and ck["n_steps"] == 60 and ck["step"] == 20)
    txt = run(RUNC, OUTC, dict(base, h5_fake_s_per_step=slow_b), "C2_frac075_resume", 0)
    check("C2: 이어 하기에서 probe.json의 frac 0.75를 씀 (NTL_CFG에 frac 없음)", "체크포인트에서 이어 하기: 20/60" in txt and "stage1_frac 0.75 (40시간 규칙 (b))" in txt)
    check("C2: T4 Stage 1 60/60 (⌈0.75 x 80⌉), warmup 6 (= int(60 x 0.1)) True",
          re.search(r"^T4 Stage 1 스텝 60/60 .*stage1_frac 0\.75 -> ⌈0\.75 x 80⌉ = 60.*warmup 6 \(= int\(60 x 0\.1\)\) .* -> True$", txt, re.M) is not None)
    gj = json.load(open(OUTC / "h5_gpu_main.json"))
    check("C2: 곡선 8점 스텝 8·15·23·30·38·45·53·60, frac 0.75 기록, MAIN DONE", [q["step"] for q in gj["stage1_curve"]] == [8, 15, 23, 30, 38, 45, 53, 60]
          and gj["run"]["stage1"]["frac"] == 0.75 and gj["run"]["stage1"]["n_steps_full"] == 80 and gj["run"]["stage1"]["warmup"] == 6
          and "== H5 MAIN GPU DONE ==" in txt, [q["step"] for q in gj["stage1_curve"]])
    # C (c)
    txt = run(SM / "run_slow", SM / "out_slow", dict(base, h5_fake_s_per_step={"P1": 2000, "P2": 2000, "P3": 2000, "P4": 2000}), "C3_too_slow", 1)
    pj = json.load(open(SM / "run_slow/probe.json"))
    check("C3: 0.75로도 40시간 넘음 -> 시작 안 함 (5장 (c)), 'H5 BUDGET 0.75' 줄 뒤 FAIL", pj["chosen"] is None and "(c)" in pj["reason"] and "H5 BUDGET 0.75" in txt
          and "== H5 FAIL ==" in txt and not (SM / "run_slow/ntl_lora_v16h5_stage1_ckpt.pt").exists(), pj["reason"][:200])

    # D: 멈춤 규칙 R1
    d_base = dict(base, stage1_ckpt_min=1e-4)  # 체크포인트를 거의 매 스텝 저장해 "멈춘 자리는 안 씀"을 봄
    shape = {"1": 2.0426, "2": 1.5186, "3": 1.5505, "4": 1.3625, "5": 1.3381, "6": 1.2325, "7": 1.1847, "8": 1.1614}
    txt = run(SM / "run_D0", SM / "out_D0", dict(d_base, h5_fake_val_loss=shape), "D0_h3m_shape", 0)
    check("D0: H3m 모양(25% -> 37.5% 한 번 오름)은 멈추지 않음, 8점 모두 '계속', MAIN DONE",
          all((curve_line(txt, j) or "") == "계속" for j in range(1, 9)) and "DIVERGE" not in txt and "== H5 MAIN GPU DONE ==" in txt)
    RUN1, OUT1, txt = diverge_case(full_lm, dict(d_base, h5_fake_val_loss={"1": 2.0, "2": 1.5, "3": 1.4, "4": 1.3, "5": 1.35, "6": 1.4}), "D1_two_rises",
                                   "(b) 검증 손실 두 점 연속 오름", want_point=6)
    ck = torch.load(RUN1 / "ntl_lora_v16h5_stage1_ckpt.pt", map_location="cpu", weights_only=False)
    check("D1: 멈춘 스텝 60은 체크포인트에 없음, 마지막 정상 체크포인트 (50 ≤ 스텝 < 60)", 50 <= ck["step"] < 60, f"체크포인트 스텝 {ck['step']}")
    txt2 = run(RUN1, OUT1, dict(d_base, h5_fake_val_loss={"1": 2.0, "2": 1.5, "3": 1.4, "4": 1.3, "5": 1.35, "6": 1.4}), "D1b_rerun", 6)
    check("D1b: 같은 명령을 다시 돌려도 이어 하지 않음 (표시 파일, 학습 없음)", "(앞 실행에서 멈춤, 이어 하지 않음)" in txt2 and "[stage1]" not in txt2
          and "Open Pool" not in txt2)
    diverge_case(full_lm, dict(d_base, h5_fake_val_loss={"1": 2.0, "2": 1.5, "3": 1.4, "4": 1.6}), "D2_p4_gt_p2", "(c) 50% 점(4) 검증 손실", want_point=4)
    diverge_case(full_lm, dict(d_base, h5_fake_val_loss={"1": 2.0, "2": float("nan")}), "D3_val_nan", "(a) 검증 손실 nan", want_point=2)
    RUN4, _, txt = diverge_case(full_lm, dict(d_base, h5_fake_nan_micro=[25, 70], stage1_skip_max=0.5), "D4_nan20", "(a') 학습 손실 비정상(NaN·inf) 마이크로 배치 연속 20개")
    ck = torch.load(RUN4 / "ntl_lora_v16h5_stage1_ckpt.pt", map_location="cpu", weights_only=False)
    check("D4: NaN 구간(마이크로 배치 25~44)에는 체크포인트를 쓰지 않음 (체크포인트 스텝 ≤ 25)", ck["step"] <= 25 and ck["skipped"] == 0, f"스텝 {ck['step']} 건너뜀 {ck['skipped']}")
    diverge_case(full_lm, dict(d_base, h5_fake_nan_micro=[25, 26]), "D5_nan_1pct", "(a') 학습 손실 비정상 마이크로 배치 1개가 Stage 1 전체 80개의 1% 초과")

    # W: run_h5_gpu.sh 종료 코드 처리 (가짜 PY, 점검용 로그)
    fake_py = SM / "fake_py.sh"
    wlog = SM / "W_wrapper.log"
    fake_py.write_text('#!/usr/bin/env bash\nif [[ -f "$FAKE_MARK" ]]; then echo "== H5 DIVERGE STOP == 사유: (가짜)"; fi\nexit "$FAKE_RC"\n')
    fake_py.chmod(0o755)
    mark = SM / "fake_mark"

    def wr(rc, with_mark):
        if with_mark:
            mark.write_text("1")
        elif mark.exists():
            mark.unlink()
        before = wlog.read_text() if wlog.exists() else ""
        subprocess.run(["bash", str(HERE / "run_h5_gpu.sh")], cwd=str(ROOT), env=dict(os.environ, PY=str(fake_py), H5_LOG=str(wlog), FAKE_RC=str(rc),
                                                                                      FAKE_MARK=str(mark)), check=False)
        return wlog.read_text()[len(before):]
    a = wr(6, True)
    b = wr(6, False)
    c = wr(1, False)
    check("W: 종료 코드 6 + DIVERGE 줄 -> FAIL 줄 없음 / 6인데 이번 실행에 DIVERGE 줄 없음 -> FAIL / 1 -> FAIL",
          "== H5 FAIL ==" not in a and "종료 코드 6)" in a and "== H5 FAIL == (종료 코드 6" in b and "== H5 FAIL == (종료 코드 1" in c, repr(a[-120:]))

    bad = [n for n, ok in RESULTS if not ok]
    rss = None
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
    except Exception:
        pass
    log(f"\n== 요약: 점검 {len(RESULTS)}개, 실패 {len(bad)}개 {bad} | {(time.time() - T0) / 60:.1f}분 | 하위 실행 최대 RSS {rss and round(rss, 2)}GB")
    log("### H5 SMOKE 통과" if not bad else "### H5 SMOKE 실패")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print("### H5 SMOKE 실패", flush=True)
        sys.exit(1)
