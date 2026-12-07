"""실험 v18-H4 (나) train_h4v18.py 동작 점검 (CPU, 작은 무작위 Qwen3). 숫자(BA 등)는 의미 없고 코드 경로만 봅니다 (설계 10장).
analysis_v16/H5_llama8b_l24/smoke_cpu.py 틀을 H4v18용으로 바꿈.

작은 모델: 실제 config(/home/linux/jw/models/Qwen3-14B-Base/config.json)를 층 40 그대로·은닉 64·FFN 128·헤드 4(KV 2)·head_dim 16으로 줄인
무작위 Qwen3ForCausalLM을 이 점검 안에서 seed 0으로 새로 만들어 저장합니다(out/v18/H4/smoke/tiny, lm_head 포함, 남의 가중치 아님).
토크나이저는 실제 Qwen3-14B-Base 것을 복사합니다. CPU fp32, 양자화 없이 nn.Linear. 앞 27층(또는 25층)을 잘라 씁니다.
Stage 1 데이터는 실제 풀 D(out/v18/H4/h4v18_stage1_pool.parquet, 137,473행, T3 대조)에서 smoke용으로 640행만 씁니다.
산출 폴더는 out/v18/H4/smoke/ 아래라 실제 산출물(out/v18/H4/oof.npz, run_main 등)을 건드리지 않습니다.

- U1 층 자르기 (27층): Qwen3Model, 누락 키 0, 남는 키 144, 은닉 상태 깊이 0~27 = 40층 전체 모델, T2 기대값 식(실제 14B 27층 14,974,994 / 25층 13,926,418)
- U2 48시간 규칙 (choose_probe_config·time_estimate를 AST로, 풀 D 137,473행): (a) frac 1.0, (b) 맞는 frac (0.05 내림), (c) 멈춤
- U3 풀링 마스크 (접두 151643 + 지문 + 구분 + 지문, 두 번째 사본만)
- A  1회 (스텝 30에서 끊음): 설정 줄, T1·T2(Qwen3Model 27층, LoRA 108, 깊이 8개)·T3(풀 D 137,473행·묶음 md5·train/test 0)·T5, 탐침(가짜 값 P3), 규칙 (a), 체크포인트(EMA 기록 포함)
- A0 T3 실패 (묶음 md5를 틀리게) -> 탐침·학습 전에 멈춤
- B  2회: 이어 하기 -> Stage 1 끝(80스텝, warmup 8, 곡선 8점, 학습 EMA 구간 평균 8점) -> Stage 2 fold 0~4 -> oof.npz 키·모양 = H3m oof.npz,
     fold 0 문턱 줄, MAIN DONE. B2: 다시 돌리면 다시 학습하지 않음. ntl_eval.py가 oof.npz를 읽음
- C  48시간 규칙 실제 경로: (b) 가짜 s/스텝 -> "H4v18 BUDGET <frac>", 끊고 이어 해도 같은 frac / (c) -> 시작 안 함
- D0 검증 손실 한 번 오르고 내림 -> 계속 / D1 두 점 연속 오름 + 학습 EMA 오름 -> DIVERGE STOP(6), 이어 하지 않음
  D1x 두 점 연속 오름 + 학습 EMA 내림 -> 기록만 하고 계속 / D3 검증 손실 NaN -> 멈춤 / D4 학습 손실 연속 20개 NaN -> 멈춤
- E1 62.5% 점 BA 0.50 < 0.5307 -> CURVE STOP(6) / E0 0.54 -> 계속
- L  25층 분기: 27층 가짜 OOM -> LAYER25(8), LAYER25.json / --struct L25A-Q14 -> T2 25층(LoRA 100, 남는 키 166, 깊이 끝 25)
- W  run_h4v18_gpu.sh: 종료 코드 6 + STOP 줄이면 FAIL 줄 없음, 8 + LAYER25 줄이면 25층으로 다시, 그 밖은 FAIL (가짜 PY)
사용: OMP_NUM_THREADS=4 /home/linux/jw/venv-ntl/bin/python analysis_v18/H4_14b_data/smoke_cpu_h4v18.py > analysis_v18/H4_14b_data/logs/smoke_cpu.log 2>&1
끝 표시: "### H4v18 SMOKE 통과" / "### H4v18 SMOKE 실패"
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
REAL = Path("/home/linux/jw/models/Qwen3-14B-Base")
H3M_OOF = ROOT / "out/v15/H3/oof.npz"
SM = ROOT / "out/v18/H4/smoke"
TINY = SM / "tiny"
KEEP = 27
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
    from transformers import Qwen3Config, Qwen3ForCausalLM
    d = json.load(open(REAL / "config.json"))
    d.update(num_hidden_layers=40, hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    if d.get("layer_types"):
        d["layer_types"] = d["layer_types"][:40]
    for k in ("architectures", "torch_dtype", "transformers_version"):
        d.pop(k, None)
    cfg = Qwen3Config(**d)
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(cfg).eval()
    TINY.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(TINY, safe_serialization=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        if (REAL / f).exists():
            shutil.copy2(REAL / f, TINY / f)
    log(f"  작은 모델 저장(seed 0, 새로 만듦): {TINY} | 층 {cfg.num_hidden_layers} | 은닉 {cfg.hidden_size} | 어휘 {cfg.vocab_size} | "
        f"layer_types {len(getattr(cfg, 'layer_types', None) or [])}개 | 파일 {sorted(p.name for p in TINY.iterdir())}")
    return m, cfg


def extract(names, consts=(), g=None):
    """train_h4v18.py에서 이름이 names인 함수와 consts에 든 이름을 대입하는 줄만 꺼내 실행합니다."""
    tree = ast.parse((HERE / "train_h4v18.py").read_text(encoding="utf-8"))
    g = g if g is not None else {}
    g.setdefault("math", math), g.setdefault("np", np), g.setdefault("torch", torch), g.setdefault("json", json)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), "train_h4v18.py", "exec"), g)
        if isinstance(node, ast.Assign):
            tg = node.targets[0]
            ids = [t.id for t in tg.elts] if isinstance(tg, ast.Tuple) else [getattr(tg, "id", None)]
            if any(i in consts for i in ids):
                exec(compile(ast.Module([node], []), "train_h4v18.py", "exec"), g)
    return g


def per_layer_lora():
    real = json.load(open(REAL / "config.json"))
    h, nh, nkv = real["hidden_size"], real["num_attention_heads"], real["num_key_value_heads"]
    hd = real.get("head_dim") or h // nh
    io_ = dict(q_proj=(h, nh * hd), k_proj=(h, nkv * hd), v_proj=(h, nkv * hd), o_proj=(nh * hd, h))
    return sum(16 * (io_[t][0] + io_[t][1]) for t in TARGETS), h, real


def u1(full_lm):
    log("\n== U1 층 자르기 (keep = 27, AutoModel = Qwen3Model)")
    from transformers import AutoConfig, AutoModel
    c = AutoConfig.from_pretrained(TINY)
    c.num_hidden_layers = KEEP
    if getattr(c, "layer_types", None):
        c.layer_types = c.layer_types[:KEEP]
    trunk, li = AutoModel.from_pretrained(TINY, config=c, dtype=torch.float32, attn_implementation="sdpa", output_loading_info=True)
    trunk.norm = torch.nn.Identity()
    un = sorted(li["unexpected_keys"])
    check("몸통 Qwen3Model, 남긴 층 27", type(trunk).__name__ == "Qwen3Model" and len(trunk.layers) == KEEP, type(trunk).__name__)
    check("누락 키 0, 남는 키 144 (층 27~39 x 11 + lm_head)", len(li["missing_keys"]) == 0 and len(un) == 144
          and all(k.startswith("lm_head") or int(re.search(r"layers\.(\d+)\.", k).group(1)) >= KEEP for k in un), f"{len(un)}개 {un[:2]}")
    ids = torch.tensor([[151643, 9707, 1879, 13, 271, 9707, 1879, 13]])
    am = torch.ones_like(ids)
    with torch.no_grad():
        ref = full_lm.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
        got = trunk.eval()(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
    mx = max(float((ref[d] - got[d]).abs().max()) for d in range(KEEP + 1))
    check("잘린 몸통 은닉 상태 깊이 0~27 = 40층 전체 모델 (최대 차이 ≤ 1e-5)", len(got) == KEEP + 1 and mx <= 1e-5, f"은닉 상태 {len(got)}개, 최대 차이 {mx:.2e}")
    g = extract([], consts=("STRUCTS",), g={"__name__": "x"})
    per, h, real = per_layer_lora()
    for nm, keep, depths, n_tr in (("L27A-Q14", 27, [2, 4, 6, 8, 12, 16, 20, 27], 14974994), ("L25A-Q14", 25, [2, 4, 6, 8, 12, 16, 20, 25], 13926418)):
        S = g["STRUCTS"][nm]
        ex = S["h5_expect"]
        tot = per * keep + 2 * h * 8 + h * 8 * 18 + 18
        check(f"구조 {nm}: {keep}층·깊이 {depths}·q·k·v·o·echo, T2 층당 LoRA {per:,}, 학습 파라미터 {tot:,} = {n_tr:,}, LoRA {keep * 4}, "
              f"Linear4bit {keep * 7}, 남는 키 {(40 - keep) * 11 + 1}",
              S["keep_layers"] == keep and S["depths"] == depths and tuple(S["lora_targets"]) == TARGETS and S["echo_input"] is True
              and per == 524288 and tot == ex["n_trainable"] == n_tr and ex["n_lora"] == keep * 4 and ex["n_linear4bit"] == keep * 7
              and ex["unexpected"] == (40 - keep) * 11 + 1 and ex["num_hidden_layers"] == real["num_hidden_layers"] == 40
              and ex["model_type"] == "qwen3" and ex["hidden_size"] == 5120, ex)


NB = 137473


def u2():
    log("\n== U2 48시간 규칙 (train_h4v18.py의 choose_probe_config·time_estimate, 가짜 값, 풀 D 137,473행)")
    names = ["choose_probe_config", "stage1_n_steps", "time_estimate", "infer_rows_per_s"]
    consts = ("PROBE_CANDIDATES", "PROBE_TIE_ORDER", "PROBE_MAX_GIB", "STAGE2_ROWS_EST", "PREDICT_ROWS_EST")

    def G():
        cfg = dict(stage1_epochs=1, main_budget_h=48.0, stage1_frac=1.0, h4_frac_min=0.5, h4_frac_step=0.05, h5_speed_ratio=1.166,
                   stage2_epochs=2, lora_fold_subset=[0, 1, 2, 3, 4], struct="L27A-Q14")
        return extract(names, consts, g={"CFG": cfg, "ARGS": SimpleNamespace(stage="main"), "ROOT": SM / "no_such_root"})
    g = G()
    check("후보 순서·설정 (모두 checkpointing 켬), 동률 순서 P2 → P3 → P1 → P4, 10.0GiB / 5%",
          g["PROBE_CANDIDATES"] == [("P1", 2, 4, True), ("P2", 4, 2, True), ("P3", 8, 1, True), ("P4", 1, 8, True)]
          and g["PROBE_TIE_ORDER"] == ["P2", "P3", "P1", "P4"] and (g["PROBE_MAX_GIB"], g["PROBE_TIE"]) == (10.0, 0.05))

    def R(sp, mem=(4, 4, 5, 4)):
        return [dict(name=n, batch_size=bs, grad_accum=ac, grad_ckpt=ck, oom=False, peak_gib=mem[i], s_per_step=[99, sp, 99, 99][i])
                for i, (n, bs, ac, ck) in enumerate(g["PROBE_CANDIDATES"])]
    e = g["time_estimate"](dict(name="P2", batch_size=4, grad_accum=2, s_per_step=6.6), NB)
    check("시간 추정: Stage 1 ⌈⌈137,473/4⌉/2⌉ = 17,185스텝, Stage 2 5번 x 540스텝, 예측 9,735행", e["stage1_steps"] == 17185 and e["stage2_runs"] == 5
          and e["stage2_steps"] == 540 and e["predict_rows"] == 9735, {k: e[k] for k in ("stage1_steps", "stage2_runs", "stage2_steps", "predict_rows")})
    for sp, tag in ((6.6, "(a)"), (9.5, "(b)"), (30.0, "(c)")):
        gx = G()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pick, reason = gx["choose_probe_config"](R(sp), NB)
        out = buf.getvalue()
        e1 = gx["time_estimate"](dict(name="P2", batch_size=4, grad_accum=2, s_per_step=sp), NB, frac=1.0)
        room = 48.0 / 1.166 - e1["stage2_h"] - e1["predict_h"]
        fmax = room / e1["stage1_h"]
        want = min(math.floor(fmax / 0.05 + 1e-9) * 0.05, 0.95)
        fr = gx["CFG"]["stage1_frac"]
        if tag == "(a)":
            ok = pick is not None and fr == 1.0 and "BUDGET" not in out and e1["total_h"] * 1.166 <= 48
        elif tag == "(b)":
            ef = gx["time_estimate"](dict(name="P2", batch_size=4, grad_accum=2, s_per_step=sp), NB)
            ok = (pick is not None and abs(fr - round(want, 4)) < 1e-9 and 0.5 <= fr < 1 and f"H4v18 BUDGET {fr}" in out
                  and ef["total_h"] * 1.166 <= 48 and gx["CFG"].get("h5_budget_rule") == "(b)"
                  and gx["time_estimate"](dict(name="P2", batch_size=4, grad_accum=2, s_per_step=sp), NB, frac=fr + 0.05)["total_h"] * 1.166 > 48)
        else:
            ok = pick is None and "(c)" in reason and gx["CFG"].get("h4_probe_fail") == "budget"
        check(f"48시간 규칙 {tag}: {sp} s/스텝 -> frac 1.0 합계 x 1.166 = {e1['total_h'] * 1.166:.2f}시간, 맞는 frac {fmax:.3f} -> frac {fr} / "
              f"{'시작' if pick else '멈춤'}", ok, f"| {reason[:160]} | 출력 {out.strip()[:120]}")
    gx = G()
    pick, reason = gx["choose_probe_config"](R(6.6, mem=(10.5, 11.0, 12.0, 10.2)), NB)
    check("메모리: 후보 모두 10.0GiB 초과 -> 고른 것 없음, h4_probe_fail = memory (25층 분기 조건)", pick is None and gx["CFG"].get("h4_probe_fail") == "memory", reason)


def u3():
    log("\n== U3 풀링 마스크 (train_h4v18.py의 collate·pool_mask_check, echo)")
    g = extract(["collate", "make_batches", "pool_mask_check"], g={"CFG": dict(echo_input=True, pad_id=151643, bos_id=151643)})
    seqs = [np.array([151643, 5, 6, 271, 5, 6], dtype=np.int32), np.array([151643, 9, 271, 9], dtype=np.int32)]
    starts = np.array([4, 3])
    want = torch.tensor([[0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 0, 0]])
    ids, mask, pool = g["collate"](seqs, starts, [0, 1], 151643, torch.device("cpu"))
    ok_chk = g["pool_mask_check"](seqs, starts, sep_len=1)
    check("풀링 마스크: 접두·첫 사본·구분·패딩 0, 두 번째 사본만 1, 패딩 151643, pool_mask_check True",
          torch.equal(pool, want) and ok_chk and bool((ids[mask == 0] == 151643).all()), f"pool {pool.tolist()} | check {ok_chk}")
    check("pool_mask_check가 잘못된 시작(첫 사본 포함)을 잡음", g["pool_mask_check"](seqs, starts - 1, sep_len=1) is False)


def run(work, out, cfg, tag, expect_rc, struct="L27A-Q14"):
    env = dict(os.environ, NTL_BASE_MODEL=str(TINY), NTL_WORK=str(work), NTL_OUT=str(out), NTL_CFG=json.dumps(cfg), CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    lp = SM / f"{tag}.log"
    t = time.time()
    cmd = [PY, "-W", "ignore", str(HERE / "train_h4v18.py"), "--stage", "main", "--struct", struct]
    with open(lp, "w") as f:
        rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    txt = lp.read_text(encoding="utf-8")
    log(f"\n== {tag}: 작업 폴더 {work.relative_to(ROOT)}, 종료 코드 {rc} (기대 {expect_rc}), {time.time() - t:.0f}초, 로그 {lp.relative_to(ROOT)}")
    for line in txt.splitlines():
        if re.match(r"(T\d|H4v18 |\[probe\]|\[stage1|\[stage2|\[H4v18 곡선\]|stage2-|Stage-1만|Stage 1 곡선|Stage 2 fold 0|합친|== H4v18|STAGE1|Stage 1|저장|테스트 로짓|OOF fold|LoRA 층)", line) \
                or "체크포인트" in line or "Traceback" in line or "Error" in line:
            log("   | " + line[:420])
    check(f"{tag} 종료 코드 {expect_rc}", rc == expect_rc)
    if expect_rc == 0:
        check(f"{tag} Traceback 없음", "Traceback" not in txt)
    return txt


def expect_t2(full_lm, keep=KEEP):
    n_tr = 0
    for li in range(keep):
        at = full_lm.model.layers[li].self_attn
        for nm in TARGETS:
            lin = getattr(at, nm)
            n_tr += 16 * lin.in_features + lin.out_features * 16
    n_tr += 8 * (64 * 2) + (64 * 8 * 18 + 18)  # 깊이 8개: LayerNorm 8개, 머리 64 x 8 -> 18
    return dict(model_type="qwen3", hidden_size=64, num_hidden_layers=40, keep=keep, n_linear4bit=0, n_lora=keep * len(TARGETS),
                n_trainable=n_tr, missing=0, unexpected=(40 - keep) * 11 + 1)


def t_all_ok(gj):
    need = {"T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"}
    return need <= set(gj["checks"]) and all(
        gj["checks"][k].get("ok", all(v.get("ok", True) for v in gj["checks"][k].values() if isinstance(v, dict))) for k in need), \
        {k: gj["checks"].get(k, {}).get("ok") for k in sorted(need)}


def curve_line(txt, j):
    m = re.search(rf"^\[H4v18 곡선\] 점 {j}/8 .*멈춤 규칙: (.*)$", txt, re.M)
    return m.group(1) if m else None


def stop_case(cfg, tag, want_reason, want_point=None, mark="DIVERGE"):
    RUN_, OUT_ = SM / f"run_{tag}", SM / f"out_{tag}"
    txt = run(RUN_, OUT_, cfg, tag, 6)
    m = re.search(rf"^== H4v18 {mark} STOP == 사유: (.*?) \| 남은 체크포인트", txt, re.M)
    ok = m is not None and want_reason in m.group(1) and (RUN_ / "H4v18_DIVERGED.json").exists() and not (RUN_ / "ntl_lora_v18h4_stage1.pt").exists() \
        and "== H4v18 FAIL ==" not in txt and "Traceback" not in txt and not (OUT_ / "oof.npz").exists()
    if want_point is not None:
        ok &= (curve_line(txt, want_point) or "").startswith("멈춤") and all((curve_line(txt, j) or "") == "계속" for j in range(1, want_point))
    check(f"{tag}: '{want_reason}'로 {mark} STOP, 종료 코드 6, 표시 파일, Stage 1 가중치·OOF 없음, FAIL 줄 없음", ok, m.group(1) if m else None)
    return RUN_, OUT_, txt


def main():
    if SM.exists():
        shutil.rmtree(SM)  # 이 점검이 만든 폴더만 지움 (out/v18/H4/smoke)
    SM.mkdir(parents=True)
    log(f"== 0. 작은 모델 만들기 | 스레드 {THREADS}")
    full_lm, cfg = make_tiny()
    u1(full_lm)
    u2()
    u3()
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    fake = dict(h5_fake_probe={"P1": 3.0, "P2": 11.0, "P3": 3.0, "P4": 5.0}, h5_fake_s_per_step={"P1": 1.50, "P2": 1.0, "P3": 1.52, "P4": 1.45})
    # 작은 모델의 실제 BA는 0.53보다 훨씬 낮으므로, (e)를 보는 E 경우 밖에서는 62.5% 점 BA를 가짜 0.60으로 둠
    base = dict(force_lora=True, h5_smoke_limit=640, h5_expect=expect_t2(full_lm), h4_fake_val_ba={"5": 0.60}, **fake)

    # A: 끊음
    RUN, OUT = SM / "run_main", SM / "out_main"
    txt = run(RUN, OUT, dict(base, h5_smoke_stop_step=30), "A_cut", 1)
    check("A: 설정 줄 Stage 1 lr 1e-4 (머리 5e-4), warmup int(n x 0.1), Stage 2 lr 5e-5, r 1.166, 48시간, 62.5% 문턱 0.5307",
          re.search(r"^H4v18 설정: Stage 1 lr 0\.0001 \(머리 0\.0005\) \| Stage 1 warmup = max\(1, int\(n_steps x 0\.1\)\) \| Stage 2 lr 5e-05 warmup n_steps // 20 \| 실측 비 r 1\.166 \| 48\.0시간 규칙 .* 62\.5% 점 BA 문턱 0\.5307", txt, re.M) is not None)
    check("A: T1 줄 True", re.search(r"^T1 .* -> True$", txt, re.M) is not None)
    check("A: T2 줄 (Qwen3Model, layer_types 27, 원래 층 40, 남긴 층 27, LoRA 108, 남는 키 144) True, 깊이 8개",
          re.search(r"^T2 백본 config: 몸통 Qwen3Model / layer_types 27개 / model_type qwen3 / hidden 64 / 원래 층 40 / 남긴 층 27 / .*LoRA 층 108 .*남는 키 144 .* -> True$", txt, re.M) is not None
          and "깊이 [2, 4, 6, 8, 12, 16, 20, 27]" in txt, re.search(r"^T2 .*$", txt, re.M).group(0)[:200] if re.search(r"^T2 .*$", txt, re.M) else None)
    m = re.search(r"LoRA 층 108개 \(종류별 (\{.*?\})\)", txt)
    check("A: LoRA 종류별 27개씩 q·k·v·o", m is not None and all(f"'{t}': 27" in m.group(1) for t in TARGETS), m.group(1) if m else None)
    m = re.search(r"^T3 Stage 1 데이터 \(풀 D\): ([\d,]+)행 \(기대 ([\d,]+)\) .*묶음 md5 (\w+) = 16128deebd481d00200e990b8861ff0d (\w+) \| train 본문 같음 0·test 0 \| 대리 행 파일 겹침 (.*?) \| 지금 풀\(고정판 Stage 1\)에도 있는 행 (\d+) -> (\w+)", txt, re.M)
    check("A: T3 137,473행, 묶음 md5 16128de…, train·test 0, 고정판에도 있는 행 97,310", m is not None and m.group(1) == m.group(2) == "137,473"
          and m.group(4) == "True" and m.group(6) == "97310" and m.group(7) == "True", m.groups() if m else None)
    m = re.search(r'^T5 train 2,699행: 사본당 383토큰 넘어 잘린 지문 (\d+)개 \| 첫 토큰 151643 True \| 풀링 마스크에 접두·패딩 없음, 두 번째 사본만 True .*구분 토큰 id \[(\d+)\] \(기록\) -> True$', txt, re.M)
    check("A: T5 train 잘림 0, 첫 토큰 151643, 두 번째 사본만, 구분 토큰 하나", m is not None and m.group(1) == "0", m.groups() if m else None)
    check("A: T5 Stage 1 데이터 줄", re.search(r"^T5 Stage 1 데이터 [\d,]+행: 잘린 지문 \d+개 .* 151643", txt, re.M) is not None)
    pj = json.load(open(RUN / "probe.json"))
    check("A: 탐침이 P3을 고름, 48시간 규칙 (a) frac 1.0", pj["chosen"] == "P3" and pj["batch_size"] == 8 and pj["grad_accum"] == 1
          and pj["stage1_frac"] == 1.0 and pj["h5_budget_rule"] == "(a)" and "H4v18 BUDGET" not in txt, f"{pj['chosen']} {pj['reason'][:200]}")
    ckp = RUN / "ntl_lora_v18h4_stage1_ckpt.pt"
    check("A: 체크포인트 있음·Stage 1 가중치 없음·FAIL 표시", ckp.exists() and not (RUN / "ntl_lora_v18h4_stage1.pt").exists()
          and "== H4v18 FAIL ==" in txt and "시간 예산 도달" in txt)
    ck = torch.load(ckp, map_location="cpu", weights_only=False) if ckp.exists() else None
    pg = ck["optim"]["param_groups"] if ck else []
    check("A: 스텝 30에서 끊김 (⌈640/8⌉ = 80스텝), frac 1.0, 옵티마이저 초기 lr LoRA 1e-4 / 머리·norm 5e-4, EMA 기록 30스텝",
          ck is not None and ck["step"] == 30 and ck["n_steps"] == 80 and ck.get("frac") == 1.0
          and [round(p["initial_lr"], 10) for p in pg] == [1e-4, 5e-4] and sorted(ck.get("ema_trace") or {}) == list(range(1, 31)),
          f"{ck and ck['step']}/{ck and ck['n_steps']} lr {[p.get('initial_lr') for p in pg]} ema {len(ck.get('ema_trace') or {}) if ck else None}")
    if ck:
        lr_now = pg[0]["lr"]
        want = 1e-4 * min(1, 31 / 8) * 0.5 * (1 + math.cos(math.pi * 30 / 80))
        check("A: 저장된 lr = 1e-4 x warmup(8) x cosine(30/80)", abs(lr_now - want) < 1e-12, f"{lr_now:.6e} vs {want:.6e}")
    check("A: T6 줄 (checkpointing True, grad norm > 0, attention > 0, MLP 없음)",
          re.search(r"\[stage1\] T6 .*gradient checkpointing True \| 첫 갱신 LoRA B grad norm [1-9].*attention [1-9].*MLP 없음.* -> True", txt) is not None)
    check("A: 곡선 점 1~3 '계속' 한 줄 (H11 같은 점 값, 학습 EMA 구간 평균)", all((curve_line(txt, j) or "") == "계속" for j in (1, 2, 3))
          and "H11 같은 점 손실 1.9877 / BA 0.3352" in txt and re.search(r"점 2/8 .*학습 EMA 구간 평균 \d\.\d{4} \(10스텝\)", txt) is not None)

    # A0: T3 실패
    txt = run(SM / "run_t3bad", SM / "out_t3bad", dict(base, h4_bundle_md5="0" * 32), "A0_t3_mismatch", 1)
    check("A0: 묶음 md5가 다르면 T3 실패로 탐침·학습 전에 멈춤", re.search(r"^T3 .* -> False", txt, re.M) is not None
          and "T3 실패" in txt and "[probe]" not in txt and not (SM / "run_t3bad/ntl_lora_v18h4_stage1_ckpt.pt").exists() and "== H4v18 FAIL ==" in txt)

    # B: 이어 하기
    txt = run(RUN, OUT, base, "B_resume", 0)
    check("B: 체크포인트에서 이어 하기·탐침 결과 재사용(frac 1.0)·이어 한 시각", "체크포인트에서 이어 하기" in txt and "탐침 결과를 씁니다" in txt
          and "stage1_frac 1.0" in txt and "이어 한 시각" in txt)
    check("B: Stage 1 가중치 저장·체크포인트 남음·MAIN DONE", (RUN / "ntl_lora_v18h4_stage1.pt").exists() and ckp.exists()
          and "Stage 1 체크포인트를 남김" in txt and "== H4v18 MAIN GPU DONE ==" in txt)
    check("B: T4 Stage 1 80/80, warmup 8 (= int(80 x 0.1)) True", re.search(r"^T4 Stage 1 스텝 80/80 .*warmup 8 \(= int\(80 x 0\.1\)\) .* -> True$", txt, re.M) is not None)
    check("B: fold 0~4 학습 행에 그 fold 지문 0개, Stage 2 (smoke 640행 -> 160스텝, warmup 8)",
          all(re.search(rf"\[stage2-fold{k}-s42\] 학습 행 640개 \| fold {k} 행과 겹치는 행 번호 0개 \| fold {k} 지문\(md5\)과 같은 학습 지문 0개 -> True", txt) for k in range(5))
          and len(re.findall(r"^T4 stage2-fold\d-s42: 행 640 \| 스텝 160/160 \(식 160\) \| warmup 8 .* -> True$", txt, re.M)) == 5)
    zs = np.load(RUN / "ntl_lora_v18h4_stage1only_fold0.npz")
    f0 = np.where(v4["fold"] == 0)[0]
    gj = json.load(open(OUT / "h4v18_gpu_main.json"))
    check("B: Stage-1만 fold 0 로짓 (540, 18), rows = fold 0", zs["S1"].shape == (540, 18) and (zs["rows"] == f0).all() and "Stage-1만 fold 0 단독 BA" in txt)
    cv = gj["stage1_curve"]
    check("B: 곡선 8점 스텝 10·20·…·80, 점 8개 모두 '계속', 학습 EMA 구간 평균 8점 (점마다 10스텝, 이어 하기 뒤 점 3도 10스텝)",
          [q["step"] for q in cv] == [10, 20, 30, 40, 50, 60, 70, 80] and all((curve_line(txt, j) or "") == "계속" for j in range(4, 9))
          and all(q.get("train_ema_n") == 10 and q.get("train_ema_mean") is not None for q in cv), [(q["step"], q.get("train_ema_n")) for q in cv])
    zm = np.load(OUT / "oof.npz")
    zh = np.load(H3M_OOF)
    check("B: oof.npz 키·모양·dtype = H3m out/v15/H3/oof.npz", sorted(zm.files) == sorted(zh.files)
          and all(zm[k].shape == zh[k].shape and zm[k].dtype == zh[k].dtype for k in zh.files),
          {k: (zm[k].shape, str(zm[k].dtype), str(zh[k].dtype)) for k in zh.files})
    check("B: ids·y·fold·labels·test_ids = H3m oof.npz, fold = oof_v4, ids·y = oof_v10",
          all((zm[k] == zh[k]).all() for k in ("ids", "y", "fold", "labels", "test_ids")) and (zm["fold"] == v4["fold"]).all()
          and (zm["ids"] == v10["ids"].astype(str)).all() and (zm["y"] == v10["y"]).all())
    tests = [np.load(RUN / f"ntl_lora_v18h4_oof_fold{k}_s42.npz")["test"] for k in range(5)]
    check("B: test = fold 5개 평균, NaN 0", np.allclose(zm["test"], np.mean(tests, axis=0)) and np.isfinite(zm["oof"]).all())
    check("B: fold 0 문턱 줄 (0.6252, 기록만)", re.search(r"^Stage 2 fold 0 BA \d\.\d{4} \| S1 커널 틀 문턱 0\.6252 .*(이상|미만) \(기록만, 판단은 S1\)$", txt, re.M) is not None)
    ok, d = t_all_ok(gj)
    check("B: h4v18_gpu_main.json T1~T8 ok, 이어 한 시각 기록", ok and len(gj["run"].get("resumes", [])) >= 1, d)
    oof_before = zm["oof"].copy()
    txt = run(RUN, OUT, base, "B2_rerun", 0)
    check("B2: 저장된 Stage 1 가중치를 씀, Stage 1·탐침·Stage 2 다시 안 돎, oof 같음",
          "저장된 Stage 1 가중치를 사용합니다" in txt and "체크포인트에서 이어 하기" not in txt and "[probe]" not in txt
          and len(re.findall(r"stage2-fold\d-s42: 저장된 가중치·조각", txt)) == 5 and "== H4v18 MAIN GPU DONE ==" in txt
          and np.array_equal(np.load(OUT / "oof.npz")["oof"], oof_before))
    r = subprocess.run([PY, "-I", "-W", "ignore", str(ROOT / "tools/eval/ntl_eval.py"), "--allow-mismatch", "--cand", f"SM={OUT / 'oof.npz'}:oof",
                        "--mode", "replace", "--slot", "lora", "--no-path"], cwd=str(ROOT), capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
    check("B: ntl_eval.py가 oof.npz를 읽음 (판정 입력 줄)", r.returncode == 0 and "판정 입력" in r.stdout, r.stdout[-200:] + r.stderr[-300:])

    # C (b): 맞는 frac, 끊고 이어 하기. 640행 P3 80스텝: frac 1.0 합계 = 80 s + 5 x 160 s(Stage 2 540스텝 추정) ... 가짜 s/스텝으로 (b)가 되게
    sp_b = None
    for cand in [x / 10 for x in range(10, 4000)]:  # (b)가 되는 가장 작은 s/스텝 찾기 (규칙과 같은 식)
        n1, n2 = 80, 5 * 540
        rps = 3.0 * 8 / cand
        pred = 9735 / rps / 3600
        tot = (cand * n1 + cand * n2) / 3600 + pred
        if tot * 1.166 > 48 and ((48 / 1.166 - cand * n2 / 3600 - pred) / (cand * n1 / 3600)) >= 0.5:
            sp_b = cand
            break
    slow_b = {k: sp_b for k in ("P1", "P2", "P3", "P4")}
    RUNC, OUTC = SM / "run_frac", SM / "out_frac"
    txt = run(RUNC, OUTC, dict(base, h5_fake_s_per_step=slow_b, h5_smoke_stop_step=20), "C1_frac_cut", 1)
    pj = json.load(open(RUNC / "probe.json"))
    fr = pj["stage1_frac"]
    nsf = math.ceil(fr * 80)
    check(f"C1: 'H4v18 BUDGET <frac>' 줄, probe.json stage1_frac {fr} (0.5 ~ 0.95)·규칙 (b), P3 ({sp_b} s/스텝)",
          re.search(rf"^H4v18 BUDGET {fr} \| P3: frac 1\.0의 .*설계 6장 \(b\)", txt, re.M) is not None
          and 0.5 <= fr <= 0.95 and pj["h5_budget_rule"] == "(b)" and pj["chosen"] == "P3", pj.get("reason", "")[:200])
    ck = torch.load(RUNC / "ntl_lora_v18h4_stage1_ckpt.pt", map_location="cpu", weights_only=False)
    check(f"C1: 체크포인트 frac {fr}, n_steps ⌈{fr} x 80⌉ = {nsf}, 스텝 20", ck["frac"] == fr and ck["n_steps"] == nsf and ck["step"] == 20)
    txt = run(RUNC, OUTC, dict(base, h5_fake_s_per_step=slow_b), "C2_frac_resume", 0)
    check("C2: 이어 하기에서 probe.json의 frac을 씀 (NTL_CFG에 frac 없음)", f"체크포인트에서 이어 하기: 20/{nsf}" in txt and f"stage1_frac {fr} (48시간 규칙 (b))" in txt)
    gj = json.load(open(OUTC / "h4v18_gpu_main.json"))
    check(f"C2: 곡선 마지막 점 {nsf}, frac 기록, warmup int({nsf} x 0.1), MAIN DONE", gj["stage1_curve"][-1]["step"] == nsf and len(gj["stage1_curve"]) == 8
          and gj["run"]["stage1"]["frac"] == fr and gj["run"]["stage1"]["n_steps_full"] == 80 and gj["run"]["stage1"]["warmup"] == max(1, int(nsf * 0.1))
          and "== H4v18 MAIN GPU DONE ==" in txt, [q["step"] for q in gj["stage1_curve"]])
    txt = run(SM / "run_slow", SM / "out_slow", dict(base, h5_fake_s_per_step={"P1": 4000, "P2": 4000, "P3": 4000, "P4": 4000}), "C3_too_slow", 1)
    pj = json.load(open(SM / "run_slow/probe.json"))
    check("C3: 0.5로도 48시간 넘음 -> 시작 안 함 (6장 (c)), FAIL, 25층으로 가지 않음", pj["chosen"] is None and "(c)" in pj["reason"]
          and "== H4v18 FAIL ==" in txt and "LAYER25" not in txt and not (SM / "run_slow/ntl_lora_v18h4_stage1_ckpt.pt").exists(), pj["reason"][:200])

    # D: 발산 멈춤
    d_base = dict(base, stage1_ckpt_min=1e-4)
    shape = {"1": 1.8613, "2": 1.9877, "3": 1.4338, "4": 1.3436, "5": 1.2424, "6": 1.1690, "7": 1.1056, "8": 1.0999}  # H11 모양
    txt = run(SM / "run_D0", SM / "out_D0", dict(d_base, h5_fake_val_loss=shape), "D0_h11_shape", 0)
    check("D0: H11 모양(25% 점 한 번 오름)은 멈추지 않음, 8점 모두 '계속', MAIN DONE",
          all((curve_line(txt, j) or "") == "계속" for j in range(1, 9)) and "STOP" not in txt and "== H4v18 MAIN GPU DONE ==" in txt)
    rise = {"1": 2.0, "2": 1.5, "3": 1.4, "4": 1.3, "5": 1.35, "6": 1.4}
    RUN1, OUT1, txt = stop_case(dict(d_base, h5_fake_val_loss=rise, h4_fake_ema={"4": 1.30, "5": 1.35, "6": 1.40}), "D1_two_rises_ema_up",
                                "(b) 검증 손실 두 점 연속 오름", want_point=6)
    ck = torch.load(RUN1 / "ntl_lora_v18h4_stage1_ckpt.pt", map_location="cpu", weights_only=False)
    check("D1: 멈춘 스텝 60은 체크포인트에 없음, 마지막 정상 체크포인트 (50 ≤ 스텝 < 60)", 50 <= ck["step"] < 60, f"체크포인트 스텝 {ck['step']}")
    txt2 = run(RUN1, OUT1, dict(d_base, h5_fake_val_loss=rise), "D1b_rerun", 6)
    check("D1b: 같은 명령을 다시 돌려도 이어 하지 않음 (표시 파일, 학습 없음)", "(앞 실행에서 멈춤, 이어 하지 않음)" in txt2 and "[stage1]" not in txt2
          and "Stage 1 풀 D 파일" not in txt2)
    txt = run(SM / "run_D1x", SM / "out_D1x", dict(d_base, h5_fake_val_loss=dict(rise, **{"7": 1.3, "8": 1.2}),
                                                              h4_fake_ema={"4": 1.30, "5": 1.25, "6": 1.20, "7": 1.15, "8": 1.10}), "D1x_two_rises_ema_down", 0)
    check("D1x: 검증 손실 두 점 연속 오름(점 6)이지만 학습 EMA가 내려가면 기록만 하고 계속, 8점 모두 '계속', MAIN DONE",
          "점 6: 검증 손실은 두 점 연속 오르지만 학습 EMA 구간 평균이 내려가 기록만 하고 계속" in txt and "STOP" not in txt
          and all((curve_line(txt, j) or "") == "계속" for j in range(1, 9)) and "== H4v18 MAIN GPU DONE ==" in txt)
    stop_case(dict(d_base, h5_fake_val_loss={"1": 2.0, "2": float("nan")}), "D3_val_nan", "(a) 검증 손실 nan", want_point=2)
    RUN4, _, txt = stop_case(dict(d_base, h5_fake_nan_micro=[25, 70], stage1_skip_max=0.5), "D4_nan20", "(a') 학습 손실 비정상(NaN·inf) 마이크로 배치 연속 20개")
    ck = torch.load(RUN4 / "ntl_lora_v18h4_stage1_ckpt.pt", map_location="cpu", weights_only=False)
    check("D4: NaN 구간에는 체크포인트를 쓰지 않음 (체크포인트 스텝 ≤ 25)", ck["step"] <= 25 and ck["skipped"] == 0, f"스텝 {ck['step']} 건너뜀 {ck['skipped']}")

    # E: 62.5% 점 BA
    stop_case(dict(d_base, h4_fake_val_ba={"5": 0.50}), "E1_ba_low", "(e) 62.5% 점(5) BA 0.5000 < 0.5307", want_point=5, mark="CURVE")
    txt = run(SM / "run_E0", SM / "out_E0", dict(d_base, h4_fake_val_ba={"5": 0.54}, h5_smoke_stop_step=55), "E0_ba_ok", 1)
    check("E0: 62.5% 점 BA 0.54 ≥ 0.5307 -> 계속 (55스텝에서 smoke 끊음)", (curve_line(txt, 5) or "") == "계속" and "62.5% 문턱 0.5307" in txt
          and "STOP" not in txt and "시간 예산 도달" in txt)

    # L: 25층 분기
    RUNL, OUTL = SM / "run_L27", SM / "out_L"
    txt = run(RUNL, OUTL, dict(base, h4_fake_mem_fail=True), "L1_l27_oom", 8)
    check("L1: 27층 탐침 후보 모두 (가짜) OOM -> '== H4v18 LAYER25 ==', 종료 코드 8, LAYER25.json, FAIL 줄 없음",
          "== H4v18 LAYER25 ==" in txt and (OUTL / "LAYER25.json").exists() and "== H4v18 FAIL ==" not in txt
          and not (RUNL / "ntl_lora_v18h4_stage1_ckpt.pt").exists())
    txt = run(SM / "run_L25", OUTL, dict(base, h4_fake_mem_fail=True, h5_expect=expect_t2(full_lm, 25), h5_smoke_stop_step=10), "L2_l25", 1, struct="L25A-Q14")
    check("L2: --struct L25A-Q14 -> T2 25층(LoRA 100, 남는 키 166, 깊이 끝 25) True, 탐침 통과, Stage 1 시작 (10스텝에서 smoke 끊음)",
          re.search(r"^T2 백본 config: 몸통 Qwen3Model / layer_types 25개 / .*남긴 층 25 / .*LoRA 층 100 .*남는 키 166 .* -> True$", txt, re.M) is not None
          and "깊이 [2, 4, 6, 8, 12, 16, 20, 25]" in txt and "LAYER25" not in txt and (SM / "run_L25/ntl_lora_v18h4_stage1_ckpt.pt").exists()
          and (OUTL / "h4v18_gpu_main_l25.json").exists())

    # W: run_h4v18_gpu.sh 종료 코드 처리 (가짜 PY)
    fake_py = SM / "fake_py.sh"
    wlog = SM / "W_wrapper.log"
    wl25 = SM / "W_LAYER25.json"
    fake_py.write_text('#!/usr/bin/env bash\nst="${@: -1}"\necho "fake struct $st"\n'
                       'if [[ "$st" == L27A-Q14 && -n "$FAKE_L25" ]]; then echo "== H4v18 LAYER25 =="; echo x > "$H4_L25_FILE"; exit 8; fi\n'
                       'if [[ -f "$FAKE_MARK" ]]; then echo "== H4v18 ${FAKE_KIND:-DIVERGE} STOP == 사유: (가짜)"; fi\nexit "$FAKE_RC"\n')
    fake_py.chmod(0o755)
    mark = SM / "fake_mark"

    def wr(rc, with_mark, kind="DIVERGE", l25=False):
        if with_mark:
            mark.write_text("1")
        elif mark.exists():
            mark.unlink()
        if wl25.exists():
            wl25.unlink()
        before = wlog.read_text() if wlog.exists() else ""
        subprocess.run(["bash", str(HERE / "run_h4v18_gpu.sh")], cwd=str(ROOT), env=dict(os.environ, PY=str(fake_py), H4_LOG=str(wlog), FAKE_RC=str(rc),
                       FAKE_MARK=str(mark), FAKE_KIND=kind, FAKE_L25="1" if l25 else "", H4_L25_FILE=str(wl25)), check=False)
        return wlog.read_text()[len(before):]
    a = wr(6, True)
    a2 = wr(6, True, kind="CURVE")
    b = wr(6, False)
    c = wr(1, False)
    l = wr(0, False, l25=True)
    check("W: 6 + DIVERGE/CURVE 줄 -> FAIL 없음 / 6인데 STOP 줄 없음 -> FAIL / 1 -> FAIL",
          "== H4v18 FAIL ==" not in a and "== H4v18 FAIL ==" not in a2 and "종료 코드 6, struct L27A-Q14)" in a
          and "== H4v18 FAIL == (종료 코드 6" in b and "== H4v18 FAIL == (종료 코드 1" in c, repr(a[-160:]))
    check("W: 8 + LAYER25 줄 -> 같은 실행 안에서 L25A-Q14로 다시, 끝 종료 코드 0, FAIL 없음",
          "fake struct L27A-Q14" in l and "25층 분기 (설계 4.2)" in l and "fake struct L25A-Q14" in l and "== H4v18 FAIL ==" not in l
          and "종료 코드 0, struct L25A-Q14)" in l, repr(l[-300:]))
    wl25.write_text("x")
    before = wlog.read_text()
    subprocess.run(["bash", str(HERE / "run_h4v18_gpu.sh")], cwd=str(ROOT), env=dict(os.environ, PY=str(fake_py), H4_LOG=str(wlog), FAKE_RC="0",
                   FAKE_MARK=str(mark), H4_L25_FILE=str(wl25)), check=False)
    l3 = wlog.read_text()[len(before):]
    check("W: LAYER25.json이 있으면 처음부터 25층으로 이어 함", "LAYER25 표시 파일" in l3 and "fake struct L25A-Q14" in l3 and "fake struct L27A-Q14" not in l3, repr(l3[-200:]))

    bad = [n for n, ok in RESULTS if not ok]
    rss = None
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
    except Exception:
        pass
    log(f"\n== 요약: 점검 {len(RESULTS)}개, 실패 {len(bad)}개 {bad} | {(time.time() - T0) / 60:.1f}분 | 하위 실행 최대 RSS {rss and round(rss, 2)}GB")
    log("### H4v18 SMOKE 통과" if not bad else "### H4v18 SMOKE 실패")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print("### H4v18 SMOKE 실패", flush=True)
        sys.exit(1)
