"""실험 14-H46 train_h46.py 동작 점검 (CPU, 작은 무작위 Llama). 숫자(BA 등)는 의미 없고 코드 경로만 봅니다.
(analysis_v14/H6_gemma_lora/smoke_cpu.py 틀을 Llama용으로 바꿈.)

작은 모델: 실제 config(/home/linux/jw/models/Llama-3.1-8B/config.json)를 층 4·은닉 64·FFN 128·헤드 4(KV 2)로 줄인 무작위
LlamaForCausalLM을 save_pretrained로 저장합니다(out/v14/H46/smoke/tiny, lm_head 포함). 토크나이저는 실제 것을 복사합니다.
CPU fp32, 양자화 없이 nn.Linear. 앞 3층을 잘라 씁니다(keep = 3 -> 깊이 [2, 4, ..., 24]가 [2]로 자동 축소).
산출 폴더는 out/v14/H46/smoke/(run, out, ...)이라 실제 P0 산출물(out/v14/H46/h46_fold0_logits.npz 등)을 건드리지 않습니다.

- U1 층 자르기: 누락 키 0, 남는 키 = 층 3 9개 + lm_head = 10, 잘린 몸통(norm = Identity) 은닉 상태 깊이 0~3 = 4층 전체 모델의 같은 깊이
- U2 탐침 규칙(train_h46.py의 choose_probe_config·stage1_n_steps·상수를 AST로 꺼내 가짜 값으로): S2 값이면 P3, 5% 안 동률 순서
     P2 → P3 → P1 → P4, 10.0GiB 초과 제외(정확히 10.0은 통과), 모두 OOM이면 멈춤, 예상 Stage 1 > 7.0시간이면 멈춤,
     스텝 수 식(Stage 1 44,984행 -> 5,623, Stage 2 2,159행 2 epoch -> 540, warmup 27)
- U3 풀링 마스크(collate를 AST로 꺼냄): BOS 자리·패딩 0, 지문 토큰 전체 1
- A  P0 1회 (Stage 1을 스텝 30에서 예산 도달처럼 끊음, h46_smoke_stop_step): T1·T2(LoRA 12개)·T3(44,984행, H6 표본 md5 같음)·T5, 탐침(가짜 메모리·s/스텝으로 P3 고름),
     Stage 1 예산에 닿아 체크포인트 저장, "== H46 FAIL ==", 종료 코드 1
- B  P0 2회 (같은 폴더): 체크포인트에서 이어 Stage 1 끝 -> S1 -> Stage 2 fold 0 시드 42 -> 1042 -> h46_fold0_logits.npz 키·모양,
     fold 0 학습 행에 fold 0 지문 0개, 시드별 배치 순서 해시 다름, L_42 != L_1042, h46_gpu.json, "== H46 P0 GPU DONE =="
- C  main: 시드 42 fold 1~4 + 전체 -> 합친 OOF(키·ids·fold = oof_v10·oof_v4, fold 0 = P0 L_42 정확히), "== H46 MAIN GPU DONE =="
- D  h46s: 시드 1042 fold 1~4 -> 합친 OOF (fold 0 = P0 L_1042, test = fold 5개 평균), "== H46S GPU DONE =="
- E  P0, 모든 후보 가짜 OOM -> 탐침 멈춤 -> "== H46 FAIL ==", Stage 1 가중치 없음
사용: /home/linux/jw/venv-ntl/bin/python analysis_v14/H46_llama_l24/smoke_cpu.py > analysis_v14/H46_llama_l24/logs/smoke_cpu.log 2>&1
끝 표시: "### H46 SMOKE 통과" / "### H46 SMOKE 실패"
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

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PY = "/home/linux/jw/venv-ntl/bin/python"
REAL = Path("/home/linux/jw/models/Llama-3.1-8B")
SM = ROOT / "out/v14/H46/smoke"
TINY = SM / "tiny"
RUN, OUT, OOMD, OOMO = SM / "run", SM / "out", SM / "oom", SM / "oom_out"
KEEP = 3
T0 = time.time()
RESULTS = []


def log(*a):
    print(*a, flush=True)


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    log(f"  [{'통과' if ok else '실패'}] {name} {detail}")


def make_tiny():
    from transformers import LlamaConfig, LlamaForCausalLM
    d = json.load(open(REAL / "config.json"))
    d.update(num_hidden_layers=4, hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    d.pop("architectures", None)
    cfg = LlamaConfig(**d)
    torch.manual_seed(0)
    m = LlamaForCausalLM(cfg).eval()
    TINY.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(TINY, safe_serialization=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy2(REAL / f, TINY / f)
    log(f"  작은 모델 저장: {TINY} | 층 {cfg.num_hidden_layers} | 은닉 {cfg.hidden_size} | 어휘 {cfg.vocab_size} | 파일 {sorted(p.name for p in TINY.iterdir())}")
    return m, cfg


def extract(names, consts=()):
    """train_h46.py에서 이름이 names인 함수와 consts에 든 이름을 대입하는 줄만 꺼내 실행합니다."""
    tree = ast.parse((HERE / "train_h46.py").read_text(encoding="utf-8"))
    g = {"math": math, "np": np, "torch": torch, "CFG": {"stage1_epochs": 1}}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), "train_h46.py", "exec"), g)
        if isinstance(node, ast.Assign):
            tg = node.targets[0]
            ids = [t.id for t in tg.elts] if isinstance(tg, ast.Tuple) else [getattr(tg, "id", None)]
            if any(i in consts for i in ids):
                exec(compile(ast.Module([node], []), "train_h46.py", "exec"), g)
    return g


def u1(full_lm, cfg):
    log("\n== U1 층 자르기 (keep = 3)")
    from transformers import AutoConfig, LlamaModel
    c3 = AutoConfig.from_pretrained(TINY)
    c3.num_hidden_layers = KEEP
    trunk, li = LlamaModel.from_pretrained(TINY, config=c3, dtype=torch.float32, attn_implementation="sdpa", output_loading_info=True)
    trunk.norm = torch.nn.Identity()
    un = sorted(li["unexpected_keys"])
    check("누락 키 0, 남는 키 10 (층 3의 9개 + lm_head)", len(li["missing_keys"]) == 0 and len(un) == 10
          and all(k.startswith("lm_head") or ".layers.3." in k or k.startswith("layers.3.") for k in un), un)
    check("남긴 층 3", len(trunk.layers) == KEEP)
    ids = torch.tensor([[128000, 9906, 1917, 13, 578, 4062, 374, 6437]])
    am = torch.ones_like(ids)
    with torch.no_grad():
        ref = full_lm.model(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
        got = trunk.eval()(input_ids=ids, attention_mask=am, output_hidden_states=True, use_cache=False).hidden_states
    mx = [float((ref[d] - got[d]).abs().max()) for d in range(KEEP + 1)]
    check("잘린 몸통 은닉 상태 깊이 0~3 = 4층 전체 모델 (최대 차이 ≤ 1e-5)", len(got) == KEEP + 1 and max(mx) <= 1e-5, f"은닉 상태 {len(got)}개, 최대 차이 {mx}")
    tree = ast.parse((HERE / "train_h46.py").read_text(encoding="utf-8"))
    depths = None
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "depths" and isinstance(node.value, ast.List):
            depths = [e.value for e in node.value.elts]
            break
    check("깊이 기본값 [2, 4, 6, 8, 12, 16, 20, 24], keep 3이면 [2]", depths == [2, 4, 6, 8, 12, 16, 20, 24]
          and [d for d in depths if d <= KEEP] == [2], depths)


def u2():
    log("\n== U2 탐침 규칙·스텝 수 (train_h46.py의 choose_probe_config, 가짜 값)")
    g = extract(["choose_probe_config", "stage1_n_steps"], consts=("PROBE_CANDIDATES", "PROBE_TIE_ORDER", "PROBE_MAX_GIB"))
    check("후보 순서·설정 (모두 checkpointing 켬)", g["PROBE_CANDIDATES"] == [("P1", 2, 4, True), ("P2", 4, 2, True), ("P3", 8, 1, True), ("P4", 1, 8, True)],
          g["PROBE_CANDIDATES"])
    check("동률 순서 P2 → P3 → P1 → P4", g["PROBE_TIE_ORDER"] == ["P2", "P3", "P1", "P4"])
    check("상수 10.0GiB / 5% / 7.0시간", (g["PROBE_MAX_GIB"], g["PROBE_TIE"], g["PROBE_MAX_STAGE1_H"]) == (10.0, 0.05, 7.0))
    choose = g["choose_probe_config"]

    def R(peaks, sps, ooms=()):
        return [dict(name=n, batch_size=bs, grad_accum=ac, grad_ckpt=ck, oom=n in ooms, peak_gib=None if n in ooms else peaks[i],
                     s_per_step=None if n in ooms else sps[i]) for i, (n, bs, ac, ck) in enumerate(g["PROBE_CANDIDATES"])]
    n = 44984
    cases = [
        ("S2 실측 (P1 2.718 / P2 2.116 / P3 1.838 / P4 3.441) -> P3", R([4.06, 4.50, 5.20, 3.96], [2.718, 2.116, 1.838, 3.441]), "P3"),
        ("P2 1.92가 P3 1.838의 5% 안 -> P2", R([4.06, 4.50, 5.20, 3.96], [2.718, 1.92, 1.838, 3.441]), "P2"),
        ("P2 1.93은 5% 밖 -> P3", R([4.06, 4.50, 5.20, 3.96], [2.718, 1.93, 1.838, 3.441]), "P3"),
        ("P1·P3 동률(P2·P4 느림) -> P3", R([4, 4, 5, 4], [1.80, 2.5, 1.82, 3.0]), "P3"),
        ("P1·P4만 동률 -> P1", R([4, 4, 5, 4], [1.80, 2.5, 2.5, 1.81]), "P1"),
        ("P3 10.5GiB 제외 -> P2", R([4.06, 4.50, 10.5, 3.96], [2.718, 2.116, 1.838, 3.441]), "P2"),
        ("P3 정확히 10.0GiB는 통과 -> P3", R([4.06, 4.50, 10.0, 3.96], [2.718, 2.116, 1.838, 3.441]), "P3"),
        ("P2·P3 OOM -> P1", R([4.06, 0, 0, 3.96], [2.718, 0, 0, 3.441], ooms=("P2", "P3")), "P1"),
        ("모두 OOM -> 멈춤", R([0] * 4, [0] * 4, ooms=("P1", "P2", "P3", "P4")), None),
        ("모두 10.0GiB 초과 -> 멈춤", R([10.5, 10.2, 10.1, 11.0], [1, 1, 1, 1]), None),
        ("예상 Stage 1 = 4.49 x 5,623스텝 = 7.01시간 > 7.0 -> 멈춤", R([4, 4, 5, 4], [9, 9, 4.49, 9]), None),
        ("예상 Stage 1 = 4.48 x 5,623스텝 = 6.998시간 -> P3", R([4, 4, 5, 4], [9, 9, 4.48, 9]), "P3"),
    ]
    for name, res, want in cases:
        pick, reason = choose(res, n)
        got = pick["name"] if pick else None
        check(name, got == want, f"-> {got} ({reason})")
    st = g["stage1_n_steps"]
    check("Stage 1 스텝 수: P1 2x4 / P2 4x2 / P3 8x1 / P4 1x8 모두 5,623 = ⌈44,984 / 8⌉", {st(n, bs, ac) for _, bs, ac, _ in g["PROBE_CANDIDATES"]} == {5623}
          and math.ceil(n / 8) == 5623)
    s2 = {2 * math.ceil(math.ceil(2159 / bs) / ac) for _, bs, ac, _ in g["PROBE_CANDIDATES"]}
    check("Stage 2 fold 0 2,159행 2 epoch 스텝 540, warmup 27 (모든 후보)", s2 == {540} and 540 // 20 == 27, s2)


def u3():
    log("\n== U3 풀링 마스크 (train_h46.py의 collate)")
    g = extract(["collate"])
    seqs = [np.array([128000, 5, 6, 7], dtype=np.int32), np.array([128000, 9], dtype=np.int32), np.array([128000, 1, 2, 3, 4, 5], dtype=np.int32)]
    ids, mask, pool = g["collate"](seqs, np.array([1, 1, 1]), [0, 1, 2], 128001, torch.device("cpu"))
    want = torch.tensor([[0, 1, 1, 1, 0, 0], [0, 1, 0, 0, 0, 0], [0, 1, 1, 1, 1, 1]])
    check("풀링 마스크 = attention_mask에서 BOS 자리 0 (패딩 0)", torch.equal(pool, want) and torch.equal(mask.sum(1) - 1, pool.sum(1))
          and bool((ids[mask == 0] == 128001).all()), f"pool {pool.tolist()} | mask 합 {mask.sum(1).tolist()}")


def run(stage, work, out, cfg, tag, expect_rc):
    env = dict(os.environ, NTL_BASE_MODEL=str(TINY), NTL_WORK=str(work), NTL_OUT=str(out), NTL_CFG=json.dumps(cfg), CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="8", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    lp = SM / f"{tag}.log"
    t = time.time()
    with open(lp, "w") as f:
        rc = subprocess.run([PY, "-W", "ignore", str(HERE / "train_h46.py"), "--stage", stage], cwd=str(ROOT), env=env,
                            stdout=f, stderr=subprocess.STDOUT).returncode
    txt = lp.read_text(encoding="utf-8")
    log(f"\n== {tag}: stage {stage}, 작업 폴더 {work.relative_to(ROOT)}, 종료 코드 {rc} (기대 {expect_rc}), {time.time() - t:.0f}초, 로그 {lp.relative_to(ROOT)}")
    for line in txt.splitlines():
        if re.match(r"(T\d|\[probe\]|\[tok\]|\[stage1|\[stage2|stage2-|Stage-1만|fold \d|합친|== H46|체크포인트|STAGE1|Stage 1|저장|탐침|테스트 로짓|Open Pool 파일|시드 |OOF fold|LoRA 층)", line) \
                or "배치 순서 해시" in line or "체크포인트" in line or "Traceback" in line or "Error" in line:
            log("   | " + line[:400])
    check(f"{tag} 종료 코드 {expect_rc}", rc == expect_rc)
    if expect_rc == 0:
        check(f"{tag} Traceback 없음", "Traceback" not in txt)
    return txt


def main():
    for d in (RUN, OUT, OOMD, OOMO):
        if d.exists():
            shutil.rmtree(d)  # 이 점검이 만든 폴더만 지움 (out/v14/H46/smoke 아래)
        d.mkdir(parents=True)
    log("== 0. 작은 모델 만들기")
    full_lm, cfg = make_tiny()
    u1(full_lm, cfg)
    u2()
    u3()

    n_tr = 0
    for li in range(KEEP):
        at = full_lm.model.layers[li].self_attn
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = getattr(at, nm)
            n_tr += 16 * lin.in_features + lin.out_features * 16
    n_tr += 1 * (64 * 2) + (64 * 1 * 18 + 18)  # 깊이 [2] 하나: LayerNorm 1개, 머리 64 -> 18
    expect = dict(model_type="llama", hidden_size=64, num_hidden_layers=4, keep=KEEP, n_linear4bit=0, n_lora=KEEP * 4,
                  n_trainable=n_tr, missing=0, unexpected=10)
    base = dict(force_lora=True, keep_layers=KEEP, h46_expect=expect, h46_smoke_limit=640, stage2_epochs=1, lora_stage1_eval_points=3,
                h46_fake_probe={"P1": 3.0, "P2": 11.0, "P3": 3.0, "P4": 5.0},
                h46_fake_s_per_step={"P1": 1.50, "P2": 1.0, "P3": 1.52, "P4": 1.45})
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
    f0 = np.where(v4["fold"] == 0)[0]

    # A: 예산으로 끊기
    txt = run("p0", RUN, OUT, dict(base, h46_smoke_stop_step=30), "A_p0_cut", 1)
    check("A: T1 줄 True", re.search(r"^T1 .* -> True$", txt, re.M) is not None)
    check("A: T2 줄 (LoRA 층 12, 깊이 [2]) True", re.search(r"^T2 백본 config: model_type llama .* LoRA 층 12 .* -> True$", txt, re.M) is not None
          and "깊이 [2]" in txt)
    m = re.search(r"^T3 Stage 1 데이터 \(sample\): ([\d,]+)행 .* 라벨별 최소 ([\d,]+) / 최대 ([\d,]+) .*같음 (\w+) -> (\w+)", txt, re.M)
    check("A: T3 44,984행, 라벨별 2,496~2,500, H6 표본 md5 같음", m is not None and m.group(1) == "44,984" and m.group(4) == "True" and m.group(5) == "True",
          m.groups() if m else None)
    check("A: T5 train 잘림 0·BOS·풀링 마스크 True", re.search(r"^T5 train 2,699행: BOS 포함 384토큰 넘어 잘린 지문 0개 .* -> True$", txt, re.M) is not None)
    check("A: T5 Stage 1 표본 줄", re.search(r"^T5 Stage 1 표본 [\d,]+행: BOS 포함 384토큰 넘어 잘린 지문 \d+개", txt, re.M) is not None)
    pj = json.load(open(RUN / "probe.json"))
    check("A: 탐침이 P3을 고름 (P2 가짜 11.0GiB 제외, P4 1.45의 5% 안 P1·P3 중 순서상 P3)", pj["chosen"] == "P3" and pj["batch_size"] == 8
          and pj["grad_accum"] == 1 and pj["lora_grad_ckpt"] is True, f"{pj['chosen']} {pj['reason']}")
    ckp = RUN / "ntl_lora_v14h46_stage1_ckpt.pt"
    check("A: 체크포인트 있음·Stage 1 가중치 없음·FAIL 표시", ckp.exists() and not (RUN / "ntl_lora_v14h46_stage1.pt").exists()
          and "== H46 FAIL ==" in txt and "시간 예산 도달" in txt)
    ck = torch.load(ckp, map_location="cpu", weights_only=False) if ckp.exists() else dict(step=-1, n_steps=-1, epoch=-1, bi=-1, batch_size=-1, grad_accum=-1)
    log(f"  체크포인트: step {ck['step']}/{ck['n_steps']}, epoch {ck['epoch']}, bi {ck['bi']}, 배치 {ck['batch_size']} x {ck['grad_accum']}")
    check("A: 스텝 30에서 끊김 (n_steps = ⌈640/8⌉ = 80)", ck["step"] == 30 and ck["n_steps"] == 80, f"{ck['step']}/{ck['n_steps']}")
    check("A: T6 줄 (gradient checkpointing True, grad norm > 0)", re.search(r"\[stage1\] T6 .*gradient checkpointing True \| 첫 갱신 LoRA B grad norm [1-9]", txt) is not None)

    # B: 이어 하기
    txt = run("p0", RUN, OUT, dict(base), "B_p0_resume", 0)
    check("B: 체크포인트에서 이어 하기·탐침 결과 재사용", "체크포인트에서 이어 하기" in txt and "탐침 결과를 씁니다" in txt and "앞 실행 기록을 이어 받음" in txt)
    check("B: Stage 1 가중치 저장·체크포인트 지움·P0 DONE", (RUN / "ntl_lora_v14h46_stage1.pt").exists() and not ckp.exists()
          and "== H46 P0 GPU DONE ==" in txt)
    check("B: T4 Stage 1 줄 True", re.search(r"^T4 Stage 1 스텝 80/80 .* -> True$", txt, re.M) is not None)
    check("B: fold 0 학습 행에 fold 0 지문 0개 (시드 두 번)",
          len(re.findall(r"\[stage2-fold0-s(?:42|1042)\] 학습 행 640개 \| fold 0 행과 겹치는 행 번호 0개 \| fold 0 지문\(md5\)과 같은 학습 지문 0개 -> True", txt)) == 2)
    hs = re.findall(r"\[stage2-fold0-s(\d+)\] 첫 epoch 배치 순서 해시: seed 42 (\w+) / 실행 seed (\d+) (\w+)", txt)
    check("B: 시드 42는 해시 같음, 1042는 다름", len(hs) == 2 and hs[0][0] == "42" and hs[0][1] == hs[0][3] and hs[1][0] == "1042" and hs[1][1] != hs[1][3], hs)
    z = np.load(OUT / "h46_fold0_logits.npz")
    check("B: h46_fold0_logits.npz 키·모양", sorted(z.files) == ["L_1042", "L_42", "S1", "ids", "labels", "rows", "y"]
          and all(z[k].shape == (540, 18) and z[k].dtype == np.float32 for k in ("S1", "L_42", "L_1042")), sorted(z.files))
    check("B: rows = oof_v4 fold 0, ids·y = oof_v10, labels = oof_v4", (z["rows"] == f0).all() and (z["ids"] == v10["ids"].astype(str)[f0]).all()
          and (z["y"] == v10["y"][f0]).all() and list(z["labels"]) == list(v4["labels"]))
    check("B: L_42 != L_1042 != S1, 모두 유한", not np.array_equal(z["L_42"], z["L_1042"]) and not np.array_equal(z["L_42"], z["S1"])
          and all(np.isfinite(z[k]).all() for k in ("S1", "L_42", "L_1042")))
    gj = json.load(open(OUT / "h46_gpu.json"))
    need = {"T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"}
    check("B: h46_gpu.json 점검 T1~T8 모두 있음·ok", need <= set(gj["checks"]) and all(
        gj["checks"][k].get("ok", all(v.get("ok", True) for v in gj["checks"][k].values() if isinstance(v, dict))) for k in need),
          {k: gj["checks"].get(k, {}).get("ok") for k in sorted(need)})
    check("B: h46_gpu.json 시드별 기록 (스텝·warmup·시간·건너뜀·첫 grad norm·해시)", all(
        all(k in gj["run"].get(f"stage2-fold0-s{s}", {}) for k in ("step", "warmup", "minutes", "skipped", "first_grad_norm", "batch_hash", "gpu_peak_gib"))
        for s in (42, 1042)) and gj["run"]["stage1"]["resumed_from"] == ck["step"], {k: gj["run"][k] for k in ("stage1",)})
    check("B: Stage 1 곡선 3점·탐침 기록", len(gj["stage1_curve"]) == 3 and gj["probe"]["chosen"] == "P3", [(q["step"], round(q["val_ba"], 4)) for q in gj["stage1_curve"]])
    check("B: T8 줄 True", re.search(r"^T8 .* -> True$", txt, re.M) is not None)
    check("B: 산출물은 점검 폴더에 씀 (실제 out/v14/H46/h46_fold0_logits.npz 아님)", f"저장: {OUT / 'h46_fold0_logits.npz'}" in txt)

    # C: main
    txt = run("main", RUN, OUT, dict(base), "C_main", 0)
    zm = np.load(OUT / "ntl_lora_v14h46_oof.npz")
    check("C: 합친 OOF 키·모양", sorted(zm.files) == ["fold", "ids", "oof", "test", "test_ids", "y"] and zm["oof"].shape == (2699, 18), sorted(zm.files))
    check("C: fold = oof_v4, ids·y = oof_v10", (zm["fold"] == v4["fold"]).all() and (zm["ids"] == v10["ids"].astype(str)).all() and (zm["y"] == v10["y"]).all())
    check("C: fold 0 = P0 L_42 (정확히)", np.array_equal(zm["oof"][f0], z["L_42"]))
    check("C: fold 1~4 + 전체 가중치 (시드 42), fold 0 다시 학습 안 함", all((RUN / f"ntl_lora_v14h46_fold{k}_s42.pt").exists() for k in (1, 2, 3, 4, "full"))
          and "stage2-fold0" not in txt and "[stage2-foldfull-s42]" in txt and "== H46 MAIN GPU DONE ==" in txt)

    # D: h46s
    txt = run("h46s", RUN, OUT, dict(base), "D_h46s", 0)
    zs = np.load(OUT / "ntl_lora_v14h46s_oof.npz")
    check("D: 키·fold·fold 0 = P0 L_1042·main과 다름", sorted(zs.files) == sorted(zm.files) and (zs["fold"] == v4["fold"]).all()
          and np.array_equal(zs["oof"][f0], z["L_1042"]) and not np.array_equal(zs["oof"], zm["oof"]) and "== H46S GPU DONE ==" in txt)
    check("D: 시드 1042 fold 1~4 가중치, 전체 학습 없음, test = fold 5개 평균", all((RUN / f"ntl_lora_v14h46_fold{k}_s1042.pt").exists() for k in (1, 2, 3, 4))
          and "stage2-foldfull" not in txt and "fold 모델 5개 평균" in txt and zs["test"].shape == zm["test"].shape)

    # E: 모두 OOM
    txt = run("p0", OOMD, OOMO, dict(base, h46_fake_oom=["P1", "P2", "P3", "P4"]), "E_p0_oom", 1)
    pj = json.load(open(OOMD / "probe.json"))
    check("E: 탐침 멈춤·Stage 1 없음·FAIL", pj["chosen"] is None and "[probe] 멈춤" in txt and not (OOMD / "ntl_lora_v14h46_stage1.pt").exists()
          and "== H46 FAIL ==" in txt, pj["reason"])

    bad = [n for n, ok in RESULTS if not ok]
    log(f"\n== 요약: 점검 {len(RESULTS)}개, 실패 {len(bad)}개 {bad} | {(time.time() - T0) / 60:.1f}분")
    log("### H46 SMOKE 통과" if not bad else "### H46 SMOKE 실패")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print("### H46 SMOKE 실패", flush=True)
        sys.exit(1)
