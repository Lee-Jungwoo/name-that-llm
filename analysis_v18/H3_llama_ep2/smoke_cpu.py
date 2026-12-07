"""실험 v18-H3 train_v18h3.py 동작 점검 (CPU, 작은 무작위 Llama). 숫자(BA 등)는 의미 없고 코드 경로만 봅니다 (design.md 7장).
(analysis_v16/H5_llama8b_l24/smoke_cpu.py 틀을 v18-H3용으로 바꿈. 그 파일은 고치지 않음.)

작은 모델: 실제 config(/home/linux/jw/models/Llama-3.1-8B/config.json)를 층 32·은닉 64·FFN 128·헤드 4(KV 2)·head_dim 16으로 줄인 무작위
LlamaForCausalLM을 이 점검 안에서 seed 0으로 새로 만듭니다(out/v18/H3/smoke/tiny, 남의 가중치 아님). 토크나이저는 실제 Llama-3.1-8B 것 복사. CPU fp32.
산출은 모두 out/v18/H3/smoke/ 아래입니다. out/v16/H5/·analysis_v16/H5_llama8b_l24/는 읽기만 합니다(H5 probe.json md5 대조·시간 규칙 한 번).

- H5REF  원본 train_h5.py(읽기만)를 smoke 폴더(out/v18/H3/smoke/h5ref)로 돌려 '작은 H5'의 stage1.pt·곡선·probe.json·oof.npz를 만듦 (v18-H3 입력 꼴 그대로)
- U2     시간 규칙 (train_v18h3.py의 v18_budget·time_estimate를 AST로 꺼냄, 풀 전체 230,950행): H5 실측 3.2738 s/스텝 -> (a) frac 1.0·합계 x 1.161 <= 35,
         3.6 -> (b) 0.75, 5.0 -> (c) 멈춤 / 실제 H5 probe.json(읽기만) md5 ff967347… -> (a)
- A      첫 실행, Stage 1 스텝 4에서 끊음: 설정 줄(lr 5e-5·머리 2.5e-4, warmup int(n x 0.05), seed 43), "[probe] P" 줄 없음, probe.json 사본(md5 대조, 규칙 (a)),
         시작 가중치 = H5REF stage1.pt, 시작 점검이 H5REF 100% 점과 같음, 배치 해시 seed 43 != 42, 체크포인트(스텝 4, 새 AdamW lr 5e-5 / 2.5e-4, warmup 4), FAIL(끊음)
- B      이어 하기: 시작 가중치 다시 안 읽음, Stage 1 80/80 warmup 4, 곡선 8점(H5 같은 점, 학습 구간 평균), Stage 1 끝 점검 계속 -> Stage 2 fold 0~4 ->
         oof.npz 키·모양·dtype = H3m·H5REF oof.npz, H5 단독과 나란히 줄, DONE / B2 다시 돌려도 다시 학습 안 함 / ntl_eval이 oof.npz를 읽음
- E1~E4  시작 전 멈춤: 시작 점검 밖(기대 BA 0.999), 시작 가중치 md5 다름, H5 probe.json md5 다름, H5 곡선에 100% 점 없음 -> Stage 1 스텝 없음
- F      Stage 1 끝 실패 기준: 100% 점 손실 > H5 끝 -> "== V18H3 STAGE1 END STOP ==" 종료 코드 6, Stage 1 가중치 남음, fold 없음 / F2 다시 돌려도 같은 멈춤
- D1     기록만: 50% 전 두 점 연속 오름(학습도 오름), 50% 뒤 두 점 연속 오름이지만 학습 손실 구간 평균은 내림, R1′ 값 기록만 -> 멈추지 않음
- D2     50% 뒤 검증·학습 같이 두 점 연속 오름 -> "== V18H3 DIVERGE STOP ==" (6), 멈춘 자리는 체크포인트에 안 씀, 다시 돌려도 이어 하지 않음
- D3     검증 손실 NaN(점 2, 50% 전이라도) -> 멈춤 / D4 학습 손실 연속 20개 NaN -> 멈춤
- W      run_v18h3_gpu.sh: 종료 코드 6 + DIVERGE·END STOP 줄이면 FAIL 줄 없음, 그 밖은 FAIL / GPU에 계산 프로세스가 있으면 시작 안 함
사용: OMP_NUM_THREADS=4 /home/linux/jw/venv-ntl/bin/python analysis_v18/H3_llama_ep2/smoke_cpu.py > analysis_v18/H3_llama_ep2/logs/smoke_cpu.log 2>&1
끝 표시: "### V18H3 SMOKE 통과" / "### V18H3 SMOKE 실패"
"""
import ast
import contextlib
import hashlib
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

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PY = "/home/linux/jw/venv-ntl/bin/python"
REAL = Path("/home/linux/jw/models/Llama-3.1-8B")
H5_TRAIN = ROOT / "analysis_v16/H5_llama8b_l24/train_h5.py"  # 읽기만 (실행만)
H5_PROBE_REAL = ROOT / "out/v16/H5/run_main/probe.json"  # 읽기만
H3M_OOF = ROOT / "out/v15/H3/oof.npz"
SM = ROOT / "out/v18/H3/smoke"
TINY = SM / "tiny"
H5REF = SM / "h5ref"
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


def md5_file(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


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
    log(f"  작은 모델 저장(seed 0, 새로 만듦): {TINY} | 층 {cfg.num_hidden_layers} | 은닉 {cfg.hidden_size}")
    return m


def expect_t2(full_lm):
    n_tr = 0
    for li in range(KEEP):
        at = full_lm.model.layers[li].self_attn
        for nm in TARGETS:
            lin = getattr(at, nm)
            n_tr += 16 * lin.in_features + lin.out_features * 16
    n_tr += 8 * (64 * 2) + (64 * 8 * 18 + 18)
    return dict(model_type="llama", hidden_size=64, num_hidden_layers=32, keep=KEEP, n_linear4bit=0, n_lora=KEEP * len(TARGETS),
                n_trainable=n_tr, missing=0, unexpected=73)


def extract(names, consts=(), g=None):
    """train_v18h3.py에서 이름이 names인 함수와 consts 대입 줄만 꺼내 실행합니다."""
    tree = ast.parse((HERE / "train_v18h3.py").read_text(encoding="utf-8"))
    g = g if g is not None else {}
    g.setdefault("math", math), g.setdefault("np", np), g.setdefault("json", json)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), "train_v18h3.py", "exec"), g)
        if isinstance(node, ast.Assign):
            tg = node.targets[0]
            ids = [t.id for t in tg.elts] if isinstance(tg, ast.Tuple) else [getattr(tg, "id", None)]
            if any(i in consts for i in ids):
                exec(compile(ast.Module([node], []), "train_v18h3.py", "exec"), g)
    return g


def u2():
    log("\n== U2 시간 규칙 (train_v18h3.py v18_budget·time_estimate, 풀 전체 230,950행, 35시간, r 1.161)")
    from types import SimpleNamespace

    def G():
        cfg = dict(stage1_epochs=1, main_budget_h=35.0, h5_frac_fallback=0.75, h5_speed_ratio=1.161, stage1_frac=1.0,
                   stage2_epochs=2, lora_fold_subset=[0, 1, 2, 3, 4], struct="L24A-Llama")
        return extract(["v18_budget", "time_estimate", "stage1_n_steps", "infer_rows_per_s"], ("STAGE2_ROWS_EST", "PREDICT_ROWS_EST"),
                       g={"CFG": cfg, "ARGS": SimpleNamespace(stage="main"), "ROOT": SM / "no_such_root"})
    nb = 230950
    for sp, want_rule, want_frac in ((3.2738, "(a)", 1.0), (3.6, "(b)", 0.75), (5.0, "(c)", None)):
        g = G()
        res, rule, msg, e = g["v18_budget"](dict(name="P3", batch_size=8, grad_accum=1, s_per_step=sp), nb)
        ok = rule == want_rule and (res is None if want_frac is None else res["stage1_frac"] == want_frac)
        if want_rule == "(a)":
            ok &= e["stage1_steps"] == 28869 and e["predict_rows"] == 540 + 9735 and abs(e["total_h"] * 1.161 - 33.8) < 0.1 \
                and abs(res["stage1_budget_h"] - (35 - e["stage2_h"] - e["predict_h"] - 0.5)) < 1e-3
        if want_rule == "(b)":
            ok &= e["stage1_steps_run"] == 21652
        check(f"시간 규칙 {want_rule}: {sp} s/스텝 -> {msg} -> {res}", ok)
    if H5_PROBE_REAL.exists():
        d = json.load(open(H5_PROBE_REAL))
        m = md5_file(H5_PROBE_REAL)
        g = G()
        res, rule, msg, e = g["v18_budget"](dict(name=d["chosen"], batch_size=d["batch_size"], grad_accum=d["grad_accum"], s_per_step=d["s_per_step"]), nb)
        check(f"실제 H5 probe.json (읽기만) md5 {m} = ff967347…, P3 8 x 1 -> 규칙 {rule}, {msg}, Stage 1 예산 {res and res['stage1_budget_h']}시간",
              m == "ff9673479ce0f1ce21e158755bbd3c8a" and d["chosen"] == "P3" and rule == "(a)" and res["stage1_frac"] == 1.0)


def run(script, work, out, cfg, tag, expect_rc):
    env = dict(os.environ, NTL_BASE_MODEL=str(TINY), NTL_WORK=str(work), NTL_OUT=str(out), NTL_CFG=json.dumps(cfg), CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS=THREADS, MKL_NUM_THREADS=THREADS, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    lp = SM / f"{tag}.log"
    t = time.time()
    with open(lp, "w") as f:
        rc = subprocess.run([PY, "-W", "ignore", str(script), "--stage", "main"], cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    txt = lp.read_text(encoding="utf-8")
    log(f"\n== {tag}: 작업 폴더 {Path(work).relative_to(ROOT)}, 종료 코드 {rc} (기대 {expect_rc}), {time.time() - t:.0f}초, 로그 {lp.relative_to(ROOT)}")
    for line in txt.splitlines():
        if re.match(r"(T\d|V18H3|H5 설정|\[probe\]|\[stage1\] (T6|V18H3|체크|완료|시간)|\[V18H3 곡선\]|\[H5 곡선\]|stage2-fold\d-s42: fold|Stage-1만|합친|== |STAGE1|Stage 1 (곡선|가중치)|탐침 결과)", line) \
                or "Traceback" in line or "Error" in line:
            log("   | " + line[:400])
    check(f"{tag} 종료 코드 {expect_rc}", rc == expect_rc)
    if expect_rc == 0:
        check(f"{tag} Traceback 없음", "Traceback" not in txt)
    return txt


def v18(work, out, cfg, tag, rc):
    return run(HERE / "train_v18h3.py", work, out, cfg, tag, rc)


def curve(txt, j):
    m = re.search(rf"^\[V18H3 곡선\] 점 {j}/8 .*멈춤 규칙: (계속|멈춤 \(.*?\))( \| 기록: (.*))?$", txt, re.M)
    return (m.group(1), m.group(3) or "") if m else (None, None)


def main():
    if SM.exists():
        shutil.rmtree(SM)  # 이 점검이 만든 폴더만 지움 (out/v18/H3/smoke)
    SM.mkdir(parents=True)
    log(f"== 0. 작은 모델 만들기 | 스레드 {THREADS} | train_v18h3.py md5 {md5_file(HERE / 'train_v18h3.py')} | train_h5.py md5 {md5_file(H5_TRAIN)}")
    full_lm = make_tiny()
    u2()
    fake = dict(h5_fake_probe={"P1": 3.0, "P2": 11.0, "P3": 3.0, "P4": 5.0}, h5_fake_s_per_step={"P1": 1.50, "P2": 1.0, "P3": 1.52, "P4": 1.45})
    base_h5 = dict(force_lora=True, h5_smoke_limit=640, h5_expect=expect_t2(full_lm), **fake)

    # H5REF: 원본 train_h5.py로 '작은 H5' (smoke 폴더에만 씀)
    txt = run(H5_TRAIN, H5REF / "run_main", H5REF / "out", base_h5, "H5REF", 0)
    h5st = H5REF / "run_main/ntl_lora_v16h5_stage1.pt"
    pts = [json.loads(l) for l in open(H5REF / "run_main/ntl_lora_v16h5_stage1_val.jsonl")]
    h5end = [d for d in pts if d["step"] == d["n_steps"]][-1]
    check("H5REF: 원본 train_h5.py DONE, stage1.pt·곡선 8점·probe.json·oof.npz 있음", "== H5 MAIN GPU DONE ==" in txt and h5st.exists() and len(pts) == 8
          and (H5REF / "run_main/probe.json").exists() and (H5REF / "out/oof.npz").exists(), f"H5REF 끝 손실 {h5end['val_loss']:.4f} BA {h5end['val_ba']:.4f}")
    rel = lambda p: str(Path(p).relative_to(ROOT))
    pm = md5_file(H5REF / "run_main/probe.json")
    pj_src_before = (H5REF / "run_main/probe.json").read_bytes()
    base = dict(force_lora=True, h5_smoke_limit=640, h5_expect=expect_t2(full_lm), v18_h5_dir=rel(H5REF / "run_main"), v18_probe_md5=pm,
                v18_h5_oof=rel(H5REF / "out/oof.npz"))
    below = {"8": h5end["val_loss"] - 0.01}  # Stage 1 끝 점검 통과용 가짜 100% 점 손실

    # A
    RUN, OUT = SM / "run_main", SM / "out_main"
    txt = v18(RUN, OUT, dict(base, h5_smoke_stop_step=4, v18_init_md5=md5_file(h5st)), "A_cut", 1)
    check("A: 설정 줄 Stage 1 lr 5e-5 (머리 0.00025), warmup int(n x 0.05), 배치 seed 43, 새 AdamW, 탐침 안 함, 35시간 x 1.161, (b) 점 4부터, R1′ 멈춤 False",
          re.search(r"^V18H3 설정: Stage 1 lr 5e-05 \(머리 0\.00025\) \| Stage 1 warmup = max\(1, int\(n_steps x 0\.05\)\) \| Stage 1 배치 seed 43 \| 새 AdamW \| "
                    r"탐침 안 함 \(H5 probe\.json\) \| 시간 규칙 35\.0시간 x 실측 비 1\.161 \| \(b\) 점 4부터 \+ 학습 구간 평균 \| R1′ 멈춤 False", txt, re.M) is not None)
    check("A: T1·T2·T3·T5 True (T3 230,950행, 묶음 md5 58d29eed…)", all(re.search(rf"^{t} .*-> True", txt, re.M) for t in ("T1", "T2", "T3", "T5"))
          and "묶음 md5 58d29eeda2a767fca6fe003c90a3df50 = 58d29eeda2a767fca6fe003c90a3df50 True" in txt)
    check("A: 탐침 안 함 ('[probe] P' 줄 없음), 'V18H3 BUDGET (a)' 줄", "[probe] P" not in txt and re.search(r"^V18H3 BUDGET \(a\) \| 탐침 안 함: .*md5 " + pm, txt, re.M) is not None)
    pj = json.load(open(RUN / "probe.json"))
    check("A: probe.json 사본 = H5 설정 + v18 규칙 (a)·frac 1.0·Stage 1 예산 35 - (Stage 2 + 예측 + 0.5), H5 원본은 그대로",
          pj["chosen"] == "P3" and pj["v18_rule"] == "(a)" and pj["stage1_frac"] == 1.0 and pj["v18_src_md5"] == pm and pj["main_budget_h"] == 35.0
          and abs(pj["stage1_budget_h"] - (35 - pj["v18_estimate"]["stage2_h"] - pj["v18_estimate"]["predict_h"] - 0.5)) < 1e-3
          and (H5REF / "run_main/probe.json").read_bytes() == pj_src_before, {k: pj.get(k) for k in ("v18_rule", "stage1_frac", "stage1_budget_h")})
    m = re.search(r"^V18H3 시작 가중치 (\S+) \(md5 (\w+)\): fold 0 540행 검증 손실 ([\d.]+) \| BA ([\d.]+) \| 기대\(H5 100% 점\) 손실 ([\d.]+) / BA ([\d.]+) ± 0\.02 -> (\w+)", txt, re.M)
    check("A: 시작 가중치 = H5REF stage1.pt (md5 대조), 시작 점검 손실·BA = H5REF 100% 점 (차 < 1e-3) -> True",
          m is not None and m.group(1) == str(h5st) and m.group(2) == md5_file(h5st) and m.group(7) == "True"
          and abs(float(m.group(3)) - h5end["val_loss"]) < 1e-3 and abs(float(m.group(4)) - h5end["val_ba"]) < 1e-3, m.groups() if m else None)
    m = re.search(r"V18H3 배치 순서 해시: H5 seed 42 (\w+) / 이번 seed 43 (\w+) -> 다름 (\w+)", txt)
    check("A: Stage 1 배치 순서 seed 43 해시 != seed 42 해시", m is not None and m.group(1) != m.group(2) and m.group(3) == "True", m.groups() if m else None)
    ckp = RUN / "ntl_lora_v18h3_stage1_ckpt.pt"
    ck = torch.load(ckp, map_location="cpu", weights_only=False) if ckp.exists() else None
    pg = ck["optim"]["param_groups"] if ck else []
    check("A: 체크포인트 스텝 4/80, 새 AdamW 초기 lr 5e-5 / 2.5e-4, v18_iv 저장, FAIL(끊음)", ck is not None and ck["step"] == 4 and ck["n_steps"] == 80
          and [round(p["initial_lr"], 12) for p in pg] == [5e-5, 2.5e-4] and ck.get("v18_iv", {}).get("n", 0) == 4 and "== V18H3 FAIL ==" in txt,
          f"{ck and ck['step']} lr {[p.get('initial_lr') for p in pg]} iv {ck and ck.get('v18_iv')}")
    if ck:
        want = 5e-5 * min(1, 5 / 4) * 0.5 * (1 + math.cos(math.pi * 4 / 80))
        st0 = torch.load(h5st, map_location="cpu", weights_only=True)["state"]
        moved = any(not torch.equal(st0[k], ck["state"][k]) for k in st0)
        check("A: lr = 5e-5 x warmup(int(80 x 0.05) = 4) x cosine(4/80), 가중치가 H5REF에서 움직임, 학습 키 = H5REF 키", abs(pg[0]["lr"] - want) < 1e-15 and moved
              and sorted(st0) == sorted(ck["state"]), f"{pg[0]['lr']:.6e} vs {want:.6e}")
    check("A: GPU 대신 CPU, H3m 곡선 비교 없음", "H3m 같은 점" not in txt)

    # B
    txt = v18(RUN, OUT, dict(base, h5_fake_val_loss=below), "B_resume", 0)
    check("B: 체크포인트에서 이어 하기, 시작 가중치 다시 안 읽음, 복사한 probe.json 씀", "체크포인트에서 이어 하기: 4/80" in txt and "V18H3 시작 가중치" not in txt
          and "V18H3 BUDGET" not in txt and "탐침 결과를 씁니다" in txt)
    check("B: T4 Stage 1 80/80 warmup 4 (= int(80 x 0.05)) True", re.search(r"^T4 Stage 1 스텝 80/80 .*warmup 4 \(= int\(80 x 0\.05\)\) .* -> True$", txt, re.M) is not None)
    cs = [curve(txt, j) for j in range(1, 9)]
    check("B: 곡선 8점 모두 '계속', H5 같은 점 값·학습 구간 평균 찍힘", all(c[0] == "계속" for c in cs) and len(re.findall(r"\| H5 같은 점 손실 [\d.]+ / BA [\d.]+ \| 학습 손실 구간 평균 [\d.]+", txt)) == 8, cs)
    vals = [json.loads(l) for l in open(RUN / "ntl_lora_v18h3_stage1_val.jsonl")]
    check("B: 곡선 파일 8점, 스텝 10·…·80, 학습 구간 개수 (점 1은 4 + 6 = 10, 나머지 10)", [v["step"] for v in vals] == list(range(10, 81, 10))
          and [v["train_iv_n"] for v in vals] == [10] * 8 and all(v["train_iv_mean"] > 0 for v in vals), [v["train_iv_n"] for v in vals])
    check("B: Stage 1 끝 점검 -> Stage 2로 계속, Stage 1 가중치 저장·체크포인트 남음",
          re.search(r"^V18H3 Stage 1 끝 점검: .* vs H5 끝 [\d.]+ .* -> Stage 2로 계속", txt, re.M) is not None and (RUN / "ntl_lora_v18h3_stage1.pt").exists() and ckp.exists())
    check("B: Stage 2 fold 0~4 (640행, 160스텝, warmup 8)", len(re.findall(r"^T4 stage2-fold\d-s42: 행 640 \| 스텝 160/160 \(식 160\) \| warmup 8 .* -> True$", txt, re.M)) == 5)
    zm, zh, z5 = np.load(OUT / "oof.npz"), np.load(H3M_OOF), np.load(H5REF / "out/oof.npz")
    check("B: oof.npz 키·모양·dtype = H3m oof.npz = H5REF oof.npz, ids·y·fold·labels·test_ids 같음",
          sorted(zm.files) == sorted(zh.files) == sorted(z5.files) and all(zm[k].shape == zh[k].shape and zm[k].dtype == zh[k].dtype for k in zh.files)
          and all((zm[k] == z5[k]).all() for k in ("ids", "y", "fold", "labels", "test_ids")) and np.isfinite(zm["oof"]).all())
    check("B: H5 단독과 나란히 줄 (V18H3 단독 vs H5 단독, 1순위 다른 비율, 커널 문턱)", re.search(r"^V18H3 단독 OOF [\d.]+ vs H5 단독 [\d.]+ .*커널 문턱", txt, re.M) is not None)
    gj = json.load(open(OUT / "v18h3_gpu_main.json"))
    ck_ok = {k: gj["checks"].get(k, {}).get("ok") for k in ("T1", "T2", "T3", "T5", "T7", "V18_budget", "V18_init", "V18_end")}
    check("B: v18h3_gpu_main.json 점검 ok (T1·T2·T3·T5·V18_budget·V18_init·V18_end), 배치 seed 43 기록, DONE",
          all(v for k, v in ck_ok.items() if k != "T7") and gj["run"]["stage1"]["batch_seed"] == 43 and gj["run"]["stage1"]["lr"] == 5e-5
          and gj["run"]["stage1"]["warmup"] == 4 and "== V18H3 MAIN GPU DONE ==" in txt, ck_ok)
    oof_before = zm["oof"].copy()
    txt = v18(RUN, OUT, dict(base, h5_fake_val_loss=below), "B2_rerun", 0)
    check("B2: 저장된 Stage 1 가중치 씀, Stage 1·Stage 2 다시 안 돎, 끝 점검 다시 통과, oof 같음",
          "저장된 Stage 1 가중치를 사용합니다" in txt and "체크포인트에서 이어 하기" not in txt and "Stage 2로 계속" in txt
          and len(re.findall(r"stage2-fold\d-s42: 저장된 가중치·조각", txt)) == 5 and np.array_equal(np.load(OUT / "oof.npz")["oof"], oof_before))
    r = subprocess.run([PY, "-I", "-W", "ignore", str(ROOT / "tools/eval/ntl_eval.py"), "--allow-mismatch", "--cand", f"SM={OUT / 'oof.npz'}:oof",
                        "--mode", "replace", "--slot", "lora", "--no-path"], cwd=str(ROOT), capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
    check("B: ntl_eval.py가 oof.npz를 읽음 (판정 입력 줄)", r.returncode == 0 and "판정 입력" in r.stdout, r.stdout[-160:] + r.stderr[-200:])

    # E: 시작 전 멈춤
    def no_steps(t, w):
        return re.search(r"^\[stage1\] \d+/", t, re.M) is None and not (w / "ntl_lora_v18h3_stage1_ckpt.pt").exists()
    w = SM / "run_E1"
    t = v18(w, SM / "out_E1", dict(base, v18_init_expect_override={"loss": 9.0, "ba": 0.999}), "E1_init_off", 1)
    check("E1: 시작 점검 밖 -> '-> False', AssertionError, Stage 1 스텝 없음", re.search(r"^V18H3 시작 가중치 .* -> False", t, re.M) is not None
          and "V18H3 시작 점검 실패" in t and no_steps(t, w))
    w = SM / "run_E2"
    t = v18(w, SM / "out_E2", dict(base, v18_init_md5="0" * 32), "E2_init_md5", 1)
    check("E2: 시작 가중치 md5 다름 -> 멈춤, Stage 1 스텝 없음", "V18H3: 시작 가중치" in t and "!= 000000" in t and no_steps(t, w))
    w = SM / "run_E3"
    t = v18(w, SM / "out_E3", dict(base, v18_probe_md5="0" * 32), "E3_probe_md5", 1)
    check("E3: H5 probe.json md5 다름 -> 멈춤, Stage 1 스텝 없음", "probe.json md5" in t and no_steps(t, w))
    noend = SM / "h5_noend"
    noend.mkdir()
    for f in ("probe.json", "ntl_lora_v16h5_stage1.pt"):
        shutil.copy2(H5REF / "run_main" / f, noend / f)
    (noend / "ntl_lora_v16h5_stage1_val.jsonl").write_text("".join(json.dumps(d) + "\n" for d in pts[:6]))
    w = SM / "run_E4"
    t = v18(w, SM / "out_E4", dict(base, v18_h5_dir=rel(noend)), "E4_h5_not_done", 1)
    check("E4: H5 곡선에 100% 점 없음(H5 미완료) -> 멈춤, Stage 1 스텝 없음", "100% 점이 없습니다" in t and no_steps(t, w))

    # F: Stage 1 끝 실패 기준
    w, o = SM / "run_F", SM / "out_F"
    above = {"8": h5end["val_loss"] + 0.5}
    t = v18(w, o, dict(base, h5_fake_val_loss=above), "F_end_fail", 6)
    check("F: Stage 1 끝 손실 > H5 끝 -> '== V18H3 STAGE1 END STOP ==' (6), Stage 1 가중치 남음, fold·oof 없음, FAIL 줄 없음",
          re.search(r"^== V18H3 STAGE1 END STOP == Stage 1 끝 fold 0 검증 손실 [\d.]+ > H5 끝 ", t, re.M) is not None and (w / "ntl_lora_v18h3_stage1.pt").exists()
          and not list(w.glob("*_fold?_s42*")) and not (o / "oof.npz").exists() and "== V18H3 FAIL ==" not in t and "Traceback" not in t)
    t = v18(w, o, dict(base, h5_fake_val_loss=above), "F2_rerun", 6)
    check("F2: 다시 돌려도 Stage 1 다시 안 돌고 같은 멈춤", "저장된 Stage 1 가중치를 사용합니다" in t and "END STOP" in t and re.search(r"^\[stage1\] \d+/", t, re.M) is None)

    # D: 곡선 규칙
    w = SM / "run_D1"
    t = v18(w, SM / "out_D1", dict(base, h5_smoke_stop_step=75, h5_fake_val_loss={"1": 1.0, "2": 1.1, "3": 1.2, "4": 1.25, "5": 1.3, "6": 1.35, "7": 1.0},
                                   v18_fake_train_iv={"1": 1.0, "2": 1.1, "3": 1.2, "4": 0.9, "5": 0.8, "6": 0.7}), "D1_record_only", 1)
    cs = {j: curve(t, j) for j in range(1, 8)}
    check("D1: 점 3 두 점 연속 오름(학습도 오름) -> 50% 전은 기록만, 점 4~6 오름이지만 학습 구간 평균 내림 -> 기록만, R1′ 값 기록만, 멈추지 않음",
          all(cs[j][0] == "계속" for j in range(1, 8)) and "50% 전은 기록만" in cs[3][1] and all("학습 손실은 오르지 않음" in cs[j][1] for j in (4, 5, 6))
          and "R1′ 50% BA" in cs[4][1] and "기록만)" in cs[4][1] and "DIVERGE" not in t, {j: cs[j][1][:90] for j in (3, 4, 5, 6)})
    w = SM / "run_D2"
    cfg2 = dict(base, stage1_ckpt_min=1e-4, h5_fake_val_loss={"4": 1.0, "5": 1.1, "6": 1.2}, v18_fake_train_iv={"4": 1.0, "5": 1.1, "6": 1.2})  # 체크포인트 거의 매 스텝
    t = v18(w, SM / "out_D2", cfg2, "D2_diverge", 6)
    cs = {j: curve(t, j) for j in range(1, 7)}
    ok = (cs[6][0] or "").startswith("멈춤 ((b) 검증 손실 두 점 연속 오름") and all(cs[j][0] == "계속" for j in range(1, 6)) \
        and re.search(r"^== V18H3 DIVERGE STOP == 사유: \(b\)", t, re.M) is not None and (w / "V18H3_DIVERGED.json").exists() \
        and not (w / "ntl_lora_v18h3_stage1.pt").exists() and "== V18H3 FAIL ==" not in t
    ckd = torch.load(w / "ntl_lora_v18h3_stage1_ckpt.pt", map_location="cpu", weights_only=False) if (w / "ntl_lora_v18h3_stage1_ckpt.pt").exists() else None
    check("D2: 50% 뒤 검증·학습 같이 두 점 연속 오름 -> DIVERGE STOP (6) 점 6, 멈춘 스텝 60은 체크포인트에 없음", ok and ckd is not None and 50 <= ckd["step"] < 60,
          f"{cs[6]} 체크포인트 {ckd and ckd['step']}")
    t = v18(w, SM / "out_D2", cfg2, "D2b_rerun", 6)
    check("D2b: 다시 돌려도 이어 하지 않음", "(앞 실행에서 멈춤, 이어 하지 않음)" in t and re.search(r"^\[stage1\] \d+/", t, re.M) is None)
    t = v18(SM / "run_D3", SM / "out_D3", dict(base, h5_fake_val_loss={"2": float("nan")}), "D3_val_nan", 6)
    check("D3: 점 2(50% 전) 검증 손실 NaN -> (a) 멈춤", re.search(r"^== V18H3 DIVERGE STOP == 사유: \(a\) 검증 손실 nan", t, re.M) is not None)
    t = v18(SM / "run_D4", SM / "out_D4", dict(base, h5_fake_nan_micro=[12, 40], stage1_skip_max=0.5), "D4_nan20", 6)
    check("D4: 학습 손실 연속 20개 NaN -> (a') 멈춤", "== V18H3 DIVERGE STOP == 사유: (a') 학습 손실 비정상(NaN·inf) 마이크로 배치 연속 20개" in t)

    # W: run_v18h3_gpu.sh
    fake_py = SM / "fake_py.sh"
    wlog = SM / "W_wrapper.log"
    fake_py.write_text('#!/usr/bin/env bash\nif [[ -n "$FAKE_LINE" ]]; then echo "$FAKE_LINE"; fi\nexit "$FAKE_RC"\n')
    fake_py.chmod(0o755)

    def wr(rc, line, skip="1"):
        before = wlog.read_text() if wlog.exists() else ""
        subprocess.run(["bash", str(HERE / "run_v18h3_gpu.sh")], cwd=str(ROOT), check=False,
                       env=dict(os.environ, PY=str(fake_py), V18H3_LOG=str(wlog), FAKE_RC=str(rc), FAKE_LINE=line, V18H3_SKIP_GPU_CHECK=skip))
        return wlog.read_text()[len(before):]
    a = wr(6, "== V18H3 DIVERGE STOP == 사유: (가짜)")
    b = wr(6, "== V18H3 STAGE1 END STOP == (가짜)")
    c = wr(6, "")
    d = wr(1, "")
    check("W: 6 + DIVERGE 줄 / 6 + END STOP 줄 -> FAIL 줄 없음, 6인데 표시 줄 없음 -> FAIL, 1 -> FAIL",
          "== V18H3 FAIL ==" not in a and "== V18H3 FAIL ==" not in b and "종료 코드 6)" in a and "== V18H3 FAIL == (종료 코드 6" in c
          and "== V18H3 FAIL == (종료 코드 1" in d, repr(b[-100:]))
    busy = subprocess.run(["/usr/lib/wsl/lib/nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    if busy:
        e = wr(0, "학습이 돌면 안 됨", skip="0")
        check(f"W: GPU에 계산 프로세스({busy.split()[0]} 등, 지금 v16-H5)가 있으면 시작 안 함 (가짜 PY 안 부름)",
              "GPU에 계산 프로세스" in e and "학습이 돌면 안 됨" not in e, repr(e[-160:]))
    else:
        log("  (GPU가 비어 있어 'GPU 사용 중이면 시작 안 함' 점검은 건너뜀)")

    bad = [n for n, ok in RESULTS if not ok]
    rss = None
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
    except Exception:
        pass
    log(f"\n== 요약: 점검 {len(RESULTS)}개, 실패 {len(bad)}개 {bad} | {(time.time() - T0) / 60:.1f}분 | 하위 실행 최대 RSS {rss and round(rss, 2)}GB")
    log("### V18H3 SMOKE 통과" if not bad else "### V18H3 SMOKE 실패")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print("### V18H3 SMOKE 실패", flush=True)
        sys.exit(1)
