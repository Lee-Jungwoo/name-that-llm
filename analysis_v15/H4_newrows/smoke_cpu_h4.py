"""실험 15-H4 train_h4.py 동작 점검 (CPU, 작은 무작위 Qwen3). 숫자(BA 등)는 의미 없고 코드 경로만 봅니다.
(analysis_v15/H3_qwen8b_l24/smoke_cpu.py 틀을 복사해 H4의 바뀐 경로만 보게 바꿈.)

작은 모델: 실제 config(/home/linux/jw/models/Qwen3-8B-Base/config.json)를 층 4·은닉 64·FFN 128·헤드 4(KV 2)·head_dim 16으로 줄인
무작위 Qwen3ForCausalLM을 save_pretrained로 저장합니다(out/v15/H4/smoke/tiny). 토크나이저는 실제 것을 복사합니다. CPU fp32, 양자화 없음, 앞 3층(깊이 [2]).
가짜 어댑터: 같은 작은 모델에 L18A LoRA·norm·머리를 붙이고 무작위 값(B ≠ 0)을 넣어 H3m 어댑터와 같은 형식(cfg struct L18A, echo True,
lora_pool_mode "full")으로 저장합니다. 가짜 새 행: 실제 새 행에서 라벨마다 60/30행 + 걸러져야 할 행 4개(라벨 밖, train 본문, 고정 풀 본문, train 프롬프트).
산출 폴더는 out/v15/H4/smoke/ 아래라 실제 산출물(out/v15/H4/oof.npz, run_main 등)을 건드리지 않습니다. 입력 파일은 읽기만 합니다.

- U  단위: train_h4.py의 STAGE_CFG·CFG 값(newrows, 13.2·16.0시간, 38,193행, md5, warmup 0.03, T9 값), stage1_warmup(4,775 -> 143),
       h4_budget_estimate(12.5% 점 다시 셈, 16시간 경계), cap_per_label(실제 새 행 3,000 -> 28,027행, 라벨별 min, 순서 유지, 재현),
       norm_sha1(실제 새 행 38,193행 sha1 열과 같음, 2장 라벨별 수)
- G1 새로 시작, T9 기대값을 일부러 틀림 -> "== H4 FAIL ==" (T9), 0% 점은 곡선 파일에 있음, 어댑터 md5·상태 md5 = 가짜 어댑터, T3 걸러내기 1/1/1/1
- G2 새로 시작(T9 기대값 = G1 0% 점), Stage 1을 스텝 30에서 끊음 -> 체크포인트, 12.5% 점 다시 셈 줄(안 넘음), T7, warmup 2
- G3 이어 하기 -> 0% 점 다시 안 셈, Stage 1b 끝(곡선 9점 0·10·…·80), 체크포인트 남음, Stage 2 fold 0~4, oof.npz 키·모양, T1~T9, DONE
- G4 다시 돌림 -> 저장된 Stage 1b 가중치·조각만 씀, oof.npz 같음
- H  예산 초과(main_budget_h 2.0) -> 12.5% 점에서 "== H4 OVER BUDGET ==" 종료 코드 3, 체크포인트(스텝 10) 남음, Stage 1b 가중치 없음
- I  h4_cap_per_label 40 -> T3 행 수 자동(라벨마다 min(수, 40)), stage1_rows.npz 라벨별 수
- J  새 행 md5 틀림 -> FAIL / K1 어댑터 md5 틀림 -> FAIL / K2 어댑터 lora_pool_mode가 "full"이 아님 -> FAIL / L probe.json 없음 -> FAIL
사용: /home/linux/jw/venv-ntl/bin/python analysis_v15/H4_newrows/smoke_cpu_h4.py > analysis_v15/H4_newrows/logs/smoke_cpu_h4.log 2>&1
끝 표시: "### H4 SMOKE 통과" / "### H4 SMOKE 실패"
"""
import ast
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PY = "/home/linux/jw/venv-ntl/bin/python"
REAL = Path("/home/linux/jw/models/Qwen3-8B-Base")
SM = ROOT / "out/v15/H4/smoke"
TINY = SM / "tiny"
KEEP = 3
T0 = time.time()
RESULTS = []
TARGETS_L18A = ("q_proj", "k_proj", "v_proj", "o_proj")
NEW_ROWS = ROOT / "out/v15/H4/h4_new_rows.parquet"
TAG = "v15h4"


def log(*a):
    print(*a, flush=True)


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    log(f"  [{'통과' if ok else '실패'}] {name} {detail}")


def md5_file(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def extract(names, consts=(), g=None):
    """train_h4.py에서 이름이 names인 함수·클래스와 consts에 든 이름을 대입하는 줄만 꺼내 실행합니다."""
    tree = ast.parse((HERE / "train_h4.py").read_text(encoding="utf-8"))
    g = g if g is not None else {}
    for k, v in dict(math=math, np=np, torch=torch, json=json, hashlib=hashlib, nn=nn, F=F, nullcontext=nullcontext).items():
        g.setdefault(k, v)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            exec(compile(ast.Module([node], []), "train_h4.py", "exec"), g)
        if isinstance(node, ast.Assign):
            tg = node.targets[0]
            ids = [t.id for t in tg.elts] if isinstance(tg, ast.Tuple) else [getattr(tg, "id", None)]
            if any(i in consts for i in ids):
                exec(compile(ast.Module([node], []), "train_h4.py", "exec"), g)
    return g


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
    log(f"  작은 모델 저장: {TINY} | 층 {cfg.num_hidden_layers} | 은닉 {cfg.hidden_size} | 어휘 {cfg.vocab_size}")
    return m, cfg


def make_fake_adapter(path, pool_mode="full", seed=7):
    """train_h4.py의 LoRALinear·add_lora·StyleClassifier로 작은 L18A 분류기를 만들고, 학습 파라미터에 무작위 값을 넣어 H3m 어댑터 형식으로 저장."""
    from transformers import AutoConfig, AutoModel
    cfg = dict(lora_r=16, lora_alpha=32, lora_dropout=0.05)
    g = extract(["LoRALinear", "add_lora", "StyleClassifier", "state_md5"], g={"CFG": cfg})
    c3 = AutoConfig.from_pretrained(TINY)
    c3.num_hidden_layers = KEEP
    c3.layer_types = c3.layer_types[:KEEP]
    trunk = AutoModel.from_pretrained(TINY, config=c3, dtype=torch.float32, attn_implementation="sdpa")
    trunk.norm = nn.Identity()
    torch.manual_seed(seed)
    n = g["add_lora"](trunk, TARGETS_L18A)
    model = g["StyleClassifier"](trunk, [2], 18, None)
    tr = {k for k, p in model.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for k, p in model.named_parameters():
            if p.requires_grad:
                p.copy_(torch.randn_like(p) * (0.05 if ".B." in k else 0.2) + (1.0 if k.startswith("norms.") and k.endswith("weight") else 0.0))
    state = {k: v.cpu() for k, v in model.state_dict().items() if k in tr}
    torch.save({"state": state, "cfg": {"struct": "L18A", "echo_input": True, "lora_pool_mode": pool_mode, "lora_file_tag": "v15h3"},
                "labels": None}, path)
    return dict(n_lora=n, n_tensors=len(state), n_params=sum(v.numel() for v in state.values()), md5=md5_file(path), state_md5=g["state_md5"](state))


def make_fake_rows(path):
    """실제 새 행에서 라벨마다 앞 6라벨 60행·나머지 30행(seed 0) + 걸러져야 할 행 4개. 기대 라벨별 수를 돌려줌."""
    g = extract(["norm_sha1"])
    d = pd.read_parquet(NEW_ROWS)
    order = d.model.value_counts().index.tolist()
    parts = []
    for i, lab in enumerate(order):
        parts.append(d[d.model == lab].sample(n=60 if i < 6 else 30, random_state=0))
    s = pd.concat(parts).sort_index()
    rest = d.drop(s.index)
    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
    norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()
    tn = set(train.text.astype(str).map(norm))
    pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model"]).head(2000)
    ptxt = next(t for t in pool.text.astype(str) if norm(t) not in tn)
    extra = [
        dict(model="not-a-label", text=rest.text.iloc[0], prompt_key="pzz1"),                 # 18라벨 밖
        dict(model="claude-opus-5", text=train.text.iloc[0].upper() + " !!!", prompt_key="pzz2"),  # train 정규화 본문 같음
        dict(model="gpt-5.5", text="  " + ptxt.replace(" ", "  ") + ".", prompt_key="pzz3"),   # 고정 풀 정규화 본문 같음
        dict(model="glm-5.3", text=rest.text.iloc[1], prompt_key=str(train.prompt_id.iloc[0])),  # prompt_key = train prompt_id
    ]
    ex = pd.DataFrame([dict(id=f"smoke_{i}", sha1=g["norm_sha1"](e["text"]), origin="smoke", **e) for i, e in enumerate(extra)])
    out = pd.concat([s.iloc[:100], ex.iloc[:2], s.iloc[100:], ex.iloc[2:]], ignore_index=True)[d.columns]
    out.to_parquet(path, index=False)
    exp = {lab: int((s.model == lab).sum()) for lab in order}
    return exp, md5_file(path), len(out)


def u_tests():
    log("\n== U 단위 점검 (train_h4.py에서 꺼냄)")
    g = extract([], consts=("STAGE_CFG",), g={"ARGS": SimpleNamespace(stage="main")})
    sc = g["STAGE_CFG"]
    check("STAGE_CFG main: newrows, Stage 1b 예산 13.2, 승인 16.0, 38,193행, 탐침 안 함, fold 0~4 시드 42, test folds",
          sc["lora_pool_mode"] == "newrows" and sc["stage1_budget_h"] == 13.2 and sc["main_budget_h"] == 16.0 and sc["h3_expect_stage1_rows"] == 38193
          and sc["lora_mem_probe"] is False and sc["lora_stage2_seeds"] == [42] and sc["lora_fold_subset"] == [0, 1, 2, 3, 4] and sc["lora_test"] == "folds", sc)
    g = extract([], consts=("CFG",), g={"ARGS": SimpleNamespace(stage="main", struct="L18A"), "ROOT": ROOT})
    c = g["CFG"]
    check("CFG H4: tag v15h4, 새 행·어댑터·probe md5, warmup 0.03, cap None, T9 0.5630/1.1614 ±0.01, +2.4시간, 라벨별 합 38,193 (17라벨)",
          c["lora_file_tag"] == TAG and c["h4_rows_md5"] == "39fab83b6ee42043ab5fec22001ca586" and c["h4_init_md5"] == "9087ff0e8b1426e67f1b6b1ba90b0a82"
          and c["h4_probe_md5"] == "6f79b94b4a0335446f67f5d786d7ab51" and c["h4_init"] == "out/v15/H3/run_main/ntl_lora_v15h3_stage1.pt"
          and c["h4_init_pool_mode"] == "full" and c["stage1_warmup_frac"] == 0.03 and c["h4_cap_per_label"] is None
          and (c["h4_t9_ba"], c["h4_t9_loss"], c["h4_t9_tol"]) == (0.5630, 1.1614, 0.01) and c["h4_extra_h"] == 2.4
          and sum(c["h4_expect_per_label"].values()) == 38193 and len(c["h4_expect_per_label"]) == 17 and c["h4_expect_w"] == (0.362, 27.74)
          and c["stage1_lr"] == 2e-4 and c["stage1_epochs"] == 1 and c["stage2_lr"] == 5e-5 and c["stage2_epochs"] == 2)
    cfg = dict(stage1_warmup_frac=0.03, h4_extra_h=2.4)
    g = extract(["stage1_warmup", "h4_budget_estimate", "cap_per_label", "norm_sha1", "state_md5"], consts=("LABELS",), g={"CFG": cfg})
    w = g["stage1_warmup"]
    check("stage1_warmup: 4,775 -> 143, 80 -> 2, 10 -> 1, 28,869 -> 866 (Stage 2는 n//20 그대로)", (w(4775), w(80), w(10), w(28869)) == (143, 2, 1, 866),
          (w(4775), w(80), w(10), w(28869)))
    b = g["h4_budget_estimate"]
    check("h4_budget_estimate: 27.2분 -> 6.03시간, 102분 -> 16.0(안 넘음), 103분 -> 16.13(넘음)",
          abs(b(27.2, 0.125) - 6.0267) < 1e-3 and not (b(102, 0.125) > 16.0) and b(103, 0.125) > 16.0, (b(27.2, 0.125), b(102, 0.125), b(103, 0.125)))
    d = pd.read_parquet(NEW_ROWS)
    cp = g["cap_per_label"]
    k1, k2 = cp(d.model.values, 3000, seed=42), cp(d.model.values, 3000, seed=42)
    k3 = cp(d.model.values, 3000, seed=43)
    vc = d.model[k1].value_counts().to_dict()
    want = {lab: min(n_, 3000) for lab, n_ in d.model.value_counts().items()}
    check("cap_per_label 3,000: 38,193 -> 28,027행, 라벨별 min(수, 3,000), 같은 시드 재현, 다른 시드 다름, None이면 모두 남김",
          int(k1.sum()) == 28027 and vc == want and (k1 == k2).all() and not (k1 == k3).all() and cp(d.model.values, None).all(), int(k1.sum()))
    sel = d.index[k1]
    check("cap_per_label: 원래 순서 유지(남긴 행 번호가 오름차순), 3,000 이하 라벨은 전부 남음",
          bool((np.diff(sel) > 0).all()) and all(k1[d.model.values == lab].all() for lab, n_ in want.items() if n_ < 3000))
    sh = d.text.astype(str).map(g["norm_sha1"]).values == d.sha1.values
    check("norm_sha1: 실제 새 행 38,193행 모두 sha1 열과 같음", bool(sh.all()) and len(d) == 38193, int(sh.sum()))
    exp = extract([], consts=("CFG",), g={"ARGS": SimpleNamespace(stage="main", struct="L18A"), "ROOT": ROOT})["CFG"]["h4_expect_per_label"]
    check("설계 2장 라벨별 수 = 실제 새 행 라벨별 수", d.model.value_counts().to_dict() == exp)


def run(work, out, cfg, tag, expect_rc, probe=True):
    work.mkdir(parents=True, exist_ok=True)
    if probe and not (work / "probe.json").exists():  # run_h4_gpu.sh 대신: H3m probe.json과 같은 모양의 가짜 (md5 확인 끔)
        json.dump(dict(chosen="P3", batch_size=8, grad_accum=1, lora_grad_ckpt=True, peak_gib=5.61, stage1_budget_h=37.449, reason="smoke"),
                  open(work / "probe.json", "w"))
    env = dict(os.environ, NTL_BASE_MODEL=str(TINY), NTL_WORK=str(work), NTL_OUT=str(out), NTL_CFG=json.dumps(cfg), CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="8", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    lp = SM / f"{tag}.log"
    t = time.time()
    cmd = [PY, "-W", "ignore", str(HERE / "train_h4.py"), "--stage", "main", "--struct", "L18A"]
    with open(lp, "w") as f:
        rc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    txt = lp.read_text(encoding="utf-8")
    log(f"\n== {tag}: 작업 폴더 {work.relative_to(ROOT)}, 종료 코드 {rc} (기대 {expect_rc}), {time.time() - t:.0f}초, 로그 {lp.relative_to(ROOT)}")
    for line in txt.splitlines():
        if re.match(r"(T\d|\[tok\]|\[stage1|\[stage2|stage2-|Stage 1|fold \d|합친|== H4|STAGE1|저장|테스트 로짓|새 행|이어 시작|외부 가중치|\[H4 예산\]|h4_cap|OOF fold|LoRA 층)", line) \
                or "체크포인트" in line or "Traceback" in line or "Error" in line or "실패" in line:
            log("   | " + line[:420])
    check(f"{tag} 종료 코드 {expect_rc}", rc == expect_rc)
    if expect_rc == 0:
        check(f"{tag} Traceback 없음", "Traceback" not in txt)
    return txt


def expect_t2(full_lm):
    n_tr = 0
    for li in range(KEEP):
        lay = full_lm.model.layers[li]
        for nm in TARGETS_L18A:
            lin = getattr(lay.self_attn, nm)
            n_tr += 16 * lin.in_features + lin.out_features * 16
    n_tr += 1 * (64 * 2) + (64 * 1 * 18 + 18)  # 깊이 [2] 하나: LayerNorm 1개, 머리 64 -> 18
    return dict(model_type="qwen3", hidden_size=64, num_hidden_layers=4, keep=KEEP, n_linear4bit=0, n_lora=KEEP * len(TARGETS_L18A),
                n_trainable=n_tr, missing=0, unexpected=12)


def t_all_ok(gj):
    need = {"T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9"}
    return need <= set(gj["checks"]) and all(
        gj["checks"][k].get("ok", all(v.get("ok", True) for v in gj["checks"][k].values() if isinstance(v, dict))) for k in need), \
        {k: gj["checks"].get(k, {}).get("ok") for k in sorted(need)}


def curve(work):
    p = work / f"ntl_lora_{TAG}_stage1_val.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


def main():
    if SM.exists():
        shutil.rmtree(SM)  # 이 점검이 만든 폴더만 지움 (out/v15/H4/smoke)
    SM.mkdir(parents=True)
    inputs_before = {p: md5_file(p) for p in (NEW_ROWS, ROOT / "out/v15/H3/run_main/ntl_lora_v15h3_stage1.pt", ROOT / "out/v15/H3/run_main/probe.json")}
    log("== 0. 작은 모델·가짜 어댑터·가짜 새 행 만들기")
    full_lm, _ = make_tiny()
    u_tests()
    ad = make_fake_adapter(SM / "fake_h3m_adapter.pt")
    log(f"  가짜 어댑터: LoRA {ad['n_lora']}, 텐서 {ad['n_tensors']}, 파라미터 {ad['n_params']:,}, md5 {ad['md5']}, 상태 md5 {ad['state_md5']}")
    exp_lab, rows_md5, n_rows_file = make_fake_rows(SM / "fake_new_rows.parquet")
    n_keep = sum(exp_lab.values())
    log(f"  가짜 새 행: 파일 {n_rows_file}행 (걸러질 4행 포함), 남을 {n_keep}행, 17라벨, md5 {rows_md5}")
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)

    base = dict(force_lora=True, keep_layers=KEEP, h3_smoke_limit=640, h3_expect=expect_t2(full_lm), h4_rows_path=str(SM / "fake_new_rows.parquet"),
                h4_rows_md5=rows_md5, h4_expect_per_label=exp_lab, h3_expect_stage1_rows=n_keep, h4_expect_dropped=dict(label=1, train=1, pool=1, prompt=1),
                h4_init=str(SM / "fake_h3m_adapter.pt"), h4_init_md5=ad["md5"], h4_probe_md5=None)

    # G1: T9 기대값을 틀리게 -> FAIL, 0% 점은 남음
    W1, O1 = SM / "run_g1", SM / "out_g1"
    txt = run(W1, O1, dict(base, h4_t9_ba=-1.0, h4_t9_loss=-1.0), "G1_t9_wrong", 1)
    check("G1: 외부 가중치 줄", "외부 가중치: 백본" in txt and "revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4" in txt and "우리 H3m Stage 1 어댑터" in txt)
    m = re.search(r"^T3 Stage 1 데이터 \(newrows\): ([\d,]+)행 .*걸러져 빠진 행 (\{.*?\}) .* -> (\w+)", txt, re.M)
    check(f"G1: T3 걸러내기 라벨 밖 1·train 1·고정 풀 1·프롬프트 1, {n_keep}행, 17라벨, 라벨별 수 True", m is not None and m.group(1) == f"{n_keep:,}"
          and m.group(2) == "{'label': 1, 'train': 1, 'pool': 1, 'prompt': 1}" and m.group(3) == "True" and "라벨 17개 (기대 17)" in txt, m.groups() if m else None)
    check("G1: 본문 sha1 일치 줄", f"본문 sha1 일치 {n_rows_file:,}/{n_rows_file:,}" in txt)
    check("G1: 라벨 균형 가중치 평균 1.000 (smoke라 최소·최대는 기록만)", re.search(r"^T3 가중치: .* 평균 1\.000 .* -> True$", txt, re.M) is not None)
    m = re.search(r"어댑터 상태 md5 (\w+) = 모델 상태 md5 (\w+) (\w+)", txt)
    check("G1: 어댑터 md5·저장값 'full'·누락 키 0, 읽은 뒤 모델 상태 md5 = 가짜 어댑터 상태 md5", m is not None and m.group(1) == m.group(2) == ad["state_md5"]
          and m.group(3) == "True" and f"md5 {ad['md5']}" in txt and "lora_pool_mode 'full'" in txt and "누락 키 0" in txt, m.groups() if m else None)
    check("G1: T7 줄 (P3 8 x 1, Stage 1b 예산 13.2 CFG, 복사본 37.449 안 씀) True",
          re.search(r"^T7 probe\.json .*고른 P3 8 x 1 checkpointing True .*Stage 1b 시간 예산 13\.2시간 \(CFG, 복사본 값 37\.449 안 씀\) -> True$", txt, re.M) is not None)
    cv = curve(W1)
    check("G1: T9 실패로 멈춤, 0% 점(step 0, frac 0)은 곡선 파일에 있음, 체크포인트·Stage 1b 가중치 없음",
          "T9 실패" in txt and "== H4 FAIL ==" in txt and len(cv) == 1 and cv[0]["step"] == 0 and cv[0]["frac_point"] == 0
          and not (W1 / f"ntl_lora_{TAG}_stage1_ckpt.pt").exists() and not (W1 / f"ntl_lora_{TAG}_stage1.pt").exists(), [(q["step"], q["frac_point"]) for q in cv])
    gj = json.load(open(O1 / "h4_gpu_main.json"))
    check("G1: h4_gpu_main.json에 T9 False 기록", gj["checks"].get("T9", {}).get("ok") is False, gj["checks"].get("T9", {}).get("checks"))
    ba0, loss0 = cv[0]["val_ba"], cv[0]["val_loss"]

    # G2: T9 = G1 0% 점, 스텝 30에서 끊음
    W, O = SM / "run_main", SM / "out_main"
    good = dict(base, h4_t9_ba=ba0, h4_t9_loss=loss0, h4_t9_tol=1e-4)
    txt = run(W, O, dict(good, h3_smoke_stop_step=30), "G2_cut", 1)
    cv = curve(W)
    check("G2: 0% 점 = G1 0% 점 (같은 어댑터에서 같은 값), T9 True", len(cv) >= 1 and cv[0]["step"] == 0 and cv[0]["val_ba"] == ba0
          and abs(cv[0]["val_loss"] - loss0) < 1e-6 and re.search(r"^T9 이어 시작: .* -> True$", txt, re.M) is not None)
    check("G2: 12.5% 점(스텝 10) 다시 셈 줄, 안 넘음", re.search(r"^\[H4 예산\] 12\.5% 점: Stage 1b 경과 학습 [\d.]+분 \(10스텝.* 예상 합계 [\d.]+시간 \(승인 16\.0시간\) -> 안$", txt, re.M) is not None)
    ckp = W / f"ntl_lora_{TAG}_stage1_ckpt.pt"
    ck = torch.load(ckp, map_location="cpu", weights_only=False) if ckp.exists() else dict(step=-1, n_steps=-1)
    check("G2: 체크포인트 스텝 30/80, 검증 시간 저장, FAIL(예산 도달)", ck["step"] == 30 and ck["n_steps"] == 80 and ck.get("eval_sec", 0) > 0
          and "시간 예산 도달" in txt and "== H4 FAIL ==" in txt, f"{ck['step']}/{ck['n_steps']}")
    check("G2: 곡선 0·10·20·30", [q["step"] for q in cv] == [0, 10, 20, 30], [q["step"] for q in cv])
    check("G2: T6 줄 True", re.search(r"\[stage1\] T6 .*gradient checkpointing True \| 첫 갱신 LoRA B grad norm [1-9].* -> True", txt) is not None)
    gj = json.load(open(O / "h4_gpu_main.json"))
    check("G2: Stage 1 warmup 2 (= max(1, ⌊0.03 x 80⌋)), 12.5% 점 기록", gj["run"]["stage1"]["warmup"] == 2 and gj["run"]["h4_budget"]["over"] is False
          and gj["run"]["h4_budget"]["step"] == 10, (gj["run"]["stage1"]["warmup"], gj["run"].get("h4_budget")))

    # G3: 이어 하기 -> 끝까지
    txt = run(W, O, good, "G3_resume", 0)
    cv = curve(W)
    check("G3: 체크포인트에서 이어 하기, 0% 점 다시 안 셈 (step 0 줄 1개), T9 True(곡선 파일), 이어 한 시각",
          "체크포인트에서 이어 하기: 30/80" in txt and sum(q["step"] == 0 for q in cv) == 1 and re.search(r"^T9 이어 시작: .* -> True$", txt, re.M) is not None
          and "이어 한 시각" in txt)
    check("G3: T4 Stage 1 스텝 80/80 warmup 2 True", re.search(r"^T4 Stage 1 스텝 80/80 .*warmup 2 \(= max\(1, ⌊0\.03 x 80⌋\)\) .* -> True$", txt, re.M) is not None)
    check("G3: 곡선 9점 0·10·…·80, frac_point 0 ~ 1", [q["step"] for q in cv] == [0, 10, 20, 30, 40, 50, 60, 70, 80] and cv[-1]["frac_point"] == 1.0,
          [q["step"] for q in cv])
    s1 = W / f"ntl_lora_{TAG}_stage1.pt"
    st1 = torch.load(s1, map_location="cpu", weights_only=True) if s1.exists() else None
    g = extract(["state_md5"])
    check("G3: Stage 1b 가중치 저장(lora_pool_mode newrows, tag v15h4), 어댑터와 다름(학습됨), 체크포인트 남음",
          st1 is not None and st1["cfg"]["lora_pool_mode"] == "newrows" and st1["cfg"]["lora_file_tag"] == TAG and g["state_md5"](st1["state"]) != ad["state_md5"]
          and ckp.exists() and "Stage 1 체크포인트를 남김" in txt)
    check("G3: fold 0~4 학습 행에 그 fold 지문 0개",
          all(re.search(rf"\[stage2-fold{k}-s42\] 학습 행 640개 \| fold {k} 행과 겹치는 행 번호 0개 \| fold {k} 지문\(md5\)과 같은 학습 지문 0개 -> True", txt)
              for k in range(5)))
    check("G3: Stage 2 T4 fold마다 warmup n//20 (160스텝 -> 8)", len(re.findall(r"^T4 stage2-fold\d-s42: 행 640 \| 스텝 160/160 \(식 160\) \| warmup 8 .* -> True$", txt, re.M)) == 5)
    check("G3: fold 0~4 가중치·조각", all((W / f"ntl_lora_{TAG}_fold{k}_s42.pt").exists() and (W / f"ntl_lora_{TAG}_oof_fold{k}_s42.npz").exists() for k in range(5)))
    zm = np.load(O / "oof.npz")
    check("G3: oof.npz 키·모양", sorted(zm.files) == ["fold", "ids", "labels", "oof", "test", "test_ids", "y"] and zm["oof"].shape == (2699, 18)
          and zm["oof"].dtype == np.float32 and zm["test"].shape == (3, 18) and np.isfinite(zm["oof"]).all(), {k: zm[k].shape for k in zm.files})
    check("G3: fold = oof_v4, ids·y = oof_v10, labels = oof_v4", (zm["fold"] == v4["fold"]).all() and (zm["ids"] == v10["ids"].astype(str)).all()
          and (zm["y"] == v10["y"]).all() and list(zm["labels"]) == list(v4["labels"]))
    tests = [np.load(W / f"ntl_lora_{TAG}_oof_fold{k}_s42.npz")["test"] for k in range(5)]
    check("G3: test = fold 5개 평균", np.allclose(zm["test"], np.mean(tests, axis=0)))
    gj = json.load(open(O / "h4_gpu_main.json"))
    ok, d = t_all_ok(gj)
    check("G3: h4_gpu_main.json T1~T9 ok, 곡선 9점, 이어 한 시각, DONE", ok and len(gj["stage1_curve"]) == 9 and len(gj["run"].get("resumes", [])) >= 1
          and "== H4 MAIN GPU DONE ==" in txt and "Stage 1b 곡선 (fold 0 540행, 0% 점 포함)" in txt, d)
    r = subprocess.run([PY, "-I", "-W", "ignore", str(ROOT / "tools/eval/ntl_eval.py"), "--allow-mismatch", "--cand", f"SM={O / 'oof.npz'}:oof",
                        "--mode", "replace", "--slot", "lora", "--no-path"], cwd=str(ROOT), capture_output=True, text=True)
    check("G3: ntl_eval.py가 oof.npz를 읽음 (판정 입력 줄)", r.returncode == 0 and "판정 입력" in r.stdout, r.stdout[-300:] + r.stderr[-300:])

    # G4: 다시 돌리면 아무것도 다시 학습하지 않음
    oof_before = zm["oof"].copy()
    txt = run(W, O, good, "G4_rerun", 0)
    check("G4: 저장된 Stage 1b 가중치 씀, 새 행·어댑터 안 읽음, Stage 1b·Stage 2 다시 안 돎",
          "저장된 Stage 1b 가중치를 사용합니다" in txt and "체크포인트에서 이어 하기" not in txt and "이어 시작 어댑터 읽음" not in txt and "새 행 파일" not in txt
          and len(re.findall(r"stage2-fold\d-s42: 저장된 가중치·조각", txt)) == 5 and "== H4 MAIN GPU DONE ==" in txt)
    check("G4: oof.npz 같음, 곡선 9점 그대로", np.array_equal(np.load(O / "oof.npz")["oof"], oof_before) and len(curve(W)) == 9)

    # H: 예산 초과
    WH, OH = SM / "run_over", SM / "out_over"
    txt = run(WH, OH, dict(good, main_budget_h=2.0), "H_over_budget", 3)
    ckh = WH / f"ntl_lora_{TAG}_stage1_ckpt.pt"
    ck = torch.load(ckh, map_location="cpu", weights_only=False) if ckh.exists() else dict(step=-1)
    check("H: 12.5% 점에서 넘음 -> OVER BUDGET(종료 코드 3), FAIL 줄 없음, 체크포인트 스텝 10, Stage 1b 가중치 없음, 곡선 0·10",
          "== H4 OVER BUDGET ==" in txt and "== H4 FAIL ==" not in txt and "넘음: 체크포인트를 남기고 멈춤" in txt and ck["step"] == 10
          and not (WH / f"ntl_lora_{TAG}_stage1.pt").exists() and [q["step"] for q in curve(WH)] == [0, 10], ck["step"])
    gj = json.load(open(OH / "h4_gpu_main.json"))
    check("H: h4_gpu_main.json h4_budget over True", gj["run"]["h4_budget"]["over"] is True and gj["run"]["stage1"].get("over_budget") is True)

    # I: cap
    WI, OI = SM / "run_cap", SM / "out_cap"
    cap_cfg = {k: v for k, v in good.items() if k != "h3_expect_stage1_rows"}
    want_cap = {k: min(v, 40) for k, v in exp_lab.items()}
    txt = run(WI, OI, dict(cap_cfg, h4_cap_per_label=40, h3_smoke_stop_step=3), "I_cap", 1)
    m = re.search(r"^T3 Stage 1 데이터 \(newrows\): ([\d,]+)행 \(기대 ([\d,]+)\) .* -> (\w+)", txt, re.M)
    rz = np.load(WI / f"ntl_lora_{TAG}_stage1_rows.npz") if (WI / f"ntl_lora_{TAG}_stage1_rows.npz").exists() else None
    LBL = list(v4["labels"])
    got = {LBL[k]: int(c) for k, c in enumerate(np.bincount(rz["label"], minlength=18)) if c > 0} if rz is not None else None
    check(f"I: cap 40 -> {sum(want_cap.values())}행 (기대 행 수 자동), T3 True, stage1_rows.npz 라벨별 min(수, 40)",
          m is not None and m.group(1) == m.group(2) == f"{sum(want_cap.values()):,}" and m.group(3) == "True" and got == want_cap
          and f"h4_cap_per_label 40: {n_keep:,}행 -> {sum(want_cap.values()):,}행" in txt, m.groups() if m else None)

    # J·K·L: 멈춤
    txt = run(SM / "run_j", SM / "out_j", dict(good, h4_rows_md5="0" * 32), "J_rows_md5", 1)
    check("J: 새 행 md5 틀림 -> T3 실패·FAIL", "T3 실패: 새 행 parquet md5" in txt and "== H4 FAIL ==" in txt)
    txt = run(SM / "run_k1", SM / "out_k1", dict(good, h4_init_md5="0" * 32), "K1_adapter_md5", 1)
    check("K1: 어댑터 md5 틀림 -> T9 실패·FAIL", "T9 실패: 이어 시작 어댑터 md5" in txt and "== H4 FAIL ==" in txt)
    ad2 = make_fake_adapter(SM / "fake_adapter_newrows.pt", pool_mode="newrows")
    txt = run(SM / "run_k2", SM / "out_k2", dict(good, h4_init=str(SM / "fake_adapter_newrows.pt"), h4_init_md5=ad2["md5"]), "K2_adapter_mode", 1)
    check("K2: 어댑터 저장값 lora_pool_mode 'newrows' (기대 'full') -> FAIL", "기대값은 'full'" in txt and "== H4 FAIL ==" in txt)
    txt = run(SM / "run_l", SM / "out_l", good, "L_no_probe", 1, probe=False)
    check("L: probe.json 없음 -> FAIL (탐침 안 돎)", "probe.json이 없습니다" in txt and "== H4 FAIL ==" in txt and "[probe]" not in txt)

    check("입력 파일(새 행·H3m 어댑터·H3m probe.json) md5 그대로", all(md5_file(p) == m_ for p, m_ in inputs_before.items()))
    du = sum(f.stat().st_size for f in SM.rglob("*") if f.is_file()) / 2**20
    log(f"  smoke 폴더 크기 {du:.0f}MiB")
    bad = [n for n, ok in RESULTS if not ok]
    log(f"\n== 요약: 점검 {len(RESULTS)}개, 실패 {len(bad)}개 {bad} | {(time.time() - T0) / 60:.1f}분")
    log("### H4 SMOKE 통과" if not bad else "### H4 SMOKE 실패")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print("### H4 SMOKE 실패", flush=True)
        sys.exit(1)
