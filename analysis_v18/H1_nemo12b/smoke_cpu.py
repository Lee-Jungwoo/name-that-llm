"""실험 v18-H1 CPU smoke (design.md 7장): 실행 사본 train_v18h1_run.py를 작은 무작위 Nemo 꼴 모델로 돌려 바뀐 코드 경로만 봅니다(숫자는 의미 없음).
틀: analysis_v16/H6_family2/smoke_cpu.py. CPU에는 bf16 몸통·autocast가 없습니다(GPU 경로는 VM의 첫 로그 줄로 봄).
작은 모델: MistralConfig(40층, hidden 40, 머리 4 / KV 2, head_dim 8 -> q 출력 32 ≠ hidden 40, 어휘 131,072)를 seed 0 무작위로 새로 만들고(학습된 가중치 아님)
Nemo 공식 index(revision a4477a2f)의 키 -> 조각 배치 그대로 safetensors 5개로 저장합니다(MistralForCausalLM, lm_head 포함 = VM과 같은 남는 키 118).
토크나이저는 공식 Mistral-Nemo-Base-2407(revision a4477a2f) 파일 그대로(md5 확인). Stage 1 = 160행 → 20스텝(warmup 2), 곡선 8점(스텝 3·5·8·10·13·15·18·20).

0a  전체 크기 Nemo(40층 중 27층) meta 모델: LoRA 108개, 학습 파라미터 14,090,258 = 실행 사본 T2 기대값
0b  Kaggle 데이터셋 길: 5번 조각 빼고 trim_index.py로 줄인 index -> load_trunk가 읽고 앞 27층 은닉 상태가 5개 조각 판과 같음
A   처음 실행: 설정 줄 True, T2(mistral, LoRA 108, 남는 키 118), T5(BOS 1, 두 번째 사본만, 잘림 1개), T5b(Nemo id), 탐침 P3·P2(동률 → P3), lr 줄, 스텝 9 STOP(종료 코드 3),
    곡선 점 1~3(가짜 손실·학습 EMA, 점 1 가짜 BA 0.10), 곡선 파일 train_ema 칸. A 뒤 작업 폴더를 D·E 칸으로 복사
P1  탐침 상한 21.0: 가짜 최대 P3 22 / P2 17GiB → P2(4x2), l4_ok true
P2  P3 25 / P2 23GiB, 가짜 전체 39.49GiB → A100 상한 33.57로 P3, l4_ok false
L   P2 폴더에서 가짜 전체 22.03GiB(L4)로 이어 하기 → "== V18H1 L4 NO ==" 종료 코드 1, 이어 하기 안 함
L′  P2 폴더에서 가짜 전체 39.49GiB로 이어 하기 → 이어 하기 3/20, 스텝 5에서 STOP(종료 코드 3)
B   A 이어 하기 → 끝: 점 4에서 검증 손실 한 번 오름(학습 EMA 내려감), Stage 2 fold 0~4, OOF = H3m 키·모양, T9, 참고 줄 H11 값, TRAIN DONE
D1·D1′·D2·D3·E·E′  발산 규칙·R1′ 곡선 출구 (v16-H6 smoke와 같음)
사용: <python> -I smoke_cpu.py <실행 사본 .py> <작업 폴더(새 폴더)> <토크나이저 폴더> <trim_index.py>
"""
import ast, hashlib, json, math, os, re, shutil, subprocess, sys, time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
RUNPY, WORK, TOKD, TRIM = (Path(a).resolve() for a in sys.argv[1:5])
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
PY = sys.executable
ok = True
TAG = "v18h1"


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


# 0. 가짜 저장소 뿌리(H9_ROOT), 작은 40층 Nemo 꼴(5개 조각)
R = WORK / "root"
for rel in ("analysis_v4/oof_v4.npz", "analysis_v10/oof_v10.npz", "data/open-pool/ntl_open_pool.parquet"):
    (R / rel).parent.mkdir(parents=True, exist_ok=True)
    os.symlink(ROOT / rel, R / rel)
RUN = R / "analysis_v18/H1_nemo12b/train_v18h1_run.py"
RUN.parent.mkdir(parents=True, exist_ok=True)
shutil.copy(RUNPY, RUN)

import torch
from torch import nn
from safetensors.torch import save_file
from transformers import MistralConfig, MistralForCausalLM

TOKMD5 = {"tokenizer.json": "88a6e1962e1802221b8644408db43609", "tokenizer_config.json": "148ffb1d2dd29801d6eb8839f9200430",
          "special_tokens_map.json": "e60ae4706e691cf378545ad0bd042f6f", "config.json": "030a052d77d64a50e1cdf1434524dec6",
          "model.safetensors.index.json": "878c9d3e2f7fa2ceab2c40e3d15ff34a", "generation_config.json": "e08f2004e5773745779d7c301cba7f94"}
for n, m in TOKMD5.items():
    assert hashlib.md5((TOKD / n).read_bytes()).hexdigest() == m, f"{TOKD / n} md5가 design.md 2장 기록과 다릅니다."
NEMO_WM = json.loads((TOKD / "model.safetensors.index.json").read_text())["weight_map"]
NEMO_CFG = json.loads((TOKD / "config.json").read_text())

MODEL = WORK / "tiny_nemo_40"
cfg40 = MistralConfig(vocab_size=131072, hidden_size=40, intermediate_size=64, num_hidden_layers=40, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=8, max_position_embeddings=2048, rope_theta=1e6, sliding_window=None, bos_token_id=1, eos_token_id=2,
                      tie_word_embeddings=False, architectures=["MistralForCausalLM"])
torch.manual_seed(0)
full = MistralForCausalLM(cfg40)
sd = {k: v.contiguous() for k, v in full.state_dict().items()}
check("0 작은 모델 키 이름 = Nemo 공식 index 키 이름(363개)", sorted(sd) == sorted(NEMO_WM), (len(sd), len(NEMO_WM), sorted(set(sd) ^ set(NEMO_WM))[:4]))
MODEL.mkdir()
cfg40.save_pretrained(MODEL)
by_file = {}
for k, f in NEMO_WM.items():
    by_file.setdefault(f, {})[k] = sd[k]
for f, part in by_file.items():
    save_file(part, str(MODEL / f), metadata={"format": "pt"})
(MODEL / "model.safetensors.index.json").write_text(json.dumps(dict(metadata=dict(total_size=sum(v.numel() * 4 for v in sd.values())), weight_map=NEMO_WM), indent=2))
for n in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
    shutil.copy(TOKD / n, MODEL / n)
del full

tree = ast.parse(RUN.read_text(encoding="utf-8"))
CFG = dict(keep_layers=27, quant_4bit=False, lora_r=16, lora_alpha=32, lora_dropout=0.05, lora_targets=["q_proj", "k_proj", "v_proj", "o_proj"],
           depths=[2, 4, 6, 8, 12, 16, 20, 27])
g = dict(torch=torch, nn=nn, math=math, time=time, os=os, re=re, CFG=CFG, nullcontext=nullcontext)
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in {"LoRALinear", "add_lora", "StyleClassifier", "load_trunk"}:
        exec(compile(ast.Module([node], []), "train_v18h1_run.py", "exec"), g)
_m = re.search(r'"L27A": dict\(.*?h3_expect=dict\((.*?)\)\),', RUN.read_text(encoding="utf-8"), re.S)  # 실행 사본의 STRUCTS["L27A"]["h3_expect"]
exp_struct = eval("dict(" + _m.group(1) + ")") if _m else None

# 0a. 전체 크기 meta 모델
from transformers import MistralModel
fc = MistralConfig(**{k: v for k, v in NEMO_CFG.items() if k not in ("architectures", "transformers_version", "torch_dtype")})
fc.num_hidden_layers = 27
with torch.device("meta"):
    tm = MistralModel(fc)
    tm.norm = nn.Identity()
    nl = g["add_lora"](tm, tuple(CFG["lora_targets"]))
    ntr_full = sum(p.numel() for p in g["StyleClassifier"](tm, CFG["depths"], 18, None).parameters() if p.requires_grad)
print(f"0a 전체 크기 meta: LoRA {nl} / 학습 파라미터 {ntr_full:,} | 실행 사본 기대 {exp_struct}", flush=True)
check("0a 전체 크기 Nemo 27층: LoRA 108, 학습 파라미터 14,090,258 = 실행 사본 T2 기대값, 남는 키 118",
      nl == 108 and ntr_full == 14090258 and exp_struct is not None and exp_struct["n_trainable"] == ntr_full and exp_struct["n_lora"] == 108
      and exp_struct["unexpected"] == 118 and exp_struct["hidden_size"] == 5120 and exp_struct["num_hidden_layers"] == 40, (nl, ntr_full))
del tm

# 작은 모델 T2 값
trunk, info = g["load_trunk"](str(MODEL), torch.device("cpu"))
trunk.norm = nn.Identity()
n_lora = g["add_lora"](trunk, tuple(CFG["lora_targets"]))
n_tr = sum(p.numel() for p in g["StyleClassifier"](trunk, CFG["depths"], 18, None).parameters() if p.requires_grad)
print(f"작은 모델: {info['model_class']} 남긴 층 {len(trunk.layers)} / LoRA {n_lora} / 학습 파라미터 {n_tr:,} / 누락 {len(info['missing'])} / 남는 키 {len(info['unexpected'])} "
      f"(예 {info['unexpected'][:2]})", flush=True)
check("0 작은 모델 MistralModel 27층, LoRA 108, 누락 0, 남는 키 118 = 층 27~39 x 9 + lm_head (VM과 같음)",
      info["model_class"] == "MistralModel" and len(trunk.layers) == 27 and n_lora == 108 and len(info["missing"]) == 0 and len(info["unexpected"]) == 118,
      (len(info["missing"]), len(info["unexpected"])))
del trunk

# 0b. Kaggle 데이터셋 길: 5번 조각 빼고 index 줄임
MK = WORK / "tiny_nemo_kaggle"
MK.mkdir()
for p in MODEL.iterdir():
    if p.name != "model-00005-of-00005.safetensors":
        shutil.copy(p, MK / p.name)
tr = subprocess.run([PY, "-I", str(TRIM), str(MK), "27"], capture_output=True, text=True)
print("   ", tr.stdout.strip()[-300:], tr.stderr.strip()[-300:])
ta, ia = g["load_trunk"](str(MODEL), torch.device("cpu"))
tb, ib = g["load_trunk"](str(MK), torch.device("cpu"))
x = torch.randint(3, 131072, (2, 17))
with torch.no_grad():
    ha = ta(input_ids=x, output_hidden_states=True).hidden_states
    hb = tb(input_ids=x, output_hidden_states=True).hidden_states
same = len(ha) == len(hb) == 28 and all(torch.equal(a, b) for a, b in zip(ha[:27], hb[:27]))
print(f"0b 줄인 index: 누락 {ib['missing']} / 남는 키 {len(ib['unexpected'])} | 은닉 상태 {len(hb)}개, 앞 27개 같음 {same}", flush=True)
check("0b Kaggle 길(5번 조각 없음 + 줄인 index): 읽힘, 누락 ⊆ {norm.weight}, 앞 27층 은닉 상태 같음",
      tr.returncode == 0 and "안 쓰는 조각 ['model-00005-of-00005.safetensors']" in tr.stdout and set(ib["missing"]) <= {"norm.weight"} and same,
      (ib["missing"], len(ib["unexpected"])))
del ta, tb
if os.environ.get("V18H1_SMOKE_PRE_ONLY") == "1":  # 0·0a·0b만 (직접 돌리는 짧은 점검)
    print(f"### V18H1 SMOKE PRE {'통과' if ok else '실패'} | {(time.time() - T0) / 60:.1f}분", flush=True)
    sys.exit(0 if ok else 1)

EXPECT_T2 = dict(model_type="mistral", hidden_size=40, num_hidden_layers=40, keep=27, n_linear4bit=0, n_lora=108, n_trainable=n_tr, missing=0, unexpected=118)
FAKE = dict(h3_fake_probe={"P3": 1.0, "P2": 1.0}, h3_fake_s_per_step={"P3": 1.00, "P2": 1.03})
DESC = {"1": 2.0, "2": 1.9, "3": 1.8}
TE = {"1": 3.0, "2": 2.9, "3": 2.8}
BA1 = {"1": 0.10}


def env_for(d, cfg_extra=None, **env):
    cfg = dict(force_lora=True, h3_smoke_limit=160, h3_expect=EXPECT_T2, **FAKE)
    cfg.update(cfg_extra or {})
    e = dict(os.environ, H9_ROOT=str(R), NTL_INPUT=str(ROOT / "data"), NTL_WORK=str(d), NTL_OUT=str(d), NTL_BASE_MODEL=str(MODEL),
             NTL_CFG=json.dumps(cfg), H9_VM_START=str(time.time()), PYTHONUNBUFFERED="1")
    e.update({k: str(v) for k, v in env.items()})
    return e


def run(tag, d, cfg_extra=None, **env):
    log = WORK / f"{tag}.log"
    t = time.time()
    rc = subprocess.run([PY, "-I", "-W", "ignore", str(RUN), "--stage", "main", "--struct", "L27A"], env=env_for(d, cfg_extra, **env), cwd=str(WORK),
                        stdout=open(log, "w"), stderr=subprocess.STDOUT).returncode
    txt = log.read_text(encoding="utf-8")
    print(f"--- {tag}: 종료 코드 {rc}, {(time.time() - t) / 60:.1f}분, 로그 {log}", flush=True)
    for l in txt.splitlines():
        if re.match(r"(== V18H1|V18H1 |H9 |T[0-9] |T5b |T9|LoRA 층|\[tok\] |\[probe\] (고른|Stage 1 데이터|P[23] )|\[stage1\] (체크포인트|H9|T6|시간 예산|완료|V18H1)|\[stage1-val\]|"
                    r"탐침 결과를|stage2-fold\d-s\d+: (fold|저장된)|합친 OOF|Traceback|AssertionError|.*Error:)", l):
            print("   ", l[:300])
    return rc, txt


def val_pts(d):
    p = d / f"ntl_lora_{TAG}_stage1_val.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else []


# A
DA = WORK / "wA"
DA.mkdir()
rc, txtA = run("A_first_stop9", DA, dict(h3_smoke_stop_step=9, v18h1_smoke_fake_val_loss=DESC, v18h1_smoke_fake_train_ema=TE, v18h1_smoke_fake_val_ba=BA1))
check("A V18H1 설정 줄 True (27층·깊이 8개(27)·lr 1e-4·warmup 0.1·1 epoch·8점·P3/P2·예산 10h·mistral·BOS 1·패딩 2)",
      re.search(r"^V18H1 설정 .*'keep': 27.*'depths': \[2, 4, 6, 8, 12, 16, 20, 27\].*'probe': \['P3', 'P2'\], 'budget': 10\.0, 'model_type': 'mistral', 'bos': 1, 'pad': 2\} -> True",
                txtA, re.M) is not None)
check("A T2 Linear4bit 0, LoRA 108, 학습 파라미터 = 작은 모델 식, 남는 키 118, mistral",
      re.search(rf"^T2 .*몸통 MistralModel .*model_type mistral .*원래 층 40 / 남긴 층 27 / Linear4bit 0 / LoRA 층 108 / 학습 파라미터 {n_tr:,} / 누락 키 0 / 남는 키 118 .*-> True", txtA, re.M) is not None)
check("A T5b Nemo 토크나이저 id(BOS <s>, 패딩 </s>, '\\n\\n' = [1267], Hello world = [22177, 4304], 어휘 131,072) True",
      re.search(r"^T5b Nemo 토크나이저 .*-> True", txtA, re.M) is not None)
check("A T5 BOS 1 첫 토큰·두 번째 사본만·train 잘림 1개(≤ 1%) True",
      re.search(r"^T5 train 2,699행: 사본당 383토큰 넘어 잘린 지문 1개 \| 첫 토큰 1 True .*두 번째 사본만 True .*-> True", txtA, re.M) is not None)
check("A echo 구분 [1267]", "echo True 구분 [1267]" in txtA)
check("A T3 230,950행", "T3 Stage 1 데이터 (full): 230,950행 (기대 230,950)" in txtA)
check("A 탐침 후보 P3·P2, 5% 안 동률 → P3, l4_ok true", "후보 ['P3', 'P2']" in txtA and re.search(r"\[probe\] 고른 설정: P3 ", txtA) is not None
      and json.load(open(DA / "probe.json")).get("l4_ok") is True and json.load(open(DA / "probe.json"))["l4_cap_gib"] == 21.0)
lr1 = re.search(r"\[stage1\] V18H1 lr 갱신 1/20: 몸통 ([\d.e+-]+) / 머리 ([\d.e+-]+) \(lr 0.0001, warmup 2스텝 = 10.0%\)", txtA)
check("A lr 일정: 갱신 1 = 1e-4 x (1/2) = 5e-5, 머리 x5", lr1 is not None and abs(float(lr1.group(1)) - 5e-5) < 1e-9 and abs(float(lr1.group(2)) - 2.5e-4) < 1e-9,
      lr1.groups() if lr1 else None)
ck = torch.load(DA / f"ntl_lora_{TAG}_stage1_ckpt.pt", map_location="cpu", weights_only=False)
check("A 스텝 9에서 STOP(종료 코드 3), 체크포인트 스텝 9·n_steps 20", rc == 3 and "== V18H1 STOP == Stage 1 체크포인트 저장 뒤 멈춤 (9/20스텝)" in txtA
      and ck["step"] == 9 and ck["n_steps"] == 20, (ck["step"], ck["n_steps"]))
pA = val_pts(DA)
check("A 곡선 점 = 스텝 3·5·8, '계속', 곡선 파일 train_ema_mean = 가짜 값, 점 1 BA 0.10",
      [d["step"] for d in pA] == [3, 5, 8] and [d["train_ema_mean"] for d in pA] == [3.0, 2.9, 2.8] and pA[0]["val_ba"] == 0.10
      and all(d["train_ema_n"] >= 1 for d in pA) and len(re.findall(r"^V18H1 곡선 점 \d/8 .*-> 계속", txtA, re.M)) == 3, [(d["step"], d["train_ema_mean"], d["train_ema_n"]) for d in pA])
for t in ("D1", "D1p", "D2", "D3", "E", "Ep"):
    shutil.copytree(DA, WORK / f"w{t}")

# P1·P2·L·L′ (탐침 상한 21.0GiB, l4_ok)
DP1, DP2 = WORK / "wP1", WORK / "wP2"
DP1.mkdir()
DP2.mkdir()
rc, txt = run("P1_cap21_p2", DP1, dict(h3_smoke_stop_step=3, h3_fake_probe={"P3": 22.0, "P2": 17.0}, h3_fake_s_per_step={"P3": 1.0, "P2": 1.3}))
pj = json.load(open(DP1 / "probe.json"))
check("P1 P3 22 > 21.0 → P2(4x2), l4_ok true, 스텝 3 STOP", rc == 3 and pj["chosen"] == "P2" and pj["batch_size"] == 4 and pj["grad_accum"] == 2
      and pj["l4_ok"] is True and pj["cap_used_gib"] == 21.0 and re.search(r"\[probe\] 고른 설정: P2 ", txt) is not None, (rc, pj.get("chosen"), pj.get("l4_ok")))
rc, txt = run("P2_a100cap_p3", DP2, dict(h3_smoke_stop_step=3, h3_fake_probe={"P3": 25.0, "P2": 23.0}, h3_fake_s_per_step={"P3": 1.0, "P2": 1.3},
                                          v18h1_smoke_total_gib=39.49))
pj = json.load(open(DP2 / "probe.json"))
check("P2 둘 다 > 21.0, 전체 39.49 → A100 상한 33.57로 P3, l4_ok false, 스텝 3 STOP", rc == 3 and pj["chosen"] == "P3" and pj["l4_ok"] is False
      and pj["cap_used_gib"] == 33.57 and "V18H1 탐침: 21.0GiB 안 후보 없음 -> 이 GPU 상한 33.57GiB로 고름" in txt, (rc, pj.get("chosen"), pj.get("l4_ok"), pj.get("cap_used_gib")))
shutil.copytree(DP2, WORK / "wLp")
rc, txt = run("L_l4_no", DP2, dict(v18h1_smoke_total_gib=22.03))
check("L l4_ok false + 전체 22.03(L4) → == V18H1 L4 NO == 종료 코드 1, 이어 하지 않음", rc == 1 and re.search(r"^== V18H1 L4 NO == ", txt, re.M) is not None
      and "체크포인트에서 이어 하기" not in txt)
rc, txt = run("Lp_a100_resume", WORK / "wLp", dict(v18h1_smoke_total_gib=39.49, h3_smoke_stop_step=5))
check("L′ 같은 probe.json + 전체 39.49(A100) → 이어 하기 3/20, 스텝 5 STOP", rc == 3 and "[stage1] 체크포인트에서 이어 하기: 3/20" in txt and "L4 NO" not in txt
      and "== V18H1 STOP == Stage 1 체크포인트 저장 뒤 멈춤 (5/20스텝)" in txt)

# B (H11 참고 줄, 점 4에서 한 번 오른 뒤 내림, 학습 EMA 내려감, BA 0.5)
FB = dict(DESC, **{"4": 1.85, "5": 1.7, "6": 1.6, "7": 1.5, "8": 1.4})
rc, txtB = run("B_resume_finish", DA, dict(v18h1_smoke_fake_val_loss=FB, v18h1_smoke_fake_val_ba={"4": 0.5}), H9_CPU_FP16=1, H9_CPU_FP16_ROWS=24)
check("B 체크포인트에서 이어 하기 9/20, 배치 해시 같음", "[stage1] 체크포인트에서 이어 하기: 9/20" in txtB
      and re.search(r"\[stage1\] H9 epoch 1 배치 순서 해시 (\w+) \(체크포인트 \1\)", txtB) is not None)
check("B 곡선 점 4~8 '계속', 곡선 8점 = 3,5,8,10,13,15,18,20, 점 4~8 학습 EMA 실제 값(유한)",
      len(re.findall(r"^V18H1 곡선 점 \d/8 .*-> 계속", txtB, re.M)) == 5 and "DIVERGE" not in txtB and "CURVE STOP" not in txtB
      and [d["step"] for d in val_pts(DA)] == [3, 5, 8, 10, 13, 15, 18, 20]
      and all(d["train_ema_mean"] is not None and math.isfinite(d["train_ema_mean"]) for d in val_pts(DA)[3:]),
      [(d["step"], d["train_ema_mean"]) for d in val_pts(DA)])
check("B H11 참고 값 줄(점 4 = 1.3436 / 0.5019)", "참고 H11 같은 지점 손실 1.3436 BA 0.5019" in txtB)
check("B T4 Stage 1 20/20", re.search(r"^T4 Stage 1 스텝 20/20 .*warmup 2 .*-> True", txtB, re.M) is not None)
ch = json.loads((DA / "v18h1_stage1_choice.json").read_text())
check("B choice end", ch["use"] == "end", ch)
check("B Stage 2 fold 0~4 학습, 끝 표시", rc == 0 and all(f"[stage2-fold{k}-s42] 학습 행" in txtB for k in range(5)) and "== V18H1 TRAIN DONE ==" in txtB
      and sorted(p.name for p in DA.glob(f"ntl_lora_{TAG}_fold*_s42.pt")) == [f"ntl_lora_{TAG}_fold{k}_s42.pt" for k in range(5)])
gj = json.load(open(DA / "v18h1_gpu.json"))
st1 = gj["run"]["stage1"]
check("B warmup Stage 1 2 = int(20 x 0.10), 1 epoch", st1["warmup"] == 2 and st1["epochs"] == 1 and st1["n_steps"] == 20, (st1["warmup"], st1["n_steps"]))
check("B 멈춤 점검 기록 8점 모두 ok, T5b 기록", sorted(gj["checks"].get("V18H1_div", {}), key=int) == [str(j) for j in range(1, 9)]
      and all(v["ok"] for v in gj["checks"]["V18H1_div"].values()) and gj["checks"].get("T5b", {}).get("ok") is True)
z = np.load(DA / f"ntl_lora_{TAG}_oof.npz")
h3 = np.load(ROOT / "out/v15/H3/oof.npz")
check("B OOF 키·모양·ids·fold·y·labels = H3m oof.npz", sorted(z.files) == sorted(h3.files) and z["oof"].shape == (2699, 18) and np.isfinite(z["oof"]).all()
      and all((z[k] == h3[k]).all() for k in ("ids", "fold", "y", "test_ids", "labels")))
f16 = np.load(DA / "v18h1_fp16_check.npz")
check("B T9 fp16 경로(CPU 강제): fold 줄 5개 + 전체 줄", len(re.findall(r"^T9 fold \d: 1순위 일치", txtB, re.M)) == 5 and "T9 fp16 일치 (Kaggle T4" in txtB
      and f16["oof16"].shape == (2699, 18) and int((~np.isnan(f16["oof16"]).any(1)).sum()) == 120, float(f16["agree"]))

# D·E (A 뒤 복사본에서 이어 함). 점 4 BA는 E 칸 말고는 0.5 (곡선 출구가 안 걸리게)
OKBA = {"4": 0.5}
cases = (
    ("D1", dict(DESC, **{"4": 1.85, "5": 1.9}), {"4": 2.85, "5": 2.95}, OKBA, None, "DIVERGE", 5, "두 점 연속 오름"),
    ("D1p", dict(DESC, **{"4": 1.85, "5": 1.9}), {"4": 2.7, "5": 2.6}, OKBA, 14, "RECORD", 5, "두 점 연속 오름"),
    ("D2", dict(DESC, **{"4": 1.95}), {"4": 2.95}, OKBA, None, "DIVERGE", 4, "50% 점 검증 손실 1.9500 > 25% 점 1.9000"),
    ("D3", dict(DESC, **{"4": float("nan")}), {"4": 2.95}, OKBA, None, "DIVERGE", 4, "NaN·inf"),
    ("E", dict(DESC, **{"4": 1.7}), {"4": 2.7}, {"4": 0.13}, None, "CURVE", 4, "R1′ 50% 점 BA 0.1300 < 12.5% 점 BA 0.1000 + 0.04"),
    ("Ep", dict(DESC, **{"4": 1.7}), {"4": 2.7}, {"4": 0.15}, 11, "GO", 4, ""),
)
for t, fv, fte, fba, stop, kind, j, why in cases:
    d = WORK / f"w{t}"
    extra = dict(v18h1_smoke_fake_val_loss=fv, v18h1_smoke_fake_train_ema=fte, v18h1_smoke_fake_val_ba=fba)
    if stop:
        extra["h3_smoke_stop_step"] = stop
    rc, txt = run(f"{t}_{kind.lower()}", d, extra)
    nos1 = not (d / f"ntl_lora_{TAG}_stage1.pt").exists() and "== V18H1 TRAIN DONE ==" not in txt
    if kind in ("DIVERGE", "CURVE"):
        mark = "DIVERGE STOP" if kind == "DIVERGE" else "CURVE STOP"
        check(f"{t} 점 {j}에서 {mark}({why}), 종료 코드 6, 이어 하기 표시 없음", rc == 6 and re.search(rf"^== V18H1 {mark} == 곡선 점 {j}: .*{re.escape(why)}", txt, re.M) is not None
              and "== V18H1 STOP ==" not in txt and nos1)
    elif kind == "RECORD":
        check(f"{t} 점 {j} 두 점 오름 + 학습 EMA 내려감 → 기록만·계속, 스텝 {stop}에서 STOP(종료 코드 3)", rc == 3 and "DIVERGE" not in txt
              and re.search(rf"^V18H1 발산 점검 점 {j}: 검증 손실 조건은 맞지만 학습 EMA가 내려가 기록만 하고 계속: .*{re.escape(why)}", txt, re.M) is not None
              and re.search(rf"^V18H1 곡선 점 {j}/8 .*-> 계속", txt, re.M) is not None and nos1)
    else:
        check(f"{t} 점 4 BA 0.15 ≥ 0.14 → 계속, 스텝 {stop}에서 STOP(종료 코드 3)", rc == 3 and "CURVE STOP" not in txt and "DIVERGE" not in txt
              and re.search(r"^V18H1 곡선 점 4/8 .*BA 0\.1500.*-> 계속", txt, re.M) is not None and nos1)

print(f"### V18H1 SMOKE {'통과' if ok else '실패'} | {(time.time() - T0) / 60:.1f}분", flush=True)
print("### V18H1 SMOKE 검사 끝 (다음: 풀 토큰 길이)", flush=True)
sys.exit(0 if ok else 1)
