"""실험 14-H23 학습 경로 CPU 점검 (spec 7: smoke). 작은 DeBERTa(ntl_deb_base 토크나이저 + 층 2·hidden 32 무작위 가중치),
작은 풀(라벨당 40행), 숫자는 의미 없고 코드 경로·수식만 봅니다. xsmall은 HF 캐시에 refs만 있고 가중치가 없어 H4 smoke와 같은 작은 config를 씀.

A  v10 흉내: h23_train.py stage1b (주제 헤드 없음, 시작 가중치 없음) -> ntl_deb_smk0_stage1.pt ('v10 Stage 1' 역할)
B  H23 한 프로세스: 시작 = smk0, 주제 헤드, 검증 2점 -> 파일·λ 점검·주제 기록·0스텝 검증 = A 끝 검증
C  H23 DDP 2 rank (torchrun, gloo): 같은 설정 -> 끝까지, rank 0만 저장
D  (b) 기울기 같음: Dropout 0, λ 상수 0.1(GRL 경로 포함), 첫 갱신 기울기(unscale 뒤, clip 전)를
     한 프로세스(누적 2) vs DDP 2 rank(rank마다 1) -> 상대 차이 < 1e-4. D2: 풀 8행(마이크로 배치 1개 = 마지막 갱신 꼴, rank 1은 0 손실)
E  stage2 fold 0만 (deb_run_folds [0]): smk1 Stage 1에서 -> 부분 파일 done [0], OOF·전체 파일 없음
F  extract: smk1 Stage 1b + 주제 헤드 -> train·탐침 파일
G  (d) H4 노트북(name_that_llm_v11_H4.ipynb)의 함수 셀로 smk1 Stage 1 파일을 strict로 읽고, 같은 지문 로짓이 H23 코드와 같음
H  (c) λ 일정: 230,950행 -> 스텝 14,435, warmup 721, λ(720) = 0, λ(721) = 0, λ(7,218) = 0.1, 중간 선형, λ(14,434) = 0.1
사용: out/v11/H4/smoke/venv/bin/python -I analysis_v14/H23_topic_grl/smoke_cpu.py  (expq로; 로그 끝 "== H23 SMOKE 끝 ==")
"""
import builtins, json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SM = ROOT / "out/v14/H23/smoke"
RUNNER = HERE / "h23_train.py"
BASE = {"use_lora": False, "ngram_train_weights": [12.0], "deb_grad_ckpt": True}  # H4 실행 사본(make_deb_run.py)의 BASE
SMOKE = {"force_lora": True, "deb_val_points": [2, 2], "deb_stage2_epochs": 1, "deb_batch_size": 8}
T0 = time.time()
ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


shutil.rmtree(SM, ignore_errors=True)
for d in ("input/name-that-llm", "input/open-pool", "input/h23in", "input8/name-that-llm", "input8/open-pool", "input8/h23in", "work", "work8"):
    (SM / d).mkdir(parents=True)
for inp in ("input", "input8"):
    for f in ("train.csv", "test.csv", "sample_submission.parquet"):
        os.symlink(ROOT / "data/name-that-llm" / f, SM / inp / "name-that-llm" / f)
    os.symlink(ROOT / "analysis_v4/oof_v4.npz", SM / inp / "h23in/oof_v4.npz")
import numpy as np
import pandas as pd
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["id", "text", "model", "match_weight", "prompt_group", "prompt_canon"])
small = pool.groupby("model").sample(n=40, random_state=0).reset_index(drop=True)
small8 = small.sample(n=8, random_state=1).reset_index(drop=True)
del pool
rng = np.random.default_rng(0)
for inp, df in (("input", small), ("input8", small8)):
    df.to_parquet(SM / inp / "open-pool/ntl_open_pool.parquet")
    pd.DataFrame({"id": df["id"].astype(str), "bundle": "x", "c64": rng.integers(0, 64, len(df)), "c8": 0}).to_parquet(
        SM / inp / "h23in/pool_topic.parquet", index=False)
    np.save(SM / inp / "h23in/probe_ids.npy", df["id"].astype(str).values[:50].astype("U"))
tiny = SM / "tiny_base"
shutil.copytree(ROOT / "out/v10/ntl_deb_base", tiny)
cfg = json.load(open(tiny / "config.json"))
cfg.update(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=2, pooler_hidden_size=32, dtype="float32")
json.dump(cfg, open(tiny / "config.json", "w"), indent=1)
import torch
from transformers import AutoConfig, AutoModel
torch.manual_seed(0)
AutoModel.from_config(AutoConfig.from_pretrained(tiny)).save_pretrained(tiny, safe_serialization=False)
print(f"작은 풀 {len(small)}행 / {len(small8)}행, 작은 DeBERTa {tiny} | torch {torch.__version__}", flush=True)


def run(name, mode, extra, world=1, inp="input", work="work", env_extra=None):
    w = SM / work
    env = dict(os.environ, NTL_INPUT=str(SM / inp), NTL_WORK=str(w), NTL_DEB_MODEL=str(tiny), PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NTL_CFG=json.dumps({**BASE, **SMOKE, **extra}), **(env_extra or {}))
    env.pop("NTL_STOP_AT", None)
    if world == 1:
        cmd = [sys.executable, "-I", str(RUNNER), mode]
    else:
        cmd = [sys.executable, "-I", "-m", "torch.distributed.run", "--nproc_per_node", str(world), "--master_port", "29561",
               str(RUNNER), mode]
    print(f"\n######## {name}: {mode} world {world} | NTL_CFG {env['NTL_CFG']}" + (f" | {env_extra}" if env_extra else ""), flush=True)
    t = time.time()
    r = subprocess.run(cmd, env=env, cwd=str(w), capture_output=True, text=True)
    out = r.stdout + r.stderr
    keep = [l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|Loading weights|^\s*$|FutureWarning", l)]
    print("\n".join(keep), flush=True)
    print(f"######## {name} 끝: 종료 코드 {r.returncode}, {time.time() - t:.0f}초", flush=True)
    return r.returncode, out


W = SM / "work"
# ---------------------------------------------------------------- A
rc, outA = run("A (v10 흉내)", "stage1b", {"deb_file_tag": "smk0", "deb_stage1_init": None, "deb_topic_grl": False, "deb_stage1_lr": 2e-5,
                                           "deb_stage1_warmup": 0.1, "deb_stage1_seed_offset": 0})
check(rc == 0 and "== H23 stage1b DONE ==" in outA and (W / "ntl_deb_smk0_stage1.pt").exists(), "A 끝까지, smk0 Stage 1 저장")
mfa = re.search(r"Kaggle 커널 분할\(oof_v4 fold\)과 같은가: (True|False) \| scikit-learn (\S+)", outA)
check(mfa is not None and "fold별 검증 행 수: [540, 540, 540, 539, 540]" in outA,
      f"A fold는 oof_v4 fold를 씀 (이 서버 StratifiedGroupKFold와 같은가 {mfa.groups() if mfa else None}: 기록만, 1.9.1은 Kaggle 분할과 다름)")
cA = pd.read_csv(W / "deb_curve_smk0.csv").dropna(subset=["val_loss"]).iloc[-1]

# ---------------------------------------------------------------- B
H23 = {"deb_file_tag": "smk1", "deb_stage1_init": "ntl_deb_smk0_stage1.pt"}
rc, outB = run("B (H23 한 프로세스)", "stage1b", H23)
check(rc == 0 and "== H23 stage1b DONE ==" in outB, "B 끝까지")
m = re.search(r"\[deb-stage1\] 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+) \| 최대 lr 본체 ([\d.e-]+) / 헤드 ([\d.e-]+) \| 배치 seed (\d+)", outB)
n_steps, warm = (int(m.group(2)), int(m.group(3))) if m else (None, None)
check(m and m.group(1) == f"{len(small):,}" and n_steps == math.ceil(math.ceil(len(small) / 8) / 2) and warm == max(1, int(n_steps * 0.05))
      and m.group(6) == "43" and float(m.group(4)) == 1e-5 and float(m.group(5)) == 2e-4, f"B 학습 줄 (행·스텝·warmup·lr·seed 43) {m.groups() if m else None}")
check("주제 헤드 있음 (군집" in outB and "DDP world 1" in outB and "v14-H23 주제 군집" in outB and "빠진 행 0" in outB, "B 주제 헤드·군집 붙임")
mv = re.search(r"\[deb-stage1\] val 0/\d+: loss ([\d.]+), BA ([\d.]+)", outB)
check(mv and abs(float(mv.group(1)) - cA.val_loss) < 0.003 and abs(float(mv.group(2)) - cA.val_ba) < 0.003,
      f"B 0스텝 검증 = A 끝 검증 ({mv.groups() if mv else None} vs {cA.val_loss:.4f}/{cA.val_ba:.4f})")
lam = dict((int(a), float(b)) for a, b in re.findall(r"λ 점검: 스텝 (\d+) λ ([\d.]+)", outB))
mid = math.ceil(n_steps * 0.5) if n_steps else None
check(lam.get(0) == 0 and lam.get(warm) == 0 and abs(lam.get(mid, -1) - 0.1) < 1e-9 and abs(lam.get(n_steps - 1, -1) - 0.1) < 1e-9,
      f"B λ 점검 줄 {lam} (warmup {warm}, 중간 {mid})")
tl = pd.read_csv(W / "deb_topic_smk1.csv") if (W / "deb_topic_smk1.csv").exists() else None
check(tl is not None and len(tl) >= 1 and tl.step.iloc[-1] == n_steps and {"label_loss", "topic_loss", "topic_acc", "lam"} <= set(tl.columns),
      f"B 주제 기록 {None if tl is None else tl.tail(2).to_dict('records')}")
s1 = torch.load(W / "ntl_deb_smk1_stage1.pt", map_location="cpu", weights_only=True)
th = torch.load(W / "ntl_deb_smk1_topichead.pt", map_location="cpu", weights_only=True)
check(not any(k.startswith("topic_head") for k in s1["state"]) and set(th["state"]) == {"0.weight", "0.bias", "3.weight", "3.bias"}
      and th["state"]["3.weight"].shape[0] == 64 and th["state"]["0.weight"].shape[0] == 256, "B Stage 1 파일에 주제 헤드 없음, 주제 헤드 파일 (256, 64)")
s0 = torch.load(W / "ntl_deb_smk0_stage1.pt", map_location="cpu", weights_only=True)["state"]
diff = max(float((s0[k].float() - s1["state"][k].float()).abs().max()) for k in s0 if s0[k].is_floating_point())
check(diff > 0 and set(s0) == set(s1["state"]), f"B Stage 1b가 가중치를 바꿈 (최대 차이 {diff:.3g}), 키 집합 = H4 형식")

# ---------------------------------------------------------------- C
rc, outC = run("C (H23 DDP 2 rank, gloo)", "stage1b", {**H23, "deb_file_tag": "smk2"}, world=2)
r1 = (W / "h23_stage1b_rank1.log").read_text() if (W / "h23_stage1b_rank1.log").exists() else ""
check(rc == 0 and "== H23 stage1b DONE ==" in outC and "DDP world 2 (rank 0" in outC and "DDP world 2 (rank 1" in r1
      and (W / "ntl_deb_smk2_stage1.pt").exists() and (W / "ntl_deb_smk2_topichead.pt").exists(), "C DDP 끝까지, rank 0이 저장")
mC = re.search(r"\[deb-stage1\] 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+)", outC)
check(mC and int(mC.group(2)) == n_steps and int(mC.group(3)) == warm, "C 스텝·warmup = B (rank당 마이크로 배치 1개)")
mvC = re.search(r"\[deb-stage1\] val 0/\d+: loss ([\d.]+), BA ([\d.]+)", outC)
check(mvC and mv and mvC.groups() == mv.groups(), f"C 0스텝 검증 = B ({mvC.groups() if mvC else None})")

# ---------------------------------------------------------------- D (b) 기울기
NOD = {"H23_SMOKE_NODROP": "1", "H23_SMOKE_LAMBDA": "0.1"}
for tag, inp, work in (("D", "input", "work"), ("D2", "input8", "work8")):
    if tag == "D2":
        shutil.copy(W / "ntl_deb_smk0_stage1.pt", SM / work / "ntl_deb_smk0_stage1.pt")
    g1, g2 = SM / work / f"grad_{tag}_1.pt", SM / work / f"grad_{tag}_2.pt"
    rc1, o1 = run(f"{tag} 기울기 한 프로세스", "stage1b", {**H23, "deb_file_tag": f"g{tag}1", "deb_stop_steps": 1, "deb_dump_grad": str(g1)},
                  inp=inp, work=work, env_extra=NOD)
    rc2, o2 = run(f"{tag} 기울기 DDP 2", "stage1b", {**H23, "deb_file_tag": f"g{tag}2", "deb_stop_steps": 1, "deb_dump_grad": str(g2)},
                  world=2, inp=inp, work=work, env_extra=NOD)
    if rc1 == 0 and rc2 == 0 and g1.exists() and g2.exists():
        a, b = torch.load(g1), torch.load(g2)
        num = sum(float(((a[k] - b[k]) ** 2).sum()) for k in a)
        den = sum(float((a[k] ** 2).sum()) for k in a)
        rel = math.sqrt(num / den)
        worst = max(float((a[k] - b[k]).abs().max() / a[k].abs().max().clamp(min=1e-12)) for k in a)
        tg = [k for k in a if k.startswith("topic_head")]
        enc = sum(float((a[k] ** 2).sum()) for k in a if k.startswith("backbone"))
        print(f"{tag}: 파라미터 {len(a)}개 (주제 헤드 {len(tg)}) | 상대 차이 ‖Δ‖/‖g‖ {rel:.3e} | 텐서별 최대 상대 {worst:.3e} | 본체 기울기 노름 {math.sqrt(enc):.4g}",
              flush=True)
        check(set(a) == set(b) and len(tg) == 4 and rel < 1e-4, f"{tag} DDP 한 스텝 기울기 = 한 프로세스 누적 2 기울기 (상대 차이 {rel:.3e} < 1e-4)")
    else:
        check(False, f"{tag} 기울기 실행 실패 (종료 코드 {rc1}, {rc2})")
check("마이크로 배치 8행 x rank당 1개" in o2, "D2 DDP rank당 마이크로 배치 1개")
m8 = re.search(r"\[deb-stage1\] 행 ([\d,]+)개 \| 스텝 (\d+)", o2)
check(m8 and m8.group(1) == "8" and m8.group(2) == "1", "D2 풀 8행 = 마이크로 배치 1개, 갱신 1번 (rank 1은 0 손실로 참여)")

# ---------------------------------------------------------------- E stage2 fold 0
rc, outE = run("E (stage2 fold 0만)", "stage2", {**H23, "deb_topic_grl": False, "deb_run_folds": [0], "deb_skip_full": True})
check(rc == 0 and "== H23 stage2 DONE ==" in outE and "저장된 DeBERTa Stage 1 가중치를 사용합니다" in outE and "DeBERTa fold 0 BA" in outE,
      "E 저장된 smk1 Stage 1에서 fold 0만")
pz = np.load(W / "ntl_deb_smk1_oof_partial.npz") if (W / "ntl_deb_smk1_oof_partial.npz").exists() else None
check(pz is not None and list(pz["done"]) == [0] and not (W / "ntl_deb_smk1_oof.npz").exists() and not (W / "ntl_deb_smk1_full.pt").exists(),
      "E 부분 파일 done [0], OOF·전체 파일 없음")
if pz is not None:
    f4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["fold"]
    nz = np.abs(pz["oof"]).sum(1) > 0
    check((nz == (f4 == 0)).all(), f"E fold 0 OOF 행 = oof_v4 fold 0 행 ({int(nz.sum())}행)")

# ---------------------------------------------------------------- F extract
rc, outF = run("F (extract)", "extract", H23, env_extra={"H23_EXTRACT_LIMIT": "50"})
files = ["h23_s1b_train_emb.npy", "h23_s1b_train_logits.npy", "h23_s1b_train_topic_logits.npy", "h23_probe_emb.npy", "h23_probe_logits.npy",
         "h23_probe_topic_logits.npy", "h23_probe_ids.npy", "h23_extract.json"]
check(rc == 0 and "== H23 extract DONE ==" in outF and all((W / f).exists() for f in files), "F 추출 파일")
if rc == 0:
    e = np.load(W / "h23_s1b_train_emb.npy")
    check(e.shape == (2699, 32) and np.load(W / "h23_probe_topic_logits.npy").shape == (50, 64), f"F 모양 {e.shape}")

# ---------------------------------------------------------------- G (d) H4 코드가 읽음
nb4 = json.load(open(ROOT / "name_that_llm_v11_H4.ipynb", encoding="utf-8"))
code4 = ["".join(c["source"]) for c in nb4["cells"] if c["cell_type"] == "code"]
pick = lambda p: next(s for s in code4 if s.startswith(p))
os.environ.update(NTL_INPUT=str(SM / "input"), NTL_WORK=str(SM / "g4"), NTL_CFG=json.dumps({**BASE, **SMOKE}))
(SM / "g4").mkdir()
g4 = {"__name__": "__main__", "__builtins__": builtins}
for p in ("import gc, glob, json", "import torch\nfrom torch import nn", "# v11-H4: 파일 이름을 deb_file_tag로"):
    exec(compile(pick(p), "<h4>", "exec"), g4)
dev = torch.device("cpu")
m4, tok4 = g4["build_deberta"](str(tiny), dev)
try:
    g4["load_deb"](m4, W / "ntl_deb_smk1_stage1.pt")
    loaded = True
except Exception as ex:  # noqa: BLE001
    print("H4 load_deb 실패:", repr(ex), flush=True)
    loaded = False
check(loaded, "G H4 노트북 load_deb(strict)가 smk1 Stage 1 파일을 읽음")
if loaded:
    tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv").text.astype(str).values[:16]
    l4 = g4["deb_predict"](m4, tok4, dev, tr)
    gH = {"__name__": "__main__", "__builtins__": builtins}
    nbH = json.load(open(ROOT / "name_that_llm_v14_H23_train.ipynb", encoding="utf-8"))
    codeH = ["".join(c["source"]) for c in nbH["cells"] if c["cell_type"] == "code"]
    for p in ("import gc, glob, json", "import torch\nfrom torch import nn", "# v11-H4: 파일 이름을 deb_file_tag로"):
        exec(compile(next(s for s in codeH if s.startswith(p)), "<h23>", "exec"), gH)
    mH, tokH = gH["build_deberta"](str(tiny), dev)
    gH["load_deb"](mH, W / "ntl_deb_smk1_stage1.pt")
    lH = gH["deb_predict"](mH, tokH, dev, tr)
    check(np.abs(l4 - lH).max() < 1e-5, f"G 같은 파일·같은 지문 로짓 H4 코드 = H23 코드 (최대 차이 {np.abs(l4 - lH).max():.2e})")

    # ------------------------------------------------------------ H (c) λ 일정
    tlam = gH["topic_lambda"]
    N = math.ceil(math.ceil(230950 / 8) / 2)
    wu = max(1, int(N * 0.05))
    md = math.ceil(N * 0.5)
    vals = {s: tlam(s, wu, N) for s in (0, 720, 721, 722, (721 + 7218) // 2, 7217, 7218, 7219, 14434)}
    print(f"H: 스텝 {N}, warmup {wu}, 중간 {md}, λ {vals}", flush=True)
    check(N == 14435 and wu == 721 and md == 7218 and vals[720] == 0 and vals[721] == 0 and abs(vals[7218] - 0.1) < 1e-12
          and abs(vals[14434] - 0.1) < 1e-12 and abs(vals[722] - 0.1 / (7218 - 721)) < 1e-12 and 0 < vals[7217] < 0.1,
          "H λ 일정 (721에서 0, 7,218에서 0.1, 사이 선형)")

print(f"\n점검 {sum(ok)}/{len(ok)} 맞음, {time.time() - T0:.0f}초", flush=True)
print("== H23 SMOKE 끝 ==" if all(ok) else "== H23 SMOKE 실패 ==", flush=True)
