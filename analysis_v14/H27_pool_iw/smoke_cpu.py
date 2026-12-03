"""실험 14-H27 학습 경로 CPU 점검 (design.md 6.3 S-a~S-d). analysis_v14/H23_topic_grl/smoke_cpu.py를 본떴습니다.
작은 DeBERTa(ntl_deb_base 토크나이저 + 층 2·hidden 32 무작위 가중치), 작은 풀(라벨당 40행). 숫자는 의미 없고 코드 경로·수식만 봅니다.

A  v10 흉내: h27_train.py stage1b (가중 없음, 시작 가중치 없음) -> ntl_deb_smk0_stage1.pt ('v10 Stage 1' 역할)
B  (S-a) H27 한 프로세스: 시작 = smk0, 행 가중치 = 라벨 균형 x w(작은 풀용 무작위 w, 라벨 안 평균 1), 검증 2점
   -> 끝까지, 가중치 붙임 줄(빠진 행 0), 0스텝 검증 = A 끝 검증, Stage 1b가 가중치를 바꿈
C  H27 DDP 2 rank (torchrun, gloo): 같은 설정 -> 끝까지, rank 0만 저장, 0스텝 검증 = B
D  (S-c) 기울기 같음: Dropout 0, 첫 갱신 기울기(unscale 뒤, clip 전) 한 프로세스(누적 2) vs DDP 2 rank -> 상대 차이 < 1e-4.
   D2: 풀 8행(마이크로 배치 1개 = 마지막 갱신 꼴, rank 1은 0 손실)
S  (S-b) w ≡ 1이면 H4 코드와 손실·기울기 같음(최대 차이 0): 한 프로세스 안에서 H4 노트북 셀과 H27 노트북 셀의 deb_train_stage를
   같은 시작 가중치·같은 40행(마이크로 배치 5개 → 갱신 3번, 마지막 갱신은 1개)으로 돌려, 모든 backward 손실(scaler.scale 입력)과
   모든 갱신의 clip 직전 기울기, 끝 파라미터를 비교. 대조: 무작위 w면 H27 손실이 H4와 다름(가중치가 실제로 쓰임).
   S2: H27 deb_stage1_pool이 라벨 균형 x w를 id로 정확히 붙이고, 파일에서 빠진 id는 0.
E  stage2 fold 0만 (deb_run_folds [0]): smk1 Stage 1에서 -> 부분 파일 done [0], OOF·전체 파일 없음, fold 0 행 = oof_v4 fold 0
G  (S-d) H4 노트북(name_that_llm_v11_H4.ipynb)의 함수 셀로 smk1 Stage 1 파일을 strict로 읽고, 같은 지문 로짓이 H27 코드와 같음
H  230,950행 -> 스텝 14,435, warmup 721 (R5 기대값 산수)
사용: out/v11/H4/smoke/venv/bin/python -I analysis_v14/H27_pool_iw/smoke_cpu.py  (expq로; 로그 끝 "== H27 SMOKE 끝 ==")
"""
import builtins, json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SM = ROOT / "out/v14/H27/smoke"
RUNNER = HERE / "h27_train.py"
NB27 = ROOT / "name_that_llm_v14_H27_train.ipynb"
NB4 = ROOT / "name_that_llm_v11_H4.ipynb"
BASE = {"use_lora": False, "ngram_train_weights": [12.0], "deb_grad_ckpt": True}  # H4 실행 사본(make_deb_run.py)의 BASE
SMOKE = {"force_lora": True, "deb_val_points": [2, 2], "deb_stage2_epochs": 1, "deb_batch_size": 8}
T0 = time.time()
ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


shutil.rmtree(SM, ignore_errors=True)
for d in ("input/name-that-llm", "input/open-pool", "input/h27in", "input8/name-that-llm", "input8/open-pool", "input8/h27in", "work", "work8", "s"):
    (SM / d).mkdir(parents=True)
for inp in ("input", "input8"):
    for f in ("train.csv", "test.csv", "sample_submission.parquet"):
        os.symlink(ROOT / "data/name-that-llm" / f, SM / inp / "name-that-llm" / f)
    os.symlink(ROOT / "analysis_v4/oof_v4.npz", SM / inp / "h27in/oof_v4.npz")
import numpy as np
import pandas as pd
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["id", "text", "model", "match_weight", "prompt_group", "prompt_canon"])
small = pool.groupby("model").sample(n=40, random_state=0).reset_index(drop=True)
small8 = small.sample(n=8, random_state=1).reset_index(drop=True)
del pool
rng = np.random.default_rng(0)


def rand_w(df):
    """작은 풀용 무작위 w (라벨 안 평균 1, 0.2~3 사이)."""
    w = rng.uniform(0.2, 3.0, len(df))
    for m in df.model.unique():
        s = (df.model == m).values
        w[s] = w[s] / w[s].mean()
    return w


IW = {}
for inp, df in (("input", small), ("input8", small8)):
    df.to_parquet(SM / inp / "open-pool/ntl_open_pool.parquet")
    IW[inp] = pd.DataFrame({"id": df["id"].astype(str), "lab": df.model, "p": 0.5, "w": rand_w(df)})
    IW[inp].to_parquet(SM / inp / "h27in/pool_weights.parquet", index=False)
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
        cmd = [sys.executable, "-I", "-m", "torch.distributed.run", "--nproc_per_node", str(world), "--master_port", "29571",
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
rc, outA = run("A (v10 흉내)", "stage1b", {"deb_file_tag": "smk0", "deb_stage1_init": None, "deb_pool_iw": False, "deb_stage1_lr": 2e-5,
                                           "deb_stage1_warmup": 0.1, "deb_stage1_seed_offset": 0})
check(rc == 0 and "== H27 stage1b DONE ==" in outA and (W / "ntl_deb_smk0_stage1.pt").exists(), "A 끝까지, smk0 Stage 1 저장")
mfa = re.search(r"Kaggle 커널 분할\(oof_v4 fold\)과 같은가: (True|False) \| scikit-learn (\S+)", outA)
check(mfa is not None and "fold별 검증 행 수: [540, 540, 540, 539, 540]" in outA,
      f"A fold는 oof_v4 fold를 씀 (이 서버 StratifiedGroupKFold와 같은가 {mfa.groups() if mfa else None}: 기록만)")
check("v14-H27 중요도 가중치" not in outA, "A deb_pool_iw False면 중요도 가중치를 붙이지 않음")
cA = pd.read_csv(W / "deb_curve_smk0.csv").dropna(subset=["val_loss"]).iloc[-1]

# ---------------------------------------------------------------- B (S-a)
H27 = {"deb_file_tag": "smk1", "deb_stage1_init": "ntl_deb_smk0_stage1.pt"}
rc, outB = run("B (H27 한 프로세스)", "stage1b", H27)
check(rc == 0 and "== H27 stage1b DONE ==" in outB, "B 끝까지")
m = re.search(r"\[deb-stage1\] 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+) \| 최대 lr 본체 ([\d.e-]+) / 헤드 ([\d.e-]+) \| 배치 seed (\d+)", outB)
n_steps, warm = (int(m.group(2)), int(m.group(3))) if m else (None, None)
n_rows_b = int(m.group(1).replace(",", "")) if m else None
check(m and n_steps == math.ceil(math.ceil(n_rows_b / 8) / 2) and warm == max(1, int(n_steps * 0.05))
      and m.group(6) == "43" and float(m.group(4)) == 1e-5 and float(m.group(5)) == 2e-4, f"B 학습 줄 (행·스텝·warmup·lr·seed 43) {m.groups() if m else None}")
mi = re.search(r"v14-H27 중요도 가중치: .* \(md5 (\w+)\) ([\d,]+)행 \| 풀 행에서 빠진 행 (\d+) \(0으로\)", outB)
mf = re.search(r"최종 행 가중치\(라벨 균형 x w\): 평균 ([\d.]+) / 최소 ([\d.]+) / 최대 ([\d.]+)", outB)
check(mi and mi.group(3) == "0" and mf, f"B 중요도 가중치 붙임 (빠진 행 0) {mi.groups() if mi else None} | 최종 {mf.groups() if mf else None}")
mt = re.search(r"\[deb-stage1\] v14-H27: 행 가중치 평균 ([\d.]+) / 최소 ([\d.]+) / 최대 ([\d.]+) \| DDP world 1", outB)
check(mt and mf and abs(float(mt.group(2)) - float(mf.group(2))) < 1e-5 and abs(float(mt.group(3)) - float(mf.group(3))) < 1e-5,
      f"B 학습 루프가 받은 가중치 = 최종 행 가중치 {mt.groups() if mt else None}")
mv = re.search(r"\[deb-stage1\] val 0/\d+: loss ([\d.]+), BA ([\d.]+)", outB)
check(mv and abs(float(mv.group(1)) - cA.val_loss) < 0.003 and abs(float(mv.group(2)) - cA.val_ba) < 0.003,
      f"B 0스텝 검증 = A 끝 검증 ({mv.groups() if mv else None} vs {cA.val_loss:.4f}/{cA.val_ba:.4f})")
s1 = torch.load(W / "ntl_deb_smk1_stage1.pt", map_location="cpu", weights_only=True)
s0 = torch.load(W / "ntl_deb_smk0_stage1.pt", map_location="cpu", weights_only=True)["state"]
diff = max(float((s0[k].float() - s1["state"][k].float()).abs().max()) for k in s0 if s0[k].is_floating_point())
check(diff > 0 and set(s0) == set(s1["state"]), f"B Stage 1b가 가중치를 바꿈 (최대 차이 {diff:.3g}), 키 집합 = H4 형식")
check(s1["cfg"].get("deb_pool_iw") is True and s1["cfg"].get("deb_pool_iw_file") == "pool_weights.parquet", "B 저장 cfg에 deb_pool_iw 기록")

# ---------------------------------------------------------------- C
rc, outC = run("C (H27 DDP 2 rank, gloo)", "stage1b", {**H27, "deb_file_tag": "smk2"}, world=2)
r1 = (W / "h27_stage1b_rank1.log").read_text() if (W / "h27_stage1b_rank1.log").exists() else ""
check(rc == 0 and "== H27 stage1b DONE ==" in outC and "DDP world 2 (rank 0" in outC and "DDP world 2 (rank 1" in r1
      and (W / "ntl_deb_smk2_stage1.pt").exists(), "C DDP 끝까지, rank 0이 저장")
mC = re.search(r"\[deb-stage1\] 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+)", outC)
check(mC and int(mC.group(2)) == n_steps and int(mC.group(3)) == warm, "C 스텝·warmup = B (rank당 마이크로 배치 1개)")
mvC = re.search(r"\[deb-stage1\] val 0/\d+: loss ([\d.]+), BA ([\d.]+)", outC)
check(mvC and mv and mvC.groups() == mv.groups(), f"C 0스텝 검증 = B ({mvC.groups() if mvC else None})")

# ---------------------------------------------------------------- D (S-c) 기울기
NOD = {"H27_SMOKE_NODROP": "1"}
o2 = ""
for tag, inp, work in (("D", "input", "work"), ("D2", "input8", "work8")):
    if tag == "D2":
        shutil.copy(W / "ntl_deb_smk0_stage1.pt", SM / work / "ntl_deb_smk0_stage1.pt")
    g1, g2 = SM / work / f"grad_{tag}_1.pt", SM / work / f"grad_{tag}_2.pt"
    rc1, o1 = run(f"{tag} 기울기 한 프로세스", "stage1b", {**H27, "deb_file_tag": f"g{tag}1", "deb_stop_steps": 1, "deb_dump_grad": str(g1)},
                  inp=inp, work=work, env_extra=NOD)
    rc2, o2 = run(f"{tag} 기울기 DDP 2", "stage1b", {**H27, "deb_file_tag": f"g{tag}2", "deb_stop_steps": 1, "deb_dump_grad": str(g2)},
                  world=2, inp=inp, work=work, env_extra=NOD)
    if rc1 == 0 and rc2 == 0 and g1.exists() and g2.exists():
        a, b = torch.load(g1), torch.load(g2)
        num = sum(float(((a[k] - b[k]) ** 2).sum()) for k in a)
        den = sum(float((a[k] ** 2).sum()) for k in a)
        rel = math.sqrt(num / den)
        worst = max(float((a[k] - b[k]).abs().max() / a[k].abs().max().clamp(min=1e-12)) for k in a)
        print(f"{tag}: 파라미터 {len(a)}개 | 상대 차이 ‖Δ‖/‖g‖ {rel:.3e} | 텐서별 최대 상대 {worst:.3e}", flush=True)
        check(set(a) == set(b) and rel < 1e-4, f"{tag} DDP 한 스텝 기울기 = 한 프로세스 누적 2 기울기 (상대 차이 {rel:.3e} < 1e-4)")
    else:
        check(False, f"{tag} 기울기 실행 실패 (종료 코드 {rc1}, {rc2})")
check("마이크로 배치 8행 x rank당 1개" in o2, "D2 DDP rank당 마이크로 배치 1개")
m8 = re.search(r"\[deb-stage1\] 행 ([\d,]+)개 \| 스텝 (\d+)", o2)
check(m8 and m8.group(2) == "1", f"D2 풀 {m8.group(1) if m8 else None}행 = 갱신 1번 (rank 1은 0 손실로 참여)")


# ---------------------------------------------------------------- S (S-b) w ≡ 1이면 H4 코드와 같음
def nb_ns(nb_path, tag):
    code = ["".join(c["source"]) for c in json.load(open(nb_path, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    g = {"__name__": "__main__", "__builtins__": builtins}
    for p in ("import gc, glob, json", "import torch\nfrom torch import nn", "# v11-H4: 파일 이름을 deb_file_tag로"):
        exec(compile(next(s for s in code if s.startswith(p)), f"<{tag}>", "exec"), g)
    return g


os.environ.update(NTL_INPUT=str(SM / "input"), NTL_WORK=str(SM / "s"), NTL_CFG=json.dumps({**BASE, **SMOKE, "deb_grad_ckpt": False}))
g4 = nb_ns(NB4, "h4")
g27 = nb_ns(NB27, "h27")
dev = torch.device("cpu")
tr_all = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
texts = small.text.astype(str).values[:40].tolist()
labs = small.model.map({l: i for i, l in enumerate(g4["LABELS"])}).values[:40]
lbw = np.random.default_rng(5).uniform(0.545, 3.623, 40)
lbw = lbw / lbw.mean()


def one_run(g, weights, tag):
    torch.manual_seed(0)
    model, tok = g["build_deberta"](str(tiny), dev)
    g["load_deb"](model, W / "ntl_deb_smk0_stage1.pt")
    for mm in model.modules():
        if isinstance(mm, torch.nn.Dropout):
            mm.p = 0.0
    rec = {"loss": [], "grad": []}
    orig_clip, orig_scale = torch.nn.utils.clip_grad_norm_, torch.amp.GradScaler.scale

    def clip_rec(params, max_norm, *a, **k):
        params = list(params)
        rec["grad"].append({i: p.grad.detach().clone() for i, p in enumerate(params) if p.grad is not None})
        return orig_clip(params, max_norm, *a, **k)

    def scale_rec(self, outputs):
        rec["loss"].append(outputs.detach().clone())
        return orig_scale(self, outputs)
    torch.nn.utils.clip_grad_norm_, torch.amp.GradScaler.scale = clip_rec, scale_rec
    try:
        g["CFG"]["deb_file_tag"] = tag
        fin = g["deb_train_stage"](model, tok, dev, texts, labs, 1, 1e-5, 1.0, f"s-{tag}", weights=weights, val=None, val_points=1,
                                   warmup_frac=0.05, seed_offset=1)
    finally:
        torch.nn.utils.clip_grad_norm_, torch.amp.GradScaler.scale = orig_clip, orig_scale
    rec["state"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rec["fin"] = fin
    return rec


r4 = one_run(g4, lbw, "s4")
r27 = one_run(g27, lbw * np.ones(40), "s27")
dl = max(float((a - b).abs().max()) for a, b in zip(r4["loss"], r27["loss"])) if len(r4["loss"]) == len(r27["loss"]) else float("inf")
dg = (max(float((a[i] - b[i]).abs().max()) for a, b in zip(r4["grad"], r27["grad"]) for i in a)
      if len(r4["grad"]) == len(r27["grad"]) and all(set(a) == set(b) for a, b in zip(r4["grad"], r27["grad"])) else float("inf"))
dp = max(float((r4["state"][k].float() - r27["state"][k].float()).abs().max()) for k in r4["state"])
print(f"S-b: backward 손실 {len(r4['loss'])}/{len(r27['loss'])}개, 갱신 {len(r4['grad'])}/{len(r27['grad'])}번 | 손실 최대 차이 {dl:.3e} | "
      f"기울기 최대 차이 {dg:.3e} | 끝 파라미터 최대 차이 {dp:.3e}", flush=True)
check(r4["fin"] and r27["fin"] and len(r4["loss"]) == 5 and len(r4["grad"]) == 3 and dl == 0 and dg == 0 and dp == 0,
      "S-b w ≡ 1이면 H27 코드 = H4 코드 (손실 5개·기울기 3번·끝 파라미터 최대 차이 0)")
wr = np.random.default_rng(6).uniform(0.2, 3.0, 40)
rR = one_run(g27, lbw * wr, "s27r")
dlr = max(float((a - b).abs().max()) for a, b in zip(r4["loss"], rR["loss"]))
check(dlr > 0, f"S-b 대조: 무작위 w면 H27 손실이 H4와 다름 (최대 차이 {dlr:.3e})")

# S2: deb_stage1_pool 가중치 붙임
g27["pool"] = small.copy()
g27["train"] = tr_all
g27["CFG"]["deb_pool_mode"] = "full"
dp27, w27 = g27["deb_stage1_pool"]()
y27 = dp27.model.map({l: i for i, l in enumerate(g27["LABELS"])}).values
cnt = np.bincount(y27, minlength=len(g27["LABELS"]))
lb27 = (len(y27) / (cnt > 0).sum() / np.maximum(cnt, 1))[y27]
exp = lb27 * dp27["id"].astype(str).map(dict(zip(IW["input"]["id"], IW["input"]["w"]))).values
check(np.array_equal(w27, exp), f"S2 deb_stage1_pool 행 가중치 = 라벨 균형 x w(id로 붙임) 정확히 ({len(w27)}행, 평균 {w27.mean():.6f})")
drop_id = str(dp27["id"].iloc[3])
IW["input"][IW["input"]["id"] != drop_id].to_parquet(SM / "s/pool_weights_miss.parquet", index=False)
g27["CFG"]["deb_pool_iw_file"] = "pool_weights_miss.parquet"
dpm, wm = g27["deb_stage1_pool"]()  # 파일 이름이 달라 입력 폴더 것은 안 찾고 WORK_DIR(s/) 것을 씀
g27["CFG"]["deb_pool_iw_file"] = "pool_weights.parquet"
check(wm[3] == 0 and np.array_equal(np.delete(wm, 3), np.delete(exp, 3)), "S2 파일에서 빠진 id는 가중치 0, 나머지는 그대로")

# ---------------------------------------------------------------- E stage2 fold 0
rc, outE = run("E (stage2 fold 0만)", "stage2", {**H27, "deb_run_folds": [0], "deb_skip_full": True})
check(rc == 0 and "== H27 stage2 DONE ==" in outE and "저장된 DeBERTa Stage 1 가중치를 사용합니다" in outE and "DeBERTa fold 0 BA" in outE,
      "E 저장된 smk1 Stage 1에서 fold 0만")
check("v14-H27 중요도 가중치" not in outE, "E Stage 2는 풀 가중치를 쓰지 않음")
pz = np.load(W / "ntl_deb_smk1_oof_partial.npz") if (W / "ntl_deb_smk1_oof_partial.npz").exists() else None
check(pz is not None and list(pz["done"]) == [0] and not (W / "ntl_deb_smk1_oof.npz").exists() and not (W / "ntl_deb_smk1_full.pt").exists(),
      "E 부분 파일 done [0], OOF·전체 파일 없음")
if pz is not None:
    f4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["fold"]
    nz = np.abs(pz["oof"]).sum(1) > 0
    check((nz == (f4 == 0)).all(), f"E fold 0 OOF 행 = oof_v4 fold 0 행 ({int(nz.sum())}행)")

# ---------------------------------------------------------------- G (S-d) H4 코드가 읽음
m4, tok4 = g4["build_deberta"](str(tiny), dev)
try:
    g4["load_deb"](m4, W / "ntl_deb_smk1_stage1.pt")
    loaded = True
except Exception as ex:  # noqa: BLE001
    print("H4 load_deb 실패:", repr(ex), flush=True)
    loaded = False
check(loaded, "G (S-d) H4 노트북 load_deb(strict)가 smk1 Stage 1 파일을 읽음")
if loaded:
    tr = tr_all.text.astype(str).values[:16]
    l4 = g4["deb_predict"](m4, tok4, dev, tr)
    mH, tokH = g27["build_deberta"](str(tiny), dev)
    g27["load_deb"](mH, W / "ntl_deb_smk1_stage1.pt")
    lH = g27["deb_predict"](mH, tokH, dev, tr)
    check(np.abs(l4 - lH).max() < 1e-5, f"G 같은 파일·같은 지문 로짓 H4 코드 = H27 코드 (최대 차이 {np.abs(l4 - lH).max():.2e})")

# ---------------------------------------------------------------- H 산수
N = math.ceil(math.ceil(230950 / 8) / 2)
wu = max(1, int(N * 0.05))
check(N == 14435 and wu == 721, f"H 230,950행 -> 스텝 {N}, warmup {wu} (R5 기대 14,435 / 721)")

print(f"\n점검 {sum(ok)}/{len(ok)} 맞음, {time.time() - T0:.0f}초", flush=True)
print("== H27 SMOKE 끝 ==" if all(ok) else "== H27 SMOKE 실패 ==", flush=True)
