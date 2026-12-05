"""재는 일 v15-R15 CPU 점검 C1 (design.md 5장): r15_infer.py를 작은 무작위 Qwen3(out/v12/H4/cpu_check/tiny_qwen3, 18층, hidden 32, 실제 Qwen3 토크나이저)와
그 구조의 가짜 어댑터 10개로 CPU에서 돌립니다. 8B 구조 assert는 NTL_CFG의 h3_expect를 작은 모델 값으로 바꿔 통과시킵니다(원문의 CFG.update 줄).

  P  pick_proxy(r15_infer.py 원문 정의)가 design.md 3.3 식과 같은 표본을 고름 (B / B1 / H41 / 끔)
  A  기본 실행: 원문 정의 exec·치환 1줄, 10개 파일, 표본 B, 검증 행 로짓 = 같은 정의로 직접 계산한 값(일치율 1.0), 끝 표시
  B  이어 하기: A의 파일 7개를 두고 다시 → 3개만 새로 계산, 값이 A와 같음
  C  대리 끔(가짜 r 큼): 10개 파일 모두 대리 0행, 끝 표시
  D  멈춤: STOP_AT = 시작 시각 → 첫 fold 모델 뒤 "== R15 STOP ==", 종료 코드 3, 파일 1개
  E  VM 안 재현 조건: 세 번째 fold 모델(s42 fold 1)의 PC 값을 섞음 → RECHECK LOW, 그 뒤 모델은 대리 0행, 앞 모델은 대리 있음
사용: <torch 있는 python> -I -W ignore analysis_v15/R15_h3m_proxy/smoke_cpu.py <작업 폴더>
"""
import ast
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

T00 = time.time()
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
W = Path(sys.argv[1]).resolve()
W.mkdir(parents=True, exist_ok=True)
INFER = HERE / "r15_infer.py"
SRC = ROOT / "analysis_v15/H3_qwen8b_l24/train_h3.py"
MODEL = W / "tiny_qwen3"
shutil.copytree(ROOT / "out/v12/H4/cpu_check/tiny_qwen3", MODEL)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


# ---------------------------------------------------------------- P. pick_proxy (원문 정의를 꺼내 씀)
isrc = INFER.read_text(encoding="utf-8")
node = next(n for n in ast.parse(isrc).body if isinstance(n, ast.FunctionDef) and n.name == "pick_proxy")
PG = {}
exec(compile(ast.get_source_segment(isrc, node), "<pick_proxy>", "exec"), PG)
sizes = [("B", 6295), ("B1", 5400), ("H41", 2700)]


def formula(el, r, n_left=9, n_val=540, load_s=15.0, n_models=10, cap=2.80):  # design.md 3.3 식을 따로 적음
    for nm, n in sizes:
        if el + (n_left * (n_val * r + load_s) + n_models * n * r) / 3600 <= cap:
            return nm
    return None


want = {0.05: "B", 0.13: "B", 0.14: "B1", 0.15: "B1", 0.20: "H41", 0.27: "H41", 0.30: None, 1.0: None}
got = {r: PG["pick_proxy"](0.3, r, 9, 540, 15.0, sizes, 2.80, 10)[0] for r in want}
check("P pick_proxy = design.md 3.3 식 (경과 0.3시간, 읽기 15초)", got == want and all(formula(0.3, r) == got[r] for r in want), f"{got}")

# ---------------------------------------------------------------- 입력 (작게: fold마다 검증 30행, 대리 110행)
sv = np.load(ROOT / "out/v15/R15/inputs/r15_pc_ref.npz")
inp = pd.read_parquet(ROOT / "out/v15/R15/inputs/r15_inputs.parquet")
val = inp[inp.kind == "val"]
val = pd.concat([val[val.fold == k].iloc[:30] for k in range(5)]).sort_index()
px = inp[inp.kind == "proxy"]
px = pd.concat([px[px.part == 0].iloc[:60], px[(px.part == 1) & (px.tier == 1)].iloc[:30], px[(px.part == 1) & (px.tier == 2)].iloc[:20]])
IN = W / "in"
IN.mkdir()
pd.concat([val, px]).reset_index(drop=True).to_parquet(IN / "r15_inputs.parquet", index=False)
print(f"입력: 검증 {len(val)}행 (fold별 {np.bincount(val.fold).tolist()}), 대리 {len(px)}행 (H41 {int((px.part == 0).sum())}, B1 {int(((px.part == 0) | (px.tier == 1)).sum())})")

# ---------------------------------------------------------------- 가짜 어댑터: r15_infer.py의 1절(원문 exec)을 그대로 써서 작은 판독기를 만들고 학습 파라미터를 무작위로
os.environ.update(R15_SRC=str(SRC), R15_IN=str(IN), R15_OUT=str(W / "prep_out"), NTL_BASE_MODEL=str(MODEL), R15_CPU_CHECK="1", CUDA_VISIBLE_DEVICES="",
                  OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1")
part1 = isrc.split("# ---------------------------------------------------------------- 2. 입력")[0]
G = {"__name__": "__prep__", "__file__": str(INFER)}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(part1, "<r15_infer part 1>", "exec"), G)
H = G["G"]  # train_h3.py 원문 정의가 든 이름 공간
import torch  # noqa: E402

real_check = H["check_backbone_config"]
H["check_backbone_config"] = lambda info: H["CHECKS"].__setitem__("T2", {})  # 기대값을 재려고 한 번만 끔
with contextlib.redirect_stdout(io.StringIO()):
    m0, tok0 = H["build_classifier"](str(MODEL), torch.device("cpu"))
H["check_backbone_config"] = real_check
from transformers import AutoConfig  # noqa: E402

cfg = AutoConfig.from_pretrained(MODEL)
expect = dict(model_type="qwen3", hidden_size=cfg.hidden_size, num_hidden_layers=cfg.num_hidden_layers, keep=18, n_linear4bit=0,
              n_lora=sum(1 for m in m0.modules() if isinstance(m, H["LoRALinear"])), n_trainable=sum(p.numel() for p in m0.parameters() if p.requires_grad),
              missing=0, unexpected=0)
os.environ["NTL_CFG"] = json.dumps(dict(h3_expect=expect))
print(f"작은 판독기 기대값(h3_expect): {expect}")
H["CFG"]["h3_expect"] = expect
with contextlib.redirect_stdout(io.StringIO()):
    model, tok = H["build_classifier"](str(MODEL), torch.device("cpu"))  # 원문 T2 점검 통과
model.eval()
names = [n for n, p in model.named_parameters() if p.requires_grad]
ref = {}
for s in (42, 1042):
    ref[s] = np.zeros((len(val), 18), np.float32)
    for k in range(5):
        g = torch.Generator().manual_seed(s * 10 + k)
        state = {n: (torch.randn(p.shape, generator=g) * 0.5).float() for n, p in model.named_parameters() if p.requires_grad}
        torch.save({"state": state, "cfg": dict(H["CFG"]), "labels": H["LABELS"], "seed": s, "fold": k}, IN / f"ntl_lora_v15h3_fold{k}_s{s}.pt")
        H["load_lora"](model, IN / f"ntl_lora_v15h3_fold{k}_s{s}.pt")
        model.eval()
        rows = np.where(val.fold.values == k)[0]
        ref[s][rows] = H["predict_logits"](model, tok, torch.device("cpu"), val.text.values[rows].tolist(), tag="ref")
np.savez(IN / "r15_pc_ref.npz", ids=val.id.values.astype("U"), fold=val.fold.values, y=val.y.values, labels=sv["labels"], seeds=np.array([42, 1042]),
         oof_s42=ref[42], oof_s1042=ref[1042])
print(f"가짜 어댑터 10개, 학습 파라미터 {len(names)}개 텐서 | 검증 기준 로짓 = 같은 원문 정의로 직접 계산 | {time.time() - T00:.0f}초")


def run(tag, out, **env):
    e = dict(os.environ, R15_OUT=str(out), **{k: str(v) for k, v in env.items()})
    t = time.time()
    p = subprocess.run([sys.executable, "-I", "-W", "ignore", str(INFER)], env=e, capture_output=True, text=True, cwd=str(W))
    log = p.stdout + p.stderr
    (W / f"run_{tag}.log").write_text(log)
    print(f"--- 실행 {tag}: 종료 코드 {p.returncode}, {time.time() - t:.0f}초, 로그 {W / f'run_{tag}.log'}")
    print("\n".join(l for l in log.splitlines() if l.startswith("[R15") and any(s in l for s in ("치환", "표본", "RECHECK", "요약", "멈춤", "저장된")))[:3000])
    return p.returncode, log


def files(out):
    return {(int(np.load(f)["seed"]), int(np.load(f)["fold"])): np.load(f) for f in sorted(out.glob("r15_s*_f*.npz"))}


# ---------------------------------------------------------------- A. 기본 실행
OA = W / "A"
rc, log = run("A", OA, R15_FAKE_R=0.0001)
fa = files(OA)
plan = json.load(open(OA / "r15_plan.json"))
check("A 끝 표시·종료 코드 0·실패 표시 없음", rc == 0 and "\n== R15 INFER DONE ==" in "\n" + log and "== R15 FAIL ==" not in log)
check("A 원문 exec 줄과 치환 1줄", "원문 exec: 대입 7개 + CFG.update 3줄 + 정의 12개 | 치환 1줄" in log and "T2 {" in log)
check("A fold 모델 파일 10개, 표본 B 110행", len(fa) == 10 and plan["pick"] == "B" and all(int(z["px_idx"].size) == 110 for z in fa.values()), f"{plan['pick']}")
agree = [json.loads(str(z["rec"]))["agree"] for z in fa.values()]
mx = max(float(np.abs(z["val"] - ref[s][z["val_idx"]]).max()) for (s, k), z in fa.items())
check("A 검증 로짓 = 직접 계산(일치율 1.0, 최대 차이 < 1e-4)", min(agree) == 1.0 and mx < 1e-4, f"최소 일치 {min(agree)}, 최대 차이 {mx:.2e}")
check("A 대리 로짓이 유한하고 fold 모델마다 다름", all(np.isfinite(z["px"]).all() for z in fa.values()) and np.abs(fa[(42, 0)]["px"] - fa[(1042, 0)]["px"]).max() > 1e-3)
rj = json.load(open(OA / "r15_run.json"))
check("A r15_run.json 요약", rj["summary"]["models"] == 10 and rj["summary"]["all_ge_98"] is True and rj["summary"]["px_set"] == "B", f"{rj['summary']}")

# ---------------------------------------------------------------- B. 이어 하기
OB = W / "B"
OB.mkdir()
keep = list(fa)[:7]
for (s, k) in keep:
    shutil.copy(OA / f"r15_s{s}_f{k}.npz", OB / f"r15_s{s}_f{k}.npz")
shutil.copy(OA / "r15_plan.json", OB / "r15_plan.json")
rc, log = run("B", OB, R15_FAKE_R=1000)  # 가짜 r가 커도 저장된 표본 정하기(r15_plan.json)를 씀
fb = files(OB)
same = all(np.array_equal(fa[key]["val"], fb[key]["val"]) and np.array_equal(fa[key]["px"], fb[key]["px"]) for key in fa)
check("B 이어 하기: 저장된 7개 건너뜀, 3개 새로, 값이 A와 같음, 표본 B 유지", rc == 0 and log.count("저장된 r15_s") == 7 and len(fb) == 10 and same
      and all(int(z["px_idx"].size) == 110 for z in fb.values()))

# ---------------------------------------------------------------- C. 대리 끔
OC = W / "C"
rc, log = run("C", OC, R15_FAKE_R=1000)
fc = files(OC)
check("C 대리 끔: 파일 10개 모두 대리 0행, 검증 행은 있음, 끝 표시", rc == 0 and len(fc) == 10 and all(z["px"].shape == (0, 18) for z in fc.values())
      and json.load(open(OC / "r15_plan.json"))["pick"] is None and "== R15 INFER DONE ==" in log)

# ---------------------------------------------------------------- D. 멈춤
OD = W / "D"
rc, log = run("D", OD, R15_FAKE_R=0.0001, R15_STOP_AT=int(time.time()))
check("D 멈춤: 종료 코드 3, '== R15 STOP ==', 파일 1개", rc == 3 and "\n== R15 STOP ==" in "\n" + log and len(files(OD)) == 1)

# ---------------------------------------------------------------- E. VM 안 재현 조건
IE = W / "inE"
shutil.copytree(IN, IE)
z = dict(np.load(IN / "r15_pc_ref.npz"))
rows = np.where(z["fold"] == 1)[0]
z["oof_s42"] = z["oof_s42"].copy()
z["oof_s42"][rows] = np.roll(z["oof_s42"][rows], 1, axis=1)  # 1순위를 모두 바꿈
np.savez(IE / "r15_pc_ref.npz", **z)
OE = W / "E"
rc, log = run("E", OE, R15_FAKE_R=0.0001, R15_IN=IE)
fe = files(OE)
order = [(s, k) for k in range(5) for s in (42, 1042)]
pxn = [int(fe[key]["px_idx"].size) for key in order]
check("E RECHECK LOW: s42 fold 1부터 대리 0행, 앞 두 모델은 대리 110행, 끝 표시", rc == 0 and "R15 RECHECK LOW: s42 fold 1" in log and pxn[:2] == [110, 110]
      and all(n == 0 for n in pxn[2:]) and json.load(open(OE / "r15_run.json"))["summary"]["all_ge_98"] is False, f"{pxn}")

print(f"\n== R15 CPU 점검 {'통과' if ok else '실패'} == {time.time() - T00:.0f}초")
print("### R15 SMOKE 끝" if ok else "### R15 SMOKE 실패")
sys.exit(0 if ok else 1)
