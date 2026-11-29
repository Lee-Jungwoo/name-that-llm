"""실험 11-H4 실행 사본의 동작 점검 (CPU, 작은 DeBERTa, 작은 풀). 숫자는 의미 없고 코드 경로만 봅니다.

실제 실행 사본(out/v11/H4/work/run/v11h4_deb.ipynb, v11c0_deb.ipynb)의 셀을 그대로 exec합니다(Colab 준비 셀은 /content가 없어 건너뜀).
- 입력: train/test는 대회 파일, 풀은 고정판에서 라벨당 40행을 뽑은 작은 파일(prompt_group 포함), DeBERTa는 ntl_deb_base의 토크나이저 +
  층 2개·hidden 32의 작은 config(사전학습 가중치 없음 -> from_config).
- A: v10 흉내(tag smk0, 시작 가중치 없음) -> Stage 1, Stage 2 fold 5개, 전체 학습. ntl_deb_smk0_stage1.pt가 'v10 Stage 1' 역할
- B1: H4(tag smk1, 시작 가중치 = smk0 Stage 1), NTL_STOP_AT = 1 -> 0스텝 검증 뒤 체크포인트 저장하고 멈춤
- B2: 같은 설정으로 다시 -> 체크포인트에서 이어 해서 Stage 1b, Stage 2, 전체 학습까지
- B3: 같은 설정으로 또 -> 저장된 Stage 1b·fold·전체 모델을 모두 건너뜀
- C: C0(tag smk2, Stage 1b 끔, 전체 학습 건너뜀) -> fold OOF만
점검: B1의 0스텝 검증 = A의 Stage 1 끝 값(fp16 반올림 몫만), B 학습 줄의 스텝·warmup·seed, 파일 이름, C의 fold 0 Stage 1 BA = A의 값.
사용: out/v11/H4/smoke/venv/bin/python -I analysis_v11/H4_deb_stage1_ep2/smoke_cpu.py > analysis_v11/H4_deb_stage1_ep2/logs/smoke_cpu.log 2>&1
"""
import json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SM = ROOT / "out/v11/H4/smoke"
RUN = ROOT / "out/v11/H4/work/run"
BASE = {"use_lora": False, "ngram_train_weights": [12.0], "deb_grad_ckpt": True}  # make_deb_run.py의 BASE
SMOKE = {"force_lora": True, "deb_val_points": [4, 2], "deb_stage2_epochs": 1, "deb_batch_size": 8}

if len(sys.argv) > 1:  # 자식: 실행 사본 하나를 exec
    nb_path, = sys.argv[1:]
    import builtins
    nb = json.load(open(nb_path, encoding="utf-8"))
    g = {"__name__": "__main__", "__builtins__": builtins}
    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"])
        try:
            exec(compile(src, f"<cell {i}>", "exec"), g)
        except SystemExit as e:
            print(f"SystemExit (cell {i}): {e}", flush=True)
            sys.exit(3)
    sys.exit(0)

T0 = time.time()
shutil.rmtree(SM / "input", ignore_errors=True)
shutil.rmtree(SM / "work", ignore_errors=True)
(SM / "input/name-that-llm").mkdir(parents=True)
(SM / "input/open-pool").mkdir(parents=True)
(SM / "work").mkdir()
for f in ("train.csv", "test.csv", "sample_submission.parquet"):
    os.symlink(ROOT / "data/name-that-llm" / f, SM / "input/name-that-llm" / f)
import numpy as np
import pandas as pd
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "match_weight", "prompt_group"])
small = pool.groupby("model").sample(n=40, random_state=0).reset_index(drop=True)
small.to_parquet(SM / "input/open-pool/ntl_open_pool.parquet")
del pool
tiny = SM / "tiny_base"
shutil.rmtree(tiny, ignore_errors=True)
shutil.copytree(ROOT / "out/v10/ntl_deb_base", tiny)
cfg = json.load(open(tiny / "config.json"))
cfg.update(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=2, pooler_hidden_size=32, dtype="float32")
json.dump(cfg, open(tiny / "config.json", "w"), indent=1)
import torch
from transformers import AutoConfig, AutoModel
torch.manual_seed(0)
AutoModel.from_config(AutoConfig.from_pretrained(tiny)).save_pretrained(tiny, safe_serialization=False)  # '사전학습' 가중치 역할(무작위)
print(f"작은 풀 {len(small)}행, 작은 DeBERTa config {tiny}", flush=True)

ENV = dict(os.environ, NTL_INPUT=str(SM / "input"), NTL_WORK=str(SM / "work"), NTL_DEB_MODEL=str(tiny),
           NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
ENV.pop("NTL_STOP_AT", None)


def step(name, nb, extra, stop_at=None):
    env = dict(ENV, NTL_CFG=json.dumps({**BASE, **SMOKE, **extra}))
    if stop_at is not None:
        env["NTL_STOP_AT"] = str(stop_at)
    print(f"\n######## {name}: {nb.name} | NTL_CFG {env['NTL_CFG']}" + (f" | NTL_STOP_AT {stop_at}" if stop_at else ""), flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-I", __file__, str(nb)], env=env, cwd=str(SM / "work"), capture_output=True, text=True)
    out = r.stdout + r.stderr
    keep = [l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|Loading weights|^\s*$", l)]
    print("\n".join(keep), flush=True)
    print(f"######## {name} 끝: 종료 코드 {r.returncode}, {time.time() - t:.0f}초", flush=True)
    return r.returncode, out


H4, C0 = RUN / "v11h4_deb.ipynb", RUN / "v11c0_deb.ipynb"
ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


rc, outA = step("A (v10 흉내)", H4, {"deb_file_tag": "smk0", "deb_stage1_init": None, "deb_stage1_lr": 2e-5, "deb_stage1_warmup": 0.1,
                                     "deb_stage1_seed_offset": 0, "deb_stage1_epochs_total": 1})
check(rc == 0 and "== DEB RUN DONE ==" in outA, "A 끝까지 실행")
W = SM / "work"
check((W / "ntl_deb_smk0_stage1.pt").exists() and (W / "ntl_deb_smk0_full.pt").exists() and (W / "ntl_deb_smk0_oof.npz").exists(), "A 파일 이름")
curveA = pd.read_csv(W / "deb_curve_smk0.csv")
endA = curveA[curveA.stage == "deb-stage1"].dropna(subset=["val_loss"]).iloc[-1]
print(f"A Stage 1 끝 검증: loss {endA.val_loss:.5f}, BA {endA.val_ba:.5f}", flush=True)

H4X = {"deb_file_tag": "smk1", "deb_stage1_init": "ntl_deb_smk0_stage1.pt"}  # 나머지는 노트북 기본값(H4)
rc, outB1 = step("B1 (H4, 즉시 멈춤)", H4, H4X, stop_at=1)
check(rc == 3 and (W / "ntl_deb_smk1_stage1_ckpt.pt").exists() and not (W / "ntl_deb_smk1_stage1.pt").exists(), "B1 체크포인트 저장 후 멈춤")
m = re.search(r"\[deb-stage1\] val 0/(\d+): loss ([\d.]+), BA ([\d.]+)", outB1)
check(m and abs(float(m.group(2)) - endA.val_loss) < 0.003 and abs(float(m.group(3)) - endA.val_ba) < 0.003,
      f"B1 0스텝 검증 = A Stage 1 끝 값 ({m.groups() if m else None} vs {endA.val_loss:.4f}/{endA.val_ba:.4f})")
m2 = re.search(r"\[deb-stage1\] 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+) \| 최대 lr 본체 ([\d.e-]+) / 헤드 ([\d.e-]+) \| 배치 seed (\d+)", outB1)
mA = re.search(r"\[deb-stage1\] 행 ([\d,]+)개 \| 스텝 (\d+)", outA)
check(m2 and mA and m2.group(1) == mA.group(1) and m2.group(2) == mA.group(2), f"B 행·스텝이 A와 같음 ({m2.groups() if m2 else None})")
if m2:
    n = int(m2.group(2))
    check(int(m2.group(3)) == max(1, int(n * 0.05)) and float(m2.group(4)) == 1e-5 and float(m2.group(5)) == 2e-4 and m2.group(6) == "43",
          "B warmup = int(스텝 x 0.05), lr 1e-5 / 2e-4, 배치 seed 43")
check("md5" in outB1 and "Stage 1b 함" in outB1, "B 시작 가중치 md5 출력, Stage 1b 함")

rc, outB2 = step("B2 (H4, 체크포인트에서 이어 하기)", H4, H4X)
check(rc == 0 and "체크포인트에서 이어 하기: 0/" in outB2 and "== DEB RUN DONE ==" in outB2, "B2 이어 해서 끝까지")
check(all((W / f).exists() for f in ("ntl_deb_smk1_stage1.pt", "ntl_deb_smk1_full.pt", "ntl_deb_smk1_oof.npz", "deb_curve_smk1.csv"))
      and not (W / "ntl_deb_smk1_stage1_ckpt.pt").exists(), "B2 파일 (체크포인트는 지워짐)")
import torch
ck = torch.load(W / "ntl_deb_smk1_full.pt", map_location="cpu", weights_only=True)
check(ck["cfg"]["deb_stage1_init"] == "ntl_deb_smk0_stage1.pt" and ck["cfg"]["deb_stage1_epochs_total"] == 2 and ck["cfg"]["deb_stage1_lr"] == 1e-5,
      f"저장 cfg에 deb_stage1_init / epochs_total / lr ({ck['cfg']['deb_stage1_init']}, {ck['cfg']['deb_stage1_epochs_total']}, {ck['cfg']['deb_stage1_lr']})")
s1a = torch.load(W / "ntl_deb_smk0_stage1.pt", map_location="cpu", weights_only=True)["state"]
s1b = torch.load(W / "ntl_deb_smk1_stage1.pt", map_location="cpu", weights_only=True)["state"]
diff = max(float((s1a[k].float() - s1b[k].float()).abs().max()) for k in s1a if s1a[k].is_floating_point())
check(diff > 0, f"Stage 1b가 가중치를 바꿈 (최대 차이 {diff:.3g})")
n_val = (pd.read_csv(W / "deb_curve_smk1.csv").stage == "deb-stage1").sum()
print(f"B 곡선 Stage 1 줄 수 {n_val}", flush=True)

rc, outB3 = step("B3 (H4, 다 끝난 뒤 다시)", H4, H4X)
check(rc == 0 and "저장된 DeBERTa Stage 1 가중치를 사용합니다" in outB3 and "이미 끝난 fold [0, 1, 2, 3, 4]" in outB3
      and "저장된 전체 학습 모델을 사용합니다" in outB3, "B3 모두 건너뜀")

# 서버에는 /content가 없어 실행 사본의 Colab 준비 셀(C0 설정이 든 NTL_CFG)이 건너뛰어지므로, make_deb_run.py에 준 C0 설정을 여기서도 줌
rc, outC = step("C (C0)", C0, {"deb_file_tag": "smk2", "deb_stage1_init": "ntl_deb_smk0_stage1.pt", "deb_stage1b": False, "deb_skip_full": True, "deb_stage1_epochs_total": 1})
check(rc == 0 and "== DEB RUN DONE ==" in outC and "Stage 1b 없음" in outC and "deb_skip_full" in outC, "C 끝까지, Stage 1b 없음, 전체 학습 건너뜀")
check((W / "ntl_deb_smk2_oof.npz").exists() and not (W / "ntl_deb_smk2_full.pt").exists() and not (W / "ntl_deb_smk2_stage1.pt").exists()
      and "[deb-stage1]" not in outC, "C 파일 (OOF만)")
fa = re.search(r"DeBERTa Stage 1 fold 0 BA: ([\d.]+)", outA.split("저장된 DeBERTa Stage 1")[0])
fA = re.findall(r"DeBERTa Stage 1 fold 0 BA: ([\d.]+)", outB3)  # B3은 smk1 Stage 1b
fC = re.findall(r"DeBERTa Stage 1 fold 0 BA: ([\d.]+)", outC)
print(f"Stage 1 fold 0 BA: A {fa.group(1) if fa else None}, C {fC}", flush=True)
check(fa and fC and fa.group(1) == fC[0], "C의 Stage 1 = A의 Stage 1 (fold 0 BA 같음)")
oA, oC = np.load(W / "ntl_deb_smk0_oof.npz"), np.load(W / "ntl_deb_smk2_oof.npz")
check((oA["ids"] == oC["ids"]).all() and (oC["fold"] == np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)["fold"]).all(), "C OOF ids·fold")
print(f"\n점검 {sum(ok)}/{len(ok)} 맞음, {time.time() - T0:.0f}초", flush=True)
print("== SMOKE 끝 ==" if all(ok) else "== SMOKE 실패 ==", flush=True)
