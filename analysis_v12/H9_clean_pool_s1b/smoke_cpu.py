"""실험 12-H9 실행 사본의 동작 점검 (CPU, 작은 DeBERTa, 작은 풀). 숫자는 의미 없고 코드 경로만 봅니다.
(analysis_v11/H4_deb_stage1_ep2/smoke_cpu.py를 복사해 H9 풀 파일 읽기·md5 확인·H9r을 넣었습니다.)

실제 실행 사본(out/v12/H9/work/run/v12h9_deb.ipynb, v12h9r_deb.ipynb)의 셀을 그대로 exec합니다(Colab 준비 셀은 /content가 없어 건너뜀).
- 입력: train/test는 대회 파일, 11/18 풀은 고정판에서 라벨당 40행(prompt_group 포함), H9 풀은 out/v12/H9/ntl_pool_v12h9.parquet에서
  라벨마다 다른 수(20 + 3 x 라벨 순번, 새 데이터가 있는 라벨은 절반을 새 행에서)를 뽑은 작은 파일(input/deb-pool/ntl_pool_v12h9.parquet).
  DeBERTa는 ntl_deb_base의 토크나이저 + 층 2개·hidden 32의 작은 config(사전학습 가중치 없음).
- A: 'v10 Stage 1' 흉내(tag smk0, 시작 가중치 없음, H9 풀 끔 -> 11/18 작은 풀로 Stage 1), fold OOF만.
- M: H9(tag smk1)인데 풀 md5를 틀리게 -> 멈춰야 함.
- B1: H9(tag smk1, 시작 가중치 = smk0 Stage 1, 작은 H9 풀 + 그 md5), NTL_STOP_AT = 1 -> 0스텝 검증 뒤 체크포인트 저장하고 멈춤
- B2: 같은 설정으로 다시 -> 체크포인트에서 이어 해서 Stage 1b, Stage 2 fold 5개, 전체 학습까지
- B3: 같은 설정으로 또 -> 저장된 Stage 1b·fold·전체 모델을 모두 건너뜀
- R: H9r(v12h9r_deb.ipynb, tag smk1r, 시작 가중치 = smk1 Stage 1b, Stage 1b 끔, 전체 학습 건너뜀) -> fold OOF만
점검: 풀 md5 확인, H9 풀 행 수·행 가중치(최소/최대) = 작은 H9 풀로 직접 계산한 값, 1장 셀의 Open Pool은 11/18 작은 풀 그대로,
B1의 0스텝 검증 = A의 Stage 1 끝 값, 스텝·warmup·lr·seed 43, 이어 하기, 산출물 키·모양 [2,699 x 18], H9r이 Stage 1b를 건너뜀.
사용: out/v11/H4/smoke/venv/bin/python -I analysis_v12/H9_clean_pool_s1b/smoke_cpu.py > analysis_v12/H9_clean_pool_s1b/logs/smoke_cpu.log 2>&1
"""
import hashlib, json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SM = ROOT / "out/v12/H9/smoke"
RUN = ROOT / "out/v12/H9/work/run"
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
shutil.rmtree(SM, ignore_errors=True)
for d in ("input/name-that-llm", "input/open-pool", "input/deb-pool", "work"):
    (SM / d).mkdir(parents=True)
for f in ("train.csv", "test.csv", "sample_submission.parquet"):
    os.symlink(ROOT / "data/name-that-llm" / f, SM / "input/name-that-llm" / f)
import numpy as np
import pandas as pd
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "match_weight", "prompt_group"])
small = pool.groupby("model").sample(n=40, random_state=0).reset_index(drop=True)
small.to_parquet(SM / "input/open-pool/ntl_open_pool.parquet")
del pool
h9 = pd.read_parquet(ROOT / "out/v12/H9/ntl_pool_v12h9.parquet")
LABELS = sorted(h9.model.unique())
parts = []
for i, lab in enumerate(LABELS):
    g = h9[h9.model == lab]
    n = 20 + 3 * i
    new = g[g.source_dataset.astype(str).str.startswith("v12h9/")]
    if len(new):
        parts += [new.sample(n=n // 2, random_state=0), g.drop(new.index).sample(n=n - n // 2, random_state=0)]
    else:
        parts.append(g.sample(n=n, random_state=0))
sh9 = pd.concat(parts).reset_index(drop=True)
del h9
P9 = SM / "input/deb-pool/ntl_pool_v12h9.parquet"
sh9.to_parquet(P9, index=False)
P9_MD5 = hashlib.md5(P9.read_bytes()).hexdigest()
c9 = sh9.model.value_counts()
W_MIN, W_MAX = len(sh9) / 18 / c9.max(), len(sh9) / 18 / c9.min()
print(f"작은 11/18 풀 {len(small)}행 | 작은 H9 풀 {len(sh9)}행 (새 행 {int(sh9.source_dataset.astype(str).str.startswith('v12h9/').sum())}), "
      f"md5 {P9_MD5}, 기대 가중치 최소 {W_MIN:.3f} / 최대 {W_MAX:.3f}", flush=True)
tiny = SM / "tiny_base"
shutil.copytree(ROOT / "out/v10/ntl_deb_base", tiny)
cfg = json.load(open(tiny / "config.json"))
cfg.update(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=2, pooler_hidden_size=32, dtype="float32")
json.dump(cfg, open(tiny / "config.json", "w"), indent=1)
import torch
from transformers import AutoConfig, AutoModel
torch.manual_seed(0)
AutoModel.from_config(AutoConfig.from_pretrained(tiny)).save_pretrained(tiny, safe_serialization=False)  # '사전학습' 가중치 역할(무작위)
print(f"작은 DeBERTa config {tiny}", flush=True)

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


H9, H9R = RUN / "v12h9_deb.ipynb", RUN / "v12h9r_deb.ipynb"
ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


W = SM / "work"
rc, outA = step("A ('v10 Stage 1' 흉내, 11/18 작은 풀)", H9, {
    "deb_file_tag": "smk0", "deb_stage1_init": None, "deb_stage1_pool_file": None, "deb_stage1_lr": 2e-5, "deb_stage1_warmup": 0.1,
    "deb_stage1_seed_offset": 0, "deb_stage1_epochs_total": 1, "deb_skip_full": True})
check(rc == 0 and "== DEB RUN DONE ==" in outA and (W / "ntl_deb_smk0_stage1.pt").exists(), "A 끝까지 실행, Stage 1 가중치")
mA = re.search(r"\[deb-stage1\] 행 ([\d,]+)개", outA)
check(mA and mA.group(1) == f"{len(small):,}" and "Stage 1b 풀 파일" not in outA, f"A는 11/18 작은 풀 ({mA.group(1) if mA else None}행)")
curveA = pd.read_csv(W / "deb_curve_smk0.csv")
endA = curveA[curveA.stage == "deb-stage1"].dropna(subset=["val_loss"]).iloc[-1]
print(f"A Stage 1 끝 검증: loss {endA.val_loss:.5f}, BA {endA.val_ba:.5f}", flush=True)

H9X = {"deb_file_tag": "smk1", "deb_stage1_init": "ntl_deb_smk0_stage1.pt", "deb_stage1_pool_md5": P9_MD5}  # 나머지는 노트북 기본값(H9)
rc, outM = step("M (H9, 풀 md5 틀림)", H9, {**H9X, "deb_stage1_pool_md5": "0" * 32}, stop_at=1)
check(rc != 0 and "Stage 1b 풀 md5" in outM and not (W / "ntl_deb_smk1_stage1_ckpt.pt").exists(), "M md5가 틀리면 학습 전에 멈춤")

rc, outB1 = step("B1 (H9, 즉시 멈춤)", H9, H9X, stop_at=1)
check(rc == 3 and (W / "ntl_deb_smk1_stage1_ckpt.pt").exists() and not (W / "ntl_deb_smk1_stage1.pt").exists(), "B1 체크포인트 저장 후 멈춤")
check(f"md5 {P9_MD5}" in outB1 and f"-> 라벨 밖·train과 같은 지문 0행 제거 -> {len(sh9):,}행" in outB1, "B1 H9 풀 파일 md5 출력, 라벨·train 중복 제거 0행")
check("Open Pool: 720개 지문" in outB1, "1장 셀(n-gram 등)이 읽는 Open Pool은 11/18 작은 풀 그대로 (720행)")
check("train prompt_id와 같은 풀 행 0개를 뺍니다" in outB1, "B1 P0 다시 걸어 0행")
mw = re.search(r"행 가중치\(라벨 균형\): 최소 ([\d.]+) / 최대 ([\d.]+) / 평균 ([\d.]+)", outB1)
check(mw and abs(float(mw.group(1)) - W_MIN) < 6e-4 and abs(float(mw.group(2)) - W_MAX) < 6e-4 and mw.group(3) == "1.000",
      f"B1 행 가중치 = 직접 계산 ({mw.groups() if mw else None} vs {W_MIN:.3f}/{W_MAX:.3f})")
m = re.search(r"\[deb-stage1\] val 0/(\d+): loss ([\d.]+), BA ([\d.]+)", outB1)
check(m and abs(float(m.group(2)) - endA.val_loss) < 0.003 and abs(float(m.group(3)) - endA.val_ba) < 0.003,
      f"B1 0스텝 검증 = A Stage 1 끝 값 ({m.groups() if m else None} vs {endA.val_loss:.4f}/{endA.val_ba:.4f})")
m2 = re.search(r"\[deb-stage1\] 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+) \| 최대 lr 본체 ([\d.e-]+) / 헤드 ([\d.e-]+) \| 배치 seed (\d+)", outB1)
if m2:
    n = int(m2.group(2))
    check(m2.group(1) == f"{len(sh9):,}" and n == math.ceil(len(sh9) / 16) and int(m2.group(3)) == max(1, int(n * 0.05))
          and float(m2.group(4)) == 1e-5 and float(m2.group(5)) == 2e-4 and m2.group(6) == "43",
          f"B 행 = 작은 H9 풀, 스텝 = ceil(행/16), warmup = int(스텝 x 0.05), lr 1e-5 / 2e-4, 배치 seed 43 ({m2.groups()})")
else:
    check(False, "B 학습 줄")
check("Stage 1b 함" in outB1, "B 시작 가중치 md5 출력, Stage 1b 함")

rc, outB2 = step("B2 (H9, 체크포인트에서 이어 하기)", H9, H9X)
check(rc == 0 and "체크포인트에서 이어 하기: 0/" in outB2 and "== DEB RUN DONE ==" in outB2, "B2 이어 해서 끝까지")
check(all((W / f).exists() for f in ("ntl_deb_smk1_stage1.pt", "ntl_deb_smk1_full.pt", "ntl_deb_smk1_oof.npz", "deb_curve_smk1.csv"))
      and not (W / "ntl_deb_smk1_stage1_ckpt.pt").exists(), "B2 파일 (체크포인트는 지워짐)")
ck = torch.load(W / "ntl_deb_smk1_full.pt", map_location="cpu", weights_only=True)
check(ck["cfg"]["deb_stage1_pool_file"] == "ntl_pool_v12h9.parquet" and ck["cfg"]["deb_stage1_pool_md5"] == P9_MD5
      and ck["cfg"]["deb_stage1_init"] == "ntl_deb_smk0_stage1.pt" and ck["cfg"]["deb_stage1_lr"] == 1e-5,
      f"저장 cfg에 deb_stage1_pool_file / md5 / init / lr ({ck['cfg'].get('deb_stage1_pool_file')}, {ck['cfg'].get('deb_stage1_pool_md5')})")
s1a = torch.load(W / "ntl_deb_smk0_stage1.pt", map_location="cpu", weights_only=True)["state"]
s1b = torch.load(W / "ntl_deb_smk1_stage1.pt", map_location="cpu", weights_only=True)["state"]
diff = max(float((s1a[k].float() - s1b[k].float()).abs().max()) for k in s1a if s1a[k].is_floating_point())
check(diff > 0, f"Stage 1b가 가중치를 바꿈 (최대 차이 {diff:.3g})")
z = np.load(W / "ntl_deb_smk1_oof.npz")
ref = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
check(sorted(z.files) == ["fold", "ids", "oof", "y"] and z["oof"].shape == (2699, 18) and (z["fold"] == ref["fold"]).all()
      and (z["y"] == ref["y"]).all(), f"H9 OOF 키 {sorted(z.files)}, 모양 {z['oof'].shape}, fold = 커널 분할")

rc, outB3 = step("B3 (H9, 다 끝난 뒤 다시)", H9, H9X)
check(rc == 0 and "저장된 DeBERTa Stage 1 가중치를 사용합니다" in outB3 and "이미 끝난 fold [0, 1, 2, 3, 4]" in outB3
      and "저장된 전체 학습 모델을 사용합니다" in outB3 and "[deb-stage1]" not in outB3, "B3 모두 건너뜀")

# 서버에는 /content가 없어 실행 사본의 Colab 준비 셀(H9r 설정이 든 NTL_CFG)이 건너뛰어지므로, make_deb_run.py에 준 H9r 설정을 여기서도 줌
rc, outR = step("R (H9r)", H9R, {"deb_file_tag": "smk1r", "deb_stage1_init": "ntl_deb_smk1_stage1.pt", "deb_stage1b": False, "deb_skip_full": True,
                                 "deb_stage1_pool_md5": P9_MD5})
check(rc == 0 and "== DEB RUN DONE ==" in outR and "Stage 1b 없음" in outR and "deb_skip_full" in outR, "R 끝까지, Stage 1b 없음, 전체 학습 건너뜀")
check((W / "ntl_deb_smk1r_oof.npz").exists() and not (W / "ntl_deb_smk1r_full.pt").exists() and not (W / "ntl_deb_smk1r_stage1.pt").exists()
      and "[deb-stage1]" not in outR and "Stage 1b 풀 파일" not in outR, "R 파일 (OOF만), 풀을 읽지 않음")
fB = re.findall(r"DeBERTa Stage 1 fold 0 BA: ([\d.]+)", outB3)
fR = re.findall(r"DeBERTa Stage 1 fold 0 BA: ([\d.]+)", outR)
print(f"Stage 1 fold 0 BA: B3(H9 Stage 1b) {fB}, R {fR}", flush=True)
check(fB and fR and fB[0] == fR[0], "R의 Stage 1 = H9 Stage 1b (fold 0 BA 같음)")
zr = np.load(W / "ntl_deb_smk1r_oof.npz")
check(sorted(zr.files) == ["fold", "ids", "oof", "y"] and zr["oof"].shape == (2699, 18) and (zr["ids"] == z["ids"]).all()
      and (zr["fold"] == ref["fold"]).all(), f"H9r OOF 키·모양 {zr['oof'].shape}·ids·fold")
print(f"\n점검 {sum(ok)}/{len(ok)} 맞음, {time.time() - T0:.0f}초", flush=True)
print("== SMOKE 끝 ==" if all(ok) else "== SMOKE 실패 ==", flush=True)
