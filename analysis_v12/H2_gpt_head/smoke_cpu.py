"""실험 12-H2 실행 사본의 동작 점검 (CPU, 작은 DeBERTa, 작은 풀). 숫자는 의미 없고 코드 경로만 봅니다.
(analysis_v11/H4_deb_stage1_ep2/smoke_cpu.py를 복사해 고침)

실제 실행 사본(out/v12/H2/work/run/v12h2_deb.ipynb, v12h2s43_deb.ipynb, v12h2c1_deb.ipynb)의 셀을 그대로 exec합니다
(Colab 준비 셀은 /content가 없어 건너뛰므로, make_deb_run.py에 준 덮어쓰기를 NTL_CFG로 같이 줌).
- 0: 고정판 풀 전체로 G1 행 수 확인(노트북 1장 + deb_gpt_pool과 같은 규칙). 기대 75,447행, 라벨별 luna 18,874 / terra 15,697 / sol 14,720 /
     gpt-5.5 14,315 / astra 11,841, 뺀 GPT 행 42, 가중치 최소 0.799 / 최대 1.274 (설계 3.2절).
- 입력: train/test는 대회 파일, 풀은 고정판에서 라벨당 40행을 뽑은 작은 파일(prompt_group 포함), DeBERTa는 ntl_deb_base의 토크나이저 +
  층 2개·hidden 32의 작은 config. 시작 가중치 smk_init.pt = 작은 모델 + 무작위 18-way 헤드(H4 Stage 1b 역할, fp16 저장).
- A: H2(tag smka, G1 파일 ntl_deb_smka_g1.pt), NTL_STOP_AT = 1 -> 0스텝 점검, G1 0스텝 검증 뒤 체크포인트 저장하고 멈춤
- B: 같은 설정으로 다시 -> G1 체크포인트에서 이어 해서 G1, G2 fold 5개, 전체 학습, test 로짓까지
- C: S43(tag smks, deb_g2_seed 43, deb_g1_must_exist) -> smka의 G1을 불러 G1 건너뜀, fold OOF만
- D: C1(tag smkc, deb_g1_skip) -> 0스텝 점검 뒤 G1 없이 G2 fold OOF만
- E: S43 설정에 없는 G1 파일 이름 -> 멈춤(G1을 다시 학습하지 않음)
점검: 파일 이름, OOF 키·모양 [2,699 x 5]·cols·ids·fold, test 모양 [n_test x 5], 저장 cfg(deb_gpt_head, deb_stage1_init, G1 설정),
G1 학습 줄(행·스텝·warmup·lr·seed 42), G2 seed 42/43, G2 학습 행이 GPT 행뿐인지, C의 G2 시작 모델 = B의 G2 시작 모델.
사용: OMP_NUM_THREADS=1 out/v11/H4/smoke/venv/bin/python -I analysis_v12/H2_gpt_head/smoke_cpu.py > analysis_v12/H2_gpt_head/logs/smoke_cpu.log 2>&1
"""
import json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SM = ROOT / "out/v12/H2/smoke"
RUN = ROOT / "out/v12/H2/work/run"
BASE = {"use_lora": False, "ngram_train_weights": [12.0], "deb_grad_ckpt": True}  # make_deb_run.py의 BASE
SMOKE = {"force_lora": True, "deb_val_points": [4, 2], "deb_g1_val_points": 3, "deb_stage2_epochs": 1, "deb_batch_size": 8}
S43X = {"deb_g2_seed": 43, "deb_file_tag": "v12h2s43", "deb_skip_full": True, "deb_g1_must_exist": True}  # 실행 사본과 같은 덮어쓰기
C1X = {"deb_g1_skip": True, "deb_file_tag": "v12h2c1", "deb_skip_full": True}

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
        except AssertionError as e:  # E 단계(G1 파일 없음)의 멈춤. expq가 Traceback 문자열을 실패로 보므로 한 줄로만 찍음
            print(f"AssertionError (cell {i}): {e}", flush=True)
            sys.exit(4)
    sys.exit(0)

T0 = time.time()
ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


import numpy as np
import pandas as pd

GPT = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"]
# 0. 풀 전체로 G1 행 수 (노트북 1장의 풀 정리 + deb_gpt_pool 규칙)
LABELS = json.load(open(RUN / "v12h2_deb.ipynb", encoding="utf-8"))  # 라벨 목록은 노트북 CFG 셀에서 읽음
src = "".join(next(c for c in LABELS["cells"] if "".join(c["source"]).startswith("import gc, glob, json"))["source"])
LABELS = eval(re.search(r"LABELS = (\[.*?\])\n", src, re.S).group(1))
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
train["text"] = train["text"].astype(str)
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "match_weight", "prompt_group"])
pool = pool[pool.model.isin(LABELS)].reset_index(drop=True)
norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
pool = pool[~pool.text.map(norm).isin(set(train.text.map(norm)))].reset_index(drop=True)
tail = pool.prompt_group.fillna("").astype(str).str.split(":").str[-1]
drop = tail.isin(set(train.prompt_id.astype(str))).values
gdrop = drop & pool.model.isin(GPT).values
gp = pool[~drop & pool.model.isin(GPT).values]
cnt = gp.model.value_counts()
w = len(gp) / 5 / cnt
print(f"풀(정리 뒤) {len(pool):,}행 | G1 GPT 행 {len(gp):,} | 라벨별 {cnt.to_dict()} | 뺀 GPT 행 {int(gdrop.sum())} "
      f"{pool.model[gdrop].value_counts().to_dict()} | 가중치 최소 {w.min():.3f} / 최대 {w.max():.3f}", flush=True)
check(len(gp) == 75447 and int(gdrop.sum()) == 42 and cnt.to_dict() == {"gpt-5.6-luna": 18874, "gpt-5.6-terra": 15697, "gpt-5.6-sol": 14720,
                                                                     "gpt-5.5": 14315, "gpt-6-astra": 11841},
      "G1 행 수 75,447, 라벨별 수, 뺀 GPT 행 42 (설계 3.2절)")
check(abs(w.min() - 0.799) < 0.0005 + 1e-9 and abs(w.max() - 1.274) < 0.0005 + 1e-9, "G1 가중치 최소 0.799 / 최대 1.274")
small = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "match_weight", "prompt_group"])
small = small.groupby("model").sample(n=40, random_state=0).reset_index(drop=True)
del pool, gp

shutil.rmtree(SM, ignore_errors=True)
(SM / "input/name-that-llm").mkdir(parents=True)
(SM / "input/open-pool").mkdir(parents=True)
(SM / "input/deb-init").mkdir(parents=True)
(SM / "work").mkdir()
for f in ("train.csv", "test.csv", "sample_submission.parquet"):
    os.symlink(ROOT / "data/name-that-llm" / f, SM / "input/name-that-llm" / f)
small.to_parquet(SM / "input/open-pool/ntl_open_pool.parquet")
tiny = SM / "tiny_base"
shutil.copytree(ROOT / "out/v10/ntl_deb_base", tiny)
cfg = json.load(open(tiny / "config.json"))
cfg.update(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=2, pooler_hidden_size=32, dtype="float32")
json.dump(cfg, open(tiny / "config.json", "w"), indent=1)
import torch
from transformers import AutoConfig, AutoModel
torch.manual_seed(0)
bb = AutoModel.from_config(AutoConfig.from_pretrained(tiny))
bb.save_pretrained(tiny, safe_serialization=False)  # '사전학습' 가중치 역할(무작위)
state = {f"backbone.{k}": v for k, v in bb.state_dict().items()}
state["head.weight"], state["head.bias"] = torch.randn(len(LABELS), 32) * 0.5, torch.randn(len(LABELS)) * 0.5
state = {k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}
torch.save({"state": state, "cfg": {"deb_pooling": "mean", "deb_pool_mode": "full"}, "labels": LABELS}, SM / "input/deb-init/smk_init.pt")
print(f"작은 풀 {len(small)}행, 작은 DeBERTa config {tiny}, 시작 가중치 {SM / 'input/deb-init/smk_init.pt'}", flush=True)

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


H2, S43, C1 = RUN / "v12h2_deb.ipynb", RUN / "v12h2s43_deb.ipynb", RUN / "v12h2c1_deb.ipynb"
W = SM / "work"
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
ids_ref = train.id.astype(str).values
n_test = len(pd.read_csv(ROOT / "data/name-that-llm/test.csv"))
AX = {"deb_file_tag": "smka", "deb_g1_file": "ntl_deb_smka_g1.pt", "deb_stage1_init": "smk_init.pt"}

rc, outA = step("A (H2, 즉시 멈춤)", H2, AX, stop_at=1)
check(rc == 3 and (W / "ntl_deb_smka_g1_ckpt.pt").exists() and not (W / "ntl_deb_smka_g1.pt").exists(), "A G1 체크포인트 저장 후 멈춤")
m = re.search(r"0스텝 점검 \(train GPT (\d+)행\): .*최대 절대 차이 ([\d.]+) .*-> 통과", outA)
check(m and m.group(1) == "750" and float(m.group(2)) <= 0.05, f"A 0스텝 점검 통과, GPT 750행 ({m.groups() if m else None})")
check("md5" in outA and "smk_init.pt" in outA, "A 시작 가중치 경로·md5 출력")
m2 = re.search(r"\[deb-g1\] 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+) \| 최대 lr 본체 ([\d.e-]+) / 헤드 ([\d.e-]+) \| 배치 seed (\d+)", outA)
ng = int(re.search(r"Stage G1 데이터: ([\d,]+)행", outA).group(1).replace(",", "")) if "Stage G1 데이터" in outA else None
print(f"A G1 학습 줄 {m2.groups() if m2 else None}, G1 데이터 {ng}행", flush=True)
if m2:
    n = int(m2.group(2))
    check(int(m2.group(1).replace(",", "")) == ng and n == math.ceil(math.ceil(ng / 8) / 2) and int(m2.group(3)) == max(1, int(n * 0.05))
          and float(m2.group(4)) == 1e-5 and float(m2.group(5)) == 2e-4 and m2.group(6) == "42",
          "A G1 행 = GPT 풀 행, 스텝 = ceil(ceil(행/8)/2), warmup = int(스텝 x 0.05), lr 1e-5 / 2e-4, 배치 seed 42")
else:
    check(False, "A G1 학습 줄")
check(re.search(r"\[deb-g1\] val 0/\d+: loss", outA) is not None, "A G1 0스텝 검증 기록")

rc, outB = step("B (H2, 체크포인트에서 이어 하기)", H2, AX)
check(rc == 0 and "체크포인트에서 이어 하기: 0/" in outB and "== DEB RUN DONE ==" in outB, "B 이어 해서 끝까지")
check(all((W / f).exists() for f in ("ntl_deb_smka_g1.pt", "ntl_deb_smka_full.pt", "ntl_deb_smka_oof.npz", "ntl_deb_smka_test.npy", "deb_curve_smka.csv"))
      and not (W / "ntl_deb_smka_g1_ckpt.pt").exists(), "B 파일 (G1·전체·OOF·test·곡선, 체크포인트는 지워짐)")
z = np.load(W / "ntl_deb_smka_oof.npz")
check(sorted(z.files) == sorted(["oof", "ids", "y", "fold", "cols"]) and z["oof"].shape == (2699, 5) and z["oof"].dtype == np.float32
      and list(z["cols"]) == GPT and (z["ids"] == ids_ref).all() and (z["y"] == v4["y"]).all() and (z["fold"] == v4["fold"]).all(),
      f"B OOF 키 {sorted(z.files)}, 모양 {z['oof'].shape} {z['oof'].dtype}, cols, ids, y, fold(= Kaggle 분할)")
check(np.abs(z["oof"]).sum(1).min() > 0, "B OOF 모든 행(GPT가 아닌 행 포함)에 값이 있음")
tz = np.load(W / "ntl_deb_smka_test.npy")
check(tz.shape == (n_test, 5), f"B test 모양 {tz.shape} (기대 ({n_test}, 5))")
ck = torch.load(W / "ntl_deb_smka_full.pt", map_location="cpu", weights_only=True)
c = ck["cfg"]
check(ck["labels"] == GPT and ck["state"]["head.weight"].shape == (5, 32) and c["deb_gpt_head"] is True and c["deb_stage1_init"] == "smk_init.pt"
      and c["deb_g1_lr"] == 1e-5 and c["deb_g1_warmup"] == 0.05 and c["deb_g1_epochs"] == 1 and c["deb_g2_seed"] == 42,
      "저장 cfg에 deb_gpt_head / deb_stage1_init / G1 설정, labels = GPT 5, 헤드 [5 x hidden]")
g1s = torch.load(W / "ntl_deb_smka_g1.pt", map_location="cpu", weights_only=True)["state"]
ini = torch.load(SM / "input/deb-init/smk_init.pt", map_location="cpu", weights_only=True)["state"]
diff = float((g1s["head.weight"].float() - ini["head.weight"][:5].float()).abs().max())
check(diff > 0, f"G1이 헤드를 바꿈 (시작 헤드 GPT 5행과 최대 차이 {diff:.3g})")
fold_lines = re.findall(r"fold (\d): 학습 GPT 행 (\d+)개, 예측 행 (\d+)개\(GPT (\d+)개\)", outB)
y = v4["y"]
exp = [(str(k), str(int(((v4["fold"] != k) & (y < 5)).sum())), str(int((v4["fold"] == k).sum())), str(int(((v4["fold"] == k) & (y < 5)).sum())))
       for k in range(5)]
check(fold_lines == exp, f"B G2 fold별 학습 GPT 행 / 예측 행 / fold GPT 행 = {fold_lines}")
check(all(f"[deb-g2-fold{k}] 행 {exp[k][1]}개" in outB for k in range(5)) and len(re.findall(r"\[deb-g2-fold\d\] .*배치 seed 42\(", outB)) == 5,
      "B G2 학습 줄 행 수, 배치 seed 42")
# 이 서버의 smoke venv는 scikit-learn 1.9.1이라 자체 분할 비교 줄은 False가 나옵니다(H4 smoke도 같음, Colab 1.6.1에서는 True).
# 실행 사본은 어느 쪽이든 oof_v4.npz의 Kaggle 분할로 바꿔 쓰므로, 바꾼 뒤의 KFold BA(0.3145)와 OOF의 fold를 봅니다.
check("프롬프트 그룹 KFold BA: 0.3145" in outB and "StratifiedGroupKFold가 Kaggle 커널 분할과 같은가:" in outB,
      "B fold 분할 = Kaggle 커널 (oof_v4 분할로 바꾼 뒤 KFold BA 0.3145, OOF fold는 위에서 확인)")
sB = re.search(r"G2 시작 모델의 train GPT 750행 5-way 정확도 ([\d.]+), BA ([\d.]+)", outB)

rc, outC = step("C (S43)", S43, {**S43X, "deb_g1_file": "ntl_deb_smka_g1.pt", "deb_file_tag": "smks", "deb_stage1_init": "smk_init.pt"})
check(rc == 0 and "== DEB RUN DONE ==" in outC and "저장된 G1 가중치를 사용합니다(G1 건너뜀)" in outC and "[deb-g1]" not in outC
      and "deb_skip_full" in outC, "C 끝까지, G1 건너뜀, 전체 학습 건너뜀")
check(len(re.findall(r"\[deb-g2-fold\d\] .*배치 seed 43\(", outC)) == 5, "C G2 배치 seed 43")
sC = re.search(r"G2 시작 모델의 train GPT 750행 5-way 정확도 ([\d.]+), BA ([\d.]+)", outC)
check(sB and sC and sB.groups() == sC.groups(), f"C의 G2 시작 모델 = B의 G2 시작 모델 ({sB.groups() if sB else None} / {sC.groups() if sC else None})")
zc = np.load(W / "ntl_deb_smks_oof.npz")
check(zc["oof"].shape == (2699, 5) and not (W / "ntl_deb_smks_full.pt").exists() and not (W / "ntl_deb_smks_test.npy").exists()
      and not np.array_equal(zc["oof"], z["oof"]), "C 파일 (OOF만, B와 다른 값)")

rc, outD = step("D (C1)", C1, {**C1X, "deb_file_tag": "smkc", "deb_g1_file": "ntl_deb_smka_g1.pt", "deb_stage1_init": "smk_init.pt"})
check(rc == 0 and "== DEB RUN DONE ==" in outD and "G1 없이" in outD and "[deb-g1]" not in outD and "-> 통과" in outD
      and "저장된 G1 가중치" not in outD, "D 끝까지, 0스텝 점검 뒤 G1 없이 G2")
zd = np.load(W / "ntl_deb_smkc_oof.npz")
check(zd["oof"].shape == (2699, 5) and not (W / "ntl_deb_smkc_full.pt").exists() and not (W / "ntl_deb_smkc_g1.pt").exists()
      and not (W / "ntl_deb_smka_g1.pt").stat().st_mtime > (W / "ntl_deb_smka_oof.npz").stat().st_mtime + 1, "D 파일 (OOF만, G1 파일을 만들거나 덮지 않음)")

rc, outE = step("E (S43, G1 파일 없음)", S43, {**S43X, "deb_g1_file": "ntl_deb_nothere_g1.pt", "deb_file_tag": "smke", "deb_stage1_init": "smk_init.pt"})
check(rc != 0 and "deb_g1_must_exist" in outE and "[deb-g1]" not in outE, "E G1 결과가 없으면 멈춤 (G1을 다시 학습하지 않음)")

print(f"\n점검 {sum(ok)}/{len(ok)} 맞음, {time.time() - T0:.0f}초", flush=True)
print("== SMOKE 끝 ==" if all(ok) else "== SMOKE 실패 ==", flush=True)
