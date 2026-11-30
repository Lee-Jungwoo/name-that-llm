"""실험 12-H5 실행 사본의 동작 점검 (CPU, 작은 DeBERTa, 작은 풀). 숫자는 의미 없고 코드 경로만 봅니다.
(analysis_v12/H2_gpt_head/smoke_cpu.py를 복사해 고침)

실제 실행 사본(out/v12/H5/work/run/v12h5_deb.ipynb)의 셀을 그대로 exec합니다(Colab 준비 셀은 /content가 없어 건너뛰므로,
make_deb_run.py의 덮어쓰기를 NTL_CFG로 같이 줌). 자식 프로세스는 exec 전에 torch.manual_seed(0)을 겁니다(dropout 같게, 노트북은 그대로).
- 입력: train/test는 대회 파일, 풀은 고정판에서 라벨당 40행, DeBERTa는 ntl_deb_base의 토크나이저 + 층 2개·hidden 32의 작은 config.
  시작 가중치 smk_init.pt = 작은 모델 + 무작위 18-way 헤드(H4 Stage 1b 역할, fp16 저장). Stage 2는 1 epoch(점검용).
- A: H5(tag smka), NTL_STOP_AT = 1 -> C0 fold 0 첫 갱신 전에 멈춤(부분 파일 없음)
- B: 같은 설정으로 끝까지: fold마다 C0 -> p_ref -> H5, 전체 C0 -> p_ref -> C0 test -> H5 -> H5 test
- C: B의 부분 파일을 잘라 새 폴더에서 이어 하기 (C0 fold 0·1·2 끝, p_ref fold 0·1만, H5 fold 0 끝)
     -> C0 fold 0·1 건너뜀, C0 fold 2 다시(p_ref가 없으므로), H5 fold 0 건너뜀, H5 fold 1부터 학습
- D: C 폴더에서 다시 -> 모든 단계 건너뜀(저장된 H5 전체 모델로 test 로짓만)
- E: deb_pair_rank=False(tag smke, fold만) = v11-H4 코드 경로. v11-H4 노트북에서 같은 도구로 만든 실행 사본(tag smk4, Stage 1b 없음,
     fold만)과 OOF가 비트 단위로 같아야 함. B의 C0 fold 0 OOF도 같아야 함(C0 = H4와 같은 코드 경로, R5 전제).
점검: 파일 이름, OOF 키·모양 [2,699 x 18]·ids·y·fold, p_ref 행 = fold 밖 행(R6), 짝 수(fold별 958/958/958/960/958, 전체 1,198),
갱신 수(1 epoch: fold 135, 전체 169), 짝 사용 수(갱신 x 2 x 4), 저장 cfg(deb_pair_*), H5 fold 가중치 5개, 곡선 열, 단계 순서.
사용: OMP_NUM_THREADS=1 out/v11/H4/smoke/venv/bin/python -I analysis_v12/H5_pair_rank/smoke_cpu.py > analysis_v12/H5_pair_rank/logs/smoke_cpu.log 2>&1
"""
import json, math, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SM = ROOT / "out/v12/H5/smoke"
RUN = ROOT / "out/v12/H5/work/run"
BASE = {"use_lora": False, "ngram_train_weights": [12.0], "deb_grad_ckpt": True}  # make_deb_run.py의 BASE
SMOKE = {"force_lora": True, "deb_val_points": [4, 2], "deb_stage2_epochs": 1, "deb_batch_size": 8}

if len(sys.argv) > 1:  # 자식: 실행 사본 하나를 exec
    nb_path, = sys.argv[1:]
    import builtins
    import torch
    torch.manual_seed(0)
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
ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


import numpy as np
import pandas as pd

H5NB = RUN / "v12h5_deb.ipynb"
src = "".join(next(c for c in json.load(open(H5NB, encoding="utf-8"))["cells"]
                   if "".join(c["source"]).startswith("import gc, glob, json"))["source"])
LABELS = eval(re.search(r"LABELS = (\[.*?\])\n", src, re.S).group(1))
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
small = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "match_weight", "prompt_group"])
small = small.groupby("model").sample(n=40, random_state=0).reset_index(drop=True)

shutil.rmtree(SM, ignore_errors=True)
(SM / "input/name-that-llm").mkdir(parents=True)
(SM / "input/open-pool").mkdir(parents=True)
(SM / "input/deb-init").mkdir(parents=True)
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
# v11-H4 노트북의 실행 사본(같은 도구): E의 비교 대상
H4NB = SM / "h4_deb.ipynb"
r = subprocess.run([sys.executable, "-I", str(ROOT / "analysis_v12/H5_pair_rank/colab/make_deb_run.py"), str(ROOT / "name_that_llm_v11_H4.ipynb"),
                    str(H4NB), "{}"], capture_output=True, text=True)
print(r.stdout.strip(), r.stderr.strip()[-300:], flush=True)
print(f"작은 풀 {len(small)}행, 작은 DeBERTa config {tiny}, 시작 가중치 {SM / 'input/deb-init/smk_init.pt'}", flush=True)

ENV = dict(os.environ, NTL_INPUT=str(SM / "input"), NTL_DEB_MODEL=str(tiny),
           NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
ENV.pop("NTL_STOP_AT", None)


def step(name, nb, work, extra, stop_at=None):
    work.mkdir(parents=True, exist_ok=True)
    env = dict(ENV, NTL_WORK=str(work), NTL_CFG=json.dumps({**BASE, **SMOKE, **extra}))
    if stop_at is not None:
        env["NTL_STOP_AT"] = str(stop_at)
    print(f"\n######## {name}: {nb.name} -> {work.name} | NTL_CFG {env['NTL_CFG']}" + (f" | NTL_STOP_AT {stop_at}" if stop_at else ""), flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-I", __file__, str(nb)], env=env, cwd=str(work), capture_output=True, text=True)
    out = r.stdout + r.stderr
    keep = [l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|Loading weights|^\s*$", l)]
    print("\n".join(keep), flush=True)
    print(f"######## {name} 끝: 종료 코드 {r.returncode}, {time.time() - t:.0f}초", flush=True)
    return r.returncode, out


v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
y, fold = v4["y"], v4["fold"]
ids_ref = train.id.astype(str).values
n_test = len(pd.read_csv(ROOT / "data/name-that-llm/test.csv"))
INIT = {"deb_stage1_init": "smk_init.pt"}
WA, WC = SM / "work_a", SM / "work_c"
T = "smka"
F_ = lambda w, t, s: w / f"ntl_deb_{t}{s}"

# ---------------- A
rc, outA = step("A (H5, 즉시 멈춤)", H5NB, WA, {**INIT, "deb_file_tag": T}, stop_at=1)
check(rc == 3 and "[deb-c0-fold0]" in outA and "NTL_STOP_AT 도달" in outA and not F_(WA, T, "c0_oof_partial.npz").exists()
      and not F_(WA, T, "_oof_partial.npz").exists(), "A C0 fold 0에서 멈춤, 부분 OOF 없음")
check("DeBERTa Stage 1 시작 가중치:" in outA and "smk_init.pt (md5" in outA and "Stage 1b 안 함" in outA and "[deb-stage1]" not in outA,
      "A Stage 1 = 시작 가중치 그대로(Stage 1b 학습 없음), 경로·md5 출력")

# ---------------- B
rc, outB = step("B (H5, 끝까지)", H5NB, WA, {**INIT, "deb_file_tag": T})
check(rc == 0 and "== DEB RUN DONE ==" in outB, "B 끝까지 (== DEB RUN DONE ==)")
need = ["c0_oof.npz", "_oof.npz", "c0_oof_partial.npz", "_oof_partial.npz", "_pref.npz", "_full.pt", "_test.npy", "c0_test.npy"] \
    + [f"_fold{k}.pt" for k in range(5)]
miss = [s for s in need if not F_(WA, T, s).exists()]
check(not miss and (WA / f"deb_curve_{T}.csv").exists() and not F_(WA, T, "c0_full.pt").exists()
      and not any(F_(WA, T, f"c0_fold{k}.pt").exists() for k in range(5)),
      f"B 파일 (OOF 둘, 부분 파일 셋, H5 전체·fold 5개, test 둘, 곡선. C0 가중치는 저장 안 함) 없는 것 {miss}")
Z = {}
for arm, s in (("H5", "_oof.npz"), ("C0", "c0_oof.npz")):
    z = Z[arm] = np.load(F_(WA, T, s))
    check(sorted(z.files) == ["fold", "ids", "oof", "y"] and z["oof"].shape == (2699, 18) and z["oof"].dtype == np.float32
          and (z["ids"] == ids_ref).all() and (z["y"] == y).all() and (z["fold"] == fold).all() and np.abs(z["oof"]).sum(1).min() > 0,
          f"B {arm} OOF 키 {sorted(z.files)}, 모양 {z['oof'].shape} {z['oof'].dtype}, ids, y, fold(= Kaggle 분할), 모든 행 채움")
check(not np.array_equal(Z["H5"]["oof"], Z["C0"]["oof"]), "B H5 OOF ≠ C0 OOF")
for s in ("_test.npy", "c0_test.npy"):
    tz = np.load(F_(WA, T, s))
    check(tz.shape == (n_test, 18), f"B {s} 모양 {tz.shape} (기대 ({n_test}, 18))")
pz = dict(np.load(F_(WA, T, "_pref.npz")))
keys = sorted(pz)
exp_keys = sorted(["ids", "s1", "logits_full", "kl0_full"] + [f"{p}{k}" for k in range(5) for p in ("rows", "logits", "kl0_")])
check(keys == exp_keys, f"B p_ref 키 {keys}")
r6 = all((pz[f"rows{k}"] == np.where(fold != k)[0]).all() and pz[f"logits{k}"].shape == ((fold != k).sum(), 18) for k in range(5))
check(r6 and pz["logits_full"].shape == (2699, 18) and pz["s1"].shape == (2699, 18) and (pz["ids"] == ids_ref).all(),
      "B p_ref 행 = fold 밖 행(R6, fold 행 0개), 로짓 모양, 전체 [2,699 x 18]")
ck = torch.load(F_(WA, T, "_full.pt"), map_location="cpu", weights_only=True)
c = ck["cfg"]
check(ck["labels"] == LABELS and c["deb_pair_rank"] is True and c["deb_pair_lambda"] == 0.5 and c["deb_pair_margin"] == 1.0
      and c["deb_pair_kl_beta"] == 0.1 and c["deb_pair_lambda_warmup"] == 0.2 and c["deb_pair_per_micro"] == 4 and c["deb_pair_seed"] == 1000
      and c["deb_stage1_init"] == "smk_init.pt" and c["deb_stage1b"] is False and ck["state"]["head.weight"].dtype == torch.float16,
      "B 저장 cfg에 deb_pair_* (λ 0.5, m 1.0, β 0.1, warmup 0.2, 짝 4개, seed 1000), deb_stage1b False, fp16 저장")
fk = torch.load(F_(WA, T, "_fold0.pt"), map_location="cpu", weights_only=True)
check(fk["cfg"]["deb_pair_rank"] is True and fk["state"]["head.weight"].dtype == torch.float16, "B H5 fold 가중치 fp16, cfg 있음")
# 단계 순서와 학습 줄
starts = re.findall(r"^\[(deb-(?:c0|h5)-(?:fold\d|full))\] 행 ", outB, re.M)
exp_order = [f"deb-{a}-fold{k}" for k in range(5) for a in ("c0", "h5")] + ["deb-c0-full", "deb-h5-full"]
check(starts == exp_order, f"B 단계 순서 {starts}")
EXP_PAIRS = [958, 958, 958, 960, 958]
for k in range(5):
    na = int((fold != k).sum())
    nsteps = math.ceil(math.ceil(na / 8) / 2)
    for a in ("c0", "h5"):
        m = re.search(rf"\[deb-{a}-fold{k}\] 행 ([\d,]+)개 \| 스텝 (\d+) .*\| warmup (\d+) \| 최대 lr 본체 ([\d.e-]+) / 헤드 ([\d.e-]+) \| 배치 seed (\d+)", outB)
        check(m and int(m.group(1).replace(",", "")) == na and int(m.group(2)) == nsteps and int(m.group(3)) == max(1, int(nsteps * 0.1))
              and float(m.group(4)) == 1e-5 and float(m.group(5)) == 2e-4 and m.group(6) == "42",
              f"B {a} fold {k} 학습 줄: 행 {na}, 스텝 {nsteps}, warmup, lr 1e-5 / 2e-4, 배치 seed 42 ({m.groups() if m else None})")
    m = re.search(rf"\[deb-h5-fold{k}\] v12-H5 짝: (\d+)개 \| 무작위 마이크로 배치 (\d+)개/epoch \| 갱신마다 짝 마이크로 배치 2개 x 짝 4개 \| "
                  rf"λ 0.5 \(0 -> 목표 ([\d.]+)스텝\) \| m 1.0 \| β 0.1 \| 짝 seed 1000", outB)
    u = re.search(rf"\[deb-h5-fold{k}\] v12-H5 짝 사용 ([\d,]+)개", outB)
    check(m and int(m.group(1)) == EXP_PAIRS[k] and int(m.group(2)) == math.ceil(na / 8) and abs(float(m.group(3)) - 0.2 * nsteps) < 0.06
          and u and int(u.group(1).replace(",", "")) == nsteps * 2 * 4,
          f"B H5 fold {k}: 짝 {EXP_PAIRS[k]}개, 무작위 마이크로 배치 {math.ceil(na / 8)}개, λ warmup {0.2 * nsteps:.1f}스텝, 짝 사용 {nsteps * 8}개 "
          f"({m.groups() if m else None}, {u.group(1) if u else None})")
    check(re.search(rf"fold {k}: 학습 지문 {na}개, 검증 {(fold == k).sum()}개 \| 학습 짝 {EXP_PAIRS[k]}개 .*\| 짝의 fold {k} 행 0개", outB) is not None
          and re.search(rf"fold {k}: C0 DeBERTa BA [\d.]+ \(V11 [\d.]+, 차이 [+-][\d.]+, R5 ±0.02 안: ", outB) is not None
          and re.search(rf"fold {k}: H5 0스텝 KL\(p_ref ‖ Stage 1\) [\d.]+", outB) is not None,
          f"B fold {k}: 짝·누수 줄, R5 줄(C0 BA vs V11), H5 0스텝 KL 줄")
nfull = math.ceil(math.ceil(2699 / 8) / 2)
m = re.search(r"\[deb-h5-full\] v12-H5 짝: (\d+)개 \| 무작위 마이크로 배치 (\d+)개/epoch", outB)
check(m and int(m.group(1)) == 1198 and int(m.group(2)) == 338 and re.search(rf"\[deb-c0-full\] 행 2,699개 \| 스텝 {nfull} ", outB)
      and re.search(rf"\[deb-h5-full\] 행 2,699개 \| 스텝 {nfull} ", outB), f"B 전체: 짝 1,198개, 마이크로 배치 338개/epoch, 스텝 {nfull}(1 epoch)")
cv = pd.read_csv(WA / f"deb_curve_{T}.csv")
h5r, c0r = cv[cv.stage.str.startswith("deb-h5")], cv[cv.stage.str.startswith("deb-c0")]
check(list(cv.columns) == ["stage", "step", "n_steps", "train_loss", "val_loss", "val_ba", "minutes", "skipped", "overflow",
                           "train_ce", "train_pair", "train_kl", "pair_acc", "lam"]
      and h5r[["train_ce", "train_pair", "train_kl", "pair_acc", "lam"]].iloc[1:].notna().all().all()
      and c0r[["train_ce", "train_pair", "train_kl", "pair_acc", "lam"]].isna().all().all()
      and set(cv.stage) == set(exp_order), f"B 곡선 열(CE·짝·KL·짝 정확도·λ), H5 줄은 값, C0 줄은 빈칸, 단계 {sorted(set(cv.stage))}")
lam_end = h5r[h5r.stage == "deb-h5-fold0"].lam.iloc[-1]
check(abs(lam_end - 0.5) < 1e-9, f"B λ 끝값 0.5 (fold 0 마지막 기록 {lam_end})")

# ---------------- C: 잘라 낸 부분 파일로 이어 하기
shutil.rmtree(WC, ignore_errors=True)
WC.mkdir(parents=True)
c0p = np.load(F_(WA, T, "c0_oof_partial.npz"))
h5p = np.load(F_(WA, T, "_oof_partial.npz"))
keep_c0, keep_h5 = [0, 1, 2], [0]
oc = np.zeros_like(c0p["oof"])
oh = np.zeros_like(h5p["oof"])
for k in keep_c0:
    oc[fold == k] = c0p["oof"][fold == k]
for k in keep_h5:
    oh[fold == k] = h5p["oof"][fold == k]
np.savez(F_(WC, T, "c0_oof_partial.npz"), oof=oc, done=np.array(keep_c0), ids=c0p["ids"])
np.savez(F_(WC, T, "_oof_partial.npz"), oof=oh, done=np.array(keep_h5), ids=h5p["ids"])
np.savez(F_(WC, T, "_pref.npz"), **{k: pz[k] for k in ("ids", "s1", "rows0", "logits0", "kl0_0", "rows1", "logits1")})
rc, outC = step("C (부분 파일에서 이어 하기)", H5NB, WC, {**INIT, "deb_file_tag": T})
startsC = re.findall(r"^\[(deb-(?:c0|h5)-(?:fold\d|full))\] 행 ", outC, re.M)
expC = ["deb-h5-fold1", "deb-c0-fold2", "deb-h5-fold2", "deb-c0-fold3", "deb-h5-fold3", "deb-c0-fold4", "deb-h5-fold4", "deb-c0-full", "deb-h5-full"]
check(rc == 0 and "== DEB RUN DONE ==" in outC and startsC == expC, f"C 학습한 단계 {startsC}")
check("fold 0: (저장된 C0 OOF·p_ref)" in outC and "fold 1: (저장된 C0 OOF·p_ref)" in outC and "fold 2: (저장된 C0 OOF·p_ref)" not in outC
      and "fold 0: (저장된 H5 OOF)" in outC and "이어 하기 상태: C0 끝난 fold [0, 1, 2], H5 끝난 fold [0]" in outC,
      "C 건너뛴 단계: C0 fold 0·1, H5 fold 0 (C0 fold 2는 p_ref가 없어 다시)")
zc = {a: np.load(F_(WC, T, s))["oof"] for a, s in (("H5", "_oof.npz"), ("C0", "c0_oof.npz"))}
same = lambda a, ks: all(np.array_equal(zc[a][fold == k], Z[a]["oof"][fold == k]) for k in ks)
check(same("C0", [0, 1]) and same("H5", [0]) and np.abs(zc["H5"]).sum(1).min() > 0 and np.abs(zc["C0"]).sum(1).min() > 0,
      "C 건너뛴 fold의 OOF = B의 OOF, 모든 행 채움")
pzc = dict(np.load(F_(WC, T, "_pref.npz")))
check(sorted(pzc) == exp_keys and np.array_equal(pzc["logits0"], pz["logits0"]), "C p_ref 키가 다 채워짐, fold 0 p_ref = B")
# ---------------- D: 다 끝난 폴더에서 다시
mt = F_(WC, T, "_full.pt").stat().st_mtime
rc, outD = step("D (다 끝난 폴더에서 다시)", H5NB, WC, {**INIT, "deb_file_tag": T})
check(rc == 0 and "== DEB RUN DONE ==" in outD and not re.search(r"^\[deb-(c0|h5)-", outD, re.M)
      and "저장된 H5 전체 학습 모델을 사용합니다" in outD and "(저장된 C0 p_ref·test 로짓)" in outD
      and F_(WC, T, "_full.pt").stat().st_mtime == mt, "D 모든 단계 건너뜀, 저장된 전체 모델로 test 로짓만")
check(np.array_equal(np.load(F_(WC, T, "_oof.npz"))["oof"], zc["H5"]), "D OOF = C OOF")

# ---------------- E: C0 경로 = v11-H4 코드 경로
WE4, WE5 = SM / "work_e4", SM / "work_e5"
rc4, outE4 = step("E-1 (v11-H4 실행 사본, Stage 1b 없음, fold만)", H4NB, WE4,
                  {**INIT, "deb_file_tag": "smk4", "deb_stage1b": False, "deb_skip_full": True})
rc5, outE5 = step("E-2 (v12-H5 실행 사본, deb_pair_rank=False, fold만)", H5NB, WE5,
                  {**INIT, "deb_file_tag": "smke", "deb_pair_rank": False, "deb_skip_full": True})
e4, e5 = np.load(WE4 / "ntl_deb_smk4_oof.npz")["oof"], np.load(WE5 / "ntl_deb_smke_oof.npz")["oof"]
check(rc4 == 0 and rc5 == 0 and np.array_equal(e4, e5) and "[deb-h5" not in outE5 and "v12-H5 이어 하기" not in outE5,
      f"E deb_pair_rank=False OOF = v11-H4 실행 사본 OOF (비트 단위, 최대 차이 {float(np.abs(e4 - e5).max()):.3g})")
check(np.array_equal(Z["C0"]["oof"][fold == 0], e4[fold == 0]),
      f"E B의 C0 fold 0 OOF = v11-H4 경로 fold 0 OOF (비트 단위, 최대 차이 {float(np.abs(Z['C0']['oof'][fold == 0] - e4[fold == 0]).max()):.3g})")

print(f"\n점검 {sum(ok)}/{len(ok)} 맞음, {time.time() - T0:.0f}초", flush=True)
print("== SMOKE 끝 ==" if all(ok) else "== SMOKE 실패 ==", flush=True)
