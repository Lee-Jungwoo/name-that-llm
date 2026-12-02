"""실험 14-H2 실행 사본의 동작 점검 (CPU, 작은 무작위 CANINE). 숫자(BA 등)는 의미 없고 코드 경로만 봅니다.
(analysis_v12/H9_clean_pool_s1b/smoke_cpu.py를 복사해 CANINE·탐침·fold 부분 실행·H2s로 바꿨습니다.)

실제 실행 사본(out/v14/H2/run/p0.ipynb, main.ipynb, main_s.ipynb)의 셀을 그대로 exec합니다(Colab 준비 셀은 /content가 없어 건너뜀).
CANINE은 CanineTokenizer + 층 2개·hidden 32의 작은 config를 무작위로 새로 만든 것입니다(사전학습 가중치 역할).
- U: 탐침 규칙 h2_probe_choose를 가짜 메모리 값으로 직접 확인.
- A (P0, 진짜 Open Pool 11/18 고정판): 표본 풀 = v12-H6 Stage 1 표본(지문 md5 순서까지)인지, 44,984행·라벨별 약 2,500인지(T3),
  탐침(가짜 메모리 16 x 1 = 15.0GiB → 8 x 2, 가짜 비정상 손실 auto → fp32로 바꿔 다시), Stage 1 몇 스텝(예산으로 멈춤),
  fold 0 Stage 2 → fold 0 OOF 조각(oof [540 x 18], idx = Kaggle fold 0 행, ids, y), 끝 표시 줄 "== H2 P0 DONE ==".
- B (본 학습, 작은 풀, h2_stage1_max_h 아주 작게): 시간 멈춤 → "== H2 FAIL ==", 학습 안 함.
- C1 (본 학습, 작은 풀, NTL_STOP_AT = 1): 탐침(16 x 1) 뒤 0스텝에서 체크포인트 저장하고 멈춤.
- C2 (같은 폴더 다시): probe.json을 다시 씀, 체크포인트에서 이어 Stage 1 → Stage 2 fold 5개 + 전체 → OOF(oof, test, y, fold, ids, test_ids), fold 가중치 5개.
- D (H2s, 같은 폴더): C의 Stage 1 가중치에서 Stage 2만, 배치 seed 142, 전체 학습 없음, OOF가 C와 다름.
사용: out/v11/H4/smoke/venv/bin/python -I analysis_v14/H2_canine/smoke_cpu.py > analysis_v14/H2_canine/logs/smoke_cpu.log 2>&1
"""
import ast, hashlib, json, math, os, re, shutil, subprocess, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SM = ROOT / "out/v14/H2/smoke"
RUN = ROOT / "out/v14/H2/run"
H6_ROWS = ROOT / "out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1_rows.npz"  # v12-H6 Stage 1 표본 지문 md5 (읽기만)
SMOKE = {"force_lora": True, "deb_val_points": [4, 2], "deb_stage2_epochs": 1, "h2_probe_steps": 8, "h2_probe_skip": 2,
         "h2_expect_config": {"model_type": "canine", "hidden_size": 32, "downsampling_rate": 4}}

if len(sys.argv) > 1:  # 자식: 실행 사본 하나를 exec
    nb_path, mode = sys.argv[1], sys.argv[2]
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
        except Exception as e:  # 노트북 커널에서는 set_custom_exc가 이 줄을 찍음
            print(f"== H2 FAIL == {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            sys.exit(4)
        if mode == "sample" and src.startswith("# v14-H2: 이 셀의"):
            np = g["np"]
            dp, w = g["deb_stage1_pool"]()
            md5 = [hashlib.md5(t.encode()).hexdigest() for t in dp.text]
            ref = np.load(H6_ROWS)
            cnt = dp.model.value_counts()
            same_order = len(md5) == len(ref["md5"]) and bool((np.array(md5, dtype="U32") == ref["md5"]).all())
            same_set = set(md5) == set(ref["md5"].tolist())
            same_lab = len(md5) == len(ref["label"]) and bool((dp.model.map(g["L2I"]).values == ref["label"]).all())
            print(f"SAMPLE_CHECK rows {len(dp)} | 라벨별 최소 {cnt.min()} / 최대 {cnt.max()} | v12-H6 표본 {len(ref['md5'])}행 | "
                  f"md5 순서까지 같음 {same_order} | 집합 같음 {same_set} | 라벨 같음 {same_lab} | 가중치 최소 {w.min():.4f} / 최대 {w.max():.4f}",
                  flush=True)
            del dp, w
    sys.exit(0)

T0 = time.time()
shutil.rmtree(SM, ignore_errors=True)
for d in ("input_full/name-that-llm", "input_full/open-pool", "input_small/name-that-llm", "input_small/open-pool"):
    (SM / d).mkdir(parents=True)
for inp in ("input_full", "input_small"):
    for f in ("train.csv", "test.csv", "sample_submission.parquet"):
        os.symlink(ROOT / "data/name-that-llm" / f, SM / inp / "name-that-llm" / f)
os.symlink(ROOT / "data/open-pool/ntl_open_pool.parquet", SM / "input_full/open-pool/ntl_open_pool.parquet")
import numpy as np
import pandas as pd
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "match_weight", "prompt_group"])
small = pool.groupby("model").sample(n=40, random_state=0).reset_index(drop=True)
small.to_parquet(SM / "input_small/open-pool/ntl_open_pool.parquet")
del pool
import torch
from transformers import AutoModel, CanineConfig, CanineTokenizer
tiny = SM / "tiny_canine"
torch.manual_seed(0)
cfg = CanineConfig(hidden_size=32, intermediate_size=64, num_attention_heads=2, num_hidden_layers=2)
AutoModel.from_config(cfg).save_pretrained(tiny, safe_serialization=False)  # '사전학습' 가중치 역할(무작위)
CanineTokenizer(model_max_length=2048).save_pretrained(tiny)
print(f"작은 CANINE {tiny}: {sorted(p.name for p in tiny.iterdir())} | 작은 풀 {len(small)}행", flush=True)

ENV = dict(os.environ, NTL_DEB_MODEL=str(tiny), NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"), PYTHONUNBUFFERED="1",
           OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
ENV.pop("NTL_STOP_AT", None)
RUN_CFG = {}  # make_deb_run.py RUNS (서버에는 /content가 없어 실행 사본의 Colab 준비 셀이 건너뛰어지므로, 같은 설정을 여기서 줌)
sys.path.insert(0, str(ROOT / "analysis_v14/H2_canine/colab"))
from make_deb_run import BASE, RUNS  # noqa: E402

ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


def step(name, run, inp, work, extra, stop_at=None, mode="run"):
    env = dict(ENV, NTL_INPUT=str(SM / inp), NTL_WORK=str(work), NTL_CFG=json.dumps({**BASE, **RUNS[run], **SMOKE, **extra}))
    if stop_at is not None:
        env["NTL_STOP_AT"] = str(stop_at)
    work.mkdir(parents=True, exist_ok=True)
    print(f"\n######## {name}: {run}.ipynb | NTL_CFG {env['NTL_CFG']}" + (f" | NTL_STOP_AT {stop_at}" if stop_at else ""), flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-I", __file__, str(RUN / f"{run}.ipynb"), mode], env=env, cwd=str(work), capture_output=True, text=True)
    out = r.stdout + r.stderr
    keep = [l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|Loading weights|^\s*$", l)]
    print("\n".join(keep), flush=True)
    print(f"######## {name} 끝: 종료 코드 {r.returncode}, {time.time() - t:.0f}초", flush=True)
    return r.returncode, out


ref = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)

# ---------------------------------------------------------------- U. 탐침 규칙 (가짜 메모리 값)
src21 = next("".join(c["source"]) for c in json.load(open(RUN / "main.ipynb", encoding="utf-8"))["cells"]
             if "".join(c["source"]).startswith("# v14-H2: 이 셀의"))
fn = next(n for n in ast.parse(src21).body if isinstance(n, ast.FunctionDef) and n.name == "h2_probe_choose")
ns = {}
exec(compile(ast.Module([fn], []), "h2_probe_choose", "exec"), ns)
choose = ns["h2_probe_choose"]
cases = [({"16x1": dict(oom=False, peak_gib=13.9)}, (16, 1)), ({"16x1": dict(oom=False, peak_gib=14.0)}, (16, 1)),
         ({"16x1": dict(oom=False, peak_gib=14.01)}, (8, 2)), ({"16x1": dict(oom=True, peak_gib=None)}, (8, 2)),
         ({"16x1": dict(oom=False, peak_gib=None)}, (16, 1))]
for res, want in cases:
    check(choose(res, 14.0) == want, f"U 탐침 규칙 {res['16x1']} -> {choose(res, 14.0)} (기대 {want})")

# ---------------------------------------------------------------- A. P0 (진짜 풀)
wA = SM / "work_A"
rc, outA = step("A (P0, 진짜 Open Pool, 표본 확인)", "p0", "input_full", wA, {
    "deb_stage1_budget_h": 0.01, "h2_require_stage1_done": False, "h2_stage1_max_h": 1000.0,
    "h2_probe_fake": {"peak": {"16x1": 15.0, "8x2": 9.0}, "nonfinite": ["auto"]}}, mode="sample")
check(rc == 0 and "== H2 P0 DONE ==" in outA and "== H2 FAIL ==" not in outA, f"A 끝까지 실행, 끝 표시 줄 (종료 코드 {rc})")
m = re.search(r"SAMPLE_CHECK rows (\d+) \| 라벨별 최소 (\d+) / 최대 (\d+) \| v12-H6 표본 (\d+)행 \| md5 순서까지 같음 (\w+) \| 집합 같음 (\w+) \| 라벨 같음 (\w+)", outA)
check(m and m.group(1) == "44984" and m.group(5) == "True" and m.group(6) == "True" and m.group(7) == "True",
      f"A 표본 풀 44,984행 = v12-H6 Stage 1 표본 (md5 순서·라벨까지) ({m.group(0) if m else None})")
check(m and 2400 <= int(m.group(2)) and int(m.group(3)) <= 2500, f"A 라벨별 약 2,500 ({m.groups()[1:3] if m else None})")
t3 = re.search(r"T3 Stage 1 행 ([\d,]+)개 \(sample\) \| 라벨별 최소 ([\d,]+) / 최대 ([\d,]+)", outA)
check(t3 and t3.group(1) == "44,984", f"A T3 줄 ({t3.group(0) if t3 else None})")
# T1: 서버 scikit-learn(1.9.1)은 분할이 달라 False가 나옴(v12-H9 smoke도 같음, Colab 1.6.1은 True). 실행 사본은 oof_v4 fold로 바꾸므로
# 바꾼 뒤의 "프롬프트 그룹 KFold BA"가 Kaggle 분할 값 0.3145인지 봄
check(re.search(r"T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가: \w+ \| scikit-learn", outA) and "프롬프트 그룹 KFold BA: 0.3145" in outA,
      "A T1 줄 있음, 바꾼 분할의 KFold BA = Kaggle 분할 값 0.3145")
check("T2 백본 config: model_type canine / hidden_size 32 / downsampling_rate 4" in outA, "A T2 줄 (작은 config)")
check(len(re.findall(r"^T5 ", outA, re.M)) == 2, "A T5 줄 2개 (train, Stage 1 풀)")
check(re.search(r"CANINE 입력 확인: numpy 변환 = CanineTokenizer 출력 \(\d+개 중 다른 것 0개", outA), "A numpy 입력 = CanineTokenizer 출력")
pj = json.load(open(wA / "probe.json"))
print("A probe.json:", json.dumps({k: v for k, v in pj.items() if k != "tries"}, ensure_ascii=False), flush=True)
for tr in pj["tries"]:
    print("  try:", json.dumps(tr, ensure_ascii=False), flush=True)
check(len(pj["tries"]) == 2 and pj["tries"][0]["amp"] == "auto" and pj["tries"][0]["nonfinite"] > 0 and pj["tries"][1]["amp"] == "fp32"
      and pj["tries"][1]["nonfinite"] == 0 and pj["deb_amp"] == "fp32", "A fp16 점검: auto에서 비정상 손실 → fp32로 다시")
check(pj["chosen"] == "8x2" and pj["batch_size"] == 8 and pj["grad_accum"] == 2 and all(
      [r["batch"] for r in tr["memory"]] == ["16x1", "8x2"] for tr in pj["tries"]), "A 탐침: 가짜 16 x 1 = 15.0GiB → 8 x 2")
check(pj["stage1_steps"] == math.ceil(math.ceil(44984 / 8) / 2) and pj["longest_chars"] == 2048, f"A 탐침 스텝 {pj['stage1_steps']}, 가장 긴 입력 {pj['longest_chars']}")
check(re.search(r"\[deb-stage1\] 행 44,984개 \| 스텝 2812 \(epoch 1, 실효 배치 16\) \| warmup 281 \| 최대 lr 본체 3e-05 / 헤드 0\.0006 \| 배치 seed 42", outA),
      "A Stage 1 줄 (44,984행, 2,812스텝, warmup 281, lr 3e-5 / 6e-4, seed 42)")
check(re.search(r"T4 Stage 1 스텝 \d+/2812 .* 예산·NTL_STOP_AT 미완료 True", outA), "A T4 줄 (점검이라 예산으로 멈춤)")
check(re.search(r"\[deb-stage2-fold0\] 행 2,159개 \| 스텝 135 \(epoch 1, 실효 배치 16\) .* 최대 lr 본체 2e-05 .* 배치 seed 42", outA),
      "A Stage 2 fold 0 줄 (2,159행, lr 2e-5, seed 42)")
check("deb-stage2-fold1" not in outA and "deb-stage2-full" not in outA, "A fold 0만, 전체 학습 없음")
z = np.load(wA / "ntl_canine_v14h2p0_oof_fold0.npz")
f0 = np.where(ref["fold"] == 0)[0]
check(sorted(z.files) == ["ids", "idx", "oof", "y"] and z["oof"].shape == (540, 18) and (z["idx"] == f0).all() and (z["y"] == ref["y"][f0]).all()
      and np.isfinite(z["oof"]).all(), f"A fold 0 OOF 조각 키 {sorted(z.files)}, 모양 {z['oof'].shape}, idx = Kaggle fold 0")
cur = pd.read_csv(wA / "canine_curve_v14h2p0.csv")
check((cur.stage == "deb-stage1").sum() >= 1 and cur[cur.stage == "deb-stage1"].val_ba.notna().all(), f"A Stage 1 곡선 줄 {(cur.stage == 'deb-stage1').sum()}개 (fold 0)")
tj = json.load(open(wA / "ntl_canine_v14h2p0_times.json"))
check(tj["run"] == "P0" and "deb-stage1" in tj["stats"] and tj["batch"] == [8, 2] and tj["deb_amp"] == "fp32", f"A times.json {tj['batch']} {tj['deb_amp']}")
check(not (wA / "ntl_canine_v14h2p0_oof.npz").exists() and not (wA / "ntl_canine_v14h2p0_full.pt").exists(), "A 전체 OOF·전체 모델 없음")

# ---------------------------------------------------------------- B. 시간 멈춤
wB = SM / "work_B"
rc, outB = step("B (본 학습, 시간 멈춤)", "main", "input_small", wB, {"h2_stage1_max_h": 1e-9})
check(rc == 3 and "== H2 FAIL == 시간 멈춤" in outB and "[deb-stage1]" not in outB and not (wB / "ntl_canine_v14h2_stage1.pt").exists(),
      f"B 시간 멈춤 → 실패 표시, 학습 안 함 (종료 코드 {rc})")

# ---------------------------------------------------------------- C. 본 학습 (작은 풀): 멈춤 → 이어 하기 → 끝까지
wC = SM / "work_C"
rc, outC1 = step("C1 (본 학습, 즉시 멈춤)", "main", "input_small", wC, {}, stop_at=1)
check(rc == 3 and (wC / "ntl_canine_v14h2_stage1_ckpt.pt").exists() and not (wC / "ntl_canine_v14h2_stage1.pt").exists()
      and "== H2 FAIL ==" in outC1, "C1 체크포인트 저장 후 멈춤, 실패 표시")
pjC = json.load(open(wC / "probe.json"))
check(pjC["chosen"] == "16x1" and pjC["deb_amp"] == "auto" and len(pjC["tries"]) == 1, f"C1 탐침 (CPU, 가짜 값 없음) {pjC['chosen']} {pjC['deb_amp']}")
check("T3 Stage 1 행 720개 (full)" in outC1, "C1 T3 작은 풀 720행 (full)")
rc, outC2 = step("C2 (본 학습, 이어 하기)", "main", "input_small", wC, {})
check(rc == 0 and "== H2 MAIN DONE ==" in outC2 and "체크포인트에서 이어 하기: 0/" in outC2, f"C2 이어 해서 끝까지 (종료 코드 {rc})")
check("[probe] 앞 실행의 탐침 결과를 씁니다: 16x1" in outC2 and "[probe] auto 16x1 2048자 입력" not in outC2, "C2 탐침을 다시 하지 않고 probe.json을 씀")
check(all(f"deb-stage2-fold{k}" in outC2 for k in range(5)) and "deb-stage2-full" in outC2, "C2 fold 5개 + 전체")
zC = np.load(wC / "ntl_canine_v14h2_oof.npz")
check(sorted(zC.files) == ["fold", "ids", "oof", "test", "test_ids", "y"] and zC["oof"].shape == (2699, 18) and (zC["fold"] == ref["fold"]).all()
      and (zC["y"] == ref["y"]).all() and zC["test"].shape[1] == 18 and np.isfinite(zC["oof"]).all(), f"C2 OOF 키 {sorted(zC.files)}, 모양, fold = 커널 분할")
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
check((zC["ids"] == v10["ids"].astype(str)).all(), "C2 OOF ids = oof_v10 ids (T6)")
check(all((wC / f"ntl_canine_v14h2_fold{k}.pt").exists() for k in range(5)) and (wC / "ntl_canine_v14h2_full.pt").exists()
      and not (wC / "ntl_canine_v14h2_stage1_ckpt.pt").exists(), "C2 fold 가중치 5개 + 전체, 체크포인트 지워짐")
ck = torch.load(wC / "ntl_canine_v14h2_fold0.pt", map_location="cpu", weights_only=True)
check(ck["cfg"]["deb_file_tag"] == "v14h2" and ck["cfg"]["deb_max_len"] == 2048 and ck["cfg"]["deb_stage1_lr"] == 3e-5, "C2 저장 cfg")

# ---------------------------------------------------------------- D. H2s
rc, outD = step("D (H2s)", "main_s", "input_small", wC, {})
check(rc == 0 and "== H2 H2S DONE ==" in outD and "Stage 1b 없음" in outD and "[deb-stage1]" not in outD, f"D 끝까지, Stage 1 없음 (종료 코드 {rc})")
check(re.search(r"\[deb-stage2-fold0\] .* 배치 seed 142\(\+epoch\)", outD) and "deb-stage2-full" not in outD, "D Stage 2 배치 seed 142, 전체 학습 없음")
zD = np.load(wC / "ntl_canine_v14h2s_oof.npz")
check(sorted(zD.files) == ["fold", "ids", "oof", "y"] and (zD["fold"] == ref["fold"]).all() and not np.allclose(zD["oof"], zC["oof"]),
      "D OOF 키, fold, H2와 다름")
check(not any((wC / f"ntl_canine_v14h2s_fold{k}.pt").exists() for k in range(5)), "D fold 가중치 저장 안 함")
fC = re.findall(r"CANINE Stage 1 fold 0 BA: ([\d.]+)", outC2)
fD = re.findall(r"CANINE Stage 1 fold 0 BA: ([\d.]+)", outD)
check(fC and fD and fC[0] == fD[0], f"D의 Stage 1 = C의 Stage 1 (fold 0 BA {fC} / {fD})")
print(f"\n점검 {sum(ok)}/{len(ok)} 맞음, {time.time() - T0:.0f}초", flush=True)
print("== SMOKE 끝 ==" if all(ok) else "== SMOKE 실패 ==", flush=True)
