"""실험 14-H12 Colab 실행 사본의 동작 점검 (CPU, 작은 무작위 Qwen3). 숫자는 의미 없고 코드 경로·형식만 봅니다.
(analysis_v12/H4_lora_seed_avg/cpu_check.py와 analysis_v12/H2_gpt_head/smoke_cpu.py를 본떠 새로 씀)

실제 실행 사본(colab/make_lora_run.py로 만든 v14h12_H12 / _C0 / _H12r)의 코드 셀을 자식 프로세스에서 그대로 exec합니다.
Colab 준비 셀은 /content가 없어 건너뛰므로, 실행 사본 메타데이터의 NTL_CFG에 점검용 덮어쓰기를 더해 환경 변수로 줍니다.
- 모델: 무작위 작은 Qwen3(18층, hidden 32). 토크나이저는 로컬 캐시의 Qwen2.5-Coder-0.5B(Qwen 계열 BPE). max_len 96.
- v9 Stage 1 가중치: 그 작은 모델의 학습 파라미터로 만든 가짜 ntl_lora_v9_stage1.pt (입력 폴더 lora_v9/).
- Stage 1b 표본: out/v14/H12/stage1b/{H12,C0}_train.parquet이 있으면 라벨마다 앞 90행(1,620행 -> 203스텝), 없으면 train에서 라벨마다 90행.
- Stage 2는 stage2_budget_h를 아주 작게 줘 fold마다 몇 스텝만 돌고(시간 예산 = v9처럼 그 자리까지 학습한 가중치를 씀) 나머지 경로는 실제와 같습니다.
단계:
  A  H12, NTL_STOP_AT = 1          -> 0% 곡선 뒤 첫 갱신 경계에서 체크포인트 저장하고 멈춤 ("== H12 STOP ==")
  B  H12, Stage 1b 시간 예산 5초  -> 중간(25% 곡선 뒤쯤)에서 체크포인트 저장하고 멈춤
  C  H12, 이어 하기               -> Stage 1b 끝까지, 가중치 저장, fold 5개 + full, OOF, "== H12 TRAIN DONE v14h12 =="
  D  C0 (처음부터)                -> Stage 1b(T8 줄), fold 5개, full 없음
  E  H12r (H12 Stage 1b 가중치 사본을 입력에) -> Stage 1b 건너뜀, Stage 2 seed 43, fold만
  F  H12r, 입력에 Stage 1b 가중치 없음 -> "== H12 FAIL ==" (Stage 1b를 다시 학습하지 않음)
  G1 H12 다시, NTL_STOP_AT까지 10분, full 가중치 있음 -> fold·full 모두 불러오기만
  G2 같은데 full 가중치 없음 -> full 건너뜀(45분 규칙), fold 평균 test로 OOF 저장, 끝 표시
점검: T1·T2·T3·T4·T5·T7·T8 줄 형식, 스텝 수 식, 이어 하기, 곡선 지점, 파일 이름, OOF 키·모양·fold·y·ids, 끝·실패·멈춤 표시.
사용: OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 out/v11/H4/smoke/venv/bin/python -I -W ignore analysis_v14/H12_lora_s1b_clean/smoke_cpu.py
"""
import glob, json, math, os, re, shutil, subprocess, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SM = ROOT / "out/v14/H12/smoke"
SMOKE = {"force_lora": True, "max_len": 96, "stage2_budget_h": 0.0015}

if len(sys.argv) > 1:  # 자식: 실행 사본 하나를 exec ("init"이면 torch 셀까지 실행하고 가짜 v9 Stage 1 가중치를 만듦)
    mode, nb_path = sys.argv[1:3]
    import builtins
    nb = json.load(open(nb_path, encoding="utf-8"))
    g = {"__name__": "__main__", "__builtins__": builtins}
    codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for i, src in enumerate(codes):
        try:
            exec(compile(src, f"<cell {i}>", "exec"), g)
        except SystemExit as e:
            print(f"자식 SystemExit (cell {i}): {e}", flush=True)
            sys.exit(3)
        except BaseException as e:  # expq가 'Traceback' 문자열을 실패로 보므로 바꿔 찍음
            tb = traceback.format_exc().replace("Traceback (most recent call last)", "TB (most recent call last)")
            print("".join("TB| " + l + "\n" for l in tb.splitlines()[-12:]), flush=True)
            print(f"자식 예외 (cell {i}): {type(e).__name__}: {e}", flush=True)
            sys.exit(4)
        if mode == "init" and src.startswith("import torch"):
            import torch
            dev = g["pick_device"]()
            m, _ = g["build_classifier"](os.environ["NTL_BASE_MODEL"], dev)
            out = Path(os.environ["NTL_INPUT"]) / "lora_v9/ntl_lora_v9_stage1.pt"
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": g["trainable_state"](m), "cfg": dict(g["CFG"]), "labels": g["LABELS"]}, out)
            print("가짜 v9 Stage 1 가중치:", out, flush=True)
            sys.exit(0)
    sys.exit(0)

T0 = time.time()
ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3Model

shutil.rmtree(SM, ignore_errors=True)  # 이 점검이 만드는 임시 폴더만 지움
INP, RUN, MODEL = SM / "input", SM / "run", SM / "tiny_qwen3"
(INP / "competitions/name-that-llm").mkdir(parents=True)
(INP / "stage1b").mkdir()
for f in ("train.csv", "test.csv", "sample_submission.parquet"):
    os.symlink(ROOT / "data/name-that-llm" / f, INP / "competitions/name-that-llm" / f)
for grp in ("H12", "C0", "H12r"):
    r = subprocess.run([sys.executable, "-I", str(HERE / "colab/make_lora_run.py"), str(ROOT / "name_that_llm_v14_H12.ipynb"),
                        str(RUN / f"v14h12_{grp}.ipynb"), grp], capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip()[-500:], flush=True)
    assert r.returncode == 0
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
src = {}
for nm in ("H12", "C0"):
    f = ROOT / f"out/v14/H12/stage1b/{nm}_train.parquet"
    if f.exists():
        d = pd.read_parquet(f, columns=["text", "model"]).groupby("model", sort=False).head(90)
        src[nm] = f"{f.relative_to(ROOT)} 라벨마다 앞 90행"
    else:  # Stage 1b 표본 파일이 아직 없으면 train에서 (H12 = 라벨마다 앞 90행, C0 = 뒤 90행)
        g_ = train[["text", "model"]].groupby("model", sort=False)
        d = g_.head(90) if nm == "H12" else g_.tail(90)
        src[nm] = f"train.csv 라벨마다 {'앞' if nm == 'H12' else '뒤'} 90행 (Stage 1b 표본 파일이 아직 없음)"
    d.reset_index(drop=True).to_parquet(INP / "stage1b" / f"{nm}_train.parquet", index=False)
    print(f"Stage 1b 점검 표본 {nm}: {len(d)}행 ({src[nm]})", flush=True)

tok_dir = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-0.5B-Instruct/snapshots/*/"))[0]
tok = AutoTokenizer.from_pretrained(tok_dir)
torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=18, num_attention_heads=2,
                  num_key_value_heads=1, head_dim=16, max_position_embeddings=1024)
Qwen3Model(cfg).save_pretrained(MODEL)
tok.save_pretrained(MODEL)
print("가짜 모델:", MODEL, flush=True)

ENV = dict(os.environ, NTL_INPUT=str(INP), NTL_BASE_MODEL=str(MODEL), NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"),
           PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
for k in ("NTL_STOP_AT", "NTL_FULL_MIN_LEFT_MIN", "NTL_CFG", "NTL_WORK"):
    ENV.pop(k, None)


def step(name, grp, extra=None, env_extra=None, mode="run", work=None):
    nb = RUN / f"v14h12_{grp}.ipynb"
    meta = json.load(open(nb, encoding="utf-8"))["metadata"]["ntl_h12"]
    w = SM / "work" / (work or grp)
    w.mkdir(parents=True, exist_ok=True)
    env = dict(ENV, NTL_CFG=json.dumps({**meta["ntl_cfg"], **SMOKE, **(extra or {})}), NTL_WORK=str(w), **(env_extra or {}))
    print(f"\n######## {name}: {nb.name} | NTL_CFG {env['NTL_CFG']} | NTL_WORK {w}"
          + "".join(f" | {k} {v}" for k, v in (env_extra or {}).items()), flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-I", "-W", "ignore", __file__, mode, str(nb)], env=env, cwd=str(w), capture_output=True, text=True)
    out = r.stdout + r.stderr
    keep = [l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|Loading weights|^\s*$", l)]
    print("\n".join(keep).replace("Traceback (most recent call last)", "TB (most recent call last)"), flush=True)
    print(f"######## {name} 끝: 종료 코드 {r.returncode}, {time.time() - t:.0f}초", flush=True)
    return r.returncode, out, w


rc, out, _ = step("init (가짜 v9 Stage 1 가중치)", "H12", mode="init")
check(rc == 0 and (INP / "lora_v9/ntl_lora_v9_stage1.pt").exists(), "가짜 v9 Stage 1 가중치")

n_rows = len(pd.read_parquet(INP / "stage1b/H12_train.parquet"))
n_steps = math.ceil(math.ceil(n_rows / 4) / 2)
warm = max(1, n_steps // 20)
curve_at = sorted({round(n_steps * i / 4) for i in range(5)})
print(f"기대: Stage 1b {n_rows}행 -> 스텝 {n_steps}, warmup {warm}, 곡선 지점 {curve_at}", flush=True)
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
fold_n = [int((v4["fold"] != k).sum()) for k in range(5)]
st2 = [2 * math.ceil(math.ceil(n / 4) / 2) for n in fold_n]

# A
rc, outA, W = step("A (H12, NTL_STOP_AT = 1)", "H12", env_extra={"NTL_STOP_AT": "1"})
ck = W / "ntl_lora_v14h12_stage1b_ckpt.pt"
check(rc == 3 and "== H12 STOP ==" in outA and ck.exists() and not (W / "ntl_lora_v14h12_stage1b.pt").exists(),
      "A 멈춤 표시, Stage 1b 체크포인트 저장, Stage 1b 가중치 없음")
check(re.search(r"T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가: \w+", outA) is not None and "프롬프트 그룹 KFold BA: 0.3145" in outA,
      "A T1 줄 (이 서버 scikit-learn은 자체 분할이 다를 수 있음; 바꾼 뒤 KFold BA 0.3145 = Kaggle 분할)")
check(re.search(r"T2 v9 Stage 1 가중치 .*ntl_lora_v9_stage1\.pt md5 [0-9a-f]{32}", outA) is not None, "A T2 md5 줄")
check(f"[stage1b] 행 {n_rows:,}개 | 스텝 {n_steps} | warmup {warm} | lr 0.0001" in outA, f"A T3 줄 (행 {n_rows}, 스텝 {n_steps}, warmup {warm}, lr 1e-4)")
check(re.search(rf"Stage 1b 표본 .*H12_train\.parquet md5 [0-9a-f]{{32}} \| {n_rows:,}행", outA) is not None, "A Stage 1b 표본 md5·행 줄")
m0 = re.search(r"\[stage1b\] 전이 곡선 0/\d+ \(0%\): train 2,699행 손실\(온도 1 CE\) ([\d.]+), BA ([\d.]+) \| fold 0 BA ([\d.]+) \(T2", outA)
check(m0 is not None, "A 0% 전이 곡선 줄 (T2·T4)")
c = torch.load(ck, map_location="cpu", weights_only=False)
check(c["step"] == 0 and c["bi"] == 0 and c["curve_done"] == [0] and c["n_steps"] == n_steps and c["n_rows"] == n_rows,
      f"A 체크포인트 step {c['step']}, bi {c['bi']}, curve_done {c['curve_done']}")

# B
rc, outB, _ = step("B (H12, Stage 1b 시간 예산 5초, 체크포인트 거의 매 스텝)", "H12", extra={"lora_stage1b_budget_h": 5 / 3600, "stage1_ckpt_min": 0.0001})
c = torch.load(ck, map_location="cpu", weights_only=False)
check(rc == 3 and "== H12 STOP ==" in outB and "체크포인트에서 이어 하기: 0/" in outB and "시간 예산 도달" in outB and 0 < c["step"] < n_steps
      and c["bi"] % 2 == 0, f"B 이어 한 뒤 중간에서 멈춤 (체크포인트 step {c['step']}, bi {c['bi']}, curve_done {c['curve_done']})")
stepB = c["step"]

# C
rc, outC, W = step("C (H12, 이어 해서 끝까지)", "H12")
check(rc == 0 and f"체크포인트에서 이어 하기: {stepB}/{n_steps}" in outC and f"[stage1b] 완료: {n_steps}스텝, 비정상 손실로 건너뜀 0회" in outC
      and "== H12 TRAIN DONE v14h12 ==" in outC, f"C 이어 하기 {stepB} -> {n_steps}스텝, 건너뜀 0회, 끝 표시")
cur = pd.read_csv(W / "curve_stage1b.csv")
check(cur.step.tolist() == curve_at and (cur.tag == "v14h12").all() and len(cur) == 5, f"C 전이 곡선 지점 {cur.step.tolist()} (기대 {curve_at})")
check((W / "ntl_lora_v14h12_stage1b.pt").exists() and not ck.exists(), "C Stage 1b 가중치 저장, 체크포인트 지움")
hs = re.search(r"Stage 1b 가중치 저장: .* 해시 (\w+) \(T7\)", outC)
hst = re.search(r"Stage 2 시작 상태 ntl_lora_v14h12_stage1b\.pt 해시 (\w+) \(T7\)", outC)
hf = re.findall(r"fold (\d): 시작 상태 해시 (\w+) \(T7\)", outC)
hfull = re.search(r"full: 시작 상태 .*ntl_lora_v14h12_stage1b\.pt 해시 (\w+) \(T7\)", outC)
H12_HASH = hs.group(1) if hs else None
check(hs and hst and hfull and len(hf) == 5 and {h for _, h in hf} == {H12_HASH} == {hst.group(1)} == {hfull.group(1)},
      f"C T7 fold·full 시작 상태 해시 = Stage 1b 가중치 해시 ({H12_HASH}, fold {hf}, full {hfull.group(1) if hfull else None})")
t5 = [f"[stage2-fold{k}] 행 {fold_n[k]:,}개 | 스텝 {st2[k]} | warmup {max(1, st2[k] // 20)}" in outC for k in range(5)]
check(all(t5) and st2 == [540] * 5 and "[stage2-full] 행 2,699개 | 스텝 676 | warmup 33" in outC, f"C T5 줄 (fold 스텝 {st2}, full 676)")
files = sorted(p.name for p in W.glob("ntl_lora_v14h12_*"))
want = sorted([f"ntl_lora_v14h12_fold{k}.pt" for k in range(5)] + ["ntl_lora_v14h12_full.pt", "ntl_lora_v14h12_oof.npz", "ntl_lora_v14h12_stage1b.pt"])
check(files == want, f"C 파일 {files}")
z = np.load(W / "ntl_lora_v14h12_oof.npz")
check(sorted(z.files) == sorted(["oof", "test", "y", "fold", "ids", "test_ids"]) and z["oof"].shape == (2699, 18) and z["oof"].dtype == np.float32
      and (z["fold"] == v4["fold"]).all() and (z["y"] == v10["y"]).all() and (z["ids"] == v10["ids"].astype(str)).all() and np.isfinite(z["oof"]).all(),
      f"C OOF 키 {sorted(z.files)}, 모양 {z['oof'].shape}, T6 fold·y·ids = oof_v4·oof_v10")
check("저장(full 전, test = fold 평균)" in outC and "테스트 로짓: train 전체로 학습한 모델 1개" in outC, "C full 전 OOF 저장, full test")
sv = torch.load(W / "ntl_lora_v14h12_stage1b.pt", map_location="cpu", weights_only=True)
check(sv["cfg"]["lora_stage1b_file"] == "H12_train.parquet" and sv["cfg"]["lora_stage1b_lr"] == 1e-4 and sv["cfg"]["lora_file_tag"] == "v14h12",
      "C Stage 1b 가중치의 저장 cfg")

# D
rc, outD, WD = step("D (C0, 처음부터)", "C0")
check(rc == 0 and "== H12 TRAIN DONE v14h12c0 ==" in outD and f"[stage1b] 완료: {n_steps}스텝, 비정상 손실로 건너뜀 0회" in outD,
      "D C0 끝까지 (Stage 1b 처음부터)")
m8 = re.search(r"\[stage1b\] T8 처음 200스텝 평균 ([\d.]+)초/스텝 \(기준 ≤ 2\.0\)", outD)
check(m8 is not None if n_steps >= 200 else True, f"D T8 줄 ({m8.group(0) if m8 else None})")
cd = pd.read_csv(WD / "curve_stage1b.csv")
check(abs(cd.train_loss.iloc[0] - cur.train_loss.iloc[0]) <= 0.002 and cd.step.tolist() == curve_at,
      f"D T4 0% 손실 C0 {cd.train_loss.iloc[0]:.6f} = H12 {cur.train_loss.iloc[0]:.6f} (≤ 0.002), 곡선 지점")
hc = re.findall(r"fold (\d): 시작 상태 해시 (\w+) \(T7\)", outD)
hcs = re.search(r"Stage 1b 가중치 저장: .* 해시 (\w+) \(T7\)", outD)
check(len(hc) == 5 and hcs and {h for _, h in hc} == {hcs.group(1)} and hcs.group(1) != H12_HASH, f"D T7 C0 해시 {hcs.group(1) if hcs else None} ≠ H12 {H12_HASH}")
check(re.search(r"Stage 1b 표본 .*C0_train\.parquet", outD) is not None, "D C0 표본 파일")
filesD = sorted(p.name for p in WD.glob("ntl_lora_v14h12c0_*"))
check(filesD == sorted([f"ntl_lora_v14h12c0_fold{k}.pt" for k in range(5)] + ["ntl_lora_v14h12c0_oof.npz", "ntl_lora_v14h12c0_stage1b.pt"])
      and "테스트 로짓: fold 모델 5개 평균" in outD, f"D 파일 (full 없음) {filesD}")

# E
(INP / "h12r").mkdir()
shutil.copyfile(W / "ntl_lora_v14h12_stage1b.pt", INP / "h12r/ntl_lora_v14h12r_stage1b.pt")
rc, outE, WE = step("E (H12r, H12 Stage 1b 사본)", "H12r")
he = re.search(r"저장된 Stage 1b 가중치를 사용합니다\(Stage 1b 건너뜀\): .*ntl_lora_v14h12r_stage1b\.pt \| 해시 (\w+) \(T7\)", outE)
hfe = re.findall(r"fold (\d): 시작 상태 해시 (\w+) \(T7\)", outE)
check(rc == 0 and "== H12 TRAIN DONE v14h12r ==" in outE and he and he.group(1) == H12_HASH and "[stage1b] 행" not in outE
      and len(hfe) == 5 and {h for _, h in hfe} == {H12_HASH}, f"E Stage 1b 건너뜀, 시작 해시 = H12 Stage 1b ({he.group(1) if he else None})")
hs43 = re.findall(r"\[stage2-fold(\d)\] 첫 epoch 배치 순서 해시: seed 42 (\w+) / 실행 seed 43 (\w+)", outE)
check(len(hs43) == 5 and all(a != b for _, a, b in hs43), "E Stage 2 seed 43 (배치 순서 해시가 seed 42와 다름)")
filesE = sorted(p.name for p in WE.glob("ntl_lora_v14h12r_*"))
check(filesE == sorted([f"ntl_lora_v14h12r_fold{k}.pt" for k in range(5)] + ["ntl_lora_v14h12r_oof.npz", "ntl_lora_v14h12r_stage1b.pt"]),
      f"E 파일 (full 없음, Stage 1b는 시작 상태 사본) {filesE}")
ze = np.load(WE / "ntl_lora_v14h12r_oof.npz")
check(ze["oof"].shape == (2699, 18) and not np.array_equal(ze["oof"], z["oof"]), "E OOF 모양, H12와 다른 값")

# F
os.remove(INP / "h12r/ntl_lora_v14h12r_stage1b.pt")
rc, outF, WF = step("F (H12r, Stage 1b 가중치 없음)", "H12r", work="H12r_noinput")
check(rc == 4 and "== H12 FAIL ==" in outF and "[stage1b] 행" not in outF and not list(WF.glob("*.pt")), "F 실패 표시, Stage 1b 학습 안 함")

# G
rc, outG, _ = step("G1 (H12 다시, full 가중치 있음, NTL_STOP_AT까지 10분)", "H12", env_extra={"NTL_STOP_AT": str(int(time.time()) + 600)})
check(rc == 0 and "full 건너뜀" not in outG and "저장된 전체 학습 가중치를 사용합니다" in outG and "== H12 TRAIN DONE v14h12 ==" in outG
      and "[stage2-fold" not in outG and all(f"fold {k}: 저장된 가중치" in outG for k in range(5)),
      "G1 끝난 fold 건너뜀, 받아 둔 full 가중치는 시간이 모자라도 불러옴, 끝 표시")
os.rename(W / "ntl_lora_v14h12_full.pt", SM / "full_aside.pt")
rc, outG, _ = step("G2 (H12 다시, full 가중치 없음, NTL_STOP_AT까지 10분)", "H12", env_extra={"NTL_STOP_AT": str(int(time.time()) + 600)})
check(rc == 0 and "full 건너뜀: NTL_STOP_AT까지" in outG and "== H12 TRAIN DONE v14h12 ==" in outG and "[stage2-fold" not in outG
      and not (W / "ntl_lora_v14h12_full.pt").exists() and "테스트 로짓: fold 모델 5개 평균" in outG,
      "G2 full 건너뜀(45분 규칙), fold 평균 test, 끝 표시")

print(f"\nsmoke {'통과' if all(ok) else '실패'}: 점검 {sum(ok)}/{len(ok)} | {(time.time() - T0) / 60:.1f}분", flush=True)
sys.exit(0 if all(ok) else 1)
