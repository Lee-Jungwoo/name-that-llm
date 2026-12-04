"""실험 14-H48 Colab 실행 사본의 동작 점검 (CPU, 작은 무작위 Qwen3). 숫자는 의미 없고 코드 경로·형식만 봅니다.
(analysis_v14/H12_lora_s1b_clean/smoke_cpu.py를 본떠 새로 씀. 그 파일은 고치지 않음)

실제 실행 사본(colab/make_lora_run.py로 만든 v14h48_p0_<군>)의 코드 셀을 자식 프로세스에서 그대로 exec합니다.
Colab 준비 셀은 /content가 없어 건너뛰므로, 실행 사본 메타데이터의 NTL_CFG에 점검용 덮어쓰기(force_lora, max_len 96)를 더해 환경 변수로 줍니다.
- 모델: 무작위 작은 Qwen3(18층, hidden 64, fp32). 토크나이저는 로컬 캐시의 Qwen2.5-Coder-0.5B(Qwen 계열 BPE).
- v9 Stage 1 가중치: 그 작은 모델의 학습 파라미터로 만든 가짜 ntl_lora_v9_stage1.pt.
- 작은 가짜 풀(ntl_open_pool.parquet): 라벨 k마다 100 + 8k행(train 지문의 단어 순서를 뒤집은 글), train prompt id 꼬리 행 20개,
  train과 같은 지문 5행, LABELS 밖 모델 7행 -> 노트북 필터 뒤 3,024행, 378스텝, warmup 18.
단계:
  P  실제 풀 점검(모델 없음): 실행 사본의 데이터 셀까지 exec하고 lora_stage1_pool() -> 행 230,950, 라벨별 수 = 실험 9 로그, 가중치 범위
     0.545 ~ 3.623, 스텝 28,869, warmup 1,443, 풀에 fold 0 지문 0개, fold 0 Stage 2 학습 행에 fold 0 지문 0개.
  A  H48_42, NTL_STOP_AT = 1          -> 0% 곡선 뒤 첫 갱신 경계에서 체크포인트 저장하고 멈춤 ("== H48 STOP ==")
  B  H48_42, Stage 1b 시간 예산 4초  -> 중간에서 체크포인트 저장하고 멈춤
  C  H48_42, 이어 하기               -> Stage 1b 끝까지(손실 연속), 가중치 저장, fold 0만, OOF, "== H48 TRAIN DONE v14h48_42 =="
  D  H48_43                           -> Stage 1b 건너뜀(같은 가중치, 같은 해시), Stage 2 seed 43, fold 0만
  E  C0_42 (lora_stage1b_mode None)   -> Stage 1b 없음, 시작 상태 = v9 Stage 1 해시, fold 0만
  F  V12H4REF (v12-H4 노트북 사본, fold 5개) -> fold 0 로짓이 E와 정확히 같음 (= v12-H4와 같은 동작)
  G  H48_43, Stage 1b 가중치 없는 새 폴더 -> "== H48 FAIL ==" (Stage 1b를 다시 학습하지 않음)
사용: OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 out/v11/H4/smoke/venv/bin/python -I -W ignore analysis_v14/H48_recipe/smoke_cpu.py
"""
import glob, hashlib, json, math, os, re, shutil, subprocess, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SM = ROOT / "out/v14/H48/smoke"
SMOKE = {"force_lora": True, "max_len": 96}

if len(sys.argv) > 1:  # 자식: 실행 사본 하나를 exec ("init" = 가짜 v9 Stage 1 가중치, "pool" = 실제 풀 점검)
    mode, nb_path = sys.argv[1:3]
    import builtins
    nb = json.load(open(nb_path, encoding="utf-8"))
    g = {"__name__": "__main__", "__builtins__": builtins}
    codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for i, src in enumerate(codes):
        if mode == "pool" and src.startswith("# 실행 사본 전용(v14-H48): 실패"):  # 실행 셀 직전(lora_stage1_pool은 torch 셀에 있음)
            import numpy as np
            lp, w = g["lora_stage1_pool"]()
            CFG, LABELS, train, y, cv_folds, norm = g["CFG"], g["LABELS"], g["train"], g["y"], g["cv_folds"], None
            nrm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()  # noqa: E731  (데이터 셀의 norm과 같은 식)
            f0 = cv_folds[0][1]
            f0_txt = set(train.text.values[f0].tolist())
            f0_norm = {nrm(t) for t in f0_txt}
            n = len(lp)
            steps = CFG["stage1_epochs"] * math.ceil(math.ceil(n / CFG["batch_size"]) / CFG["grad_accum"])
            res = dict(rows=n, counts={l: int(c) for l, c in zip(LABELS, np.bincount(lp.model.map(g["L2I"]).values, minlength=len(LABELS)))},
                       w_min=round(float(w.min()), 3), w_max=round(float(w.max()), 3), w_mean=round(float(w.mean()), 6), steps=steps,
                       warmup=max(1, steps // 20), pool_fold0_exact=int(lp.text.isin(f0_txt).sum()),
                       pool_fold0_norm=int(lp.text.map(nrm).isin(f0_norm).sum()),
                       stage2_fold0_train_fold0=int(len(set(cv_folds[0][0]) & set(f0))),
                       stage2_fold0_train_text_in_fold0=int(np.isin(train.text.values[cv_folds[0][0]], list(f0_txt)).sum()),
                       fold0_rows=int(len(f0)), batch=CFG["batch_size"], accum=CFG["grad_accum"])
            print("POOLCHECK " + json.dumps(res, ensure_ascii=False), flush=True)
            sys.exit(0)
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
            print("가짜 v9 Stage 1 가중치:", out, "| 해시", g["state_hash"](g["trainable_state"](m)), flush=True)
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

print("### H48 SMOKE 시작", time.strftime("%F %T"), flush=True)
shutil.rmtree(SM, ignore_errors=True)  # 이 점검이 만드는 임시 폴더만 지움
INP, INPR, RUN, MODEL = SM / "input", SM / "input_real", SM / "run", SM / "tiny_qwen3"
for d in (INP, INPR):
    (d / "competitions/name-that-llm").mkdir(parents=True)
    for f in ("train.csv", "test.csv", "sample_submission.parquet"):
        os.symlink(ROOT / "data/name-that-llm" / f, d / "competitions/name-that-llm" / f)
(INPR / "open-pool").mkdir()
os.symlink(ROOT / "data/open-pool/ntl_open_pool.parquet", INPR / "open-pool/ntl_open_pool.parquet")
for grp in ("H48_42", "H48_43", "C0_42", "C0_43", "V12H4REF"):
    src_nb = "name_that_llm_v12_H4.ipynb" if grp == "V12H4REF" else "name_that_llm_v14_H48.ipynb"
    r = subprocess.run([sys.executable, "-I", str(HERE / "colab/make_lora_run.py"), str(ROOT / src_nb), str(RUN / f"v14h48_p0_{grp}.ipynb"), grp, "p0"],
                       capture_output=True, text=True)
    print(r.stdout.strip()[:300], r.stderr.strip()[-500:], flush=True)
    assert r.returncode == 0

ENV = dict(os.environ, NTL_BASE_MODEL=str(MODEL), NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"),
           PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
for k in ("NTL_STOP_AT", "NTL_FULL_MIN_LEFT_MIN", "NTL_CFG", "NTL_WORK", "NTL_INPUT"):
    ENV.pop(k, None)


def step(name, grp, extra=None, env_extra=None, mode="run", work="H48", inp=INP):
    nb = RUN / f"v14h48_p0_{grp}.ipynb"
    meta = json.load(open(nb, encoding="utf-8"))["metadata"]["ntl_h48"]
    w = SM / "work" / work
    w.mkdir(parents=True, exist_ok=True)
    env = dict(ENV, NTL_INPUT=str(inp), NTL_CFG=json.dumps({**meta["ntl_cfg"], **SMOKE, **(extra or {})}), NTL_WORK=str(w), **(env_extra or {}))
    print(f"\n######## {name}: {nb.name} | NTL_CFG {env['NTL_CFG']} | NTL_WORK {w}"
          + "".join(f" | {k} {v}" for k, v in (env_extra or {}).items()), flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-I", "-W", "ignore", __file__, mode, str(nb)], env=env, cwd=str(w), capture_output=True, text=True)
    out = r.stdout + r.stderr
    keep = [l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|Loading weights|^\s*$", l)]
    print("\n".join(keep).replace("Traceback (most recent call last)", "TB (most recent call last)"), flush=True)
    print(f"######## {name} 끝: 종료 코드 {r.returncode}, {time.time() - t:.0f}초", flush=True)
    return r.returncode, out, w


# ---------------------------------------------------------------- P: 실제 풀
v9log = (ROOT / "out/v9/v9_run1.log").read_text(errors="replace")
m = re.search(r"Stage 1 데이터 \(full\): ([\d,]+)행 \| 라벨별 최소 [\d,]+ / 최대 [\d,]+ \| (.*)", v9log)
V9_ROWS = int(m.group(1).replace(",", ""))
V9_COUNTS = {kv.rsplit(" ", 1)[0]: int(kv.rsplit(" ", 1)[1].replace(",", "")) for kv in m.group(2).split(", ")}
mw = re.search(r"Stage 1 행 가중치\(라벨 균형\): 최소 ([\d.]+) / 최대 ([\d.]+)", v9log)
rc, outP, _ = step("P (실제 v9 풀, 모델 없음)", "H48_42", mode="pool", work="pool", inp=INPR)
mp = re.search(r"POOLCHECK (\{.*\})", outP)
pc = json.loads(mp.group(1)) if mp else {}
print("실험 9 로그:", V9_ROWS, "행,", V9_COUNTS, "| 가중치", mw.groups(), flush=True)
check(rc == 0 and pc.get("rows") == V9_ROWS == 230950, f"P T3 Stage 1b 행 {pc.get('rows')} = 실험 9 {V9_ROWS}")
check(pc.get("counts") == V9_COUNTS, "P T3 라벨별 수 = 실험 9 로그(out/v9/v9_run1.log)")
check((pc.get("w_min"), pc.get("w_max")) == (float(mw.group(1)), float(mw.group(2))) == (0.545, 3.623) and abs(pc.get("w_mean", 0) - 1) < 1e-6,
      f"P T3 가중치 범위 {pc.get('w_min')} ~ {pc.get('w_max')}, 평균 {pc.get('w_mean')}")
check(pc.get("steps") == 28869 and pc.get("warmup") == 1443 and (pc.get("batch"), pc.get("accum")) == (4, 2),
      f"P 스텝 수 식 ceil(ceil(행 / 4) / 2) = {pc.get('steps')} (기대 28,869), warmup 5% = {pc.get('warmup')} (기대 1,443)")
check(pc.get("pool_fold0_exact") == 0 and pc.get("pool_fold0_norm") == 0 and pc.get("fold0_rows") == 540,
      f"P Stage 1b 풀에 fold 0 지문 0개 (그대로 {pc.get('pool_fold0_exact')}, 정규화 {pc.get('pool_fold0_norm')}), fold 0 = {pc.get('fold0_rows')}행")
check(pc.get("stage2_fold0_train_fold0") == 0 and pc.get("stage2_fold0_train_text_in_fold0") == 0,
      f"P Stage 2 fold 0 학습 행에 fold 0 행 {pc.get('stage2_fold0_train_fold0')}개, fold 0 지문 {pc.get('stage2_fold0_train_text_in_fold0')}개")
check("T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가:" in outP and "T1 fold별 검증 행: [540," in outP, "P T1 줄")

# ---------------------------------------------------------------- 작은 가짜 풀과 모델
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "gemini-3.1-pro-preview", "gemini-3.6-flash",
          "gemini-3.7-flash", "gemini-3.8-flash", "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
rng = np.random.default_rng(0)
rows = []
for k, lab in enumerate(LABELS):
    for i in range(100 + 8 * k):
        t = train.text.iloc[int(rng.integers(len(train)))]
        rows.append(dict(text=" ".join(t.split()[::-1]) + f" r{k}x{i}", model=lab, match_weight=1.0, prompt_group=f"fake:{k}:{i}"))
fp = pd.DataFrame(rows)
drop_idx = rng.choice(len(fp), 20, replace=False)
pids = train.prompt_id.astype(str).unique()
fp.loc[drop_idx, "prompt_group"] = [f"src:{pids[j]}" for j in range(20)]                          # train prompt id 꼬리 -> 빠짐
same = train.sample(5, random_state=0)
fp = pd.concat([fp, pd.DataFrame(dict(text=same.text.values, model=same.model.values, match_weight=1.0, prompt_group="x:y")),  # train 지문 -> 빠짐
                pd.DataFrame(dict(text=[f"other text {i}" for i in range(7)], model="other-model", match_weight=1.0, prompt_group="x:z"))],
               ignore_index=True)
(INP / "open-pool").mkdir()
fp.to_parquet(INP / "open-pool/ntl_open_pool.parquet", index=False)
keep = fp[fp.model.isin(LABELS) & ~fp.text.isin(set(train.text)) & ~fp.prompt_group.str.split(":").str[-1].isin(set(train.prompt_id.astype(str)))]
n_rows = len(keep)
cnt = keep.model.value_counts().reindex(LABELS).values
w_exp = (n_rows / 18 / cnt)
n_steps = math.ceil(math.ceil(n_rows / 4) / 2)
warm = max(1, n_steps // 20)
print(f"가짜 풀 {len(fp)}행 -> 필터 뒤 기대 {n_rows}행, 스텝 {n_steps}, warmup {warm}, 가중치 {w_exp.min():.3f} ~ {w_exp.max():.3f}", flush=True)

tok_dir = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-0.5B-Instruct/snapshots/*/"))[0]
tok = AutoTokenizer.from_pretrained(tok_dir)
torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=18, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=16, max_position_embeddings=1024)
Qwen3Model(cfg).save_pretrained(MODEL)
tok.save_pretrained(MODEL)
print("가짜 모델:", MODEL, flush=True)

rc, out, _ = step("init (가짜 v9 Stage 1 가중치)", "H48_42", mode="init", work="init")
mi = re.search(r"가짜 v9 Stage 1 가중치: .* \| 해시 (\w+)", out)
V9_HASH = mi.group(1) if mi else None
check(rc == 0 and (INP / "lora_v9/ntl_lora_v9_stage1.pt").exists() and V9_HASH, f"가짜 v9 Stage 1 가중치 (해시 {V9_HASH})")
v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
f0 = np.where(v4["fold"] == 0)[0]

# A
rc, outA, W = step("A (H48_42, NTL_STOP_AT = 1)", "H48_42", env_extra={"NTL_STOP_AT": "1"})
ck = W / "ntl_lora_v14h48_stage1b_ckpt.pt"
check(rc == 3 and "== H48 STOP ==" in outA and ck.exists() and not (W / "ntl_lora_v14h48_stage1b.pt").exists(),
      "A 멈춤 표시, Stage 1b 체크포인트 저장(태그 v14h48), Stage 1b 가중치 없음")
check(re.search(r"T2 v9 Stage 1 가중치 .*ntl_lora_v9_stage1\.pt md5 [0-9a-f]{32}", outA) is not None, "A T2 md5 줄")
pmd5 = hashlib.md5((INP / "open-pool/ntl_open_pool.parquet").read_bytes()).hexdigest()
check(re.search(rf"Stage 1b 풀 .*ntl_open_pool\.parquet md5 {pmd5} \(기대 10d1c13b5a9f9a8c3c2cf64a1d4508b8\)", outA) is not None, "A T3 풀 md5 줄")
mwA = re.search(r"Stage 1 행 가중치\(라벨 균형\): 최소 ([\d.]+) / 최대 ([\d.]+) / 평균 ([\d.]+)", outA)
check(mwA and (float(mwA.group(1)), float(mwA.group(2)), float(mwA.group(3))) == (round(w_exp.min(), 3), round(w_exp.max(), 3), 1.0)
      and "Stage 1: 출처의 프롬프트 id가 train prompt_id와 같은 풀 행 20개를 뺍니다." in outA and f"Stage 1 데이터 (full): {n_rows:,}행" in outA,
      f"A 라벨 균형 가중치 = v9 Stage 1 함수 lora_stage1_pool()의 줄 ({mwA.groups() if mwA else None}), train prompt id 20행 뺌, {n_rows}행")
check(f"[stage1b] 행 {n_rows:,}개 | 스텝 {n_steps} | warmup {warm} | lr 0.0001 | 배치 4 x 누적 2" in outA, f"A T3 줄 (행 {n_rows}, 스텝 {n_steps}, warmup {warm}, lr 1e-4)")
mh = re.search(r"\[stage1b\] 첫 epoch 배치 순서 해시: seed 42 (\w+) / 실행 seed (\d+) (\w+)", outA)
check(mh and mh.group(2) == "43" and mh.group(1) != mh.group(3), f"A T3 섞기 seed 43 ≠ 42 ({mh.group(0) if mh else None})")
m0 = re.search(r"\[stage1b\] 전이 곡선 0/\d+ \(0%\): train 2,699행 손실\(온도 1 CE\) ([\d.]+), BA ([\d.]+) \| fold 0 BA ([\d.]+) \(T2", outA)
check(m0 is not None, "A 0% 전이 곡선 줄 (T2)")
c = torch.load(ck, map_location="cpu", weights_only=False)
check(c["step"] == 0 and c["bi"] == 0 and c["curve_done"] == [0] and c["n_steps"] == n_steps and c["n_rows"] == n_rows,
      f"A 체크포인트 step {c['step']}, bi {c['bi']}, curve_done {c['curve_done']}")

# B
rc, outB, _ = step("B (H48_42, Stage 1b 시간 예산 4초, 체크포인트 거의 매 스텝)", "H48_42", extra={"lora_stage1b_budget_h": 4 / 3600, "stage1_ckpt_min": 0.0001})
c = torch.load(ck, map_location="cpu", weights_only=False)
check(rc == 3 and "== H48 STOP ==" in outB and "체크포인트에서 이어 하기: 0/" in outB and "시간 예산 도달" in outB and 0 < c["step"] < n_steps - 200
      and c["bi"] % 2 == 0, f"B 이어 한 뒤 중간에서 멈춤 (체크포인트 step {c['step']}, bi {c['bi']}, loss {c['running']:.4f})")
stepB, lossB = c["step"], c["running"]

# C
rc, outC, W = step("C (H48_42, 이어 해서 끝까지 -> fold 0)", "H48_42")
check(rc == 0 and f"체크포인트에서 이어 하기: {stepB}/{n_steps}" in outC and f"[stage1b] 완료: {n_steps}스텝, 비정상 손실로 건너뜀 0회" in outC
      and "== H48 TRAIN DONE v14h48_42 ==" in outC, f"C 이어 하기 {stepB} -> {n_steps}스텝, 건너뜀 0회, 끝 표시")
mhC = re.search(r"\[stage1b\] 첫 epoch 배치 순서 해시: seed 42 (\w+) / 실행 seed 43 (\w+)", outC)
check(mh and mhC and mhC.groups() == (mh.group(1), mh.group(3)), "C 이어 할 때도 같은 섞기 순서(seed 43)")
m8 = re.search(r"\[stage1b\] T8 처음 200스텝 평균 ([\d.]+)초/스텝 \(기준 ≤ 2\.0\)", outC)
check(m8 is not None, f"C T8 줄 ({m8.group(0) if m8 else None})")
ll = pd.read_csv(W / "loss_stage1b.csv")
ev = ll.event.tolist()
st_rows, rs_rows = ll[ll.event == "stop"], ll[ll.event == "resume"]
check(ev[0] == "start" and ev[-1] == "done" and len(st_rows) == 2 and len(rs_rows) == 2 and int(ll.iloc[-1].step) == n_steps
      and (ll[ll.event == "log"].step % 200 == 0).all() and len(ll[ll.event == "log"]) == n_steps // 200,
      f"C 손실 기록 loss_stage1b.csv 사건 {ev}")
last_stop, last_res = st_rows.iloc[-1], rs_rows.iloc[-1]
after = ll[(ll.index > last_res.name) & (ll.event == "log")]
cont = abs(after.iloc[0].loss_ema - last_stop.loss_ema) if len(after) else None
# 작은 가짜 모델은 6스텝에서 손실이 가파르게 내려가므로 다음 기록(200스텝)과의 차이는 학습 진행입니다(보고만).
# 연속 점검은 이동 평균이 체크포인트에서 그대로 되돌아오는지(정확히 같음)로 합니다. GPU에서는 설계 T4(차이 ≤ 0.02)를 로그로 봅니다.
check(int(last_stop.step) == int(last_res.step) == stepB and abs(last_stop.loss_ema - lossB) < 1e-6 and last_res.loss_ema == last_stop.loss_ema
      and cont is not None,
      f"C T4 손실 연속: 멈춤 {last_stop.step}스텝 {last_stop.loss_ema:.4f} = 이어 하기 {last_res.loss_ema:.4f} (이동 평균 복원). "
      f"다음 기록({int(after.iloc[0].step) if len(after) else None}스텝)과 차이 {cont} (보고만)")
cur = pd.read_csv(W / "curve_stage1b.csv")
check(cur.step.tolist() == [0, n_steps] and (cur.tag == "v14h48_42").all(), f"C 전이 곡선 지점 {cur.step.tolist()} (val_points 2)")
check((W / "ntl_lora_v14h48_stage1b.pt").exists() and not ck.exists(), "C Stage 1b 가중치 저장(태그 v14h48), 체크포인트 지움")
hs = re.search(r"Stage 1b 가중치 저장: .* 해시 (\w+) \(T7\)", outC)
hst = re.search(r"Stage 2 시작 상태 ntl_lora_v14h48_stage1b\.pt 해시 (\w+) \(T7\)", outC)
hf = re.findall(r"fold (\d): 시작 상태 해시 (\w+) \(T7\)", outC)
S1B_HASH = hs.group(1) if hs else None
check(hs and hst and hf == [("0", S1B_HASH)] and hst.group(1) == S1B_HASH and S1B_HASH != V9_HASH,
      f"C T7 fold 0 시작 상태 해시 = Stage 1b 가중치 해시 {S1B_HASH} ≠ v9 {V9_HASH} (fold {hf})")
check("[stage2-fold0] 행 2,159개 | 스텝 540 | warmup 27" in outC and "[stage2-fold1]" not in outC and "[stage2-full]" not in outC
      and "[stage2-fold0] 완료: 540스텝, 비정상 손실로 건너뜀 0회" in outC, "C T5 fold 0만 540스텝, 건너뜀 0회")
check("stage1 fold 0 BA:" in outC and "lora_run_folds [0]: 위 OOF BA는" in outC, "C Stage 1b만 fold 0 BA 줄, 돌린 fold BA 줄")


def oof_ok(path, tag):
    z = np.load(path)
    nz = np.abs(z["oof"]).sum(1) > 0
    return (sorted(z.files) == sorted(["oof", "test", "y", "fold", "ids", "test_ids"]) and z["oof"].shape == (2699, 18) and z["oof"].dtype == np.float32
            and (z["fold"] == v4["fold"]).all() and (z["y"] == v10["y"]).all() and (z["ids"] == v10["ids"].astype(str)).all()
            and nz[f0].all() and not nz[v4["fold"] != 0].any() and z["test"].shape == (3, 18) and np.isfinite(z["oof"]).all()), z


okz, zC = oof_ok(W / "ntl_lora_v14h48_42_oof.npz", "v14h48_42")
check(okz, "C OOF npz 키 oof·test·y·fold·ids·test_ids, 모양 (2699, 18), fold 0 행만 값, T9 fold·y·ids = oof_v4·oof_v10")

# D
rc, outD, _ = step("D (H48_43, 같은 Stage 1b 가중치)", "H48_43")
he = re.search(r"저장된 Stage 1b 가중치를 사용합니다\(Stage 1b 건너뜀\): .*ntl_lora_v14h48_stage1b\.pt \| 해시 (\w+) \(T7\)", outD)
hfd = re.findall(r"fold (\d): 시작 상태 해시 (\w+) \(T7\)", outD)
hs43 = re.findall(r"\[stage2-fold(\d)\] 첫 epoch 배치 순서 해시: seed 42 (\w+) / 실행 seed 43 (\w+)", outD)
okzD, zD = oof_ok(W / "ntl_lora_v14h48_43_oof.npz", "v14h48_43")
check(rc == 0 and "== H48 TRAIN DONE v14h48_43 ==" in outD and he and he.group(1) == S1B_HASH and "[stage1b] 행" not in outD
      and hfd == [("0", S1B_HASH)] and len(hs43) == 1 and hs43[0][1] != hs43[0][2] and okzD and not np.array_equal(zD["oof"], zC["oof"]),
      f"D Stage 1b 건너뜀, 시작 해시 = Stage 1b {he.group(1) if he else None}, Stage 2 seed 43 (배치 순서 해시 다름), fold 0만, OOF가 H48_42와 다름")

# E
rc, outE, _ = step("E (C0_42, lora_stage1b_mode None)", "C0_42")
hfe = re.findall(r"fold (\d): 시작 상태 해시 (\w+) \(T7\)", outE)
okzE, zE = oof_ok(W / "ntl_lora_v14h48c0_42_oof.npz", "v14h48c0_42")
check(rc == 0 and "== H48 TRAIN DONE v14h48c0_42 ==" in outE and "[stage1b]" not in outE and "Stage 1b" not in outE.replace("Stage 1b 가중치", "")
      and re.search(rf"Stage 2 시작 상태 ntl_lora_v9_stage1\.pt 해시 {V9_HASH} \(T7\)", outE) and hfe == [("0", V9_HASH)] and okzE,
      f"E C0: Stage 1b 없음, 시작 상태 = v9 Stage 1 해시 {V9_HASH}, fold 0만 (T7)")

# F
rc, outF, WF = step("F (V12H4REF: v12-H4 노트북 사본, fold 5개)", "V12H4REF", work="ref")
zF = np.load(WF / "ntl_lora_v12h4ref_oof.npz")
d = float(np.abs(zF["oof"][f0] - zE["oof"][f0]).max())
check(rc == 0 and "== H48 TRAIN DONE v12h4ref ==" in outF and np.array_equal(zF["oof"][f0], zE["oof"][f0]),
      f"F C0_42 fold 0 로짓 = v12-H4 노트북(같은 설정, seed 42) fold 0 로짓 (최대 차이 {d})")

# G
rc, outG, WG = step("G (H48_43, Stage 1b 가중치 없음)", "H48_43", work="noS1b")
check(rc == 4 and "== H48 FAIL ==" in outG and "[stage1b] 행" not in outG and not list(WG.glob("*.pt")), "G 실패 표시, Stage 1b 학습 안 함")

npass = sum(ok)
print(f"\nsmoke {'통과' if all(ok) else '실패'}: 점검 {npass}/{len(ok)} | {(time.time() - T0) / 60:.1f}분", flush=True)
if all(ok):
    print("### H48 SMOKE 통과", flush=True)
else:
    print("### H48 SMOKE 실패", flush=True)
sys.exit(0 if all(ok) else 1)
