"""실험 14-H4 실행 사본의 동작 점검 (CPU, 작은 무작위 ModernBERT). 숫자(BA 등)는 의미 없고 코드 경로만 봅니다.
(analysis_v14/H2_canine/smoke_cpu.py를 복사해 ModernBERT·네 단계 탐침·대체 백본으로 바꿨습니다. 원본은 고치지 않았습니다.)

실제 실행 사본(out/v14/H4/run/p0.ipynb, main.ipynb, main_s.ipynb)의 셀을 그대로 exec합니다(Colab 준비 셀은 /content가 없어 건너뜀).
ModernBERT는 S2가 받은 토크나이저(out/v14/H4/s2_tok) + 작은 config를 무작위로 새로 만든 것입니다(사전학습 가중치 역할).
  'large' 자리: 층 3·hidden 32 (NTL_DEB_MODEL), 'base' 자리(대체 백본): 층 2·hidden 16 (NTL_DEB_MODEL_ALT).
- U: 탐침 규칙 h4_probe_choose를 가짜 메모리 값으로 직접 확인 (16x1 -> 8x2 -> 8x2+gc -> 4x4+gc, 통과 = OOM 없음·≤ 14.0GiB).
- A (P0, 진짜 Open Pool 11/18 고정판): 표본 풀 = v12-H6 Stage 1 표본 = v14-H2 표본(지문 md5 순서·라벨까지)인지, 44,984행·라벨별 약 2,500인지(T3),
  탐침(가짜 메모리 16x1 15.0, 8x2 14.5GiB -> 8x2+gc, 가짜 비정상 손실 auto -> fp32로 다시), Stage 1 몇 스텝(예산으로 멈춤),
  fold 0 Stage 2 -> fold 0 OOF 조각(oof [540 x 18], idx = Kaggle fold 0 행, ids, y), T2·T5·T7 줄, 끝 표시 줄 "== H4 P0 DONE ==".
- B (본 학습, 작은 풀, h4_stage1_max_h 아주 작게, fp16 그대로): 시간 멈춤 -> "== H4 FAIL ==", 학습 안 함, 대체 백본으로 안 바꿈.
- E1 (P0, 작은 풀): 대체 백본 조건 1 (가짜 OOM 네 설정 모두) -> base로 바꿔 탐침 -> 끝까지, probe.json·구조 저장이 base.
- E1b (E1 폴더 다시): probe.json의 백본(base)으로 모델을 만들고 저장된 Stage 1·fold 0을 그대로 씀.
- E2 (P0, 작은 풀): 대체 백본 조건 2 (가짜 비정상 손실 auto -> fp32, fp32 가짜 s/스텝으로 예상 > 2.0시간) -> base(정밀도 auto부터) -> 끝까지.
- E3 (P0, 작은 풀): large·base 모두 가짜 OOM -> "== H4 FAIL == 대체 백본 ... 도 막혔습니다".
- C1 (본 학습, 작은 풀, NTL_STOP_AT = 1): 탐침(16x1) 뒤 0스텝에서 체크포인트 저장하고 멈춤.
- C2 (같은 폴더 다시): probe.json을 다시 씀, 체크포인트에서 이어 Stage 1 -> Stage 2 fold 5개 + 전체 -> OOF(oof, test, y, fold, ids, test_ids), fold 가중치 5개.
- D (H4s, 같은 폴더): C의 Stage 1 가중치에서 Stage 2만, 배치 seed 142, 전체 학습 없음, OOF가 C와 다름.
H2 smoke의 점검식 오류 두 개는 처음부터 피합니다: T1은 서버 scikit-learn(1.9.1)에서 False가 정상이므로 줄이 있는지와 바꾼 분할의 KFold BA(0.3145)만 보고,
fold 조각 키는 sorted 순서(ids, idx, oof, y)로 봅니다.
사용: out/v11/H4/smoke/venv/bin/python -I analysis_v14/H4_modernbert/smoke_cpu.py > analysis_v14/H4_modernbert/logs/smoke_cpu.log 2>&1
"""
import ast, hashlib, json, math, os, re, shutil, subprocess, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SM = ROOT / "out/v14/H4/smoke"
RUN = ROOT / "out/v14/H4/run"
TOK = ROOT / "out/v14/H4/s2_tok"  # S2가 받은 ModernBERT-large 토크나이저·config (읽기만)
H6_ROWS = ROOT / "out/v12/H6/stage1/ntl_lora_v12h6_8b_stage1_rows.npz"  # v12-H6 Stage 1 표본 지문 md5 (읽기만). v14-H2 표본과 같음(H2 smoke)
LARGE, BASE_ = "answerdotai/ModernBERT-large", "answerdotai/ModernBERT-base"
SMOKE = {"force_lora": True, "deb_val_points": [4, 2], "deb_stage2_epochs": 1, "h4_probe_steps": 8, "h4_probe_skip": 2,
         "h4_expect_config": {LARGE: {"model_type": "modernbert", "hidden_size": 32, "num_hidden_layers": 3},
                              BASE_: {"model_type": "modernbert", "hidden_size": 16, "num_hidden_layers": 2}}}
ALL4 = ["16x1", "8x2", "8x2+gc", "4x4+gc"]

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
            print(f"== H4 FAIL == {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            sys.exit(4)
        if mode == "sample" and src.startswith("# v14-H4: 이 셀의"):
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
from transformers import AutoModel, AutoTokenizer, ModernBertConfig
src_cfg = json.load(open(TOK / "config.json"))
tok = AutoTokenizer.from_pretrained(TOK)
TINY = {}
for role, (hid, nl) in {"large": (32, 3), "base": (16, 2)}.items():
    d = SM / f"tiny_{role}"
    torch.manual_seed(0 if role == "large" else 1)
    cfg = ModernBertConfig(hidden_size=hid, intermediate_size=2 * hid, num_attention_heads=2, num_hidden_layers=nl,
                           vocab_size=src_cfg["vocab_size"], pad_token_id=src_cfg["pad_token_id"], bos_token_id=src_cfg["bos_token_id"],
                           eos_token_id=src_cfg["eos_token_id"], cls_token_id=src_cfg["cls_token_id"], sep_token_id=src_cfg["sep_token_id"],
                           global_attn_every_n_layers=src_cfg["global_attn_every_n_layers"], local_attention=src_cfg["local_attention"])
    AutoModel.from_config(cfg).save_pretrained(d)  # '사전학습' 가중치 역할(무작위)
    tok.save_pretrained(d)
    TINY[role] = d
    print(f"작은 ModernBERT ({role} 자리) {d}: {sorted(p.name for p in d.iterdir())}", flush=True)
print(f"작은 풀 {len(small)}행", flush=True)

ENV = dict(os.environ, NTL_DEB_MODEL=str(TINY["large"]), NTL_DEB_MODEL_ALT=str(TINY["base"]), NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"),
           PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
ENV.pop("NTL_STOP_AT", None)
sys.path.insert(0, str(ROOT / "analysis_v14/H4_modernbert/colab"))
from make_deb_run import BASE, RUNS  # noqa: E402  (서버에는 /content가 없어 실행 사본의 Colab 준비 셀이 건너뛰어지므로 같은 설정을 여기서 줌)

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
    keep = [l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|Loading weights|Writing model shards|^\s*$", l)]
    print("\n".join(keep), flush=True)
    print(f"######## {name} 끝: 종료 코드 {r.returncode}, {time.time() - t:.0f}초", flush=True)
    return r.returncode, out


def show_probe(tag, pj):
    print(f"{tag} probe.json:", json.dumps({k: v for k, v in pj.items() if k != "tries"}, ensure_ascii=False), flush=True)
    for tr in pj["tries"]:
        print("  try:", json.dumps(tr, ensure_ascii=False), flush=True)


ref = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
f0 = np.where(ref["fold"] == 0)[0]

# ---------------------------------------------------------------- U. 탐침 규칙 (가짜 메모리 값)
src21 = next("".join(c["source"]) for c in json.load(open(RUN / "main.ipynb", encoding="utf-8"))["cells"]
             if "".join(c["source"]).startswith("# v14-H4: 이 셀의"))
mod = ast.parse(src21)
keep = [n for n in mod.body if (isinstance(n, ast.FunctionDef) and n.name in ("h4_probe_key", "h4_probe_pass", "h4_probe_choose"))
        or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "H4_PROBE_ORDER" for t in n.targets))]
ns = {}
exec(compile(ast.Module(keep, []), "h4_probe_rules", "exec"), ns)
choose = ns["h4_probe_choose"]
R = lambda oom=False, peak=None: dict(oom=oom, peak_gib=peak)  # noqa: E731
cases = [({"16x1": R(peak=13.9)}, (16, 1, False)), ({"16x1": R(peak=14.0)}, (16, 1, False)),
         ({"16x1": R(peak=14.01), "8x2": R(peak=10.0)}, (8, 2, False)), ({"16x1": R(oom=True), "8x2": R(peak=14.0)}, (8, 2, False)),
         ({"16x1": R(oom=True), "8x2": R(oom=True), "8x2+gc": R(peak=9.0)}, (8, 2, True)),
         ({"16x1": R(oom=True), "8x2": R(peak=14.5), "8x2+gc": R(peak=14.2), "4x4+gc": R(peak=8.0)}, (4, 4, True)),
         ({"16x1": R(oom=True), "8x2": R(oom=True), "8x2+gc": R(oom=True), "4x4+gc": R(oom=True)}, None),
         ({"16x1": R(oom=True), "8x2": R(oom=True), "8x2+gc": R(oom=True), "4x4+gc": R(peak=14.3)}, None),
         ({"16x1": R(peak=None)}, (16, 1, False))]
for res, want in cases:
    check(choose(res, 14.0) == want, f"U 탐침 규칙 {res} -> {choose(res, 14.0)} (기대 {want})")
check([ns["h4_probe_key"](*o) for o in ns["H4_PROBE_ORDER"]] == ALL4, f"U 탐침 순서 {ALL4}")

# ---------------------------------------------------------------- A. P0 (진짜 풀)
wA = SM / "work_A"
rc, outA = step("A (P0, 진짜 Open Pool, 표본 확인)", "p0", "input_full", wA, {
    "deb_stage1_budget_h": 0.01, "h4_require_stage1_done": False,
    "h4_probe_fake": {LARGE: {"peak": {"16x1": 15.0, "8x2": 14.5}, "nonfinite": ["auto"]}}}, mode="sample")
check(rc == 0 and "== H4 P0 DONE ==" in outA and "== H4 FAIL ==" not in outA, f"A 끝까지 실행, 끝 표시 줄 (종료 코드 {rc})")
m = re.search(r"SAMPLE_CHECK rows (\d+) \| 라벨별 최소 (\d+) / 최대 (\d+) \| v12-H6 표본 (\d+)행 \| md5 순서까지 같음 (\w+) \| 집합 같음 (\w+) \| 라벨 같음 (\w+)", outA)
check(m and m.group(1) == "44984" and m.group(5) == "True" and m.group(6) == "True" and m.group(7) == "True",
      f"A 표본 풀 44,984행 = v12-H6 Stage 1 표본 = v14-H2 표본 (md5 순서·라벨까지) ({m.group(0) if m else None})")
check(m and 2400 <= int(m.group(2)) and int(m.group(3)) <= 2500, f"A 라벨별 약 2,500 ({m.groups()[1:3] if m else None})")
t3 = re.search(r"T3 Stage 1 행 ([\d,]+)개 \(sample\) \| 라벨별 최소 ([\d,]+) / 최대 ([\d,]+)", outA)
check(t3 and t3.group(1) == "44,984", f"A T3 줄 ({t3.group(0) if t3 else None})")
check(re.search(r"T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가: \w+ \| scikit-learn", outA) and "프롬프트 그룹 KFold BA: 0.3145" in outA,
      "A T1 줄 있음 (서버 scikit-learn 1.9.1은 False가 정상), 바꾼 분할의 KFold BA = Kaggle 분할 값 0.3145")
check(f"T2 백본 config ({LARGE}): model_type modernbert / hidden_size 32 / num_hidden_layers 3" in outA, "A T2 줄 (작은 large 자리 config)")
check(re.search(r"T7 어텐션 구현 sdpa / compile 끔 \(reference_compile=False", outA), "A T7 줄 (sdpa / compile 끔)")
t5 = re.findall(r"^T5 (.*?): ([\d,]+)개 중 512토큰\(특수 토큰 포함\)을 넘어 잘리는 지문 (\d+)개", outA, re.M)
check(len(t5) == 2 and t5[0][1] == "2,699" and t5[1][1] == "44,984", f"A T5 줄 2개 (train, Stage 1 풀) {t5}")
pj = json.load(open(wA / "probe.json"))
show_probe("A", pj)
check(len(pj["tries"]) == 2 and pj["tries"][0]["amp"] == "auto" and pj["tries"][0]["nonfinite"] > 0 and pj["tries"][1]["amp"] == "fp32"
      and pj["tries"][1]["nonfinite"] == 0 and pj["deb_amp"] == "fp32", "A fp16 점검: auto에서 비정상 손실 -> fp32로 다시")
check(pj["chosen"] == "8x2+gc" and pj["batch_size"] == 8 and pj["grad_accum"] == 2 and pj["grad_ckpt"] is True and all(
      [r["batch"] for r in tr["memory"]] == ["16x1", "8x2", "8x2+gc"] for tr in pj["tries"]), "A 탐침: 가짜 16x1 15.0 / 8x2 14.5GiB -> 8x2+gc")
check(pj["fallback"] is None and pj["deb_backbone"] == LARGE, "A 대체 백본 없음 (fp32 예상 시간 ≤ 2.0시간)")
check(pj["stage1_steps"] == math.ceil(math.ceil(44984 / 8) / 2) == 2812 and pj["longest_tokens"] == 512,
      f"A 탐침 스텝 {pj['stage1_steps']}, 채운 입력 {pj['longest_tokens']}토큰")
check(re.search(r"\[deb-stage1\] 행 44,984개 \| 스텝 2812 \(epoch 1, 실효 배치 16\) \| warmup 281 \| 최대 lr 본체 3e-05 / 헤드 0\.0006 \| 배치 seed 42", outA),
      "A Stage 1 줄 (44,984행, 2,812스텝, warmup 281, lr 3e-5 / 6e-4, seed 42)")
check(re.search(r"T4 Stage 1 스텝 \d+/2812 .* 예산·NTL_STOP_AT 미완료 True", outA), "A T4 줄 (점검이라 예산으로 멈춤)")
check(re.search(r"\[deb-stage2-fold0\] 행 2,159개 \| 스텝 135 \(epoch 1, 실효 배치 16\) .* 최대 lr 본체 2e-05 .* 배치 seed 42", outA),
      "A Stage 2 fold 0 줄 (2,159행, lr 2e-5, seed 42)")
check("deb-stage2-fold1" not in outA and "deb-stage2-full" not in outA, "A fold 0만, 전체 학습 없음")
z = np.load(wA / "ntl_mbert_v14h4p0_oof_fold0.npz")
check(sorted(z.files) == ["ids", "idx", "oof", "y"] and z["oof"].shape == (540, 18) and (z["idx"] == f0).all() and (z["y"] == ref["y"][f0]).all()
      and np.isfinite(z["oof"]).all(), f"A fold 0 OOF 조각 키 {sorted(z.files)}, 모양 {z['oof'].shape}, idx = Kaggle fold 0")
cur = pd.read_csv(wA / "mbert_curve_v14h4p0.csv")
check((cur.stage == "deb-stage1").sum() >= 1 and cur[cur.stage == "deb-stage1"].val_ba.notna().all(), f"A Stage 1 곡선 줄 {(cur.stage == 'deb-stage1').sum()}개 (fold 0)")
tj = json.load(open(wA / "ntl_mbert_v14h4p0_times.json"))
check(tj["run"] == "P0" and "deb-stage1" in tj["stats"] and tj["batch"] == [8, 2] and tj["deb_amp"] == "fp32" and tj["grad_ckpt"] is True
      and tj["deb_backbone"] == LARGE, f"A times.json {tj['batch']} {tj['deb_amp']} gc {tj['grad_ckpt']} {tj['deb_backbone']}")
check(not (wA / "ntl_mbert_v14h4p0_oof.npz").exists() and not (wA / "ntl_mbert_v14h4p0_full.pt").exists(), "A 전체 OOF·전체 모델 없음")

# ---------------------------------------------------------------- B. 시간 멈춤 (fp16 그대로 -> 대체 백본 아님)
wB = SM / "work_B"
rc, outB = step("B (본 학습, 시간 멈춤)", "main", "input_small", wB, {"h4_stage1_max_h": 1e-9})
check(rc == 3 and "== H4 FAIL == 시간 멈춤" in outB and "[deb-stage1]" not in outB and "대체 백본으로 바꿉니다" not in outB
      and not (wB / "ntl_mbert_v14h4_stage1.pt").exists(), f"B 시간 멈춤 -> 실패 표시, 학습 안 함, 대체 백본 아님 (종료 코드 {rc})")

# ---------------------------------------------------------------- E. 대체 백본
wE1 = SM / "work_E1"
rc, outE1 = step("E1 (P0, 대체 백본 조건 1: 네 설정 모두 OOM)", "p0", "input_small", wE1, {"h4_probe_fake": {LARGE: {"oom": ALL4}}})
pj = json.load(open(wE1 / "probe.json"))
show_probe("E1", pj)
check(rc == 0 and "== H4 P0 DONE ==" in outE1 and "== H4 FAIL ==" not in outE1, f"E1 끝까지 (종료 코드 {rc})")
check(pj["fallback"] and pj["fallback"]["reason"].startswith("조건 1") and pj["deb_backbone"] == BASE_ and pj["first_backbone"] == LARGE
      and pj["tries"][0]["chosen"] is None and [r["batch"] for r in pj["tries"][0]["memory"]] == ALL4 and pj["tries"][-1]["backbone"] == BASE_
      and pj["chosen"] == "16x1", f"E1 probe.json: 조건 1 -> {pj['deb_backbone']}, {pj['chosen']}")
check(f"[probe] 대체 백본으로 바꿉니다: {LARGE} -> {BASE_} | 이유: 조건 1" in outE1
      and f"T2 백본 config ({BASE_}): model_type modernbert / hidden_size 16 / num_hidden_layers 2" in outE1, "E1 로그: 바꾼 이유, base T2 줄")
bc = json.load(open(wE1 / "ntl_mbert_base/config.json"))
check(bc["hidden_size"] == 16 and bc["num_hidden_layers"] == 2, f"E1 구조 저장(ntl_mbert_base)이 base config ({bc['hidden_size']}, {bc['num_hidden_layers']})")
ck = torch.load(wE1 / "ntl_mbert_v14h4p0_stage1.pt", map_location="cpu", weights_only=True)
tjE = json.load(open(wE1 / "ntl_mbert_v14h4p0_times.json"))
check(ck["cfg"]["deb_backbone"] == BASE_ and tjE["deb_backbone"] == BASE_ and (wE1 / "ntl_mbert_v14h4p0_oof_fold0.npz").exists(),
      "E1 Stage 1 가중치 cfg·times.json의 백본 = base, fold 0 조각 있음")
rc, outE1b = step("E1b (같은 폴더 다시: probe.json의 base로)", "p0", "input_small", wE1, {})
check(rc == 0 and "== H4 P0 DONE ==" in outE1b and f"probe.json의 백본 {BASE_}을 씁니다" in outE1b
      and "저장된 DeBERTa Stage 1 가중치를 사용합니다" in outE1b and "[deb-stage1]" not in outE1b and "[probe] 앞 실행의 탐침 결과를 씁니다: 백본 " + BASE_ in outE1b,
      f"E1b probe.json의 base로 모델을 만들고 저장된 Stage 1을 씀 (종료 코드 {rc})")
wE2 = SM / "work_E2"
rc, outE2 = step("E2 (P0, 대체 백본 조건 2: fp32로 바꾼 뒤 예상 > 2.0시간)", "p0", "input_small", wE2,
                 {"h4_probe_fake": {LARGE: {"nonfinite": ["auto"], "s_per_step": {"fp32": 1000.0}}}})
pj = json.load(open(wE2 / "probe.json"))
show_probe("E2", pj)
check(rc == 0 and "== H4 P0 DONE ==" in outE2, f"E2 끝까지 (종료 코드 {rc})")
check(pj["fallback"] and pj["fallback"]["reason"].startswith("조건 2") and [(t["backbone"], t["amp"]) for t in pj["tries"]]
      == [(LARGE, "auto"), (LARGE, "fp32"), (BASE_, "auto")] and pj["deb_amp"] == "auto" and pj["deb_backbone"] == BASE_,
      f"E2 probe.json: auto 비정상 -> fp32 예상 {pj['tries'][1]['est_stage1_h']}시간 > 2.0 -> base(auto)")
wE3 = SM / "work_E3"
rc, outE3 = step("E3 (P0, large·base 모두 OOM)", "p0", "input_small", wE3, {"h4_probe_fake": {LARGE: {"oom": ALL4}, BASE_: {"oom": ALL4}}})
check(rc == 3 and f"== H4 FAIL == 대체 백본 {BASE_}도 막혔습니다: 조건 1" in outE3 and "[deb-stage1]" not in outE3,
      f"E3 base도 막힘 -> 실패 표시, 학습 안 함 (종료 코드 {rc})")

# ---------------------------------------------------------------- C. 본 학습 (작은 풀): 멈춤 -> 이어 하기 -> 끝까지
wC = SM / "work_C"
rc, outC1 = step("C1 (본 학습, 즉시 멈춤)", "main", "input_small", wC, {}, stop_at=1)
check(rc == 3 and (wC / "ntl_mbert_v14h4_stage1_ckpt.pt").exists() and not (wC / "ntl_mbert_v14h4_stage1.pt").exists()
      and "== H4 FAIL ==" in outC1, "C1 체크포인트 저장 후 멈춤, 실패 표시")
pjC = json.load(open(wC / "probe.json"))
check(pjC["chosen"] == "16x1" and pjC["deb_amp"] == "auto" and len(pjC["tries"]) == 1 and pjC["grad_ckpt"] is False and pjC["deb_backbone"] == LARGE,
      f"C1 탐침 (CPU, 가짜 값 없음) {pjC['chosen']} {pjC['deb_amp']}")
check("T3 Stage 1 행 720개 (full)" in outC1, "C1 T3 작은 풀 720행 (full)")
rc, outC2 = step("C2 (본 학습, 이어 하기)", "main", "input_small", wC, {})
check(rc == 0 and "== H4 MAIN DONE ==" in outC2 and "체크포인트에서 이어 하기: 0/" in outC2, f"C2 이어 해서 끝까지 (종료 코드 {rc})")
check(f"[probe] 앞 실행의 탐침 결과를 씁니다: 백본 {LARGE}, 16x1" in outC2 and "토큰 입력 3번 학습" not in outC2, "C2 탐침을 다시 하지 않고 probe.json을 씀")
check(all(f"deb-stage2-fold{k}" in outC2 for k in range(5)) and "deb-stage2-full" in outC2, "C2 fold 5개 + 전체")
zC = np.load(wC / "ntl_mbert_v14h4_oof.npz")
check(sorted(zC.files) == ["fold", "ids", "oof", "test", "test_ids", "y"] and zC["oof"].shape == (2699, 18) and (zC["fold"] == ref["fold"]).all()
      and (zC["y"] == ref["y"]).all() and zC["test"].shape[1] == 18 and np.isfinite(zC["oof"]).all(), f"C2 OOF 키 {sorted(zC.files)}, 모양, fold = 커널 분할")
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
check((zC["ids"] == v10["ids"].astype(str)).all(), "C2 OOF ids = oof_v10 ids (T6)")
check(all((wC / f"ntl_mbert_v14h4_fold{k}.pt").exists() for k in range(5)) and (wC / "ntl_mbert_v14h4_full.pt").exists()
      and not (wC / "ntl_mbert_v14h4_stage1_ckpt.pt").exists(), "C2 fold 가중치 5개 + 전체, 체크포인트 지워짐")
ck = torch.load(wC / "ntl_mbert_v14h4_fold0.pt", map_location="cpu", weights_only=True)
check(ck["cfg"]["deb_file_tag"] == "v14h4" and ck["cfg"]["deb_max_len"] == 512 and ck["cfg"]["deb_stage1_lr"] == 3e-5
      and ck["cfg"]["deb_stage2_lr"] == 2e-5 and ck["cfg"]["deb_pad_multiple"] == 8 and ck["cfg"]["deb_backbone"] == LARGE, "C2 저장 cfg")

# ---------------------------------------------------------------- D. H4s
rc, outD = step("D (H4s)", "main_s", "input_small", wC, {})
check(rc == 0 and "== H4 H4S DONE ==" in outD and "Stage 1b 없음" in outD and "[deb-stage1]" not in outD, f"D 끝까지, Stage 1 없음 (종료 코드 {rc})")
check(re.search(r"\[deb-stage2-fold0\] .* 배치 seed 142\(\+epoch\)", outD) and "deb-stage2-full" not in outD, "D Stage 2 배치 seed 142, 전체 학습 없음")
zD = np.load(wC / "ntl_mbert_v14h4s_oof.npz")
check(sorted(zD.files) == ["fold", "ids", "oof", "y"] and (zD["fold"] == ref["fold"]).all() and not np.allclose(zD["oof"], zC["oof"]),
      "D OOF 키, fold, H4와 다름")
check(not any((wC / f"ntl_mbert_v14h4s_fold{k}.pt").exists() for k in range(5)), "D fold 가중치 저장 안 함")
fC = re.findall(r"ModernBERT Stage 1 fold 0 BA: ([\d.]+)", outC2)
fD = re.findall(r"ModernBERT Stage 1 fold 0 BA: ([\d.]+)", outD)
check(fC and fD and fC[0] == fD[0], f"D의 Stage 1 = C의 Stage 1 (fold 0 BA {fC} / {fD})")
print(f"\n점검 {sum(ok)}/{len(ok)} 맞음, {time.time() - T0:.0f}초", flush=True)
print("== SMOKE 끝 ==" if all(ok) else "== SMOKE 실패 ==", flush=True)
