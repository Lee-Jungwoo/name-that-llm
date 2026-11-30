"""v12-H6 CPU 점검 (설계 5장 네 항목): Kaggle 실행 사본(K1, K1b, K2)을 작은 가짜 Qwen3로 돌려 봅니다.

- 모델: out/v12/H4/cpu_check/tiny_qwen3(무작위 작은 Qwen3, 18층, hidden 32)을 작업 폴더로 복사해 씁니다(원본은 그대로).
  8B config assert는 환경 변수 NTL_H6_CPU_CHECK=1로 이 점검에서만 끕니다.
- 풀: 실제 고정판 data/open-pool/ntl_open_pool.parquet (md5 10d1c13b...).
- 탐침의 메모리 값은 CPU에서 잴 수 없으므로 가짜 값(FAKE_PEAK)을 넣습니다. s/스텝은 CPU에서 실제로 잽니다.
실행 순서:
  A. K1 (라벨당 2,500개, 예산 0.005시간): Stage 1 데이터 행 수·라벨별 수, 탐침과 규칙, 탐침 뒤 가중치 복원,
     예산에 닿으면 체크포인트만 남고 Stage 1 가중치 파일이 없는지, "STAGE1 미완료" 표시.
  B. K1b (A의 출력을 입력으로, 예산 0.005시간): 체크포인트의 스텝에서 이어 하는지.
  C. K1 (라벨당 30개, 작은 풀, 예산 충분): Stage 1을 끝까지 돌려 Stage 1 가중치, 검증 10점, 끝 표시 줄.
     (K1 시작 셀의 "lora_pool_per_label == 2500" 확인만 이 실행에서 끕니다.)
  D. K2 (C의 출력을 입력으로, GPU 없음 → 두 프로세스를 차례로): fold 0,1,2 / 3,4,full 부분 실행 뒤 합친 OOF.
  E. 같은 작업 스크립트를 lora_fold_subset=None으로 한 번에 돌린 OOF와 모양·키·ids·fold·y 비교.
Stage 2는 시간 예산을 작게 줘 몇 스텝만 돕니다(H4 CPU 점검과 같음). 그래서 D와 E의 로짓 값은 비교하지 않고 차이만 출력합니다.
사용: <python> -I cpu_check.py <실행 사본 폴더(stage1, stage1b, stage2 nb)> <작업 폴더(새 폴더)>
"""
import contextlib, io, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
RUN, WORK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
MODEL = WORK / "tiny_qwen3"
shutil.copytree(ROOT / "out/v12/H4/cpu_check/tiny_qwen3", MODEL)
FAKE_PEAK = {"P1": 14.6, "P2": 11.0, "P3": 9.5}  # P1은 14.0GiB를 넘게 둠 → P2·P3 중 빠른 것(5% 안이면 P2)
TAG = "v12h6_8b"
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def make_input(name, extra_dirs=()):
    inp = WORK / name
    (inp / "competitions/name-that-llm").mkdir(parents=True)
    for f in ["train.csv", "test.csv", "sample_submission.parquet"]:
        os.symlink(ROOT / "data/name-that-llm" / f, inp / "competitions/name-that-llm" / f)
    for sub, src, with_pool in extra_dirs:
        if src is not None:
            shutil.copytree(src, inp / sub)  # 커널 출력(kernel_sources) 자리. 작은 파일만 있음
        if with_pool:
            (inp / "open-pool").mkdir(exist_ok=True)
            os.symlink(ROOT / "data/open-pool/ntl_open_pool.parquet", inp / "open-pool/ntl_open_pool.parquet")
    return inp


class Tee(io.TextIOBase):
    def __init__(self, buf):
        self.buf = buf

    def write(self, s):
        sys.__stdout__.write(s)
        self.buf.write(s)
        return len(s)

    def flush(self):
        sys.__stdout__.flush()


def run_nb(label, nb_name, inp, work, over, patch=None, hooks=None):
    """실행 사본의 코드 셀을 차례로 exec. 첫 셀(NTL_CFG 설정) 뒤에 점검용 덮어쓰기를 넣습니다."""
    print(f"\n######## {label}: {nb_name} | 입력 {inp.name} | 실행 폴더 {work.name} | {(time.time() - T0) / 60:.1f}분", flush=True)
    work.mkdir(parents=True)
    nb = json.load(open(RUN / nb_name, encoding="utf-8"))
    codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert codes[0].startswith("# Kaggle 실행 사본 전용"), nb_name
    os.chdir(work)
    G = {"__name__": "__main__"}
    buf = io.StringIO()
    with contextlib.redirect_stdout(Tee(buf)):
        for i, s in enumerate(codes):
            if patch:
                s = patch(s)
            exec(compile(s, f"<{label} cell {i}>", "exec"), G)
            if i == 0:
                cfg = json.loads(os.environ["NTL_CFG"])
                cfg.update(force_lora=True, **over)
                os.environ.update(NTL_CFG=json.dumps(cfg), NTL_INPUT=str(inp), NTL_BASE_MODEL=str(MODEL), NTL_WORK=str(work),
                                  NTL_H6_CPU_CHECK="1", NTL_H6_TMP=str(work / "_tmp"))
                print("점검용 NTL_CFG:", os.environ["NTL_CFG"])
            if s.startswith("import torch") and hooks:
                hooks(G)
            print(f"[cpu_check] {label} 셀 {i} 끝 | {(time.time() - T0) / 60:.1f}분", flush=True)
    return G, buf.getvalue()


restore_ok = []


def probe_hooks(G):
    import torch
    G["probe_peak_gib"] = lambda name, device: FAKE_PEAK[name]
    orig = G["mem_probe"]

    def wrapped(model, *a, **k):
        before = {n: v.detach().clone() for n, v in G["trainable_state"](model).items()}
        r = orig(model, *a, **k)
        after = G["trainable_state"](model)
        restore_ok.append(all(torch.equal(before[n], after[n]) for n in before))
        return r
    G["mem_probe"] = wrapped


# ================================================================ 0. 고르는 규칙 (가짜 표)
print("== 0. 탐침 고르는 규칙 (가짜 표) ==")
os.environ.setdefault("NTL_CFG", "{}")


def R(name, peak, sps, oom=False):
    bs, acc = {"P1": (2, 4), "P2": (1, 8), "P3": (4, 2)}[name]
    return dict(name=name, batch_size=bs, grad_accum=acc, grad_ckpt=name == "P3", oom=oom, peak_gib=None if oom else peak,
                s_per_step=None if oom else sps)


# ================================================================ A. K1 (45,000행, 예산 0.005시간)
inpA = make_input("input_A", [("open-pool-ds", None, True)])
G_A, txt_A = run_nb("A K1", "stage1.ipynb", inpA, WORK / "k1_A", dict(stage1_budget_h=0.005), hooks=probe_hooks)
cho = G_A["choose_probe_config"]
N = 44983
cases = [
    ("모두 맞음 → 가장 빠른 P1", [R("P1", 13.0, 3.8), R("P2", 11.5, 4.3), R("P3", 10.0, 5.1)], "P1"),
    ("P1 14.6GiB → P2", [R("P1", 14.6, 3.8), R("P2", 11.5, 4.3), R("P3", 10.0, 5.1)], "P2"),
    ("P1 OOM, P3가 P2보다 2% 빠름 → 동률이라 P2", [R("P1", 0, 0, True), R("P2", 11.5, 4.30), R("P3", 10.0, 4.22)], "P2"),
    ("P2가 P1보다 4% 빠름 → 동률이라 P1", [R("P1", 13.9, 3.90), R("P2", 11.5, 3.75), R("P3", 10.0, 5.1)], "P1"),
    ("P2가 P1보다 6% 빠름 → P2", [R("P1", 13.9, 4.00), R("P2", 11.5, 3.76), R("P3", 10.0, 5.1)], "P2"),
    ("14.0GiB 딱 → 맞음", [R("P1", 14.0, 3.8), R("P2", 11.5, 4.3), R("P3", 10.0, 5.1)], "P1"),
    ("셋 다 OOM → 멈춤", [R("P1", 0, 0, True), R("P2", 0, 0, True), R("P3", 0, 0, True)], None),
    ("맞는 것이 P3 7.0 s/스텝(10.9시간) → 멈춤", [R("P1", 0, 0, True), R("P2", 14.2, 6.0), R("P3", 10.0, 7.0)], None),
    ("P3 6.3 s/스텝(9.84시간) → P3", [R("P1", 0, 0, True), R("P2", 14.2, 6.0), R("P3", 10.0, 6.3)], "P3"),
]
for name, rows, want in cases:
    pick, why = cho(rows, N)
    check(f"규칙: {name}", (pick["name"] if pick else None) == want, f"| 고름 {pick['name'] if pick else None} ({why})")

print("\n== A. K1 점검 ==")
wA = WORK / "k1_A"
m = re.search(r"Stage 1 데이터 \(sample\): ([\d,]+)행 \| 라벨별 최소 ([\d,]+) / 최대 ([\d,]+)", txt_A)
nrows = int(m.group(1).replace(",", "")) if m else -1
check("T3 Stage 1 데이터 45,000행 이하·안팎", m is not None and 44_800 <= nrows <= 45_000, m.group(0) if m else "")
check("T3 라벨별 2,500 안팎", m is not None and int(m.group(2).replace(",", "")) >= 2_450 and int(m.group(3).replace(",", "")) == 2_500)
mw = re.search(r"Stage 1 행 가중치\(라벨 균형\): 최소 ([\d.]+) / 최대 ([\d.]+) / 평균 ([\d.]+)", txt_A)
check("T3 행 가중치 1 안팎", mw is not None and 0.99 <= float(mw.group(1)) and float(mw.group(2)) <= 1.02, mw.group(0) if mw else "")
md = re.search(r"Stage 1: 출처의 프롬프트 id가 train prompt_id와 같은 풀 행 (\d+)개를 뺍니다", txt_A)
check("train 프롬프트 id 행 제외 줄", md is not None, md.group(0) if md else "")
check("T2 줄 (가짜 모델 값)", "T2 백본 config: hidden_size 32 / num_hidden_layers 18 / 남긴 층 18 / LoRA 층 72" in txt_A)
check("T1 fold 줄", re.search(r"StratifiedGroupKFold가 Kaggle 커널 분할과 같은가: \w+", txt_A) is not None)
pj = json.load(open(wA / "probe.json"))
print("probe.json:", json.dumps({k: v for k, v in pj.items() if k != "candidates"}, ensure_ascii=False))
for r in pj["candidates"]:
    print("  후보:", {k: r[k] for k in ("name", "batch_size", "grad_accum", "grad_ckpt", "oom", "peak_gib", "s_per_step", "longest_tokens")})
check("탐침 후보 3개 (P1, P2, P3)", [r["name"] for r in pj["candidates"]] == ["P1", "P2", "P3"])
check("탐침 가장 긴 배치 = echo 뒤 최대 길이", all(r["longest_tokens"] and r["longest_tokens"] > 600 for r in pj["candidates"]),
      [r["longest_tokens"] for r in pj["candidates"]])
again, _ = cho(pj["candidates"], pj["n_rows"])
check("탐침 고른 설정 = 규칙 재계산", again is not None and pj["chosen"] == again["name"] and pj["chosen"] != "P1", pj["chosen"])
check("탐침 고른 설정이 CFG에 들어감", (G_A["CFG"]["batch_size"], G_A["CFG"]["grad_accum"], G_A["CFG"]["lora_grad_ckpt"])
      == (pj["batch_size"], pj["grad_accum"], pj["lora_grad_ckpt"]))
check("탐침 뒤 LoRA·헤드 가중치 복원", restore_ok == [True], restore_ok)
g = re.search(r"\[stage1\] 첫 갱신 LoRA B grad norm ([\d.e+-]+)", txt_A)
check("첫 갱신 LoRA B grad norm > 0", g is not None and float(g.group(1)) > 0, g.group(0) if g else "")
check("예산 도달 → 체크포인트 있음", (wA / f"ntl_lora_{TAG}_stage1_ckpt.pt").exists())
check("예산 도달 → Stage 1 가중치 파일 없음", not (wA / f"ntl_lora_{TAG}_stage1.pt").exists())
check("STAGE1 미완료 표시", "STAGE1 미완료" in txt_A and "== H6 STAGE1 INCOMPLETE ==" in txt_A and "== H6 STAGE1 DONE ==" not in txt_A)
check("T7용 표본 md5 파일", (wA / f"ntl_lora_{TAG}_stage1_rows.npz").exists())
import torch
ckA = torch.load(wA / f"ntl_lora_{TAG}_stage1_ckpt.pt", map_location="cpu", weights_only=False)
print(f"A 체크포인트: {ckA['step']}/{ckA['n_steps']} 스텝, epoch {ckA['epoch']}, 마이크로 배치 {ckA['bi']}, 배치 {ckA['batch_size']} x {ckA['grad_accum']}")
check("체크포인트가 갱신 경계", ckA["bi"] % ckA["grad_accum"] == 0 and ckA["bi"] == ckA["step"] * ckA["grad_accum"])
# T7 (보고만): v4 노트북과 같은 표본(sample_pool(2500, seed=42), train 프롬프트 id 행을 빼지 않음)과 겹치는 행 수
import hashlib
v4s = G_A["sample_pool"](2500, seed=42)
v4md5 = {hashlib.md5(t.encode()).hexdigest() for t in v4s.text}
h6md5 = np.load(wA / f"ntl_lora_{TAG}_stage1_rows.npz")["md5"]
print(f"T7 (보고만, 로컬 재현): H6 Stage 1 표본 {len(h6md5):,}행 중 v4 표본({len(v4s):,}행)과 겹침 {sum(h in v4md5 for h in h6md5):,}행")
del G_A, v4s

# ================================================================ B. K1b (A 출력에서 이어 하기)
inpB = make_input("input_B", [("k1_A_out", wA, True)])
G_B, txt_B = run_nb("B K1b", "stage1b.ipynb", inpB, WORK / "k1b_B", dict(stage1_budget_h=0.005), hooks=probe_hooks)
print("\n== B. K1b 점검 ==")
mr = re.search(r"\[stage1\] 체크포인트에서 이어 하기: (\d+)/(\d+) 스텝 \(epoch (\d+), 마이크로 배치 (\d+)부터\)", txt_B)
check("이어 하기가 A 체크포인트 자리에서 시작", mr is not None and int(mr.group(1)) == ckA["step"] and int(mr.group(4)) == ckA["bi"],
      mr.group(0) if mr else "")
check("이어 하기는 탐침을 다시 하지 않고 probe.json을 씀", "[probe] 고른 설정" not in txt_B and "[probe] P1" not in txt_B and "탐침 결과를 씁니다" in txt_B)
ckB = torch.load(WORK / "k1b_B" / f"ntl_lora_{TAG}_stage1_ckpt.pt", map_location="cpu", weights_only=False)
check("B 체크포인트 스텝 > A", ckB["step"] > ckA["step"], f"{ckA['step']} → {ckB['step']}")
check("B도 STAGE1 미완료(예산)", "== H6 STAGE1 INCOMPLETE ==" in txt_B)
del G_B

# ================================================================ C. K1 작은 풀로 Stage 1 끝까지
restore_ok.clear()
inpC = make_input("input_C", [("open-pool-ds", None, True)])
G_C, txt_C = run_nb("C K1 작은 풀", "stage1.ipynb", inpC, WORK / "k1_C", dict(lora_pool_per_label=30, stage1_budget_h=2.0),
                    patch=lambda s: s.replace('CFG["lora_pool_per_label"] == 2500', 'CFG["lora_pool_per_label"] in (2500, 30)'),
                    hooks=probe_hooks)
print("\n== C. K1 (작은 풀, 끝까지) 점검 ==")
wC = WORK / "k1_C"
check("C Stage 1 가중치 있음, 체크포인트 지움", (wC / f"ntl_lora_{TAG}_stage1.pt").exists() and not (wC / f"ntl_lora_{TAG}_stage1_ckpt.pt").exists())
check("C 끝 표시 줄", "== H6 STAGE1 DONE ==" in txt_C)
check("C stage1 fold 0 BA 줄", re.search(r"stage1 fold 0 BA: [\d.]+", txt_C) is not None)
vals = [json.loads(l) for l in open(wC / f"ntl_lora_{TAG}_stage1_val.jsonl")]
check("C Stage 1 검증 10점", len(vals) == 10 and len({v["step"] for v in vals}) == 10 and all(v["n_rows"] == 540 for v in vals),
      [(v["step"], round(v["val_loss"], 3), round(v["val_ba"], 3)) for v in vals])
check("C 탐침 뒤 가중치 복원", restore_ok == [True], restore_ok)
del G_C

# ================================================================ D. K2 (C 출력 입력, 프로세스 두 개 차례로)
inpD = make_input("input_D", [("k1_C_out", wC, False)])
G_D, txt_D = run_nb("D K2", "stage2.ipynb", inpD, WORK / "k2_D", dict(stage2_budget_h=0.002))
print("\n== D. K2 점검 ==")
wD = WORK / "k2_D"
check("D 순차 실행 (GPU 없음)", "| 순차" in txt_D)
for i, sub in enumerate(["[0, 1, 2]", "[3, 4, 'full']"]):
    lg = (wD / f"h6_stage2_gpu{i}.log").read_text()
    check(f"D 프로세스 {i} 로그: fold {sub}, 탐침 결과 씀, Traceback 없음",
          f"fold 부분 실행 {sub} 끝" in lg and "탐침 결과를 씁니다" in lg and "Traceback" not in lg)
want = sorted([f"ntl_lora_{TAG}_fold{k}.pt" for k in range(5)] + [f"ntl_lora_{TAG}_full.pt", f"ntl_lora_{TAG}_oof.npz",
              f"ntl_lora_{TAG}_test_full.npz"] + [f"ntl_lora_{TAG}_oof_fold{k}.npz" for k in range(5)])
have = sorted(p.name for p in wD.glob(f"ntl_lora_{TAG}_*"))
check("D 파일 이름", have == want, have)
check("D Stage 1 파일을 다시 쓰지 않음", not (wD / f"ntl_lora_{TAG}_stage1.pt").exists())
check("D 끝 표시 줄", "== H6 STAGE2 DONE ==" in txt_D)
ck0 = torch.load(wD / f"ntl_lora_{TAG}_fold0.pt", map_location="cpu", weights_only=True)
pjC = json.load(open(wC / "probe.json"))
check("D fold 가중치 cfg: 태그·탐침 배치 설정·sample 모드", ck0["cfg"]["lora_file_tag"] == TAG and ck0["cfg"]["batch_size"] == pjC["batch_size"]
      and ck0["cfg"]["grad_accum"] == pjC["grad_accum"] and ck0["cfg"]["lora_pool_mode"] == "sample",
      {k: ck0["cfg"][k] for k in ("lora_file_tag", "batch_size", "grad_accum", "lora_grad_ckpt", "lora_fold_subset")})

# ================================================================ E. 한 번에 돈 OOF와 비교
print("\n######## E: 같은 작업 스크립트를 lora_fold_subset=None으로 한 번에", flush=True)
wE = WORK / "k2_E_single"
wE.mkdir()
env = dict(os.environ, NTL_WORK=str(wE), NTL_CFG=json.dumps({**json.loads(os.environ["NTL_CFG"]), "lora_fold_subset": None}))
p = subprocess.run([sys.executable, "-u", str(wD / "_tmp/h6_stage2_worker.py")], env=env, cwd=wE, capture_output=True, text=True)
(wE / "single.log").write_text(p.stdout + p.stderr)
print("\n".join((p.stdout + p.stderr).splitlines()[-6:]))
check("E 종료 코드 0", p.returncode == 0, p.returncode)
zD, zE = np.load(wD / f"ntl_lora_{TAG}_oof.npz"), np.load(wE / f"ntl_lora_{TAG}_oof.npz")
z4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
z10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
check("합친 OOF 키 = 한 번에 돈 OOF 키 = v9 키", sorted(zD.files) == sorted(zE.files) == sorted(["oof", "test", "y", "fold", "ids", "test_ids"]),
      (zD.files, zE.files))
check("합친 OOF 모양 [2,699 x 18] float32, 한 번과 같음", zD["oof"].shape == zE["oof"].shape == (2699, 18) and zD["oof"].dtype == zE["oof"].dtype == np.float32)
check("합친 OOF ids·fold·y·test_ids = 한 번", all((zD[k] == zE[k]).all() for k in ("ids", "fold", "y", "test_ids")))
check("T8 fold·y·ids = oof_v4·oof_v10", (zD["fold"] == z4["fold"]).all() and (zD["y"] == z4["y"]).all() and (zD["y"] == z10["y"]).all()
      and (zD["ids"] == z10["ids"].astype(str)).all())
print(f"(참고) 합친 OOF와 한 번 OOF의 로짓 최대 차 {np.abs(zD['oof'] - zE['oof']).max():.4g} (Stage 2를 시간으로 끊어 같을 필요 없음)")
print(f"\n{'CPU 점검 통과' if ok else 'CPU 점검 실패'} | {(time.time() - T0) / 60:.1f}분")
if not ok:
    sys.exit(1)
