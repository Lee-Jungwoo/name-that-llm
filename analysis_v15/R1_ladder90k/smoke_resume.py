"""재는 일 v15-R1 (가) 이어 하기 커널의 CPU 점검 (작은 가짜 Qwen3, smoke_cpu.py와 같은 틀).

P. 커널 v1 실행 사본을 작은 표본(400행)으로 돌리다 Stage 1 예산(0.004시간)에서 멈춤 → 체크포인트와 검증 점 파일.
R. 이어 하기 실행 사본에 P의 출력을 입력으로 붙여 끝까지: 체크포인트에서 이어 하기, 넓은 배치 나눠 돌리기, 가짜 메모리 부족(7번째마다) 뒤
   다시 하기(Stage 1·2), 검증 8점, Stage 1만의 fold 0 npz, Stage 2 fold 0 조각, "== R1 DONE ==".
U. 기울기 점검(dropout 끔): 마이크로 배치를 1·2·4조각으로 돌린 기울기가 같은지, 가짜 메모리 부족 뒤 다시 돌린 누적 기울기가 그냥 돌린 것과 같은지.
사용: <torch가 있는 python> -I smoke_resume.py <v1 실행 사본 nb> <이어 하기 실행 사본 nb> <작업 폴더(새 폴더)>
"""
import contextlib, io, json, os, shutil, sys, time
from pathlib import Path

import numpy as np

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
NB1, NB2, WORK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
MODEL = WORK / "tiny_qwen3"
shutil.copytree(ROOT / "out/v12/H4/cpu_check/tiny_qwen3", MODEL)
TAG = "v15r1_90k"
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def make_input(name):
    inp = WORK / name
    (inp / "competitions/name-that-llm").mkdir(parents=True)
    for f in ["train.csv", "test.csv", "sample_submission.parquet"]:
        os.symlink(ROOT / "data/name-that-llm" / f, inp / "competitions/name-that-llm" / f)
    (inp / "open-pool").mkdir()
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


def run_nb(nbp, label, inp, work, over, env, first):
    print(f"\n######## {label}: {nbp.name} | 입력 {inp.name} | 실행 폴더 {work.name} | {(time.time() - T0) / 60:.1f}분", flush=True)
    work.mkdir(parents=True)
    nb = json.load(open(nbp, encoding="utf-8"))
    codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert codes[0].startswith("# Kaggle 실행 사본 전용"), nbp.name
    os.chdir(work)
    for k in ("NTL_R1_EXPECT", "NTL_R1_FAKE_OOM"):
        os.environ.pop(k, None)
    G = {"__name__": "__main__"}
    buf = io.StringIO()
    with contextlib.redirect_stdout(Tee(buf)):
        for i, s in enumerate(codes):
            exec(compile(s, f"<{label} cell {i}>", "exec"), G)
            if i == 0:
                cfg = json.loads(os.environ["NTL_CFG"])
                first(cfg)
                cfg.update(force_lora=True, **over)
                os.environ.update(NTL_CFG=json.dumps(cfg), NTL_INPUT=str(inp), NTL_BASE_MODEL=str(MODEL), NTL_WORK=str(work),
                                  NTL_R1_CPU_CHECK="1", **env)
                print("점검용 NTL_CFG:", os.environ["NTL_CFG"])
            print(f"[smoke] {label} 셀 {i} 끝 | {(time.time() - T0) / 60:.1f}분", flush=True)
    return G, buf.getvalue()


# ================================================================ P. 커널 v1 사본, 예산에서 멈춤
inp = make_input("input_p")
G, txt = run_nb(NB1, "P v1 사본 예산 멈춤", inp, WORK / "run_P", dict(lora_pool_n=400, stage1_budget_h=0.004), {"NTL_R1_EXPECT": "none"},
                lambda cfg: None)
wp = WORK / "run_P"
print("\n== P 점검 ==")
check("P1 체크포인트만 남음", (wp / f"ntl_lora_{TAG}_stage1_ckpt.pt").exists() and not (wp / f"ntl_lora_{TAG}_stage1.pt").exists())
check("P2 끝 표시 INCOMPLETE", "== R1 STAGE1 INCOMPLETE ==" in txt)
torch = G["torch"]
ck = torch.load(wp / f"ntl_lora_{TAG}_stage1_ckpt.pt", map_location="cpu", weights_only=False)
n_val_p = len(open(wp / f"ntl_lora_{TAG}_stage1_val.jsonl").readlines()) if (wp / f"ntl_lora_{TAG}_stage1_val.jsonl").exists() else 0
check("P3 체크포인트가 중간 자리", 0 < ck["step"] < 50 and ck["n_steps"] == 50, f"| {ck['step']}/50 스텝, 다음 마이크로 배치 {ck['bi']}, 검증 점 {n_val_p}개")
del G

# ================================================================ R. 이어 하기 사본, 끝까지
inp2 = make_input("input_r")
(inp2 / "ntl-v15r1-ladder90k").mkdir()
for f in wp.glob(f"ntl_lora_{TAG}_stage1_*"):
    shutil.copy(f, inp2 / "ntl-v15r1-ladder90k" / f.name)
print("이어 하기 입력:", sorted(p.name for p in (inp2 / "ntl-v15r1-ladder90k").iterdir()))
seen = {}


def first(cfg):  # 실제 커널 설정을 적어 둠
    seen.update(cfg)


fake = ",".join(str(k) for k in range(7, 700, 7))
G, txt = run_nb(NB2, "R 이어 하기 끝까지", inp2, WORK / "run_R", dict(lora_pool_n=400, stage1_budget_h=6.0, stage2_budget_h=0.02),
                {"NTL_R1_EXPECT": "none", "NTL_R1_FAKE_OOM": fake}, first)
wr = WORK / "run_R"
print("\n== R 점검 ==")
check("R1 실제 커널 설정", (seen.get("stage1_budget_h"), seen.get("stage1_ckpt_min"), seen.get("lora_split_tokens"), seen.get("batch_size"),
                         seen.get("grad_accum"), seen.get("lora_pool_n")) == (5.1, 15, 1536, 4, 2, 90000), str({k: seen.get(k) for k in
                         ("stage1_budget_h", "stage1_ckpt_min", "lora_split_tokens", "batch_size", "grad_accum", "lora_pool_n")}))
check("R2 체크포인트에서 이어 함", f"[stage1] 체크포인트에서 이어 하기: {ck['step']}/50 스텝" in txt and "이어 하기 입력 복사" in txt)
val = [json.loads(l) for l in open(wr / f"ntl_lora_{TAG}_stage1_val.jsonl")]
check("R3 Stage 1 검증 8점 (P의 점 + 이어 한 점)", [d["step"] for d in val] == [6 * k for k in range(1, 9)], str([d["step"] for d in val]))
n_oom1 = txt.count("[stage1] 메모리 부족: ")
n_oom2 = txt.count("[stage2-fold0] 메모리 부족: ")
n_split = G["R1_MEM"]["split"]
check("R4 넓은 배치 나눠 돌림 (Stage 1)", n_split > 0, f"| {n_split}개")
check("R5 가짜 메모리 부족 뒤 다시 돌림 (Stage 1·2)", n_oom1 > 0 and n_oom2 > 0 and G["R1_MEM"]["oom"] == n_oom1 + n_oom2
      and "2조각) → 기울기를 되돌리고 4조각" in txt and "1조각) → 기울기를 되돌리고 4조각" in txt, f"| Stage 1 {n_oom1}번, Stage 2 {n_oom2}번")
check("R6 Stage 2에서는 나누지 않음", "[stage2-fold0] 메모리 부족" in txt and not any("2조각) →" in l for l in txt.splitlines() if l.startswith("[stage2")))
check("R7 건너뜀 0회", "[stage1] 완료: 50스텝, 비정상 손실로 건너뜀 0회" in txt)
z1 = np.load(wr / f"ntl_lora_{TAG}_stage1_fold0.npz")
z2 = np.load(wr / f"ntl_lora_{TAG}_oof_fold0.npz")
ref = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
pos = {i: j for j, i in enumerate(v10["ids"])}
idx = np.array([pos[i] for i in z2["ids"]])
check("R8 Stage 1 가중치·fold 0 npz·조각", (wr / f"ntl_lora_{TAG}_stage1.pt").exists() and z1["oof"].shape == (540, 18) and z2["oof"].shape == (540, 18)
      and (ref["fold"][idx] == 0).all() and (v10["y"][idx] == z2["y"]).all() and (wr / f"ntl_lora_{TAG}_fold0.pt").exists())
check("R9 끝 표시 DONE", "== R1 DONE ==" in txt and "== R1 FAIL ==" not in txt and "LoRA 실행 셀 실패" not in txt)
check("R10 로그 줄에 메모리 기록", "| 나눠 돌린 배치 " in txt and "| 메모리 부족 뒤 다시 " in txt)

# ================================================================ U. 기울기 점검
print("\n== U 기울기 점검 (dropout 끔) ==")
device = G["device"]
model, tok = G["build_classifier"](G["base_dir"], device)  # 실행 셀이 끝에서 모델을 지우므로 다시 만듭니다(Stage 1 전 초기 상태)
with torch.no_grad():  # LoRA B는 0에서 시작하므로 A 쪽 기울기가 0이 되지 않게 작은 값을 넣음
    for m in model.modules():
        if hasattr(m, "B") and hasattr(m, "A"):
            m.B.weight.normal_(0, 0.02)
tr = G["train"]
order = np.argsort(-tr.text.str.len().values)
texts = tr.text.values[np.r_[order[:4], order[1000:1004], order[2000:2004]]].tolist()
ids_list, starts = G["tokenize_all"](tok, texts)
lengths = np.array([len(s) for s in ids_list])
labels = torch.tensor(np.arange(12) % 18, dtype=torch.long)
weights = torch.tensor(np.linspace(0.5, 3.6, 12).astype(np.float32))
params = [p for p in model.parameters() if p.requires_grad]
scaler = torch.amp.GradScaler("cuda", enabled=False)
model.eval()  # dropout을 꺼서 결정적으로 (기울기는 그대로 흐름)
b0, b1 = np.array([0, 5, 9, 2]), np.array([4, 1, 10, 7])


def grads(fn):
    model.zero_grad(set_to_none=True)
    out = fn()
    return [p.grad.detach().clone() for p in params], out


def rel(a, b):
    return max(float((x - y).abs().max()) for x, y in zip(a, b)) / max(float(x.abs().max()) for x in a)


micro = lambda batch, n, w=weights: G["r1_micro"](model, tok, device, ids_list, starts, labels, w, batch, n, scaler, 2)
g1, l1 = grads(lambda: micro(b0, 1))
g2, l2 = grads(lambda: micro(b0, 2))
g4, l4 = grads(lambda: micro(b0, 4))
check("U1 1조각 = 2조각 = 4조각 (가중치 있음)", rel(g1, g2) < 1e-4 and rel(g1, g4) < 1e-4 and abs(l1 - l2) < 1e-4 and abs(l1 - l4) < 1e-4,
      f"| 상대 차이 {rel(g1, g2):.1e}, {rel(g1, g4):.1e} | 손실 {l1:.6f}, {l2:.6f}, {l4:.6f} | 폭 {lengths[b0].tolist()}")
h1, m1 = grads(lambda: micro(b0, 1, None))
h2, m2 = grads(lambda: micro(b0, 2, None))
check("U2 1조각 = 2조각 (가중치 없음, Stage 2)", rel(h1, h2) < 1e-4 and abs(m1 - m2) < 1e-4, f"| 상대 차이 {rel(h1, h2):.1e}")
gref, _ = grads(lambda: (micro(b1, 1), micro(b0, 1)))  # 누적 두 번 (기준)
mem = G["R1_MEM"]
step = lambda batch, split: G["r1_micro_step"](model, tok, device, ids_list, starts, lengths, labels, weights, batch, scaler, 2, params, "점검", split)


def with_fake(split):
    step(b1, 0)
    G["_R1_FAKE_OOM"].clear()
    G["_R1_FAKE_OOM"].add(mem["calls"] + 1)
    n0 = mem["oom"]
    out = step(b0, split)
    assert mem["oom"] == n0 + 1
    return out


ga, _ = grads(lambda: with_fake(0))
gb, _ = grads(lambda: with_fake(1))
check("U3 메모리 부족 뒤 다시 돌린 누적 기울기 = 그냥 돌린 것 (1조각 뒤 / 2조각 중간)", rel(gref, ga) < 1e-4 and rel(gref, gb) < 1e-4,
      f"| 상대 차이 {rel(gref, ga):.1e}, {rel(gref, gb):.1e}")
G["_R1_FAKE_OOM"].clear()
gc_, _ = grads(lambda: (step(b1, 0), step(b0, 1)))
check("U4 넓은 배치 나눠 돌린 누적 기울기 = 그냥 돌린 것", rel(gref, gc_) < 1e-4, f"| 상대 차이 {rel(gref, gc_):.1e}")

print(f"\n== SMOKE {'끝' if ok else '실패'} == {(time.time() - T0) / 60:.1f}분", flush=True)
sys.exit(0 if ok else 1)
