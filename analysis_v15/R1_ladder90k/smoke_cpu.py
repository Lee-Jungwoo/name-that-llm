"""재는 일 v15-R1 (가) CPU 점검: Kaggle 실행 사본을 작은 가짜 Qwen3로 돌려 봅니다(analysis_v12/H6_qwen8b_lora/cpu_check.py의 틀을 복사).

- 모델: out/v12/H4/cpu_check/tiny_qwen3(무작위 작은 Qwen3, 18층, hidden 32)을 작업 폴더로 복사해 씁니다(원본은 그대로).
  4B config assert는 환경 변수 NTL_R1_CPU_CHECK=1로 이 점검에서만 끕니다.
- 풀: 실제 고정판 data/open-pool/ntl_open_pool.parquet (md5 10d1c13b...).
실행:
  A. 실제 설정(90,000행, 표본 요약 비교 켬), Stage 1 예산 0.003시간: 풀 md5, 230,950행, 표본이 로컬 요약과 같음, 11,250스텝,
     라벨 균형 가중치, 예산에 닿으면 체크포인트만 남고 "== R1 STAGE1 INCOMPLETE ==".
  B. 작은 표본(400행, 표본 요약 비교 끔), 끝까지: Stage 1 검증 8점, Stage 1 가중치, Stage 1만의 fold 0 npz, Stage 2 fold 0(예산 0.02시간으로 줄임),
     fold 0 조각 npz(ids·y), 체크포인트가 남는지, "== R1 DONE ==".
사용: <torch가 있는 python> -I smoke_cpu.py <실행 사본 nb> <작업 폴더(새 폴더)>
"""
import contextlib, io, json, os, shutil, sys, time
from pathlib import Path

import numpy as np

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
NB, WORK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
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


def run_nb(label, inp, work, over, env):
    """실행 사본의 코드 셀을 차례로 exec. 첫 셀(NTL_CFG 설정) 뒤에 점검용 덮어쓰기를 넣습니다."""
    print(f"\n######## {label}: {NB.name} | 입력 {inp.name} | 실행 폴더 {work.name} | {(time.time() - T0) / 60:.1f}분", flush=True)
    work.mkdir(parents=True)
    nb = json.load(open(NB, encoding="utf-8"))
    codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert codes[0].startswith("# Kaggle 실행 사본 전용"), NB.name
    os.chdir(work)
    G = {"__name__": "__main__"}
    buf = io.StringIO()
    with contextlib.redirect_stdout(Tee(buf)):
        for i, s in enumerate(codes):
            exec(compile(s, f"<{label} cell {i}>", "exec"), G)
            if i == 0:
                cfg = json.loads(os.environ["NTL_CFG"])
                cfg.update(force_lora=True, **over)
                os.environ.update(NTL_CFG=json.dumps(cfg), NTL_INPUT=str(inp), NTL_BASE_MODEL=str(MODEL), NTL_WORK=str(work),
                                  NTL_R1_CPU_CHECK="1", **env)
                print("점검용 NTL_CFG:", os.environ["NTL_CFG"])
            print(f"[smoke] {label} 셀 {i} 끝 | {(time.time() - T0) / 60:.1f}분", flush=True)
    return G, buf.getvalue()


# ================================================================ A. 실제 설정, 예산 0.003시간
inp = make_input("input")
os.environ.pop("NTL_R1_EXPECT", None)
G, txt = run_nb("A 실제 표본", inp, WORK / "run_A", dict(stage1_budget_h=0.003), {})
print("\n== A 점검 ==")
check("A1 풀 md5 고정판", "| 고정판 True" in txt)
check("A2 표본이 로컬 요약과 같음", "로컬 고정판으로 미리 뽑은 표본과 같은가: True" in txt)
check("A3 Stage 1 strat 90,000행", "Stage 1 데이터 (strat): 90,000행" in txt)
check("A4 풀 230,950행에서", "풀 230,950행 → 90,000행" in txt)
check("A5 라벨 균형 가중치 0.545 / 3.623 / 1.000", "최소 0.545 / 최대 3.623 / 평균 1.000" in txt)
check("A6 fold 분할 = Kaggle 커널 분할", "StratifiedGroupKFold가 Kaggle 커널 분할과 같은가: True" in txt or "fold별 행 수: [540, 540, 540, 539, 540]" in txt,
      "(로컬 scikit-learn 분할이 다르면 넣어 둔 fold를 씀)")
check("A7 fold별 행 수", "fold별 행 수: [540, 540, 540, 539, 540]" in txt)
check("A8 11,250스텝", "/11250 스텝" in txt, "(체크포인트·예산 줄의 스텝 수)")
check("A9 마이크로 배치 4 x 누적 2", "마이크로 배치 4 x 누적 2" in txt)
check("A10 예산 도달 → 체크포인트만", (WORK / "run_A" / f"ntl_lora_{TAG}_stage1_ckpt.pt").exists()
      and not (WORK / "run_A" / f"ntl_lora_{TAG}_stage1.pt").exists())
check("A11 끝 표시 INCOMPLETE", "== R1 STAGE1 INCOMPLETE ==" in txt and "== R1 DONE ==" not in txt and "== R1 FAIL ==" not in txt)
check("A12 탐침 없음", "[probe]" not in txt)
del G

# ================================================================ B. 작은 표본, 끝까지
G, txt = run_nb("B 작은 표본 끝까지", inp, WORK / "run_B", dict(lora_pool_n=400, stage2_budget_h=0.02), {"NTL_R1_EXPECT": "none"})
wb = WORK / "run_B"
print("\n== B 점검 ==")
check("B1 Stage 1 strat 400행", "Stage 1 데이터 (strat): 400행" in txt)
val = [json.loads(l) for l in open(wb / f"ntl_lora_{TAG}_stage1_val.jsonl")]
check("B2 Stage 1 검증 8점", len(val) == 8 and [d["step"] for d in val] == [6 * k for k in range(1, 9)], str([d["step"] for d in val]))
check("B3 Stage 1 가중치와 체크포인트 처리", (wb / f"ntl_lora_{TAG}_stage1.pt").exists(), "| 체크포인트 남음: "
      + str((wb / f"ntl_lora_{TAG}_stage1_ckpt.pt").exists()) + " (30분 간격이라 짧은 점검에서는 없을 수 있음)")
z1 = np.load(wb / f"ntl_lora_{TAG}_stage1_fold0.npz")
check("B4 Stage 1만의 fold 0 npz", z1["oof"].shape == (540, 18) and len(z1["ids"]) == 540 and len(z1["y"]) == 540 and "stage1 fold 0 BA:" in txt)
z2 = np.load(wb / f"ntl_lora_{TAG}_oof_fold0.npz")
check("B5 Stage 2 fold 0 조각 npz (ids·y)", z2["oof"].shape == (540, 18) and (z2["ids"] == z1["ids"]).all() and (z2["y"] == z1["y"]).all()
      and int(z2["fold"]) == 0, str(z2.files))
ref = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
v10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
pos = {i: j for j, i in enumerate(v10["ids"])}
idx = np.array([pos[i] for i in z2["ids"]])
check("B6 조각의 ids·y가 기준 OOF의 fold 0과 같음", (ref["fold"][idx] == 0).all() and (v10["y"][idx] == z2["y"]).all() and len(set(idx)) == 540)
check("B7 fold 0 가중치", (wb / f"ntl_lora_{TAG}_fold0.pt").exists() and not (wb / f"ntl_lora_{TAG}_fold1.pt").exists())
check("B8 Stage 2 시작 상태 = Stage 1", "stage2-fold0" in txt and "fold 0: LoRA BA" in txt)
check("B9 끝 표시 DONE", "== R1 DONE ==" in txt and "== R1 FAIL ==" not in txt and "LoRA 실행 셀 실패" not in txt)
check("B10 요약 줄", "[R1] Stage 1만 fold 0 BA" in txt and "[R1] Stage 2 fold 0 단독 BA(BA90)" in txt)

print(f"\n== SMOKE {'끝' if ok else '실패'} == {(time.time() - T0) / 60:.1f}분", flush=True)
sys.exit(0 if ok else 1)
