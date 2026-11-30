"""v12-H4 CPU 점검: Kaggle 실행 사본(두 시드)을 가짜 작은 Qwen3 모델로 끝까지 돌려 봅니다.

- 모델: 무작위 초기화한 작은 Qwen3(18층, hidden 32). 토크나이저는 로컬 캐시의 Qwen2.5-Coder-0.5B(Qwen 계열 BPE).
- Stage 1 가중치: 그 작은 모델의 학습 파라미터로 만든 가짜 ntl_lora_v9_stage1.pt (가짜 입력 폴더에 둠).
- Stage 2는 시간 예산(stage2_budget_h)을 아주 작게 줘 몇 스텝만 돌고 끊깁니다. 그 밖의 경로(파일 이름, 저장, OOF)는 실제와 같습니다.
점검: 시드마다 배치 순서 해시가 seed 42와 다르고 두 시드끼리도 다른지, 파일 이름, OOF 키·모양 [2,699 x 18], fold·y·ids가
analysis_v4/oof_v4.npz, analysis_v10/oof_v10.npz와 같은지, CFG["seed"] = 42인지.
사용: .venv/bin/python analysis_v12/H4_lora_seed_avg/cpu_check.py <실행 사본 nb> <작업 폴더(새 폴더)>
"""
import contextlib, glob, io, json, os, re, sys, time
from pathlib import Path

import numpy as np

T0 = time.time()
ROOT = Path(__file__).resolve().parents[2]
RUN_NB, WORK = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
(WORK / "work").mkdir(parents=True, exist_ok=True)
INP, MODEL = WORK / "input", WORK / "tiny_qwen3"
(INP / "competitions/name-that-llm").mkdir(parents=True, exist_ok=True)
for f in ["train.csv", "test.csv", "sample_submission.parquet"]:
    os.symlink(ROOT / "data/name-that-llm" / f, INP / "competitions/name-that-llm" / f)

# 1. 가짜 작은 Qwen3
import torch
from transformers import AutoTokenizer, Qwen3Config, Qwen3Model
tok_dir = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-0.5B-Instruct/snapshots/*/"))[0]
tok = AutoTokenizer.from_pretrained(tok_dir)
torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=18, num_attention_heads=2,
                  num_key_value_heads=1, head_dim=16, max_position_embeddings=1024)
Qwen3Model(cfg).save_pretrained(MODEL)
tok.save_pretrained(MODEL)
print("가짜 모델:", MODEL, "| model_type", json.load(open(MODEL / "config.json"))["model_type"], flush=True)

# 2. 실행 사본의 셀을 차례로 실행. 첫 셀(NTL_CFG 설정) 뒤에 점검용 덮어쓰기를 더함
nb = json.load(open(RUN_NB, encoding="utf-8"))
codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
assert codes[0].startswith("# Kaggle 실행 사본 전용"), "Kaggle 실행 사본이 아닙니다."
os.chdir(WORK / "work")  # Kaggle의 /kaggle/working 자리 (WORK_DIR = ".")
G = {"__name__": "__main__"}
log = io.StringIO()


class Tee(io.TextIOBase):
    def write(self, s):
        sys.__stdout__.write(s)
        log.write(s)
        return len(s)

    def flush(self):
        sys.__stdout__.flush()


with contextlib.redirect_stdout(Tee()):
    for i, s in enumerate(codes):
        exec(compile(s, f"<run nb cell {i}>", "exec"), G)
        if i == 0:
            over = json.loads(os.environ["NTL_CFG"])
            over.update(force_lora=True, stage2_budget_h=0.002)  # CPU에서 돌게 하고, Stage 2는 몇 스텝만
            os.environ.update(NTL_CFG=json.dumps(over), NTL_INPUT=str(INP), NTL_BASE_MODEL=str(MODEL))
            print("점검용 NTL_CFG:", os.environ["NTL_CFG"])
        if s.startswith("import torch"):  # LoRA 함수 정의 셀 뒤: 가짜 Stage 1 가중치를 입력 폴더에 만듦
            dev = G["pick_device"]()
            m, _ = G["build_classifier"](str(MODEL), dev)
            (INP / "lora_v9").mkdir()
            torch.save({"state": G["trainable_state"](m), "cfg": dict(G["CFG"]), "labels": G["LABELS"]},
                       INP / "lora_v9/ntl_lora_v9_stage1.pt")
            del m
            print("가짜 Stage 1 가중치:", INP / "lora_v9/ntl_lora_v9_stage1.pt")
        print(f"[cpu_check] 셀 {i} 끝 | {(time.time() - T0) / 60:.1f}분", flush=True)
text = log.getvalue()

# 3. 점검
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")


print("\n== 점검 ==")
z4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
z10 = np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)
m = re.search(r"StratifiedGroupKFold가 Kaggle 커널 분할과 같은가: (\w+) \| scikit-learn (\S+)", text)
# 이 서버의 점검 venv는 scikit-learn 1.9.1이라 자체 분할이 달라 False가 나올 수 있음(Colab·Kaggle 1.6.1은 True). 어느 쪽이든 쓰는 fold는 기준 분할(아래 T6)
check("T1 fold 줄 있음", m is not None, m.group(0) if m else "")
check("T5 CFG seed", G["CFG"]["seed"] == 42, G["CFG"]["seed"])
hashes = re.findall(r"\[(stage2-\w+)\] 첫 epoch 배치 순서 해시: seed 42 (\w+) / 실행 seed (\d+) (\w+)", text)
check("T4 해시 줄 수 (시드 2개 x fold 5 + full)", len(hashes) == 12, len(hashes))
by = {}
for stage, h42, seed, h in hashes:
    by.setdefault(stage, {})[int(seed)] = (h42, h)
for stage, d in by.items():
    (a42, a), (b42, b) = d[43], d[44]
    check(f"T4 {stage}", a42 == b42 and len({a42, a, b}) == 3, f"seed42 {a42} / s43 {a} / s44 {b}")
check("T2 Stage 1 줄", text.count("저장된 Stage 1 가중치를 사용합니다") == 2)
for seed in (43, 44):
    tag = f"v12h4_s{seed}"
    files = sorted(p.name for p in (WORK / "work").glob(f"ntl_lora_{tag}_*"))
    want = sorted([f"ntl_lora_{tag}_fold{k}.pt" for k in range(5)] + [f"ntl_lora_{tag}_full.pt", f"ntl_lora_{tag}_oof.npz"])
    check(f"{tag} 파일 이름", files == want, files)
    z = np.load(WORK / "work" / f"ntl_lora_{tag}_oof.npz")
    check(f"{tag} OOF 키", sorted(z.files) == sorted(["oof", "test", "y", "fold", "ids", "test_ids"]), z.files)
    check(f"{tag} OOF 모양", z["oof"].shape == (2699, 18) and z["oof"].dtype == np.float32, (z["oof"].shape, z["oof"].dtype))
    check(f"{tag} T6 fold·y·ids", (z["fold"] == z4["fold"]).all() and (z["y"] == z4["y"]).all() and (z["y"] == z10["y"]).all()
          and (z["ids"] == z10["ids"].astype(str)).all())
    ck = torch.load(WORK / "work" / f"ntl_lora_{tag}_fold0.pt", map_location="cpu", weights_only=True)
    check(f"{tag} 저장 cfg", ck["cfg"]["lora_stage2_seed"] == seed and ck["cfg"]["lora_file_tag"] == tag and ck["cfg"]["seed"] == 42,
          {k: ck["cfg"][k] for k in ("seed", "lora_stage2_seed", "lora_file_tag")})
check("== SEED DONE == 2개", text.count("== SEED DONE ==") == 2)
check("== LORA RUN DONE ==", "== LORA RUN DONE ==" in text)
check("v9 파일 이름 없음(Stage 1 사본 말고)", not [p for p in (WORK / "work").glob("ntl_lora_v9_*") if "stage1" not in p.name])
print(f"\n{'CPU 점검 통과' if ok else 'CPU 점검 실패'} | {(time.time() - T0) / 60:.1f}분")
if not ok:
    sys.exit(1)
