"""실험 14-H27 학습 스크립트: name_that_llm_v14_H27_train.ipynb의 셀을 모듈처럼 exec해서 돌립니다 (design.md 4·5·6장).
analysis_v14/H23_topic_grl/h23_train.py를 복사해 주제 헤드(GRL)와 extract 모드를 뺐습니다.

모드
  stage1b : 시작 가중치(v10 Stage 1) -> Stage 1b(행 가중치 = 라벨 균형 x w) -> ntl_deb_<tag>_stage1.pt, 곡선.
            torchrun --nproc_per_node 2로 띄우면 DDP(T4 2대, NCCL; CPU면 gloo). 노트북의 deb_make_stage1을 그대로 부름.
  stage2  : 4-2 실행 셀을 그대로 exec (저장된 Stage 1 파일에서 Stage 2. deb_run_folds로 fold를 고름). 한 GPU.
쓰는 노트북 셀(코드 셀 첫 줄로 찾음): 설정, 데이터, fold(아래처럼 바꿈), n-gram 셀의 sample_pool까지, LoRA 함수, LoRA 실행(use_lora
false라 holdout_idx·device만), DeBERTa 함수, (stage2) DeBERTa 실행.
fold: StratifiedGroupKFold 분할을 계산해 Kaggle 커널 분할(oof_v4.npz의 fold)과 같은지 출력하고, oof_v4 fold를 그대로 씁니다.
셀 원문: 환경 변수 H27_CELLS(json, 커널 노트북이 씀)가 있으면 그것, 없으면 저장소의 name_that_llm_v14_H27_train.ipynb.
smoke 전용 환경 변수: H27_SMOKE_NODROP=1(모든 Dropout p=0).
끝 표시: "== H27 <모드> DONE ==", 실패는 Traceback(프로세스 종료 코드 ≠ 0).
"""
import builtins
import json
import os
import sys
import time
from pathlib import Path

MODE = sys.argv[1]
assert MODE in ("stage1b", "stage2"), MODE
T_START = time.time()
RANK = int(os.environ.get("RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
WORK = Path(os.environ.get("NTL_WORK", "."))
if RANK != 0:  # rank 1 이상은 출력이 겹치지 않게 파일로
    sys.stdout = open(WORK / f"h27_{MODE}_rank{RANK}.log", "a", buffering=1)
    sys.stderr = sys.stdout

CELL_KEYS = [("setup", "import gc, glob, json"), ("data", "COMP = locate_competition_dir()"), ("folds", "cv_folds = list("),
             ("ngram", "FUNCTION_WORDS = set("), ("lora_defs", "import torch\nfrom torch import nn"),
             ("lora_run", "holdout_idx = cv_folds[0][1]"), ("deb_defs", "# v11-H4: 파일 이름을 deb_file_tag로"),
             ("deb_run", "deb_oof, deb_test = None, None")]


def load_cells():
    if os.environ.get("H27_CELLS"):
        return json.load(open(os.environ["H27_CELLS"], encoding="utf-8"))
    nb = json.load(open(Path(__file__).resolve().parents[2] / "name_that_llm_v14_H27_train.ipynb", encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    out = {}
    for key, prefix in CELL_KEYS:
        hits = [s for s in code if s.startswith(prefix)]
        assert len(hits) == 1, (key, len(hits))
        out[key] = hits[0]
    return out


FOLD_CELL = '''cv_folds = list(StratifiedGroupKFold(CFG["n_folds"], shuffle=True, random_state=CFG["seed"]).split(train, y, groups))
# h27_train.py: fold는 Kaggle 커널의 분할(oof_v4.npz의 fold)을 그대로 씁니다 (quick_cv는 하지 않음).
_fr = os.environ.get("NTL_FOLD_REF") or str(find_optional("oof_v4.npz"))
_z = np.load(_fr, allow_pickle=True)
assert (_z["y"] == y).all() and (_z["prompt_id"] == groups).all()
_f = np.zeros(len(train), dtype=int)
for _k, (_, _b) in enumerate(cv_folds):
    _f[_b] = _k
print("StratifiedGroupKFold가 Kaggle 커널 분할(oof_v4 fold)과 같은가:", bool((_f == _z["fold"]).all()), "| scikit-learn", __import__("sklearn").__version__, "|", _fr)
cv_folds = [(np.where(_z["fold"] != k)[0], np.where(_z["fold"] == k)[0]) for k in range(CFG["n_folds"])]
print("fold별 검증 행 수:", [len(b) for _, b in cv_folds])
'''


def run_cells(keys):
    cells = load_cells()
    g = {"__name__": "__main__", "__builtins__": builtins}
    for key in keys:
        src = cells[key]
        if key == "folds":
            src = FOLD_CELL
        elif key == "ngram":
            src = src.split("class MultiViewVectorizer")[0]  # sample_pool까지만 (n-gram 학습은 뺌)
            assert "def sample_pool" in src
        exec(compile(src, f"<{key}>", "exec"), g)
    return g


def smoke_hooks(g):
    if os.environ.get("H27_SMOKE_NODROP") == "1":
        build = g["build_deberta"]

        def build_nodrop(base_dir, device):
            model, tok = build(base_dir, device)
            n = 0
            for m in model.modules():
                if isinstance(m, g["nn"].Dropout):
                    m.p = 0.0
                    n += 1
            print(f"smoke: Dropout {n}개를 p=0으로", flush=True)
            return model, tok
        g["build_deberta"] = build_nodrop


def main():
    import torch
    dist = None
    if WORLD > 1:
        import datetime
        import torch.distributed as dist
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(LOCAL_RANK)
        dist.init_process_group(backend, timeout=datetime.timedelta(minutes=60))
        print(f"DDP: rank {RANK}/{WORLD}, local {LOCAL_RANK}, backend {backend}", flush=True)
    keys = ["setup", "data", "folds", "ngram", "lora_defs", "lora_run", "deb_defs"] + (["deb_run"] if MODE == "stage2" else [])
    if MODE == "stage2":
        cells_needed = keys[:-1]
        g = run_cells(cells_needed)
        smoke_hooks(g)
        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| transformers", __import__("transformers").__version__,
                  "| deb_amp", g["CFG"]["deb_amp"], "| grad ckpt", g["CFG"]["deb_grad_ckpt"], flush=True)
        exec(compile(load_cells()["deb_run"], "<deb_run>", "exec"), g)
        print(f"== H27 stage2 DONE == {(time.time() - T_START) / 60:.1f}분", flush=True)
        return
    g = run_cells(keys)
    smoke_hooks(g)
    CFG = g["CFG"]
    device = torch.device(f"cuda:{LOCAL_RANK}") if torch.cuda.is_available() else torch.device("cpu")
    g["device"] = device
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(device), "| 장치 수", torch.cuda.device_count(), "| torch", torch.__version__,
              "| transformers", __import__("transformers").__version__, "| deb_amp", CFG["deb_amp"], "| grad ckpt", CFG["deb_grad_ckpt"], flush=True)
        torch.cuda.reset_peak_memory_stats(device)
    deb_dir = g["find_deberta"]()
    print(f"DeBERTa 폴더={deb_dir}", flush=True)
    model, dtok = g["build_deberta"](deb_dir, device)
    if MODE == "stage1b":
        stage1 = g["find_optional"](g["DEB_STAGE1_FILE"])
        assert stage1 is None and not (g["WORK_DIR"] / g["DEB_STAGE1_FILE"]).exists(), f"이미 {g['DEB_STAGE1_FILE']}가 있습니다."
        g["deb_make_stage1"](model, dtok, device)
        if torch.cuda.is_available():
            print(f"rank {RANK} GPU 메모리 최대 {torch.cuda.max_memory_allocated(device) / 2**30:.2f}GiB", flush=True)
        if dist is not None:
            dist.barrier()
            dist.destroy_process_group()
        print(f"== H27 stage1b DONE == {(time.time() - T_START) / 60:.1f}분", flush=True)


if __name__ == "__main__":
    main()
