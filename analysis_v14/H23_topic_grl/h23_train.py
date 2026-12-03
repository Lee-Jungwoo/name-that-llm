"""실험 14-H23 학습 스크립트: name_that_llm_v14_H23_train.ipynb의 셀을 모듈처럼 exec해서 돌립니다 (design.md 4·5장).

모드
  stage1b : 시작 가중치(v10 Stage 1) -> Stage 1b + GRL 주제 헤드 -> ntl_deb_<tag>_stage1.pt, _topichead.pt, 곡선, 주제 기록.
            torchrun --nproc_per_node 2로 띄우면 DDP(T4 2대, NCCL; CPU면 gloo). 노트북의 deb_make_stage1을 그대로 부름.
  stage2  : 4-2 실행 셀을 그대로 exec (저장된 Stage 1 파일에서 Stage 2. deb_run_folds로 fold를 고름). 한 GPU.
  extract : 저장된 H23 Stage 1b 모델로 train 2,699행 z·로짓·주제 로짓, 풀 탐침 표본(probe_ids.npy) z·로짓·주제 로짓. 한 GPU.
쓰는 노트북 셀(코드 셀 첫 줄로 찾음): 설정, 데이터, fold(아래처럼 바꿈), n-gram 셀의 sample_pool까지, LoRA 함수, LoRA 실행(use_lora
false라 holdout_idx·device만), DeBERTa 함수, (stage2) DeBERTa 실행.
fold: StratifiedGroupKFold 분할을 계산해 Kaggle 커널 분할(oof_v4.npz의 fold)과 같은지 출력하고, oof_v4 fold를 그대로 씁니다
(make_deb_run.py의 Colab 경로와 같음; quick_cv는 하지 않음).
셀 원문: 환경 변수 H23_CELLS(json, 커널 노트북이 씀)가 있으면 그것, 없으면 저장소의 name_that_llm_v14_H23_train.ipynb.
smoke 전용 환경 변수: H23_SMOKE_NODROP=1(모든 Dropout p=0), H23_SMOKE_LAMBDA=<값>(λ를 상수로), H23_EXTRACT_LIMIT=<행>.
끝 표시: "== H23 <모드> DONE ==", 실패는 Traceback(프로세스 종료 코드 ≠ 0).
"""
import builtins
import json
import os
import sys
import time
from pathlib import Path

MODE = sys.argv[1]
assert MODE in ("stage1b", "stage2", "extract"), MODE
T_START = time.time()
RANK = int(os.environ.get("RANK", "0"))
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
WORK = Path(os.environ.get("NTL_WORK", "."))
if RANK != 0:  # rank 1 이상은 출력이 겹치지 않게 파일로
    sys.stdout = open(WORK / f"h23_{MODE}_rank{RANK}.log", "a", buffering=1)
    sys.stderr = sys.stdout

CELL_KEYS = [("setup", "import gc, glob, json"), ("data", "COMP = locate_competition_dir()"), ("folds", "cv_folds = list("),
             ("ngram", "FUNCTION_WORDS = set("), ("lora_defs", "import torch\nfrom torch import nn"),
             ("lora_run", "holdout_idx = cv_folds[0][1]"), ("deb_defs", "# v11-H4: 파일 이름을 deb_file_tag로"),
             ("deb_run", "deb_oof, deb_test = None, None")]


def load_cells():
    if os.environ.get("H23_CELLS"):
        return json.load(open(os.environ["H23_CELLS"], encoding="utf-8"))
    nb = json.load(open(Path(__file__).resolve().parents[2] / "name_that_llm_v14_H23_train.ipynb", encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    out = {}
    for key, prefix in CELL_KEYS:
        hits = [s for s in code if s.startswith(prefix)]
        assert len(hits) == 1, (key, len(hits))
        out[key] = hits[0]
    return out


FOLD_CELL = '''cv_folds = list(StratifiedGroupKFold(CFG["n_folds"], shuffle=True, random_state=CFG["seed"]).split(train, y, groups))
# h23_train.py: fold는 Kaggle 커널의 분할(oof_v4.npz의 fold)을 그대로 씁니다 (quick_cv는 하지 않음).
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
    if os.environ.get("H23_SMOKE_LAMBDA"):
        lam = float(os.environ["H23_SMOKE_LAMBDA"])
        g["topic_lambda"] = lambda step, warmup, n_steps: lam
        print(f"smoke: λ를 상수 {lam}로 둠", flush=True)
    if os.environ.get("H23_SMOKE_NODROP") == "1":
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
        print(f"== H23 stage2 DONE == {(time.time() - T_START) / 60:.1f}분", flush=True)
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
        print(f"== H23 stage1b DONE == {(time.time() - T_START) / 60:.1f}분", flush=True)
        return
    extract(g, model, dtok, device)
    print(f"== H23 extract DONE == {(time.time() - T_START) / 60:.1f}분", flush=True)


def extract(g, model, dtok, device):
    """design 5.1 추출: Stage 1b 모델(Stage 2 전)의 train z·로짓, 풀 탐침 표본 z·주제 헤드 예측."""
    import hashlib
    import numpy as np
    import torch
    CFG, W = g["CFG"], g["WORK_DIR"]
    assert CFG["deb_topic_grl"] and model.has_topic
    s1 = g["find_optional"](g["DEB_STAGE1_FILE"]) or W / g["DEB_STAGE1_FILE"]
    th = g["find_optional"](g["DEB_TOPICHEAD_FILE"]) or W / g["DEB_TOPICHEAD_FILE"]
    g["load_deb"](model, s1)
    ck = torch.load(th, map_location="cpu", weights_only=True)
    model.topic_head.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    model.eval()
    md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
    info = {"stage1": str(s1), "stage1_md5": md5(s1), "topichead": str(th), "topichead_md5": md5(th)}
    print(f"추출: Stage 1b {s1} (md5 {info['stage1_md5']}) | 주제 헤드 {th}", flush=True)
    cap = {}
    hook = model.head.register_forward_hook(lambda m, inp, out: cap.__setitem__("z", inp[0]))

    @torch.no_grad()
    def fwd(ids_list, bs=32):
        lengths = np.array([len(s) for s in ids_list])
        Z = np.zeros((len(ids_list), model.head.in_features), dtype=np.float32)
        L = np.zeros((len(ids_list), g["K"]), dtype=np.float32)
        T = np.zeros((len(ids_list), CFG["deb_topic_k"]), dtype=np.float32)
        for batch in g["make_batches"](lengths, bs, False):
            ids, mask = g["deb_collate"](ids_list, batch, dtok.pad_token_id, device)
            L[batch] = model(ids, mask).float().cpu().numpy()
            z = cap["z"].float()
            Z[batch] = z.cpu().numpy()
            T[batch] = model.topic_head(z).float().cpu().numpy()
        return Z, L, T

    t = time.time()
    train, y = g["train"], g["y"]
    Zt, Lt, Tt = fwd(g["deb_tokenize"](dtok, train.text.values))
    from sklearn.metrics import balanced_accuracy_score
    info["train_ba"] = float(balanced_accuracy_score(y, Lt.argmax(1)))
    info["train_secs"] = time.time() - t
    print(f"train {len(train):,}행: Stage 1b 머리 로짓 BA {info['train_ba']:.4f} | {time.time() - t:.0f}초", flush=True)
    np.save(W / "h23_s1b_train_emb.npy", Zt)
    np.save(W / "h23_s1b_train_logits.npy", Lt)
    np.save(W / "h23_s1b_train_topic_logits.npy", Tt)
    np.save(W / "h23_s1b_train_ids.npy", train.id.astype(str).values.astype("U"))
    dp, _w = g["deb_stage1_pool"]()
    pid = np.load(g["find_optional"]("probe_ids.npy") or W / "probe_ids.npy").astype(str)
    lim = int(os.environ.get("H23_EXTRACT_LIMIT", "0"))
    if lim:
        pid = pid[:lim]
    pos = dict(zip(dp["id"].astype(str).values, range(len(dp))))
    idx = np.array([pos[i] for i in pid])
    t = time.time()
    Zp, Lp, Tp = fwd(g["deb_tokenize"](dtok, dp.text.values[idx]))
    c = dp["c64"].values[idx]
    yl = dp.model.map(g["L2I"]).values[idx]
    info.update(probe_rows=int(len(idx)), probe_topic_acc=float((Tp.argmax(1) == c).mean()),
                probe_label_ba=float(balanced_accuracy_score(yl, Lp.argmax(1))), probe_secs=time.time() - t)
    print(f"풀 탐침 표본 {len(idx):,}행: 주제 헤드 정확도 {info['probe_topic_acc']:.4f} (우연 약 {np.bincount(c).max() / len(c):.4f}) | "
          f"라벨 BA {info['probe_label_ba']:.4f} | {time.time() - t:.0f}초", flush=True)
    np.save(W / "h23_probe_emb.npy", Zp.astype(np.float16))
    np.save(W / "h23_probe_logits.npy", Lp)
    np.save(W / "h23_probe_topic_logits.npy", Tp)
    np.save(W / "h23_probe_ids.npy", pid.astype("U"))
    hook.remove()
    bad = int((~np.isfinite(Zt)).any(1).sum() + (~np.isfinite(Zp.astype(np.float32))).any(1).sum())
    info["nonfinite_rows"] = bad
    if device.type == "cuda":
        info["gpu_peak_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
    (W / "h23_extract.json").write_text(json.dumps(info, ensure_ascii=False, indent=1))
    print("추출 정보:", json.dumps(info, ensure_ascii=False), flush=True)
    assert bad == 0, f"NaN/inf 행 {bad}"


if __name__ == "__main__":
    main()
