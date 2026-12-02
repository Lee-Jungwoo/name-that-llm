"""실험 14-H8 임베딩 실행 사본의 동작 점검 (CPU). 설계 3.3절 E7 교차 점검 값도 만듭니다.

(가) 작은 무작위 DeBERTa(out/v11/H4/smoke/tiny_base, 읽기만, 층 2개·hidden 32)와 그 구조로 만든 작은 'Stage 1b 가중치'로
    실행 사본(out/v14/H8/run/emb.ipynb)의 셀을 그대로 exec합니다(Colab 준비 셀은 /content가 없어 건너뜀). 풀 200행 + train 50행.
    - A: 처음부터 끝까지 -> 산출 파일 형식(모양·dtype·키), pool_meta의 row·text_md5·y가 풀 parquet과 맞는지, 머리 로짓이 deb_predict와 같은지,
         z가 평균 풀링(패딩 제외)과 같은지, emb_times.json의 점검 E1~E6.
    - B1: 3단위(32행 단위, 조각 64행) 뒤 멈춤(h8_stop_after_units) -> "== H8 FAIL ==", part_00.npz + part_01.partial.npz(96행까지)
    - B2: 같은 폴더에서 다시 -> partial에서 이어 해서 끝까지. 산출물이 A와 같음
    - B3: 또 다시 -> 모든 조각을 건너뜀. 산출물이 A와 같음
    - D: 시간 멈춤(h8_pool_max_h 아주 작게) -> "시간 멈춤" + partial 저장
    - E: E1 md5 어긋남 -> 실패, E3 어긋남(기대 BA 0.99) -> 풀 계산 없이 실패
(나) E7: 진짜 Stage 1b 가중치(out/v11/H4/ntl_deb_v11h4_stage1.pt, 읽기만)를 CPU fp32로 읽어 train 앞 32행의 머리 로짓·z를 저장합니다
    -> out/v14/H8/smoke/train32_cpu_logits.npy, train32_cpu_emb.npy (GPU 값과의 차이는 knn.py가 출력).
사용: out/v11/H4/smoke/venv/bin/python -I analysis_v14/H8_deb_knn/smoke_cpu.py   (로그 analysis_v14/H8_deb_knn/logs/smoke_cpu.log)
"""
import hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SM = ROOT / "out/v14/H8/smoke"
RUN_NB = ROOT / "out/v14/H8/run/emb.ipynb"
REPO_NB = ROOT / "name_that_llm_v14_H8.ipynb"
TINY = ROOT / "out/v11/H4/smoke/tiny_base"
REAL_W = ROOT / "out/v11/H4/ntl_deb_v11h4_stage1.pt"
REAL_BASE = ROOT / "out/v11/H4/kaggle_ds/ntl_deb_base"
BASE = {"use_lora": False, "ngram_train_weights": [12.0]}  # make_deb_run.py의 BASE
SMOKE = {"force_lora": True, "h8_weights_md5": None, "h8_expect": None, "h8_limit_pool": 200, "h8_limit_train": 50,
         "h8_part_rows": 64, "h8_unit_rows": 32, "h8_rate_rows": 32, "h8_batch": 16, "h8_e5_rows": 16}


def nb_cells(path):
    return ["".join(c["source"]) for c in json.load(open(path, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]


if len(sys.argv) > 1 and sys.argv[1] == "--child":  # 자식: 실행 사본 하나를 exec
    import builtins
    g = {"__name__": "__main__", "__builtins__": builtins}
    for i, src in enumerate(nb_cells(sys.argv[2])):
        try:
            exec(compile(src, f"<cell {i}>", "exec"), g)
        except SystemExit as e:
            print(f"SystemExit (cell {i}): {e}", flush=True)
            sys.exit(3)
    sys.exit(0)

if len(sys.argv) > 1 and sys.argv[1] == "--defs":  # 자식: 정의 셀(CFG, torch 정의, DeBERTa 정의, H8 정의)만 exec하고 과제 하나
    import builtins
    task = sys.argv[2]
    cells = nb_cells(REPO_NB)
    g = {"__name__": "__main__", "__builtins__": builtins, "ROOT_": ROOT}
    for src in cells:
        if src.startswith(("import gc, glob, json", "import torch\n")) or src.startswith("# v11-H4: 파일 이름을 deb_file_tag로") \
                or src.startswith("# v14-H8: Stage 1b 가중치로 임베딩"):
            exec(compile(src, "<defs>", "exec"), g)
    MARK = "# ==== " + "DEFS TASKS ===="
    exec(compile(open(__file__, encoding="utf-8").read().split(MARK)[1], "<task>", "exec"), g)
    g[task]()
    sys.exit(0)

# ==== DEFS TASKS ====
def make_tiny_weights():
    """작은 구조로 'Stage 1b 가중치' 파일을 만듭니다(무작위, 머리 포함). cfg는 진짜와 같은 deb_pooling·deb_pool_mode."""
    import torch
    torch.manual_seed(0)
    device = torch.device("cpu")
    model, _ = build_deberta(os.environ["NTL_DEB_MODEL"], device)
    with torch.no_grad():
        model.head.weight.normal_(0, 0.5)
    cfg = {k: v for k, v in CFG.items() if k.startswith("deb_")}
    cfg.update(deb_pooling="mean", deb_pool_mode="full", deb_drop_train_prompt_ids=True, deb_stage1_epochs_total=2)
    out = Path(os.environ["H8_OUT"])
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": deb_state(model), "cfg": cfg, "labels": LABELS}, out)
    print("작은 가중치:", out, sum(v.numel() for v in model.state_dict().values()), "개", flush=True)


def check_tiny_logits():
    """A의 train 로짓·z를 deb_predict와 직접 계산한 평균 풀링과 비교합니다."""
    import numpy as np, pandas as pd, torch
    device = torch.device("cpu")
    W = Path(os.environ["H8_WORK"])
    model, tok = build_deberta(os.environ["NTL_DEB_MODEL"], device)
    load_deb(model, os.environ["H8_W"])
    tr = pd.read_csv(ROOT_ / "data/name-that-llm/train.csv").text.astype(str).values[:50]
    ref = deb_predict(model, tok, device, tr)
    got_l, got_z = np.load(W / "train_logits.npy"), np.load(W / "train_emb.npy")
    ids = deb_tokenize(tok, tr)
    zs = []
    with torch.no_grad():
        for i in range(len(ids)):
            x = torch.tensor(ids[i][None].astype(np.int64))
            h = model.backbone(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state.float()
            zs.append(h.mean(1)[0].numpy())
    zs = np.stack(zs)
    print(f"CHECK logits_vs_deb_predict {np.abs(got_l - ref).max():.3e} z_vs_meanpool {np.abs(got_z - zs).max():.3e} "
          f"head(z)_vs_logits {np.abs(model.head(torch.tensor(got_z)).detach().numpy() - got_l).max():.3e}", flush=True)


def e7_real():
    """진짜 Stage 1b 가중치, CPU fp32, train 앞 32행."""
    import numpy as np, pandas as pd, torch, resource
    torch.set_num_threads(2)
    device = torch.device("cpu")
    t = time.time()
    model, tok = build_deberta(os.environ["NTL_DEB_MODEL"], device)
    w = os.environ["H8_W"]
    print("E7 가중치 md5", h8_md5(w), flush=True)
    load_deb(model, w)
    model.eval()
    tr = pd.read_csv(ROOT_ / "data/name-that-llm/train.csv")
    ids = deb_tokenize(tok, tr.text.astype(str).values[:32])
    Z, L, b = h8_forward(model, tok, device, ids, 32)
    out = Path(os.environ["H8_SMOKE"])
    np.save(out / "train32_cpu_logits.npy", L)
    np.save(out / "train32_cpu_emb.npy", Z)
    np.save(out / "train32_cpu_ids.npy", tr.id.astype(str).values[:32].astype("U"))
    print(f"E7 CPU fp32 train 앞 32행: 로짓 {L.shape}, z {Z.shape}, |z| 최대 {np.abs(Z).max():.2f}, 1순위 {L.argmax(1).tolist()}, "
          f"{time.time() - t:.0f}초, 최대 RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f}GB", flush=True)
# ==== DEFS TASKS ====


T0 = time.time()
import numpy as np
import pandas as pd
ok = []


def check(cond, what):
    ok.append(bool(cond))
    print(f"[점검] {'맞음' if cond else '틀림'}: {what}", flush=True)


assert SM.parent.name == "H8" and SM.name == "smoke"
shutil.rmtree(SM, ignore_errors=True)
(SM / "input/name-that-llm").mkdir(parents=True)
(SM / "input/open-pool").mkdir(parents=True)
for f in ("train.csv", "test.csv", "sample_submission.parquet"):
    os.symlink(ROOT / "data/name-that-llm" / f, SM / "input/name-that-llm" / f)
pool = pd.read_parquet(ROOT / "data/open-pool/ntl_open_pool.parquet", columns=["text", "model", "match_weight", "prompt_group"])
small = pool.groupby("model").sample(n=15, random_state=0).sample(frac=1, random_state=1).reset_index(drop=True)
small.to_parquet(SM / "input/open-pool/ntl_open_pool.parquet")
del pool
print(f"작은 풀 {len(small)}행 (라벨당 15행)", flush=True)

ENV = dict(os.environ, NTL_INPUT=str(SM / "input"), NTL_DEB_MODEL=str(TINY), NTL_FOLD_REF=str(ROOT / "analysis_v4/oof_v4.npz"),
           PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
ENV.pop("NTL_STOP_AT", None)
ENV.pop("NTL_CFG", None)
TINY_W = SM / "input/deb-init/ntl_deb_v11h4_stage1.pt"


def run_defs(task, **env):
    e = dict(ENV, **{k: str(v) for k, v in env.items()})
    r = subprocess.run([sys.executable, "-I", __file__, "--defs", task], env=e, cwd=str(SM), capture_output=True, text=True)
    out = r.stdout + r.stderr
    print("\n".join(l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|^\s*$", l)), flush=True)
    return r.returncode, out


rc, out = run_defs("make_tiny_weights", H8_OUT=TINY_W)
check(rc == 0 and TINY_W.exists(), "작은 Stage 1b 가중치 만듦")


def step(name, work, extra):
    work.mkdir(parents=True, exist_ok=True)
    env = dict(ENV, NTL_WORK=str(work), NTL_CFG=json.dumps({**BASE, **SMOKE, **extra}))
    print(f"\n######## {name}: {RUN_NB.name} | NTL_WORK {work.name} | NTL_CFG {env['NTL_CFG']}", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable, "-I", __file__, "--child", str(RUN_NB)], env=env, cwd=str(work), capture_output=True, text=True)
    out = r.stdout + r.stderr
    keep = [l for l in out.splitlines() if not re.search(r"Warning|warnings.warn|Loading weights|^\s*$", l)]
    print("\n".join(keep), flush=True)
    print(f"######## {name} 끝: 종료 코드 {r.returncode}, {time.time() - t:.0f}초", flush=True)
    return r.returncode, out


FILES = ["pool_emb.npy", "pool_logits.npy", "train_emb.npy", "train_logits.npy", "train_ids.npy"]


def load_all(w):
    d = {f: np.load(w / f) for f in FILES}
    m = np.load(w / "pool_meta.npz")
    d.update({f"meta_{k}": m[k] for k in m.files})
    return d


# A
WA = SM / "work_A"
rc, outA = step("A (처음부터 끝까지)", WA, {})
check(rc == 0 and "== H8 EMB DONE ==" in outA and "== H8 FAIL ==" not in outA, "A 끝 표시, 실패 표시 없음")
A = load_all(WA)
check(A["pool_emb"].shape == (200, 32) and A["pool_emb"].dtype == np.float16, f"pool_emb {A['pool_emb'].shape} {A['pool_emb'].dtype}")
check(A["pool_logits"].shape == (200, 18) and A["pool_logits"].dtype == np.float16, f"pool_logits {A['pool_logits'].shape} {A['pool_logits'].dtype}")
check(A["train_emb"].shape == (50, 32) and A["train_emb"].dtype == np.float32 and A["train_logits"].shape == (50, 18)
      and A["train_logits"].dtype == np.float32, f"train_emb {A['train_emb'].shape} {A['train_emb'].dtype}, train_logits {A['train_logits'].shape}")
tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
check((A["train_ids"] == tr.id.astype(str).values[:50]).all(), "train_ids = train.csv 순서")
check(sorted(k for k in A if k.startswith("meta_")) == ["meta_prompt_group", "meta_row", "meta_text_md5", "meta_y"]
      and all(len(A[k]) == 200 for k in A if k.startswith("meta_")), "pool_meta 키 y·row·prompt_group·text_md5, 200행")
LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
          "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
          "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
          "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
rows = A["meta_row"]
md5s = np.array([hashlib.md5(t.encode("utf-8")).hexdigest() for t in small.text.values[rows]])
check((md5s == A["meta_text_md5"]).all(), "pool_meta row -> parquet 지문 md5 = text_md5")
check((np.array([LABELS.index(m) for m in small.model.values[rows]]) == A["meta_y"]).all(), "pool_meta y = parquet 라벨")
check((small.prompt_group.fillna("").astype(str).values[rows] == A["meta_prompt_group"]).all(), "pool_meta prompt_group = parquet")
check(np.isfinite(A["pool_emb"]).all() and np.isfinite(A["train_emb"]).all(), "NaN/inf 없음")
T = json.load(open(WA / "emb_times.json"))
check(all(k in T["checks"] for k in ("E1", "E2", "E3", "E4", "E5", "E6")) and T["checks"]["E4"]["ok"] and T["checks"]["E5"]["ok"]
      and "rate_first_rows" in T and set(T["md5"]) == {"pool_emb.npy", "pool_logits.npy", "pool_meta.npz", "train_emb.npy", "train_logits.npy"},
      f"emb_times.json 점검 E1~E6, 행/초, md5 (E5 {T['checks']['E5']})")
check(all(s in outA for s in ("E1 가중치", "E2 색인 풀", "E3 train", "E4 NaN/inf", "E5 풀 앞", "E6 512토큰", "시간 점검:")), "E1~E6·시간 점검 줄 출력")
check(sorted(p.name for p in WA.glob("part_*")) == ["part_00.npz", "part_01.npz", "part_02.npz", "part_03.npz"], "조각 4개 (64행씩, 마지막 8행)")
rc, outC = run_defs("check_tiny_logits", H8_WORK=WA, H8_W=TINY_W)
m = re.search(r"CHECK logits_vs_deb_predict ([\d.e+-]+) z_vs_meanpool ([\d.e+-]+) head\(z\)_vs_logits ([\d.e+-]+)", outC)
check(m and float(m.group(1)) < 1e-4 and float(m.group(2)) < 1e-4 and float(m.group(3)) < 1e-4,
      f"머리 로짓 = deb_predict, z = 평균 풀링(배치 없이 한 행씩), head(z) = 로짓 ({m.groups() if m else None})")

# B1 ~ B3
WB = SM / "work_B"
rc, outB1 = step("B1 (3단위 뒤 멈춤)", WB, {"h8_stop_after_units": 3})
pp = WB / "part_01.partial.npz"
check(rc == 3 and "== H8 FAIL ==" in outB1 and (WB / "part_00.npz").exists() and pp.exists() and int(np.load(pp)["done"]) == 96
      and not (WB / "pool_emb.npy").exists(), "B1 멈춤: part_00.npz + part_01.partial.npz(96행까지), 실패 표시")
rc, outB2 = step("B2 (이어 하기)", WB, {})
check(rc == 0 and "== H8 EMB DONE ==" in outB2 and "part_01.partial.npz에서 이어 함" in outB2 and "조각 00: 저장된 것 사용" in outB2
      and not pp.exists(), "B2 partial에서 이어 해서 끝까지 (partial 지워짐)")
B = load_all(WB)
check(all(np.array_equal(A[k], B[k]) for k in A), "B2 산출물 = A (모든 배열 같음)")
rc, outB3 = step("B3 (다 끝난 뒤 다시)", WB, {})
check(rc == 0 and "== H8 EMB DONE ==" in outB3 and outB3.count("저장된 것 사용") == 4 and "이번 실행에서 계산할 행 0개" in outB3, "B3 모든 조각 건너뜀")
B = load_all(WB)
check(all(np.array_equal(A[k], B[k]) for k in A), "B3 산출물 = A")

# D: 시간 멈춤
WD = SM / "work_D"
rc, outD = step("D (시간 멈춤)", WD, {"h8_pool_max_h": 1e-9})
check(rc == 3 and "== H8 FAIL == 시간 멈춤" in outD and (WD / "part_00.partial.npz").exists() and int(np.load(WD / "part_00.partial.npz")["done"]) == 32,
      "D 시간 멈춤: 처음 32행 뒤 part_00.partial.npz 저장 후 실패 표시")

# E: E1·E3 어긋남
WE = SM / "work_E1"
rc, outE1 = step("E1 (md5 어긋남)", WE, {"h8_weights_md5": "0" * 32})
check(rc == 3 and "E1 어긋남" in outE1 and "== H8 FAIL ==" in outE1 and not (WE / "train_emb.npy").exists(), "E1 md5 어긋나면 멈춤")
WE = SM / "work_E3"
rc, outE3 = step("E3 (BA 어긋남)", WE, {"h8_expect": {"pool_rows": 1, "n_labels": 18, "dropped": 0, "train_ba": 0.99, "train_ba_tol": 0.003}})
check(rc == 3 and "E3 어긋남" in outE3 and "== H8 FAIL ==" in outE3 and not list(WE.glob("part_*")), "E3 어긋나면 풀 계산 없이 멈춤")

# (나) E7
print("\n######## (나) E7: 진짜 Stage 1b 가중치 CPU fp32, train 앞 32행", flush=True)
rc, out7 = run_defs("e7_real", NTL_DEB_MODEL=REAL_BASE, H8_W=REAL_W, H8_SMOKE=SM, OMP_NUM_THREADS=2, MKL_NUM_THREADS=2)
check(rc == 0 and (SM / "train32_cpu_logits.npy").exists() and "7e8c71a25a23d3d0ec04957bab563d6c" in out7, "E7 값 저장, 가중치 md5 7e8c71a2…")
if (SM / "train32_cpu_logits.npy").exists():
    L = np.load(SM / "train32_cpu_logits.npy")
    print(f"E7 train 앞 32행 CPU 1순위 정답 {int((L.argmax(1) == np.array([LABELS.index(m) for m in tr.model.values[:32]])).sum())}/32 (참고)", flush=True)

print(f"\n점검 {sum(ok)}/{len(ok)} 맞음, {time.time() - T0:.0f}초", flush=True)
print("== SMOKE 끝 ==" if all(ok) else "== SMOKE 실패 ==", flush=True)
