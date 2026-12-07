"""v18-H5 CPU smoke (design 4.2): 작은 무작위 Qwen3(2층, hidden 64) + 진짜 Qwen3-Embedding-8B 토크나이저(out/v15/R10/tok/emb).
경우: K0 커널 폴더 만들기(인라인·출처 대조) · S1 왼쪽 패딩 배치 풀링 = 한 행씩 · S2 지시문·EOS 자리 · K1 빌드된 커널 전체(진짜 train·진짜 풀,
예산 A md5 2641cee4 대조, 풀 60행 조각 25행) · S3 이어 하기(조각 건너뜀) · S4 시간 규칙(STOP_H 0 → 풀 0행) · S5 heads.py → oof.npz (2699,18)
+ ntl_eval.py 입력 받음 · S6 h5_cell 시간 거짓 → None · S7 h5_cell 정상 → (30,18) 로그 확률 · S8 h5_cell 일치 점검 깨짐 → None · S9 층화 순서 앞부분 비율.
사용: python smoke_cpu.py <작업 폴더>   (run_smoke.sh가 부름)
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
ROOT = D.parents[1]
sys.path.insert(0, str(D))
import qemb_lib as Q  # noqa: E402
from h5_cell import h5_cell  # noqa: E402

W = Path(sys.argv[1]).resolve()
shutil.rmtree(W, ignore_errors=True)
W.mkdir(parents=True)
PY = sys.executable
res = []


def case(name, ok, info=""):
    res.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}", flush=True)


# ---------- 작은 가짜 모델 폴더 ----------
import torch  # noqa: E402
from transformers import AutoTokenizer, Qwen3Config, Qwen3Model  # noqa: E402

torch.manual_seed(0)
TOK = ROOT / "out/v15/R10/tok/emb"
inp = W / "in"
mdir = inp / "qwen-3-embedding/transformers/8b/1"
mdir.mkdir(parents=True)
cfg = Qwen3Config(vocab_size=151665, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=16, max_position_embeddings=4096, rms_norm_eps=1e-6, tie_word_embeddings=False)
Qwen3Model(cfg).save_pretrained(mdir)
for f in ("tokenizer.json", "tokenizer_config.json", "config_sentence_transformers.json"):
    shutil.copy(TOK / f, mdir / f)
shutil.copytree(TOK / "1_Pooling", mdir / "1_Pooling")
(inp / "name-that-llm").mkdir()
for f in ("train.csv", "test.csv"):
    os.symlink(ROOT / "data/name-that-llm" / f, inp / "name-that-llm" / f)
(inp / "ntl-open-pool-20261118").mkdir()
os.symlink(ROOT / "data/open-pool/ntl_open_pool.parquet", inp / "ntl-open-pool-20261118/ntl_open_pool.parquet")

import pandas as pd  # noqa: E402
train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
tok = AutoTokenizer.from_pretrained(str(mdir))
model = Qwen3Model.from_pretrained(mdir).eval()

# ---------- K0 커널 폴더 ----------
kdir = W / "kernel"
r = subprocess.run([PY, "-I", str(D / "make_kernel.py"), str(kdir)], capture_output=True, text=True)
built = (kdir / "ntl-v18-h5-qemb-emb.py").read_text() if r.returncode == 0 else ""
case("K0 커널 폴더(인라인·출처 대조)", r.returncode == 0 and "import qemb_lib as Q" not in built and "INSTRUCT" in built, r.stdout.strip() + r.stderr[-300:])

# ---------- S2 지시문·EOS ----------
ids, n_tr = Q.tokenize(tok, train.text.tolist()[:50])
pre = tok(Q.INSTRUCT, add_special_tokens=False)["input_ids"]
full = tok(Q.INSTRUCT + train.text[0])["input_ids"]  # 공식 식(붙여서 토큰화 + 후처리 EOS)과의 차이는 기록만
case("S2 지시문 앞·EOS 끝·지문 ≤ 383", all(list(a[:len(pre)]) == pre and a[-1] == Q.EOS_ID and len(a) <= len(pre) + Q.TEXT_LIM + 1 for a in ids),
     f"접두 {len(pre)}토큰, 공식 식과 같은 행0: {list(ids[0]) == full}")

# ---------- S1 왼쪽 패딩 배치 = 한 행씩 ----------
rows = np.arange(12)
Eb, _ = Q.embed(model, ids, rows=rows, max_tokens=10 ** 9, every=10 ** 9)
E1, _ = Q.embed(model, ids, rows=rows, max_tokens=1, every=10 ** 9)
d = float(np.abs(Eb - E1).max())
case("S1 왼쪽 패딩 배치 풀링 = 한 행씩", d < 1e-4 and np.allclose(np.linalg.norm(Eb, axis=1), 1, atol=1e-5), f"최대 차 {d:.2e}")

# ---------- S9 층화 순서 ----------
yy = np.repeat(np.arange(18), [2500] * 17 + [2496])
o = Q.strat_order(yy, 30000, k=18)
c = np.bincount(yy[o[:7500]], minlength=18)
case("S9 층화 순서 앞 7,500행 라벨별 고름", len(set(o.tolist())) == 30000 and c.max() - c.min() <= 2, f"라벨별 {c.min()}~{c.max()}")

# ---------- K1 빌드된 커널 전체 ----------
def run_kernel(work, **env):
    e = dict(os.environ, NTL_H5_SMOKE="1", NTL_H5_INPUT=str(inp), NTL_H5_WORK=str(work), NTL_H5_POOL_N="60", NTL_H5_CHUNK="25",
             OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", **env)
    p = subprocess.run([PY, "-I", "-W", "ignore", str(kdir / "ntl-v18-h5-qemb-emb.py")], capture_output=True, text=True, env=e)
    print(p.stdout[-2500:], p.stderr[-1500:], flush=True)
    return p.returncode, (json.load(open(work / "h5/done.json")) if (work / "h5/done.json").exists() else {})


rc, dn = run_kernel(W / "k1")
case("K1 커널 끝(G1~G3, train 2,699, 풀 60행 조각 3개)", rc == 0 and dn.get("ok") and dn.get("pool_done") == 60
     and len(list((W / "k1/h5").glob("pool_emb_*.npz"))) == 3, f"rc {rc}")
case("K1 예산 A 표본 = v12-H6·R10 (rows_md5 2641cee4)", dn.get("pool_a_md5") == Q.POOL_ROWS_MD5 and dn.get("pool_a_rows") == 44984,
     f"{dn.get('pool_a_rows')} {dn.get('pool_a_md5')}")
t1 = np.load(W / "k1/h5/train_emb.npz")
case("K1 train 임베딩 (2699,64) fp16, ids = train 순서", t1["emb"].shape == (2699, 64) and t1["ids"].dtype.kind == "U" and (t1["ids"] == np.asarray(train.id.astype(str).tolist())).all())

# ---------- S3 이어 하기 ----------
(W / "k1/h5/done.json").unlink()
rc, dn = run_kernel(W / "k1")
case("S3 이어 하기: 조각 건너뜀, 누적 60", rc == 0 and dn.get("pool_done") == 60, f"rc {rc}")

# ---------- S4 시간 규칙 ----------
rc, dn = run_kernel(W / "k4", NTL_H5_STOP_H="0")
case("S4 시간 규칙 STOP_H 0 → 풀 0행, 정상 끝", rc == 0 and dn.get("ok") and dn.get("pool_done") == 0, f"rc {rc}")

# ---------- S5 heads.py + ntl_eval ----------
hd = W / "heads"
p = subprocess.run([PY, "-I", "-W", "ignore", str(D / "heads.py"), str(W / "k1/h5"), str(hd), "0,30"], capture_output=True, text=True,
                   env=dict(os.environ, OMP_NUM_THREADS="1"))
print(p.stdout[-2000:], p.stderr[-1500:])
ok = p.returncode == 0 and "### H5 HEADS 끝" in p.stdout
if ok:
    z = np.load(hd / "oof.npz")
    lse = np.log(np.exp(z["oof"]).sum(1))
    ok = z["oof"].shape == (2699, 18) and np.isfinite(z["oof"]).all() and np.abs(lse).max() < 1e-4
    cv = json.load(open(hd / "curve.json"))
    ok = ok and [c["pool_rows"] for c in cv["curve"]] == [0, 30, 60]
case("S5 heads.py: OOF (2699,18) 로그 확률, 곡선 점 0·30·60", ok)
p = subprocess.run([str(ROOT / ".venv/bin/python"), "-I", "-W", "ignore", str(ROOT / "tools/eval/ntl_eval.py"), "--cand", f"H5S={hd}/oof.npz:oof",
                    "--mode", "replace", "--slot", "lora", "--no-path"], capture_output=True, text=True, cwd=ROOT,
                   env=dict(os.environ, OMP_NUM_THREADS="1"))
case("S5 ntl_eval.py가 oof.npz를 받음 (### NTL_EVAL 끝)", "### NTL_EVAL 끝" in p.stdout, p.stdout[-400:].replace("\n", " | ") + p.stderr[-300:])

# ---------- S6~S8 h5_cell ----------
test = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
tt = (test.text.fillna("").astype(str).tolist() * 30)[:30]
lp, rec = h5_cell(Q, tt, train, elapsed_h=8.3, model_dir=mdir, heads_path=hd / "heads.npz", cpu=True)
case("S6 h5_cell 시간 거짓(경과 8.3h) → None", lp is None and rec["time_ok"] is False, json.dumps(rec, ensure_ascii=False))
lp, rec = h5_cell(Q, tt, train, elapsed_h=5.0, model_dir=mdir, heads_path=hd / "heads.npz", cpu=True)
case("S7 h5_cell 정상 → (30,18) 로그 확률, 일치 점검 통과", lp is not None and lp.shape == (30, 18) and np.isfinite(lp).all()
     and np.abs(np.log(np.exp(lp).sum(1))).max() < 1e-4 and rec.get("chk_cos_min", 0) >= 0.999, json.dumps(rec, ensure_ascii=False))
H = dict(np.load(hd / "heads.npz", allow_pickle=True))
H["chk_emb"] = np.roll(H["chk_emb"], 1, axis=0)
np.savez(W / "heads_bad.npz", **H)
lp, rec = h5_cell(Q, tt, train, elapsed_h=5.0, model_dir=mdir, heads_path=W / "heads_bad.npz", cpu=True)
case("S8 h5_cell 일치 점검 깨짐 → None", lp is None and rec.get("chk_cos_min", 1) < 0.999, json.dumps(rec, ensure_ascii=False))
ok_, need = Q.h5_should_run(5.98 - 0.59, 6000)
case("S10 시간 규칙 셈: v17-H1 소계 5.39h + 6,000행 → 돎", ok_, f"필요 {need:.2f}h")

n_ok = sum(o for _, o in res)
print(f"smoke {n_ok}/{len(res)} PASS")
print("== H5 SMOKE 끝 ==" if n_ok == len(res) else "== H5 SMOKE 실패 ==")
