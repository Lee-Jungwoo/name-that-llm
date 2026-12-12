"""v21-H11 CPU checks of the patched infer.py (design abfb053 1.4, items 1-4). Mocked l24_predict, real gauss.py, real train labels.

    nice -n 10 .venv/bin/python -I -W ignore analysis_v21/H11_s10pre/test_h11.py 2>&1 | tee analysis_v21/H11_s10pre/logs/test_h11.log
"""
import argparse, ast, hashlib, json, os, shutil, sys, tempfile, time, types
os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
from pathlib import Path
import numpy as np, pandas as pd
try:
    import torch
except ImportError:   # server venv has no torch: the patched helpers only read torch.__version__ and torch.cuda
    torch = types.SimpleNamespace(__version__="2.x-stub", cuda=types.SimpleNamespace(is_available=lambda: False))
if "transformers" not in sys.modules:
    try:
        import transformers  # noqa: F401
    except ImportError:
        sys.modules["transformers"] = types.SimpleNamespace(__version__="4.x-stub")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE / "src"
sys.path.insert(0, str(SRC))
import gauss as GA  # noqa: E402

ok = True
def check(name, cond, detail=""):
    global ok
    ok &= bool(cond); print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)

# ---- 1. diff: only the intended original lines are gone, file compiles ----
orig = (SRC / "infer_orig.py").read_text().splitlines(); new = (SRC / "infer.py").read_text()
gone = [l for l in orig if l not in set(new.splitlines())]
EXPECT_GONE = [
    "def l24_predict(spec, texts, groups=None, train_texts=None):",
    "        if train_texts is not None and ai == len(adapters) - 1:",
    "            FEATS = (Z.copy(), featurize(enc_tr, norms, hid))",
    "    if train_texts is not None: return P_acc, (C_acc if groups is not None else None), FEATS",
    "        plain, cent, (Zte_g, Ztr_g) = l24_predict(spec, test.text.values, Gte if a.adapt_w > 0 else None, train_texts=train.text.values)",
    "        prm = _ga.fit(Ztr_g, y, Gtr, dict(red='wpca', d=128, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=5, inj=True, iters=5, repel=True, sp_scale=1.0))   # ours (Dec 1 A6): exact one-model-per-group joint up to 5",
    "        _q = _ga.scores(Ztr_g[[0, 1]], np.zeros(2, dtype=int), prm)",
]
check("1 원판에서 사라진 줄 = 1.1에 적은 7줄", gone == EXPECT_GONE, f"{len(gone)}줄")
compile(new, "infer.py", "exec"); check("1 고친 infer.py 컴파일", True)
added = len(new.splitlines()) - len(orig)
print(f"    줄 수 {len(orig)} → {len(new.splitlines())} (+{added})")

# ---- extract helpers + run_l24 from the patched file ----
tree = ast.parse(new)
WANT_F = {"_sha_file", "gpre_key", "_prm_save", "_prm_load", "gpre_load", "gpre_dump", "gpre_check", "run_l24"}
WANT_A = {"_PRM_KEYS", "_TTR"}
nodes = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in WANT_F)
         or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in WANT_A for t in n.targets))]
check("추출: 함수 8개 + 상수 2개", len(nodes) == 10, str(len(nodes)))
code = compile(ast.Module(body=nodes, type_ignores=[]), str(SRC / "infer.py"), "exec")

train = pd.read_csv(ROOT / "data/name-that-llm/train.csv"); train["text"] = train.text.fillna("")
LABELS = sorted(train.model.unique()); L2I = {l: i for i, l in enumerate(LABELS)}
y = train.model.map(L2I).values; Gtr = train.prompt_id.values
P4 = sorted(train.prompt_id.unique())[:4]
test = train[train.prompt_id.isin(P4)][["id", "text"]].reset_index(drop=True)          # 72 rows, 4 prompts
Gte = np.unique(train.prompt_id[train.prompt_id.isin(P4)].values, return_inverse=True)[1]
D = 64

def feat(texts, salt):
    out = np.zeros((len(texts), D), np.float32)
    for i, t in enumerate(texts):
        r = np.random.RandomState(int(hashlib.md5((salt + t).encode()).hexdigest()[:8], 16)); out[i] = r.randn(D)
    lab = {t: L2I[m] for t, m in zip(train.text, train.model)}
    for i, t in enumerate(texts):
        if t in lab: out[i, lab[t] % D] += 3.0
    return out

CALLS = []
def mk_l24(salt=""):
    def l24_predict(spec, texts, groups=None, train_texts=None, want_zte=False):
        CALLS.append(("train" if train_texts is not None else ("zte" if want_zte else "plain"), spec["name"]))
        Z = feat(list(texts), spec["name"]); P = np.log(np.full((len(texts), 18), 1 / 18))
        if train_texts is not None or want_zte:
            t0 = time.time(); Ztr = feat(list(train_texts), spec["name"] + salt) if train_texts is not None else None
            NS["_TTR"][spec["name"]] = time.time() - t0
            return P, None, (Z, Ztr)
        return P, None
    return l24_predict

LOGS = []
def ns(args, salt=""):
    g = dict(np=np, json=json, os=os, time=time, torch=torch, a=args, log=lambda *x: LOGS.append(" ".join(map(str, x))),
             test=test, train=train, y=y, Gtr=Gtr, Gte=Gte, LP={}, __file__=str(SRC / "infer.py"), __name__="h11test")
    exec(code, g); g["l24_predict"] = mk_l24(salt)
    # gpre_key hashes inspect.getsource(l24_predict): the mock stands in for the real function
    return g

SPEC = dict(name="q14v5", type="l24", path="/kaggle/input/qwen-3/14b-base/1", adapters=[f"/x/nlm-l24-adapters-v5/q14v5_f{k}" for k in range(5)] + ["/x/nlm-l24-adapters-v5/q14v5"],
            keep=27, layers=[2, 4, 6, 8, 12, 16, 20, 24], w=3.0, bs=8, max_len=384, twin=0.35, gauss=0.70)
def A(**kw):
    d = dict(data=str(ROOT / "data/name-that-llm"), adapt_w=1.0, gauss_pre="", gauss_dump="", gauss_check="", out="")
    d.update(kw); return argparse.Namespace(**d)

tmp = Path(tempfile.mkdtemp(prefix="h11_", dir=os.environ.get("TMPDIR", "/tmp")))
try:
    # ---- 2. prm round trip: scores bytes equal ----
    Zr = np.random.RandomState(0).randn(300, D); yr = np.arange(300) % 18; gr = np.arange(300) // 15
    cfg = dict(red='wpca', d=128, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=5, inj=True, iters=5, repel=True, sp_scale=1.0)
    prm = GA.fit(Zr, yr, gr, cfg); NS = ns(A(out=str(tmp / "o.parquet")))
    NS["_prm_save"](str(tmp / "p.npz"), prm, Zr[[0, 1]])
    meta = json.loads(json.dumps(dict(T1=prm["T1"], Tg=prm["Tg"], info=prm["info"], cfg=prm["cfg"]), default=str))
    p2, anc = NS["_prm_load"](str(tmp / "p.npz"), meta)
    lab = np.arange(300) // 15
    s1 = GA.scores(Zr, lab, dict(prm, T1=3.0, Tg=3.0)); s2 = GA.scores(Zr, lab, dict(p2, T1=3.0, Tg=3.0))
    check("2 prm 저장 → 읽기 왕복: scores 바이트 같음", s1.tobytes() == s2.tobytes() and np.array_equal(anc, Zr[[0, 1]].astype(np.float32)))

    # ---- 3. key ----
    k0 = NS["gpre_key"](SPEC, cfg)
    check("3 같은 입력 → 같은 키", k0 == NS["gpre_key"](dict(SPEC), dict(cfg)))
    check("3 bs 바뀜 → 다른 키", k0 != NS["gpre_key"](dict(SPEC, bs=16), cfg))
    check("3 어댑터 순서 바뀜 → 다른 키", k0 != NS["gpre_key"](dict(SPEC, adapters=SPEC["adapters"][::-1]), cfg))
    check("3 마운트 앞부분만 다름 → 같은 키", k0 == NS["gpre_key"](dict(SPEC, path="/kaggle/input/datasets/q/qwen-3/14b-base/1",
                                                                      adapters=[p.replace("/x/", "/kaggle/input/datasets/d/") for p in SPEC["adapters"]]), cfg))
    real_v = torch.__version__
    try:
        torch.__version__ = "0.0-fake"; check("3 torch 판 바뀜 → 다른 키", k0 != NS["gpre_key"](SPEC, cfg))
    finally:
        torch.__version__ = real_v
    fake_data = tmp / "data"; fake_data.mkdir(); (fake_data / "train.csv").write_bytes((ROOT / "data/name-that-llm/train.csv").read_bytes() + b"\n")
    NSx = ns(A(data=str(fake_data))); check("3 train.csv 바뀜 → 다른 키", k0 != NSx["gpre_key"](SPEC, cfg))

    # ---- 4. run_l24 gauss branch: live / dump / pre / mismatch / check ----
    CALLS.clear(); NS = ns(A(out=str(tmp / "o.parquet"))); NS["run_l24"](SPEC); live = NS["LP"]
    check("4(i) 플래그 없음 → live 길(train 패스 1번)", CALLS == [("train", "q14v5")] and (np.abs(live["q14v5_gauss"]).max() > 0), str(CALLS))
    dump = tmp / "trpre"
    CALLS.clear(); NS = ns(A(gauss_dump=str(dump), out=str(tmp / "o.parquet"))); NS["run_l24"](SPEC); dumped = NS["LP"]
    man = json.load(open(dump / "trpre_manifest.json"))
    check("4(iv) dump: ztr · prm · manifest 꼴", (dump / "ztr_q14v5.npy").exists() and (dump / "prm_q14v5.npz").exists()
          and man["readers"]["q14v5"]["ztr_shape"] == [len(train), D] and man["readers"]["q14v5"]["key"] == k0, str(sorted(os.listdir(dump))))
    check("4(iv) dump 런 출력 = live 출력(바이트)", all(dumped[k].tobytes() == live[k].tobytes() for k in live))
    CALLS.clear(); LOGS.clear(); NS = ns(A(gauss_pre=str(dump), out=str(tmp / "o.parquet"))); NS["run_l24"](SPEC); pre = NS["LP"]
    check("4(ii) pre 맞음 → train 패스 없음(want_zte 길)", CALLS == [("zte", "q14v5")] and any("precomputed train pass + prm used" in l for l in LOGS), str(CALLS))
    check("4(ii) pre 출력 = live 출력(바이트)", sorted(pre) == sorted(live) and all(pre[k].tobytes() == live[k].tobytes() for k in live))
    CALLS.clear(); LOGS.clear(); NS = ns(A(gauss_pre=str(dump), out=str(tmp / "o.parquet"))); NS["run_l24"](dict(SPEC, bs=16))
    check("4(iii) 키 다름 → MISMATCH 줄 + live 길", CALLS == [("train", "q14v5")] and any("GAUSS PRE MISMATCH" in l for l in LOGS), str(CALLS))
    bad = tmp / "trpre_bad"; shutil.copytree(dump, bad)
    with open(bad / "prm_q14v5.npz", "ab") as f: f.write(b"x")
    CALLS.clear(); LOGS.clear(); NS = ns(A(gauss_pre=str(bad), out=str(tmp / "o.parquet"))); NS["run_l24"](SPEC)
    check("4(iii) prm 파일 바뀜(sha) → MISMATCH + live", CALLS == [("train", "q14v5")] and any("prm sha" in l for l in LOGS))
    CALLS.clear(); LOGS.clear(); NS = ns(A(gauss_pre=str(tmp / "nothing"), out=str(tmp / "o.parquet"))); NS["run_l24"](SPEC)
    check("4(iii) 폴더 없음 → MISSING + live(예외 없음)", CALLS == [("train", "q14v5")] and any("GAUSS PRE MISSING" in l for l in LOGS))
    CALLS.clear(); NS = ns(A(gauss_check=str(dump), gauss_pre=str(dump), out=str(tmp / "o.parquet"))); NS["run_l24"](SPEC)
    ck = json.load(open(tmp / "check_q14v5.json"))
    check("4(iv) check: live 길 + check json(같은 Z → 차 0, pass_a · pass_b)", CALLS == [("train", "q14v5")] and ck.get("ztr_max_abs_diff") == 0.0
          and ck.get("pass_a") and ck.get("pass_b") and ck.get("key_equal") and ck.get("test_gauss_argmax_equal") is True, json.dumps({k: ck.get(k) for k in ("ztr_max_abs_diff", "argmax_agree_preZ_prePrm", "test_gauss_argmax_equal", "error")}))
    # negative control: perturbed live features must fail (a)
    CALLS.clear(); NS = ns(A(gauss_check=str(dump), out=str(tmp / "o.parquet")), salt="perturb"); NS["run_l24"](SPEC)
    ck2 = json.load(open(tmp / "check_q14v5.json"))
    check("4(iv) 음성 대조: 다른 Ztr → pass_a False", ck2.get("pass_a") is False and ck2["ztr_max_abs_diff"] > 1e-3, f"{ck2.get('ztr_max_abs_diff'):.3f}, argmax {ck2.get('argmax_agree_preZ_prePrm')}")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("== TEST H11", "PASS" if ok else "FAIL", "==")
sys.exit(0 if ok else 1)
