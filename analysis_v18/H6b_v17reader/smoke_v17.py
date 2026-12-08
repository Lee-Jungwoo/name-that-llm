"""v18-H6b CPU smoke (design 5장): 우리 V17H1 칸 코드 경로만. 남의 가중치·진짜 V17H1/H11 가중치 없이 가짜로.

- 14B 자리: 작은 무작위 Qwen3 40층(H6 smoke_b.py와 같은 방법), 토크나이저 = H11 학습 파일(md5 대조)을 가짜 H11 데이터셋에 둠
- 가짜 V17H1 데이터셋(ntl-v17-h1-weights): fold 어댑터 5(무작위) + OOF(fold 0 검증 행 = fold 0 어댑터 예측)
- 가짜 H11 데이터셋(ntl-v15-h11-weights): 토크나이저 파일 둘 + **다른** 무작위 어댑터 5 + 무작위 OOF → H11 파일을 읽으면 검증이 깨짐
- B′ 실행 셀(kernel_Bp 원문, 경로만 바꿈), C″ 실행 셀(kernel_Cpp 원문, 가짜 판독기 스크립트), 바뀐 infer.py·MODELS

사용: OMP_NUM_THREADS=1 out/venv_torch/venv/bin/python -I -W ignore analysis_v18/H6b_v17reader/smoke_v17.py <빈 새 폴더>
"""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
H6 = ROOT / "analysis_v18/H6_public"
H7 = ROOT / "analysis_v18/H7_beyond73"
WORK = Path(sys.argv[1]).resolve()
assert not WORK.exists() or not any(WORK.iterdir()), f"{WORK}는 빈 새 폴더여야 합니다."
WORK.mkdir(parents=True, exist_ok=True)
PY = sys.executable
n_ok = n_all = 0


def check(name, cond, detail=""):
    global n_ok, n_all
    n_all += 1
    n_ok += bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


import torch  # noqa: E402
from transformers import Qwen3Config, Qwen3Model  # noqa: E402

torch.set_num_threads(1)
READER = HERE / "h6b_v17.py"
src11, src17 = (H6 / "h6_h11.py").read_text(), READER.read_text()
import difflib  # noqa: E402
ch = [l for l in difflib.unified_diff(src11.splitlines(), src17.splitlines(), lineterm="", n=0) if l[:1] in "+-" and not l.startswith(("+++", "---"))]
cfg_ch = [l for l in ch if "h14=" in l]
check("V0 h6b_v17.py = h6_h11.py에서 머리말 + CFG h14 한 줄(어댑터·OOF 이름)만 다름",
      len(ch) == 6 and len(cfg_ch) == 2 and cfg_ch[0].replace("v15h11_fold", "v17h1_fold").replace("v15h11_oof", "v17h1_oof")[1:] == cfg_ch[1][1:],
      f"바뀐 줄 {len(ch)}")

INP = WORK / "input"
H11DS = INP / "datasets/blkbeansoymilk/ntl-v15-h11-weights"
V17DS = INP / "datasets/blkbeansoymilk/ntl-v17-h1-weights"
H11DS.mkdir(parents=True)
V17DS.mkdir(parents=True)
TINY = ROOT / "out/v12/H4/cpu_check/tiny_qwen3"
TINY14 = WORK / "tiny14"
c0 = json.load(open(TINY / "config.json"))
c0 = {k: v for k, v in c0.items() if k not in ("dtype", "transformers_version", "architectures")}
c0.update(num_hidden_layers=40, layer_types=["full_attention"] * 40, max_window_layers=40)
torch.manual_seed(0)
Qwen3Model(Qwen3Config(**c0)).save_pretrained(TINY14, safe_serialization=True)
TOK11 = ROOT / "out/v15/H9/smoke/tok8b"
for f_, (g_, m_) in {"ntl_v15h11_tokenizer.json": ("tokenizer.json", "3f99a313c3754208a7f3acfccadc53cd"),
                     "ntl_v15h11_tokenizer_config.json": ("tokenizer_config.json", "5a655ca7878bcd7dd398020de8f7df9b")}.items():
    assert hashlib.md5((TOK11 / g_).read_bytes()).hexdigest() == m_
    shutil.copy(TOK11 / g_, H11DS / f_)
    shutil.copy(TOK11 / g_, TINY14 / g_)

train = pd.read_csv(ROOT / "data/name-that-llm/train.csv")
test = train.iloc[:40][["id", "text"]].copy()
test["id"] = ["t%03d" % i for i in range(len(test))]
DATA = WORK / "data"
DATA.mkdir()
train.to_csv(DATA / "train.csv", index=False)
test.to_csv(DATA / "test.csv", index=False)

os.environ.update(NTL_INPUT=str(INP), NTL_H3K_CPU_CHECK="1", CUDA_VISIBLE_DEVICES="")
spec = importlib.util.spec_from_file_location("h6b_v17_mod", READER)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
M.train, M.y = train, train.model.map(M.L2I).values
cpu = torch.device("cpu")
with contextlib.redirect_stdout(io.StringIO()):
    m14, tok14, info14, _ = M.h14_build(str(TINY14), "cpu", [cpu])
C14, CFG = M.CFG["h14"], M.CFG
check("V0b 설정 파일 이름 = V17H1(어댑터 ntl_lora_v17h1_fold{k}_s42.pt, OOF ntl_lora_v17h1_oof.npz), 토크나이저 = H11 파일",
      C14["file"] == "ntl_lora_v17h1_fold{k}_s42.pt" and C14["oof_file"] == "ntl_lora_v17h1_oof.npz" and "ntl_v15h11_tokenizer.json" in C14["tok_files"])
CFG_KEYS = ("echo_input", "echo_sep", "lora_targets", "lora_r", "lora_alpha", "max_len", "bos_id", "pad_id")
ck_cfg = dict({k: CFG[k] for k in CFG_KEYS}, **{k: C14[k] for k in ("struct", "keep_layers", "depths", "lora_pool_mode")})
fold_of = np.load(ROOT / "out/v15/H3/oof.npz")["fold"].astype(int)
y = train.model.map(M.L2I).values


def make_ds(ds, file_tpl, oof_name, seed0, consistent):
    paths = {}
    for k in range(5):
        g = torch.Generator().manual_seed(seed0 + k)
        state = {n_: torch.randn(p.shape, generator=g) * 0.05 for n_, p in m14.named_parameters() if p.requires_grad}
        paths[k] = ds / file_tpl.format(k=k)
        torch.save({"state": state, "cfg": ck_cfg, "labels": M.LABELS, "seed": 42, "fold": k}, paths[k])
    oof = np.random.default_rng(seed0).normal(size=(len(train), 18)).astype(np.float32)
    if consistent:
        with contextlib.redirect_stdout(io.StringIO()):
            M.h14_load_adapter(m14, paths[0], fold=0)
            oof[ROWS0] = M.h14_predict_logits(m14, tok14, cpu, train.text.values[ROWS0], "prep")
    np.savez(ds / oof_name, ids=train.id.astype(str).values.astype("U"), y=y, labels=np.array(M.LABELS), oof=oof, fold=fold_of)
    return paths, ds / oof_name, oof


CHECK_ROWS = 24
ROWS0 = np.where(fold_of == 0)[0][:CHECK_ROWS]
p17, OOF17, oof17 = make_ds(V17DS, "ntl_lora_v17h1_fold{k}_s42.pt", "ntl_lora_v17h1_oof.npz", 1700, True)
p11, OOF11, _ = make_ds(H11DS, "ntl_lora_v15h11_fold{k}_s42.pt", "ntl_lora_v15h11_oof.npz", 1100, False)
del m14


def run(tag, extra):
    out = WORK / f"v17_{tag}.npz"
    cmd = [PY, "-I", str(READER), "--train-csv", str(DATA / "train.csv"), "--test-csv", str(DATA / "test.csv"), "--out", str(out),
           "--base", str(TINY14), "--mode", "cpu", "--check-rows", str(CHECK_ROWS)] + extra
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="1"))
    log = r.stdout + r.stderr
    (WORK / f"v17_{tag}.log").write_text(log)
    z = np.load(out) if out.exists() else None
    rd = json.loads(str(z["rec"])) if z is not None else {}
    print(f"   [{tag}] 종료 {r.returncode}, {time.time() - t:.1f}초, status {None if z is None else str(z['status'])}, folds {rd.get('folds')}, "
          f"check {rd.get('check', {}).get('agree')}, error {rd.get('error', '')[:120]}", flush=True)
    return r.returncode, z, rd, log


rc, z, rd, log = run("ok", ["--max-folds", "3"])
check("V1 정상: 종료 0, status ok, fold [0,1,2], 검증 일치 1.0, oof_md5 = V17H1 OOF(H11 OOF 아님), 로짓 (40,18) 유한, '== H6 H11 OK =='",
      rc == 0 and z is not None and str(z["status"]) == "ok" and rd.get("folds") == [0, 1, 2] and rd["check"]["agree"] == 1.0
      and rd["oof_md5"] == hashlib.md5(OOF17.read_bytes()).hexdigest() and rd["oof_md5"] != hashlib.md5(OOF11.read_bytes()).hexdigest()
      and z["logits"].shape == (40, 18) and np.isfinite(z["logits"]).all() and "== H6 H11 OK ==" in log and list(z["ids"]) == list(test.id))
tok_line = [l for l in log.splitlines() if "토크나이저" in l]
check("V4 토크나이저 = H11 데이터셋 파일(source dataset)", any("dataset" in l for l in tok_line), (tok_line or ["(줄 없음)"])[0][:150])
with contextlib.redirect_stdout(io.StringIO()):
    m14b, tok14b, _, _ = M.h14_build(str(TINY14), "cpu", [cpu])
    outs = []
    for k in (0, 1, 2):
        M.h14_load_adapter(m14b, p17[k], fold=k)
        outs.append(M.h14_predict_logits(m14b, tok14b, cpu, test.text.values, f"re{k}"))
    M.h14_load_adapter(m14b, p11[0], fold=0)
    o11 = M.h14_predict_logits(m14b, tok14b, cpu, test.text.values, "h11")
del m14b
check("V2 fold 평균 = V17H1 어댑터 셋으로 따로 계산한 평균(최대 차 < 1e-4), H11 어댑터 값과는 다름",
      np.abs(np.mean(outs, 0) - z["logits"]).max() < 1e-4 and np.abs(o11 - outs[0]).max() > 1e-3, f"{np.abs(np.mean(outs, 0) - z['logits']).max():.2e}")
shutil.move(V17DS, WORK / "v17ds.bak")
rc, z, rd, log = run("noV17", ["--max-folds", "3"])
shutil.move(WORK / "v17ds.bak", V17DS)
check("V3 V17H1 데이터셋 없음(H11만) → status skip, H11로 바뀌지 않음(error에 V17H1 파일 이름)", rc == 0 and str(z["status"]) == "skip"
      and "v17h1" in rd.get("error", "") and "folds" not in rd)

# ---------------- B′ 실행 셀 (kernel_Bp 원문, 경로만 바꿈)
sys.path.insert(0, str(H6))
import h6_mix  # noqa: E402

PUB = sorted(train.model.unique())
nb = json.loads((HERE / "kernel_Bp/ntl-v18-h6b-bp.ipynb").read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]
run_cell = [c for c in cells if c.startswith("# === v18-H6b B′ (our cell)")][0]
work_nb = WORK / "nbcwd"
work_nb.mkdir()
for c in cells:
    if c.startswith(("%%writefile h6b_v17.py", "%%writefile h6_mix.py")):
        name, body = c.split("\n", 1)
        (work_nb / name.split()[-1]).write_text(body)
check("B0 노트북의 판독기 셀 = h6b_v17.py 파일", (work_nb / "h6b_v17.py").read_text() == src17)


def fake_public(tag, seed=1):
    r = np.random.default_rng(seed)
    lg = r.normal(size=(40, 18)) * 2
    fp = WORK / f"final_{tag}.npz"
    np.savez(fp, ids=test.id.astype(str).values.astype("U"), labels=np.array(PUB), logits=lg)
    sp = WORK / f"sub_{tag}.parquet"
    pd.DataFrame({"id": test.id.values, "model": [PUB[i] for i in lg.argmax(1)]}).to_parquet(sp, index=False)
    return fp, sp, lg


cell_src = (run_cell.replace("'/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm'", f"'{DATA}', '{DATA}'")
            .replace("'/kaggle/temp/h6b_v17.npz'", f"'{WORK / 'cell_v17.npz'}'").replace("'/kaggle/temp'", f"'{WORK}'"))
cell_src = cell_src.replace("_h6_cmd = [_h6_sys.executable, 'h6b_v17.py',", "_h6_cmd = [_h6_sys.executable, 'h6b_v17.py', '--mode', 'cpu', '--check-rows', '24',")
assert cell_src.count("'--mode', 'cpu'") == 2 and str(DATA) in cell_src
old = os.getcwd()


def exec_cell(src, g, tag):
    os.chdir(work_nb)
    sys.path.insert(0, str(work_nb))
    sys.modules.pop("h6_mix", None)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(src, f"<{tag}>", "exec"), g)  # noqa: S102  (우리 셀, 경로만 바꿈)
    finally:
        os.chdir(old)
    (WORK / f"{tag}.log").write_text(buf.getvalue())
    return buf.getvalue()


os.environ["NTL_H14_BASE"] = str(TINY14)   # 노트북 셀의 Kaggle Models 경로 glob 대신 작은 모델 (H6 smoke_b.py와 같음)
fp, sp, lg = fake_public("cell", seed=7)
G = dict(FAST_COMMIT=False, NB_T0=time.time(), FINAL_LOGITS=str(fp), OUT=str(sp))
txt = exec_cell(cell_src, G, "bp_score")
zc = np.load(fp)
order = [M.LABELS.index(l) for l in PUB]
zv = np.load(WORK / "cell_v17.npz")
want = h6_mix.log_softmax(0.9 * h6_mix.log_softmax(lg) + 0.1 * h6_mix.log_softmax(zv["logits"][:, order] / float(zv["T"])))
check("B1 B′ 실행 셀(채점 경로): V17H1 fold 3 → w 0.10 섞기 적용(값 = 공식), final-logits·submission 다시 씀, '== H6 B DONE =='",
      G["_h6_rec"].get("applied") is True and G["_h6_rec"]["h11_rec"].get("folds") == [0, 1, 2] and "== H6 B DONE ==" in txt
      and G["_h6_rec"]["h11_rec"]["oof_md5"] == hashlib.md5(OOF17.read_bytes()).hexdigest()
      and np.abs(zc["logits"] - want).max() < 1e-10 and list(pd.read_parquet(sp).model) == [PUB[j] for j in zc["logits"].argmax(1)],
      f"바뀐 행 {G['_h6_rec'].get('changed')}/40")
fp2, sp2, lg2 = fake_public("commit", seed=9)
G2 = dict(FAST_COMMIT=True, OUT=str(sp2))
txt = exec_cell(cell_src, G2, "bp_commit")
check("B2 B′ 실행 셀(커밋 경로): status ok·fold [0] 기록만, submission 그대로, '== H6 B DONE =='", G2["_h6_rec"].get("status") == "ok"
      and G2["_h6_rec"]["h11"].get("folds") == [0] and "== H6 B DONE ==" in txt and list(pd.read_parquet(sp2).model) == [PUB[i] for i in lg2.argmax(1)])
G3 = dict(FAST_COMMIT=False, NB_T0=time.time(), FINAL_LOGITS=str(WORK / "nope.npz"), OUT=str(sp2))
txt = exec_cell(cell_src, G3, "bp_fail")
check("B3 섞기 실패(파일 없음) → '== H6 B SKIPPED (A kept) ==', submission 그대로", "error" in G3["_h6_rec"] and "== H6 B SKIPPED (A kept) ==" in txt
      and list(pd.read_parquet(sp2).model) == [PUB[i] for i in lg2.argmax(1)])

# ---------------- C″ 실행 셀 (kernel_Cpp 원문), 가짜 판독기 스크립트 / 진짜 h6b_v17.py
nbc = json.loads((HERE / "kernel_Cpp/ntl-v18-h6b-cpp.ipynb").read_text())
recc = json.loads((HERE / "kernel_Cpp/make_record.json").read_text())
cc = ["".join(c["source"]) for c in nbc["cells"]]
crun = cc[recc["inserted"][2]]
inf = cc[recc["changed_src_cells"][0]].split("\n", 1)[1]
tree = ast.parse(inf)
runners = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "RUNNERS"]
check("C4 바뀐 infer.py 문법 OK, RUNNERS = l24·enc·ext", runners and [k.value for k in runners[0].value.keys] == ["l24", "enc", "ext"])
mod = cc[recc["inserted"][2] + 1]
mt = ast.parse(mod)
names = [[ast.literal_eval(v) for k, v in zip(d.keys, d.values) if k.value == "name"][0]
         for n in ast.walk(mt) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "MODELS" for d in n.value.elts]
check("C5 MODELS = v17h1(ext) + q8v5·ll8v5·n14b_clean·q25_14·deb, q14v5 없음", names == ["v17h1", "q8v5", "ll8v5", "n14b_clean", "q25_14", "deb"], str(names))
cwork = WORK / "cwork"
cwork.mkdir()
(cwork / "h7_ext.py").write_text((H7 / "h7_ext.py").read_text())
cdata = WORK / "cdata"
cdata.mkdir()
train.groupby("model").head(2)[["id", "model"]].to_csv(cdata / "train.csv", index=False)
test.to_csv(cdata / "test.csv", index=False)
for case, body, want in [("ok", "status='ok'", "V17 READY"), ("skip", "status='skip'", "DEGENERATE"), ("crash", "raise SystemExit(3)", "DEGENERATE")]:
    out = WORK / f"cpp_{case}.npz"
    fake = f'''import sys, json, numpy as np, pandas as pd
a = sys.argv
out = a[a.index('--out') + 1]
mf = a[a.index('--max-folds') + 1]
{body}
ids = pd.read_csv(a[a.index('--test-csv') + 1]).id.astype(str).values
np.savez(out, status=np.array(status), rec=np.array(json.dumps(dict(argv=a[1:], max_folds=mf))), ids=ids.astype('U'), labels=np.array({M.LABELS!r}),
         logits=np.random.default_rng(1).normal(size=(len(ids), 18)), T=np.array(1.5), folds=np.array([0]))
'''
    (cwork / "h6b_v17.py").write_text(fake)
    csrc = (crun.replace("'/kaggle/input/competitions/name-that-llm'", repr(str(cdata))).replace("'/kaggle/temp/h6b_v17.npz'", repr(str(out)))
            .replace("'/kaggle/temp'", repr(str(WORK))))
    for fast in (True, False):
        g = dict(FAST_COMMIT=fast, NB_T0=1000.0, __name__="__cell__")
        buf = io.StringIO()
        os.chdir(cwork)
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(csrc, "cpp_cell", "exec"), g)  # noqa: S102
        finally:
            os.chdir(old)
            sys.modules.pop("h7_ext", None)
        t = buf.getvalue()
        good = "== H6b CPP " in t and want in t.split("== H6b CPP ")[-1]
        argv = g["_h7_rec"].get("v17h1", {}).get("argv", [])
        mf_ok = (argv[argv.index("--max-folds") + 1] == ("1" if fast else "3")) if argv else case == "crash"
        dl_ok = fast or not argv or abs(float(argv[argv.index("--deadline") + 1]) - (1000.0 + 2.17 * 3600)) < 1e-6
        check(f"C {case} FAST_COMMIT={fast} → {want} (max-folds {'1' if fast else '3'}, 마감 NB_T0 + 2.17h)", good and mf_ok and dl_ok, t.strip().split("\n")[-1][:110])
# C6 진짜 h6b_v17.py + C″ 실행 셀(채점 경로, cpu): ext_lp까지 (작은 모델)
(cwork / "h6b_v17.py").write_text(src17)
out = WORK / "cpp_real.npz"
csrc = (crun.replace("'/kaggle/input/competitions/name-that-llm'", repr(str(DATA))).replace("'/kaggle/temp/h6b_v17.npz'", repr(str(out)))
        .replace("'/kaggle/temp'", repr(str(WORK))).replace("'--base', _h7_base]", "'--base', _h7_base, '--mode', 'cpu', '--check-rows', '24']"))
assert "'--mode', 'cpu'" in csrc
g = dict(FAST_COMMIT=False, NB_T0=time.time(), __name__="__cell__")
buf = io.StringIO()
os.chdir(cwork)
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(csrc.replace("_h7_base = _h7_os.path.dirname(_h7_base[0]) if _h7_base else ''", f"_h7_base = {str(TINY14)!r}"), "cpp_real", "exec"), g)  # noqa: S102
finally:
    os.chdir(old)
    sys.modules.pop("h7_ext", None)
t = buf.getvalue()
(WORK / "cpp_real.log").write_text(t)
check("C6 진짜 h6b_v17.py + C″ 실행 셀(채점 경로): V17H1 fold [0,1,2] → ext 40행 유한 → '== H6b CPP V17 READY =='",
      "== H6b CPP V17 READY ==" in t and g["_h7_rec"].get("folds") == [0, 1, 2] and g["_h7_rec"].get("ext_rows") == 40
      and g["_h7_rec"]["v17h1"]["oof_md5"] == hashlib.md5(OOF17.read_bytes()).hexdigest(), t.strip().split("\n")[-1][:110])
print(f"### smoke_v17: {n_ok}/{n_all} PASS ({WORK})")
sys.exit(0 if n_ok == n_all else 1)
