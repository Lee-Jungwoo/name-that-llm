"""v21-H20 build: Kaggle 특징 커널 kernel_q14oof (H11 trpre 꼴: 입력 · 찾기 셀 같음, feats_k.py 바이트 그대로) + 점검 + expq 요청서.
    .venv/bin/python -I analysis_v21/H20_q14oof/make_h20.py | tee analysis_v21/H20_q14oof/logs/make_h20.log
노트북 셀 1 · 3 · 4는 H20_ROOT · H20_WORK · H20_LIMIT · H20_DEV8 환경값이 있으면 그것을 씀(CPU smoke용; Kaggle에서는 비어 있음 → /kaggle/input · /kaggle/working)."""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / "analysis_v21/H20_q14oof"
SLUG = "blkbeansoymilk/ntl-v21-h20-q14oof"; DISPATCH = "ctx_ba8df7aac4b3"
H11 = ROOT / "analysis_v21/H11_s10pre/kernel_trpre3"
KAGGLE_META = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": False, "language": "python", "sourceType": "notebook", "isGpuEnabled": True}
BUDGET_S = 2100
ok = True


def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""), flush=True)


sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
feats_src = (HERE / "feats_k.py").read_text()

C0 = "# v21-H20: q14v5 (and q8v5) fold-adapter train features on T4 for an honest-OOF gauss prm (own B0 fold rows + proxy rows)\n"
C1 = r'''# v21-H20: same model / adapter lookup as H11 K1 (Av734p20 cell 9)
import glob, json, os, re, subprocess, sys, time
import numpy as np
NB_T0 = time.time()
IN = os.environ.get('H20_ROOT') or '/kaggle/input'; WORK = os.environ.get('H20_WORK') or '/kaggle/working'
LIMIT = int(os.environ.get('H20_LIMIT') or 0); DEV8 = os.environ.get('H20_DEV8') or 'cuda:0'
BUDGET_S = %d
DATA = next(p for p in [IN + '/competitions/name-that-llm', IN + '/name-that-llm'] if os.path.exists(p + '/train.csv'))
configs = sorted(glob.glob(IN + '/**/config.json', recursive=True))
def model_dir(*parts):
    hits = [os.path.dirname(c) for c in configs if all(p in c.lower() for p in parts)]
    assert hits, parts
    return hits[0]
def adapter_dir(name):
    hits = glob.glob(f'{IN}/**/{name}/heads.pt', recursive=True)
    assert hits, name
    return os.path.dirname(hits[0])
B8 = model_dir('/qwen-3/', '/8b-base/')
B14 = model_dir('/qwen-3/', '/14b-base/')
AQ8V5 = [adapter_dir(f'q8v5_f{k}') for k in range(5)]
AQ14V5 = [adapter_dir(f'q14v5_f{k}') for k in range(5)] + [adapter_dir('q14v5')]
print('B8', B8, '| B14', B14, '| AQ14V5', AQ14V5, '| AQ8V5', AQ8V5, flush=True)
import torch, transformers
print('torch', torch.__version__, 'transformers', transformers.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
def run(cmd, env=None):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
    lines = []
    for line in proc.stdout:
        lines.append(line)
        if not re.search(r'Warning|warn', line):
            print(line, end='')
    return proc.wait(), ''.join(lines)
OUT = WORK + '/h20'; os.makedirs(OUT, exist_ok=True)
def spec(reader, base, keep, bs, dmap, ads):
    s = dict(reader=reader, base=base, keep=keep, bs=bs, device_map=dmap, train=DATA + '/train.csv', out=OUT, t0=NB_T0, budget_s=BUDGET_S, limit=LIMIT, adapters=ads)
    p = f'{WORK}/spec_{reader}.json'; json.dump(s, open(p, 'w'), indent=1); return p
''' % BUDGET_S
C2 = "%%writefile feats_k.py\n" + feats_src
C3 = r'''# 1) q8v5_f0..f4: own B0 fold rows only (A MODELS q8v5: keep 24, bs 16; one T4)
t = time.time()
code8, _ = run([sys.executable, 'feats_k.py', '--spec', spec('q8v5', B8, 24, 16, DEV8, [dict(name=f'q8v5_f{k}', dir=AQ8V5[k], rows='own') for k in range(5)])])
print('q8v5 exit', code8, round(time.time() - t, 1), 's', flush=True)
assert code8 == 0, 'H20 FEATS FAIL q8v5'
'''
C4 = r'''# 2) q14v5 (A MODELS q14v5: keep 27, bs 8, device_map auto over both T4). Adapter order f0..f4 -> full as in A (same merge/unmerge rounding state for the anchor).
#    own rows for all five; proxy rows (rest) for f0 . f1, f2 only if the time guard passes; full: only A's batches holding train rows 0 . 1 (anchor check)
modes = ['own+rest', 'own+rest', 'own+rest_guard', 'own', 'own']
ads = [dict(name=f'q14v5_f{k}', dir=AQ14V5[k], rows=modes[k]) for k in range(5)] + [dict(name='q14v5', dir=AQ14V5[5], rows='anchor')]
t = time.time()
code14, _ = run([sys.executable, 'feats_k.py', '--spec', spec('q14v5', B14, 27, 8, 'auto', ads)])
print('q14v5 exit', code14, round(time.time() - t, 1), 's', flush=True)
assert code14 == 0, 'H20 FEATS FAIL q14v5'
i8, i14 = (json.load(open(f'{OUT}/feats_info_{r}.json')) for r in ('q8v5', 'q14v5'))
summary = dict(nb_s=round(time.time() - NB_T0, 1), budget_s=BUDGET_S, proxy_folds=[k for k in range(5) if os.path.exists(f'{OUT}/Z_q14v5_f{k}_rest.npy')],
               q8v5=i8, q14v5=i14, files={f: os.path.getsize(f'{OUT}/{f}') for f in sorted(os.listdir(OUT))})
json.dump(summary, open(f'{WORK}/h20_summary.json', 'w'), indent=1)
print(json.dumps({k: summary[k] for k in ('nb_s', 'proxy_folds', 'files')}, indent=1))
assert len(summary['proxy_folds']) >= 2, 'H20 FEATS FAIL proxy folds < 2'
print('== H20 FEATS DONE ==', summary['nb_s'], 's, proxy folds', summary['proxy_folds'])
'''


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code": c.update(execution_count=None, outputs=[])
    return c


nb = {"cells": [cell(C0, "markdown"), cell(C1), cell(C2), cell(C3), cell(C4)],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "pygments_lexer": "ipython3"}, "kaggle": dict(KAGGLE_META)},
      "nbformat": 4, "nbformat_minor": 4}
for i in (1, 3, 4): compile("".join(nb["cells"][i]["source"]), f"cell{i}", "exec")
compile(feats_src, "feats_k.py", "exec"); check("셀 1 · 3 · 4 · feats_k.py compile", True)
check("셀 2 = feats_k.py 바이트", "".join(nb["cells"][2]["source"]) == "%%writefile feats_k.py\n" + feats_src)
h11 = json.loads((H11 / "ntl-v21-h11-trpre3.ipynb").read_text()); h11c1 = "".join(h11["cells"][1]["source"])
for frag in ("model_dir('/qwen-3/', '/8b-base/')", "model_dir('/qwen-3/', '/14b-base/')", "adapter_dir(f'q14v5_f{k}')", "adapter_dir('q14v5')", "adapter_dir(f'q8v5_f{k}')"):
    check(f"찾기 문자열 H11 K1과 같음: {frag}", frag in h11c1 and frag in C1)
h11m = h11["cells"][1]["source"]; h11models = "".join(h11m)
check("A MODELS 값(q14v5 keep 27 · bs 8, q8v5 keep 24 · bs 16)과 같음",
      '"name": "q14v5", "type": "l24", "path": B14, "adapters": AQ14V5, "keep": 27, "layers": LAYERS, "w": 3.0, "bs": 8' in h11models
      and '"name": "q8v5", "type": "l24", "path": B8, "adapters": AQ8V5, "keep": 24, "layers": LAYERS, "w": 2.0, "bs": 16' in h11models
      and "spec('q14v5', B14, 27, 8, 'auto'" in C4 and "spec('q8v5', B8, 24, 16, DEV8" in C3)
check("LAYERS · max_len = A", "LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]" in h11models and "L, MAXLEN = [2, 4, 6, 8, 12, 16, 20, 24], 384" in feats_src)
dst = HERE / "kernel_q14oof"; dst.mkdir(exist_ok=True)
for f in dst.iterdir(): f.unlink()
nbname = SLUG.split("/")[1] + ".ipynb"
(dst / nbname).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
meta = json.loads((H11 / "kernel-metadata.json").read_text()); old = json.loads(json.dumps(meta))
meta.update(id=SLUG, title=SLUG.split("/")[1], code_file=nbname)
(dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
dk = {k for k in set(meta) | set(old) if meta.get(k) != old.get(k)}
check("metadata vs H11 K1 = id · title · code_file만(입력 같음)", dk == {"id", "title", "code_file"}, sorted(dk))
check("비공개 · T4 · GPU · 인터넷 끔 · docker 고정 없음", meta["is_private"] and meta["machine_shape"] == "NvidiaTeslaT4" and meta["enable_gpu"] and not meta["enable_internet"] and "docker_image" not in meta)
check("ipynb metadata.kaggle = T4 깨끗한 블록", nb["metadata"]["kaggle"] == KAGGLE_META)
nsha = sha(dst / nbname)
req = dict(requester_name="T1 v21-H20", requester_dispatch=DISPATCH, kind="kaggle_kernel",
           title=f"v21-H20 q14oof: q14v5_f0..f4 자기 B0 fold 행 + 대리 f0 · f1(· f2 시간 가드) 나머지 행 + q8v5_f0..f4 자기 행 + full anchor 배치, A featurize, T4×2, GPU 약 0.5h(가드 {BUDGET_S} s) / 받기 약 1.3 GB / T1 v21-H20 ({DISPATCH})",
           job_id="v21_h20_q14oof", kernel_dir=str(dst.relative_to(ROOT)), download_dir="out/v21/H20/kernel_out_q14oof",
           outputs=["out/v21/H20/kernel_out_q14oof/h20_summary.json", "out/v21/H20/kernel_out_q14oof/h20/Zown_q14v5.npy", "out/v21/H20/kernel_out_q14oof/h20/Zown_q8v5.npy"],
           done_marker="== H20 FEATS DONE ==", fail_marker="H20 FEATS FAIL", timeout_h=1.5)
(HERE / "req").mkdir(exist_ok=True); (HERE / "req/q14oof.json").write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n")
sys.path.insert(0, str(ROOT / "tools/exp_queue")); import expq
errs = expq.validate(req, expq.Config(repo_root=str(ROOT)))[0]
check("expq.validate 0 errors", not errs, errs)
json.dump(dict(ipynb_sha256=nsha, feats_k_sha256=sha(HERE / "feats_k.py"), budget_s=BUDGET_S, base=str(H11.relative_to(ROOT))), open(dst / "make_record.json", "w"), indent=1)
print("ipynb sha", nsha); print("== MAKE H20 PASS ==" if ok else "== MAKE H20 FAIL =="); sys.exit(0 if ok else 1)
