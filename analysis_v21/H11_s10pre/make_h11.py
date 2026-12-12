"""v21-H11 build (design abfb053 1.2 / 1.4 item 5): K1 precompute kernel, K2 match-check kernel, Av734tp scoring variant
(+ optional on top of H8 Av734pf), expq request files. Builds only: nothing is pushed or submitted here.

    .venv/bin/python -I analysis_v21/H11_s10pre/make_h11.py 2>&1 | tee analysis_v21/H11_s10pre/logs/make_h11.log
"""
import difflib, hashlib, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue")); sys.path.insert(0, str(HERE))
import expq  # noqa: E402
import patch_infer as PI  # noqa: E402

BASE = ROOT / "analysis_v20/H19_av734/kernel_Av734p20"
PF_OLD = "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, False"   # H8 make_av734pf.py OLD/NEW, cell 29
PF_NEW = "V1_PACK, V1_UBATCH_DIV, V1_SEQ_BATCH, V1_PREFETCH = False, 1, 8, True"
OWNER = "blkbeansoymilk"
K1, K2, DS = "ntl-v21-h11-trpre3", "ntl-v21-h11-trchk", "ntl-v21-h11-trpre-ds"
DISPATCH = "ctx_43da29dc69e7"   # 12-12 23:0x S1 push dispatch (build was ctx_a11a4c5d140a)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond); print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def src(c):
    s = c.get("source", ""); return "".join(s) if isinstance(s, list) else s


def code_cell(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


nb_b = json.loads((BASE / "ntl-v20-h19-av734p20.ipynb").read_bytes())
cell27 = src(nb_b["cells"][27])
# the two gauss reader dicts, byte for byte from cell 27
m14 = re.search(r'^\s*(\{"name": "q14v5".*?\}),\s*$', cell27, re.M).group(1)
m8 = re.search(r'^\s*(\{"name": "q8v5".*?\}),\s*$', cell27, re.M).group(1)
check("셀 27에서 q14v5 · q8v5 dict를 찾음(gauss 0.70 · 0.44)", '"gauss": 0.70' in m14 and '"gauss": 0.44' in m8 and '"dp": True' in m8)
_, orig_infer, new_infer = PI.build()
pipe_cell, gauss_cell = src(nb_b["cells"][12]), src(nb_b["cells"][13])
infer_cell = "%%writefile infer.py\n" + new_infer

SETUP = r'''# v21-H11: same model / adapter lookup as Av734p20 cell 9 (only the two gauss readers)
import glob, json, os, re, subprocess, sys, time
import numpy as np, pandas as pd
NB_T0 = time.time()
DATA = next(p for p in ['/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm'] if os.path.exists(p + '/train.csv'))
configs = sorted(glob.glob('/kaggle/input/**/config.json', recursive=True))
def model_dir(*parts):
    hits = [os.path.dirname(c) for c in configs if all(p in c.lower() for p in parts)]
    assert hits, parts
    return hits[0]
def adapter_dir(name):
    hits = glob.glob(f'/kaggle/input/**/{name}/heads.pt', recursive=True)
    assert hits, name
    return os.path.dirname(hits[0])
B8 = model_dir('/qwen-3/', '/8b-base/')
B14 = model_dir('/qwen-3/', '/14b-base/')
AQ8V5 = [adapter_dir(f'q8v5_f{k}') for k in range(5)] + [adapter_dir('q8v5')]
AQ14V5 = [adapter_dir(f'q14v5_f{k}') for k in range(5)] + [adapter_dir('q14v5')]
print('B8', B8, '| B14', B14, '| AQ14V5[-1]', AQ14V5[-1], '| AQ8V5[-1]', AQ8V5[-1], flush=True)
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
LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]
MODELS = [
        @@M14@@,
        @@M8@@,
]
def cmd_for(data, out, extra):
    # Av734p20 cell 27 arguments, minus the stages that do not touch the gauss readers (prefit core, native, groups, GSQ, comp)
    return [sys.executable, 'infer.py', '--data', data, '--models', json.dumps(MODELS),
            '--tfidf_w', '0', '--distort_w', '0', '--svc_w', '0',
            '--adapt_w', '1.0', '--adapt_thr', '0.15', '--sinkhorn', '0.30', '--sinkhorn_target_mix', '0.35',
            '--comp_w', '0.0', '--out', out] + extra
'''.replace("@@M14@@", m14).replace("@@M8@@", m8)

K1_RUN = r'''# K1: live train pass of q14v5 and q8v5 (same code path as the scoring run), dumped for reuse
DUMP = '/kaggle/working/trpre'
os.makedirs('/kaggle/working/k1', exist_ok=True)
t = time.time()
code, text = run(cmd_for(DATA, '/kaggle/working/k1/submission.parquet', ['--gauss_dump', DUMP]), env=dict(os.environ, NTL_PIPE_WORKERS='1'))
man = json.load(open(f'{DUMP}/trpre_manifest.json'))
summary = dict(exit=code, wall_s=round(time.time() - t, 1), readers={n: {k: v for k, v in e.items() if k not in ('info', 'cfg')} for n, e in man['readers'].items()},
               members_failed=re.findall(r'members failed: (.*)', text))
json.dump(summary, open('/kaggle/working/k1_summary.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))
assert code == 0 and sorted(man['readers']) == ['q14v5', 'q8v5'], 'H11 K1 FAIL'
print('== H11 K1 DONE ==', round(time.time() - NB_T0), 's')
'''

K2_RUN = r'''# K2: the scoring path with the precomputed prm (--gauss_pre) against the live path (--gauss_check), same node
PRE = next(os.path.dirname(p) for p in glob.glob('/kaggle/input/**/trpre_manifest.json', recursive=True))
# fake data dir: train.csv unchanged (same key), test = 72 train texts of 4 prompts so the gauss head has grouped rows
FAKE = '/kaggle/temp/h11-data'; os.makedirs(FAKE, exist_ok=True)
for f in os.listdir(DATA):
    if f != 'test.csv' and not os.path.exists(os.path.join(FAKE, f)): os.symlink(os.path.join(DATA, f), os.path.join(FAKE, f))
tr = pd.read_csv(os.path.join(DATA, 'train.csv'), dtype={'id': str})
tr[tr.prompt_id.isin(sorted(tr.prompt_id.unique())[:4])][['id', 'text']].to_csv(os.path.join(FAKE, 'test.csv'), index=False)
res = {}
for tag, extra in (('live', ['--gauss_check', PRE]), ('pre', ['--gauss_pre', PRE])):
    d = f'/kaggle/working/{tag}'; os.makedirs(d, exist_ok=True)
    t = time.time()
    code, text = run(cmd_for(FAKE, f'{d}/submission.parquet', extra + ['--save_lp', f'{d}/lp.npy']), env=dict(os.environ, NTL_PIPE_WORKERS='1'))
    res[tag] = dict(exit=code, wall_s=round(time.time() - t, 1), used_pre=len(re.findall(r'precomputed train pass \+ prm used', text)),
                    mismatch=re.findall(r'GAUSS PRE (?:MISMATCH|MISSING).*', text), failed=re.findall(r'members failed: (.*)', text))
chk = {n: json.load(open(f'/kaggle/working/live/check_{n}.json')) for n in ('q14v5', 'q8v5')}
lp_l, lp_p = np.load('/kaggle/working/live/lp.npy'), np.load('/kaggle/working/pre/lp.npy')
sub_l, sub_p = pd.read_parquet('/kaggle/working/live/submission.parquet'), pd.read_parquet('/kaggle/working/pre/submission.parquet')
v = dict(runs=res, check=chk, lp_max_abs_diff=float(np.abs(lp_l - lp_p).max()), lp_argmax_equal=float((lp_l.argmax(1) == lp_p.argmax(1)).mean()),
         submission_equal=bool((sub_l.model.values == sub_p.model.values).all()))
v['pass_a'] = all(c.get('pass_a') for c in chk.values())
v['pass_b'] = all(c.get('pass_b') for c in chk.values())
v['pass_c'] = v['lp_argmax_equal'] == 1.0 and res['pre']['used_pre'] == 2 and not res['pre']['mismatch'] and all(r['exit'] == 0 for r in res.values())
v['PASS'] = v['pass_a'] and v['pass_b'] and v['pass_c']
v['saved_s'] = {n: round(c.get('train_featurize_s', 0) + c.get('fit_s', 0), 1) for n, c in chk.items()}
json.dump(v, open('/kaggle/working/h11_verdict.json', 'w'), indent=1, default=str)
print(json.dumps(v, indent=1, default=str))
print('== H11 K2 DONE PASS ==' if v['PASS'] else '== H11 K2 DONE FAIL ==', round(time.time() - NB_T0), 's')
'''


def notebook(cells):
    return dict(cells=cells, metadata=nb_b.get("metadata", {}), nbformat=nb_b.get("nbformat", 4), nbformat_minor=nb_b.get("nbformat_minor", 4))


def write_kernel(slug, cells, meta_extra):
    d = HERE / f"kernel_{slug.split('-')[-1]}"; d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"): old.unlink()
    text = json.dumps(notebook(cells), ensure_ascii=False, indent=1) + "\n"
    (d / f"{slug}.ipynb").write_text(text, encoding="utf-8")
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file=f"{slug}.ipynb", language="python", kernel_type="notebook", is_private=True,
                enable_gpu=True, enable_tpu=False, enable_internet=False, keywords=[], dataset_sources=["dhruvtibarewal/nlm-l24-adapters", "dhruvtibarewal/nlm-l24-adapters-v5"],
                kernel_sources=[], competition_sources=["name-that-llm"], model_sources=["qwen-lm/qwen-3/Transformers/8b-base/1", "qwen-lm/qwen-3/Transformers/14b-base/1"],
                machine_shape="NvidiaTeslaT4")
    meta.update(meta_extra)
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return d, meta, hashlib.sha256(text.encode()).hexdigest()


def main():
    meta_b = json.loads((BASE / "kernel-metadata.json").read_text())
    check("기준 Av734p20 노트북 sha = 제출한 판(ce234b4f…)", hashlib.sha256((BASE / "ntl-v20-h19-av734p20.ipynb").read_bytes()).hexdigest().startswith("ce234b4f0c5d"))
    for s in ("qwen-lm/qwen-3/Transformers/8b-base/1", "qwen-lm/qwen-3/Transformers/14b-base/1"):
        check(f"model_sources 문자열이 A와 같음: {s}", s in meta_b["model_sources"])
    for s in ("dhruvtibarewal/nlm-l24-adapters", "dhruvtibarewal/nlm-l24-adapters-v5"):
        check(f"dataset_sources가 A에 있음: {s}", s in meta_b["dataset_sources"])
    common = [code_cell(SETUP), code_cell(pipe_cell), code_cell(gauss_cell), code_cell(infer_cell)]
    d1, m1, sha1 = write_kernel(K1, [md_cell("# v21-H11 K1: q14v5 / q8v5 gauss train pass, precomputed (Ztr + prm + manifest)\n")] + common + [code_cell(K1_RUN)], {})
    d2, m2, sha2 = write_kernel(K2, [md_cell("# v21-H11 K2: precomputed vs live gauss train pass, same node (design abfb053 1.3)\n")] + common + [code_cell(K2_RUN)],
                                dict(kernel_sources=[f"{OWNER}/{K1}"]))
    for d in (d1, d2):
        nb = json.loads(next(d.glob("*.ipynb")).read_text())
        for c in nb["cells"]:
            if c["cell_type"] == "code" and not src(c).startswith("%%"):
                compile(src(c), str(d), "exec")
        check(f"{d.name}: 코드 셀 컴파일 · writefile 셀 3개(pipe · gauss · 고친 infer)", sum(src(c).startswith("%%writefile") for c in nb["cells"]) == 3
              and src(nb["cells"][2]) == pipe_cell and src(nb["cells"][3]) == gauss_cell and src(nb["cells"][4]) == infer_cell)
    check("K1 · K2 메타: 비공개, docker_image 없음, T4", all(m["is_private"] and "docker_image" not in m and m["machine_shape"] == "NvidiaTeslaT4" for m in (m1, m2)))

    # ---- Av734tp (scoring variant, build only): cell 3 slug list + cell 24 patched infer + cell 27 --gauss_pre ----
    for tag, base, slug in (("tp", BASE, "ntl-v21-h11-av734tp"), ("pftp", BASE, "ntl-v21-h11-av734pftp")):
        mb = json.loads((base / "kernel-metadata.json").read_text()); nbb = (base / mb["code_file"]).read_bytes(); nb = json.loads(nbb)
        old27 = "           '--gsq_dir', GSQ_ASSETS, '--gsq_share', '0.0325',\n"
        new27 = old27 + "           '--gauss_pre', TRPRE,   # ours v21-H11: precomputed q14v5 / q8v5 gauss train pass ('' = live pass)\n"
        head27 = "if not FAST_COMMIT:\n    LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]\n"
        head27n = ("if not FAST_COMMIT:\n    TRPRE = next((os.path.dirname(_p) for _p in glob.glob('/kaggle/input/**/trpre_manifest.json', recursive=True)), '')   # ours v21-H11\n"
                   "    print('TRPRE', TRPRE or 'none: live gauss train pass', flush=True)\n    LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]\n")
        c27 = src(nb["cells"][27]); c24 = src(nb["cells"][24]); c3 = src(nb["cells"][3])
        check(f"{tag}: 셀 27 고칠 곳 각 1번 · 셀 24 = 원판 infer.py", c27.count(old27) == 1 and c27.count(head27) == 1 and c24 == "%%writefile infer.py\n" + orig_infer)
        old3 = '_SLUGS = ["glm53-iq3xxs-segs-a-mirror2", '
        check(f"{tag}: 셀 3 입력 목록 고칠 곳 1번", c3.count(old3) == 1)
        nb["cells"][27]["source"] = c27.replace(old27, new27).replace(head27, head27n).splitlines(keepends=True)
        nb["cells"][24]["source"] = infer_cell.splitlines(keepends=True)
        nb["cells"][3]["source"] = c3.replace(old3, f'_SLUGS = ["{DS}", "glm53-iq3xxs-segs-a-mirror2", ').splitlines(keepends=True)
        want = [3, 24, 27]
        if tag == "pftp":   # + H8 prefetch line (same one-line change as make_av734pf.py), only if S1 picks both
            hits = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and PF_OLD in src(c)]
            check("pftp: prefetch 줄이 셀 29에 한 번", hits == [29] and src(nb["cells"][29]).count(PF_OLD) == 1, str(hits))
            nb["cells"][29]["source"] = src(nb["cells"][29]).replace(PF_OLD, PF_NEW).splitlines(keepends=True); want = [3, 24, 27, 29]
        text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
        nb0 = json.loads(nbb)
        diff_cells = [k for k, (x, y) in enumerate(zip(nb0["cells"], nb["cells"])) if json.dumps(x, sort_keys=True) != json.dumps(y, sort_keys=True)]
        dl27 = [ln for ln in difflib.unified_diff(c27.splitlines(), src(nb["cells"][27]).splitlines(), lineterm="", n=0) if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
        check(f"{tag}: 바뀐 셀 = {want}, 셀 27은 더한 줄 3개뿐", diff_cells == want and len(dl27) == 3 and all(l.startswith("+") for l in dl27), f"{diff_cells}, {len(dl27)}")
        meta = dict(mb); meta.update(id=f"{OWNER}/{slug}", title=slug, code_file=f"{slug}.ipynb", dataset_sources=mb["dataset_sources"] + [f"{OWNER}/{DS}"])
        keys = sorted(k for k in set(mb) | set(meta) if mb.get(k) != meta.get(k))
        check(f"{tag}: 메타 차이 = id · title · code_file · dataset_sources(+1), docker_image 없음, 비공개",
              keys == ["code_file", "dataset_sources", "id", "title"] and "docker_image" not in meta and meta["is_private"] is True, str(keys))
        d = HERE / f"kernel_Av734{tag}"; d.mkdir(exist_ok=True)
        for old in d.glob("*.ipynb"): old.unlink()
        (d / meta["code_file"]).write_text(text, encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (d / "make_record.json").write_text(json.dumps(dict(base=str(base.relative_to(ROOT)), base_ipynb_sha256=hashlib.sha256(nbb).hexdigest(),
                                                             ipynb_sha256=hashlib.sha256(text.encode()).hexdigest(), changed_cells=diff_cells), indent=1) + "\n")

    # ---- expq requests (files only; S1 submits after H8 P0) ----
    cfg = expq.Config(repo_root=str(ROOT))
    reqs = {
        "k1": dict(requester_name="T1 v21-H11", requester_dispatch=DISPATCH, kind="kaggle_kernel", job_id="v21_h11_k1",
                   title=f"(R45 새 슬러그, 노트북 바이트 그대로) v21-H11 K1 {K1}: q14v5 · q8v5 gauss train 패스(Ztr + prm) 미리 셈, Av734p20 셀 27 인자 · 바이트 같은 코드, T4×2, GPU 약 0.3h / T1 v21-H11 ({DISPATCH})",
                   kernel_dir=str(d1.relative_to(ROOT)), download_dir="out/v21/H11/kernel_out_k1",
                   outputs=["out/v21/H11/kernel_out_k1/k1_summary.json", "out/v21/H11/kernel_out_k1/trpre/trpre_manifest.json"],
                   done_marker="== H11 K1 DONE ==", fail_marker="H11 K1 FAIL", timeout_h=1.0),
        "k2": dict(requester_name="T1 v21-H11", requester_dispatch=DISPATCH, kind="kaggle_kernel", job_id="v21_h11_k2",
                   title=f"v21-H11 K2 {K2}: 미리 센 gauss(K1 출력) 대 live 일치 점검(max|ΔZtr| ≤ 1e-3, argmax ≥ 0.999), 가짜 test 72행, T4×2, GPU 약 0.35h / T1 v21-H11 ({DISPATCH})",
                   kernel_dir=str(d2.relative_to(ROOT)), download_dir="out/v21/H11/kernel_out_k2",
                   outputs=["out/v21/H11/kernel_out_k2/h11_verdict.json"],
                   done_marker="== H11 K2 DONE", fail_marker="H11 K2 FAIL", timeout_h=1.0),
    }
    (HERE / "req").mkdir(exist_ok=True)
    for k, r in reqs.items():
        errs, _ = expq.validate(r, cfg)
        check(f"요청서 {k}: expq.validate 오류 0", not errs, str(errs))
        (HERE / "req" / f"{k}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(k1_ipynb=sha1, k2_ipynb=sha2), indent=1))
    print("== MAKE H11", "PASS" if ok else "FAIL", "==")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
