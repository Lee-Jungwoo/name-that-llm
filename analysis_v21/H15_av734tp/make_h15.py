"""v21-H15 build: kernel_Av734tp (v21-H11 build, cells 3 · 24 · 27 vs Av734p20) + one print-only TRPRE env line in cell 3's FAST_COMMIT block.
Checks (all must PASS before push): base shas, only cell 3 differs from the H11 build and only by the appended block, vs Av734p20 only cells 3 · 24 · 27,
the scoring path (cell 27 under `if not FAST_COMMIT`) untouched, the env block compiles and runs on a fake manifest, metadata = H11 build's, expq.validate 0.

    .venv/bin/python -I analysis_v21/H15_av734tp/make_h15.py | tee analysis_v21/H15_av734tp/logs/make_h15.log
"""
import hashlib, json, os, shutil, subprocess, sys, tempfile, textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / "analysis_v21/H15_av734tp"
SRC = ROOT / "analysis_v21/H11_s10pre/kernel_Av734tp"; SRC_NB = SRC / "ntl-v21-h11-av734tp.ipynb"
BASE_NB = ROOT / "analysis_v20/H19_av734/kernel_Av734p20/ntl-v20-h19-av734p20.ipynb"
SHA_SRC, SHA_BASE = "ef0ac41143bbe159894971636a17d0a8fb912faf4b32fe0d76246bf8267b38bd", "ce234b4f0c5dbdff8400c6dd0e5025daff86963ba466366afbbb81b65bd17992"
DISPATCH = "ctx_d251868e9d61"
ENV_BLOCK = textwrap.dedent('''\
    # ours v21-H15: print-only. The scoring rerun uses the precomputed gauss train pass only if this image matches the K1 key env.
    try:
        import json as _hj, subprocess as _hs
        from importlib.metadata import version as _hv
        _hm = next(iter(sorted(glob.glob('/kaggle/input/**/trpre_manifest.json', recursive=True))), '')
        _hr = _hj.load(open(_hm))['readers'] if _hm else {}
        try:
            _hg = (_hs.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip().splitlines() or ['none'])[0]
        except Exception:
            _hg = 'none'
        _he = dict(torch=_hv('torch'), transformers=_hv('transformers'), gpu=_hg)
        print('TRPRE env check:', _he, '| match:', {_k: all(_v.get(_x) == _he[_x] for _x in _he) for _k, _v in _hr.items()}, '| manifest:', _hm or 'none', flush=True)
    except Exception as _hx:
        print('TRPRE env check: skipped', repr(_hx)[:200], flush=True)
''')
ok = True


def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""), flush=True)


sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
src_txt = lambda c: "".join(c["source"])
check("H11 Av734tp sha", sha(SRC_NB) == SHA_SRC, sha(SRC_NB)[:12]); check("Av734p20 sha", sha(BASE_NB) == SHA_BASE)
nb = json.loads(SRC_NB.read_text(encoding="utf-8")); base = json.loads(BASE_NB.read_text(encoding="utf-8"))
c3 = src_txt(nb["cells"][3]); check("cell 3 = FAST_COMMIT input check ending in the assert", c3.rstrip().endswith("assert not _absent and not _models, (_absent, _models)") and c3.startswith("# ours: the saved version"))
new3 = c3.rstrip("\n") + "\n" + textwrap.indent(ENV_BLOCK, "    ")
out = json.loads(json.dumps(nb)); out["cells"][3]["source"] = new3.splitlines(keepends=True)
diff_src = [i for i, (a, b) in enumerate(zip(nb["cells"], out["cells"])) if a != b]
diff_base = [i for i, (a, b) in enumerate(zip(base["cells"], out["cells"])) if a != b]
check("vs H11 build: only cell 3", diff_src == [3] and len(out["cells"]) == len(nb["cells"]), diff_src)
check("vs Av734p20: only cells 3 · 24 · 27", diff_base == [3, 24, 27] and len(out["cells"]) == len(base["cells"]) and out["metadata"] == base["metadata"], diff_base)
check("cell 3 new text = old + env block only", src_txt(out["cells"][3]).startswith(c3.rstrip("\n")) and "if FAST_COMMIT:" in c3.splitlines()[1])
check("cell 27 scoring path unchanged + --gauss_pre", src_txt(out["cells"][27]) == src_txt(nb["cells"][27]) and src_txt(out["cells"][27]).startswith("if not FAST_COMMIT:") and "'--gauss_pre', TRPRE" in src_txt(out["cells"][27]))
compile(new3.replace("if FAST_COMMIT:", "if True:", 1), "cell3", "exec"); check("cell 3 compiles", True)
# run the env block on a fake manifest (no GPU here → nvidia-smi missing → 'skipped' or gpu mismatch; both are fine, must not raise)
with tempfile.TemporaryDirectory() as td:
    man = ROOT / "analysis_v21/H11_s10pre/results/trpre_manifest.json"; d = Path(td) / "in/x"; d.mkdir(parents=True); shutil.copy(man, d)
    code = "import glob, importlib.metadata as _im\n_im.version = lambda n: {'torch': '2.11.0+cu130', 'transformers': '5.20.2'}[n]   # test stub: no torch here\n" + ENV_BLOCK.replace("/kaggle/input/**/", td.replace("\\", "/") + "/in/**/")
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    check("env block runs, prints one line with q14v5 · q8v5 match keys, no raise", r.returncode == 0 and r.stdout.startswith("TRPRE env check:") and "'q14v5'" in r.stdout and "'q8v5'" in r.stdout, r.stdout.strip()[:260])
dst = HERE / "kernel_Av734tp"; dst.mkdir(exist_ok=True)
txt = json.dumps(out, ensure_ascii=False, indent=1) + "\n"; (dst / SRC_NB.name).write_text(txt, encoding="utf-8")
meta = json.loads((SRC / "kernel-metadata.json").read_text()); (dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
check("metadata = H11 build (slug ntl-v21-h11-av734tp, private, T4, no docker pin, trpre-ds)", meta["id"] == "blkbeansoymilk/ntl-v21-h11-av734tp" and meta["is_private"]
      and meta["machine_shape"] == "NvidiaTeslaT4" and "docker_image" not in meta and "blkbeansoymilk/ntl-v21-h11-trpre-ds" in meta["dataset_sources"])
nsha = sha(dst / SRC_NB.name)
req = dict(requester_name="T1 v21-H15", requester_dispatch=DISPATCH, kind="kaggle_kernel",
           title=f"v21-H15 Av734tp: Av734p20(LB 0.734) + v21-H11 카드 3(q14v5 · q8v5 gauss train 패스 미리 계산, 데이터셋 ntl-v21-h11-trpre-ds; 키 다르면 live). FAST_COMMIT 짧은 경로(입력 점검 + TRPRE env 줄 + pool 판 20 assert + CPU 미리보기), hard 1.0h, T4×2. 제출은 S1 / T1 v21-H15 ({DISPATCH})",
           job_id="v21_h15_av734tp", kernel_dir=str(dst.relative_to(ROOT)), download_dir="out/v21/H15/kernel_out_Av734tp",
           outputs=["out/v21/H15/kernel_out_Av734tp/submission.parquet", "out/v21/H15/kernel_out_Av734tp/variant-proof.json"],
           done_marker="rows: [245586] (v20 = 245,586)", fail_marker="H3 FAIL", timeout_h=1.0)
sub = dict(title="v21-H15 Av734tp 제출 (S1 결정 때만): 커널 ntl-v21-h11-av734tp v1, Av734p20 + q14v5 · q8v5 gauss train 패스 미리 계산(출력 같은 꼴, 런 시간만 아낌)",
           requester_name="S1", requester_dispatch="ctx_e33261833b1a", kind="kaggle_submit", job_id="v21_h15_av734tp_submit", s1_decision=True,
           competition="name-that-llm", kernel="blkbeansoymilk/ntl-v21-h11-av734tp", kernel_version=1, file="submission.parquet",
           message="v21-H15 Av734tp: Av734p20 (public 0.734 copy, Open Pool v20) + precomputed q14v5/q8v5 gauss train pass (same outputs, shorter run)")
(HERE / "req/av734tp.json").write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n"); (HERE / "req/submit_av734tp.json").write_text(json.dumps(sub, ensure_ascii=False, indent=2) + "\n")
sys.path.insert(0, str(ROOT / "tools/exp_queue")); import expq
cfg = expq.Config(repo_root=str(ROOT))
errs = [e for f in ("av734tp.json", "submit_av734tp.json") for e in expq.validate(json.loads((HERE / "req" / f).read_text()), cfg)[0]]
check("expq.validate 0 errors (both)", not errs, errs)
json.dump(dict(base=str(SRC_NB.relative_to(ROOT)), base_sha=SHA_SRC, av734p20_sha=SHA_BASE, ipynb_sha256=nsha, changed_vs_h11=diff_src, changed_vs_av734p20=diff_base),
          open(dst / "make_record.json", "w"), indent=1)
print("ipynb sha", nsha); print("== MAKE H15 PASS ==" if ok else "== MAKE H15 FAIL =="); sys.exit(0 if ok else 1)
