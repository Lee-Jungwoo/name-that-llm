"""v20-H1: build the K2b kernels (continue K2 from its ckpt_pool over 12,000 more new-pool rows) + expq requests. No push.

    .venv/bin/python analysis_v20/H1_k2mount/build_k2b.py [--pool-src ntl-v20-t-s2] [--max-order 20000] [--fresh]

Kernels (private, internet off, T4 x2, no docker pin), each four cells + a launcher:
  markdown | %%writefile d27b.py (analysis_v19/H2_D/d27b.py byte for byte) | %%writefile t27b.py (analysis_v20/T_train_path/t27b.py
  byte for byte) | %%writefile k2b_launch.py | run cell (streams `python k2b_launch.py ... -- train --config`, kills at the hard limit).
  k2b-s1  : starts from K2's ckpt_pool (kernel_sources = the K2 session that exported it), resume off, rows order >= 8,000.
  k2b-s2  : resumes from k2b-s1's ckpt/state.pt.
  k2b-fin : K2b's ckpt_pool -> all 2,699 official rows 1 epoch (EMA 0.95) -> final_adapter (only after a K2b P0 PASS).
The K2 settings (mb, fold-0 prompts, init scale, stage hyper-parameters) are read from v20-T's built K2-s1 notebook so both match.
Rebuild right before pushing (t27b.py may change; --pool-src must name the K2 session whose output holds ckpt_pool).
"""
import argparse
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T = ROOT / "analysis_v20/T_train_path"
OWNER = "blkbeansoymilk"
REQUESTER = dict(requester_name="T1 v20-H1", requester_dispatch="ctx_2d6afaa7bf8f")
DATASETS = ["lightningv08/ntl-olmo2-native24-final-inference-assets", "blkbeansoymilk/ntl-27b-run6a-bundle",
            "blkbeansoymilk/ntl-v20t-data"]
ROWS_K2B_MD5 = "8d084809742e02f2025430de41297568"

RUN_CELL = '''# === v20-H1 K2b run cell (ours) ===
import json, os, subprocess, sys, threading, time
from pathlib import Path
T_NB = time.time()
LAUNCH, HARD_H = {launch!r}, {hard_h!r}
CONFIG = {config!r}
Path('/kaggle/working/t_config.json').write_text(json.dumps(CONFIG, indent=1))
os.makedirs('/kaggle/temp', exist_ok=True)
os.makedirs('/kaggle/tmp', exist_ok=True)
print('nvidia-smi:', subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total', '--format=csv'], capture_output=True, text=True).stdout, flush=True)
proc = subprocess.Popen([sys.executable, 'k2b_launch.py'] + LAUNCH + ['--', 'train', '--config', '/kaggle/working/t_config.json'],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd='/kaggle/working')
fired = []
timer = threading.Timer(max(60.0, HARD_H * 3600 - (time.time() - T_NB)), lambda: (fired.append(1), proc.kill()))
timer.start()
try:
    for line in proc.stdout:
        print(line, end='', flush=True)
    rc = proc.wait()
finally:
    timer.cancel()
print(f'child exit {{rc}}, killed by hard limit: {{bool(fired)}}, notebook {{(time.time() - T_NB) / 3600:.3f}} h', flush=True)
for f in sorted(Path('/kaggle/working').rglob('*')):
    if f.is_file():
        print(f'  out {{f.relative_to("/kaggle/working")}} {{f.stat().st_size / 2**20:.1f}} MB', flush=True)
if rc != 0 or fired:
    print(f'== T FAIL: child exit {{rc}}, killed {{bool(fired)}} ==', flush=True)
'''

MD = """# v20-H1 K2b {what}: Run 6A-closest -> K2 new-pool 8,000 (ckpt_pool) -> 12,000 more new-pool rows -> official folds 1-4 -> fold-0 eval

Ours (private). Same code as v20-T K2 (t27b.py byte for byte); a small launcher only swaps the pool row file for rows 8,000..19,999 of
rows_k2b.parquet (blkbeansoymilk/ntl-v20t-data; Open Pool version 22, CC BY-SA 4.0; first 8,000 rows = K2's list).
Settings follow the adapter's dataset card (pool LR 5e-5 / head 1.5e-4, batch 32; official LR 2.5e-5 / head 1e-4, batch 16, EMA 0.95).
External weights: tarunnn123/ntl-run6a-closest-fold0 (Apache-2.0), nischaydnk/ntl-27b-nf4-shard1..4 (Apache-2.0) inside our bundle.
"""


def k2_config():
    """CONFIG literal of v20-T's built K2-s1 notebook (mb, fold-0 prompts, init scale, stages)."""
    nb = json.loads((T / "kernel_s1/ntl-v20-t-s1.ipynb").read_text())
    src = "".join(nb["cells"][3]["source"])
    line = next(l for l in src.splitlines() if l.startswith("CONFIG = "))
    cfg = ast.literal_eval(line[len("CONFIG = "):])
    assert cfg["fold0_rows"] == 414 and len(cfg["fold0_prompts"]) == 23 and [s["name"] for s in cfg["stages"]] == ["pool", "off14"]
    return cfg


def code_cell(src):
    return dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=src)


def build(slug, what, launch, config, hard_h, kernel_sources):
    d27b = (ROOT / "analysis_v19/H2_D/d27b.py").read_text()
    t27b = (T / "t27b.py").read_text()
    launcher = (HERE / "k2b_launch.py").read_text()
    run = RUN_CELL.format(launch=list(launch), hard_h=float(hard_h), config=config)
    compile(run, "run_cell", "exec")
    nb = dict(nbformat=4, nbformat_minor=5,
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python")),
              cells=[dict(cell_type="markdown", metadata={}, source=MD.format(what=what)),
                     code_cell("%%writefile d27b.py\n" + d27b), code_cell("%%writefile t27b.py\n" + t27b),
                     code_cell("%%writefile k2b_launch.py\n" + launcher), code_cell(run)])
    kdir = HERE / f"kernel_{slug.replace('ntl-v20-h1-', '').replace('-', '_')}"
    kdir.mkdir(exist_ok=True)
    (kdir / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file=f"{slug}.ipynb", language="python", kernel_type="notebook",
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False, keywords=[],
                dataset_sources=DATASETS, kernel_sources=[f"{OWNER}/{k}" for k in kernel_sources], competition_sources=["name-that-llm"],
                model_sources=[], machine_shape="NvidiaTeslaT4")
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return kdir


def req(name, **kw):
    r = dict(REQUESTER, kind="kaggle_kernel", **kw)
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / "req" / name).write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-src", default="ntl-v20-t-s2", help="K2 session slug whose output holds ckpt_pool")
    ap.add_argument("--max-order", type=int, default=20000, help="cut the extra rows (order < max-order) if the quota is short")
    ap.add_argument("--fresh", action="store_true", help="K2b-f: all rows from closest-fold0 (not the default; outside 30 h)")
    a = ap.parse_args()
    base = k2_config()
    pool_stage = dict(base["stages"][0], name="pool2")          # same hyper-parameters as K2's pool stage, exports ckpt_pool
    off14 = dict(base["stages"][1])
    common = {k: base[k] for k in ("mb", "stop_h", "init_scale", "fold0_prompts", "fold0_rows", "fold_ident")}
    lo = 0 if a.fresh else 8000
    launch = ["--k2b-min-order", str(lo), "--k2b-max-order", str(a.max_order), "--k2b-md5", ROWS_K2B_MD5]
    tag = "k2bf" if a.fresh else "k2b"
    s1 = f"ntl-v20-h1-{tag}-s1"
    s2 = f"ntl-v20-h1-{tag}-s2"
    cfg1 = dict(common, eval_fold0=True, final_export=False, stages=[pool_stage, off14], slug=s1, session=1, resume=False)
    if not a.fresh:
        cfg1["start_adapter"] = "ckpt_pool"
    cfg2 = dict(common, eval_fold0=True, final_export=False, stages=[pool_stage, off14], slug=s2, session=2, resume=True)
    rows_txt = f"새 풀 order {lo:,} ~ {a.max_order - 1:,}"
    start_txt = "closest-fold0에서" if a.fresh else f"K2 ckpt_pool({a.pool_src})에서"
    k1 = build(s1, "session 1", launch, cfg1, 8.9, [] if a.fresh else [a.pool_src])
    req(f"{tag}_s1.json", title=f"v20-H1 K2b 세션 1({s1}): {start_txt} → {rows_txt} 1 epoch → 공식 off14 1 epoch(EMA 0.95) → fold0 414행 평가, 8.3h 자체 저장·종료. K2 P0 PASS 뒤 S1 결정 때만",
        job_id=f"v20_h1_{tag}_s1", kernel_dir=str(k1.relative_to(ROOT)), download_dir=f"out/v20/H1/{tag}_s1_out",
        outputs=[f"out/v20/H1/{tag}_s1_out/train.json"], done_marker="== T SESSION END ==", fail_marker="T FAIL", timeout_h=10.5)
    k2 = build(s2, "session 2", launch, cfg2, 8.9, [s1])
    req(f"{tag}_s2.json", title=f"v20-H1 K2b 세션 2({s2}): {s1} 이어감 → off14 → fold0 414행 평가. K2b 세션 1 뒤",
        job_id=f"v20_h1_{tag}_s2", kernel_dir=str(k2.relative_to(ROOT)), download_dir=f"out/v20/H1/{tag}_s2_out",
        outputs=[f"out/v20/H1/{tag}_s2_out/train.json"], done_marker="== T SESSION END ==", fail_marker="T FAIL", timeout_h=10.5)
    fin = f"ntl-v20-h1-{tag}-fin"
    cfgf = dict(common, eval_fold0=False, final_export=True, slug=fin, session=1, resume=False, start_adapter="ckpt_pool",
                stages=[dict(off14, name="all", data="all")])
    kf = build(fin, "final (all official rows)", launch, cfgf, 8.9, [s2])
    req(f"{tag}_fin.json", title=f"v20-H1 K2b 끝({fin}): K2b ckpt_pool({s2}) → 공식 2,699 1 epoch(EMA 0.95) → final_adapter. K2b P0 채택 후보일 때만",
        job_id=f"v20_h1_{tag}_fin", kernel_dir=str(kf.relative_to(ROOT)), download_dir=f"out/v20/H1/{tag}_fin_out",
        outputs=[f"out/v20/H1/{tag}_fin_out/train.json"], done_marker="== T FINAL SAVED", fail_marker="T FAIL", timeout_h=5.0)
    print("built", k1, k2, kf)


if __name__ == "__main__":
    main()
