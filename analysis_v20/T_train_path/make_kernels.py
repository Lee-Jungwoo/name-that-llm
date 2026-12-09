"""v20-T: build the K0 probe kernel and the K2 session kernels + their expq requests (no network, no push).

    .venv/bin/python analysis_v20/T_train_path/make_kernels.py probe
    .venv/bin/python analysis_v20/T_train_path/make_kernels.py k2 --probe out/v20/T/probe_out/probe.json [--n-pool N]

Every kernel: three cells (%%writefile d27b.py = analysis_v19/H2_D/d27b.py byte for byte, %%writefile t27b.py, a run cell that
streams `python t27b.py <mode>` and kills it at the hard limit). Inputs: competition, our bundle of the six 27B inputs
(blkbeansoymilk/ntl-27b-run6a-bundle), the qwen38 wheels (lightningv08), our rows/folds dataset (blkbeansoymilk/ntl-v20t-data),
plus the previous session's output (kernel_sources) for resumed sessions. Private, internet off, T4 x2, no docker pin.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OWNER = "blkbeansoymilk"
REQUESTER = dict(requester_name="T1 v20-T", requester_dispatch="ctx_77d8ab98cb0c")
DATASETS = ["lightningv08/ntl-olmo2-native24-final-inference-assets", "blkbeansoymilk/ntl-27b-run6a-bundle",
            "blkbeansoymilk/ntl-v20t-data"]

RUN_CELL = '''# === v20-T run cell (ours) ===
import json, os, subprocess, sys, threading, time
from pathlib import Path
T_NB = time.time()
MODE, ARGS, HARD_H = {mode!r}, {args!r}, {hard_h!r}
CONFIG = {config!r}
if CONFIG:
    Path('/kaggle/working/t_config.json').write_text(json.dumps(CONFIG, indent=1))
    ARGS = ARGS + ['--config', '/kaggle/working/t_config.json']
os.makedirs('/kaggle/temp', exist_ok=True)
os.makedirs('/kaggle/tmp', exist_ok=True)
print('nvidia-smi:', subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total', '--format=csv'], capture_output=True, text=True).stdout, flush=True)
proc = subprocess.Popen([sys.executable, 't27b.py', MODE] + ARGS, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                        cwd='/kaggle/working')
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


def code_cell(src):
    return dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=src)


def md_cell(src):
    return dict(cell_type="markdown", metadata={}, source=src)


def build(slug, title_md, mode, args, hard_h, config=None, kernel_sources=()):
    d27b = (ROOT / "analysis_v19/H2_D/d27b.py").read_text()
    t27b = (HERE / "t27b.py").read_text()
    run = RUN_CELL.format(mode=mode, args=list(args), hard_h=float(hard_h), config=config)
    compile(run, "run_cell", "exec")
    nb = dict(nbformat=4, nbformat_minor=5,
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python")),
              cells=[md_cell(title_md), code_cell("%%writefile d27b.py\n" + d27b), code_cell("%%writefile t27b.py\n" + t27b), code_cell(run)])
    kdir = HERE / f"kernel_{slug.replace('ntl-v20-t-', '')}"
    kdir.mkdir(exist_ok=True)
    (kdir / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    meta = dict(id=f"{OWNER}/{slug}", title=slug, code_file=f"{slug}.ipynb", language="python", kernel_type="notebook",
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False, keywords=[],
                dataset_sources=DATASETS, kernel_sources=[f"{OWNER}/{k}" for k in kernel_sources], competition_sources=["name-that-llm"],
                model_sources=[], machine_shape="NvidiaTeslaT4")
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    # sanity: the two %%writefile cells are byte copies
    cells = nb["cells"]
    assert cells[1]["source"] == "%%writefile d27b.py\n" + d27b and cells[2]["source"] == "%%writefile t27b.py\n" + t27b
    return kdir


def req(path, **kw):
    r = dict(REQUESTER, kind="kaggle_kernel", **kw)
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / "req" / path).write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return r


PROBE_MD = """# v20-T K0: training probe for the public Qwen3.8-27B reader (Run 6A closest, fold 0) on 2x T4

Ours (private). Loads the NF4 base as `d27b.py` does, scores 4 official rows per prompt with the adapter to find the fold it never saw,
scores the rest of that fold (closest-fold0 baseline BA, our NF4), swaps the hooks for trainable LoRA, checks step-0 equality,
times training at micro batch 4 -> 2 -> 1 with gradient checkpointing, and checks a checkpoint save/load roundtrip.
External weights: tarunnn123/ntl-run6a-closest-fold0 (Apache-2.0, sha256 6a1c5d67...ae229), nischaydnk/ntl-27b-nf4-shard1..4 (Apache-2.0),
takasuh168 base config/tokenizer (no licence stated; equals official Qwen3.8-27B vocab/merges), all inside our bundle dataset.
"""


def make_probe(slug="ntl-v20-t-probe"):
    kdir = build(slug, PROBE_MD, "probe", ["--stop-h", "0.55"], hard_h=0.6)
    tag = slug.replace("ntl-v20-t-", "")
    r = req(f"{tag}.json", title=f"v20-T K0 학습 탐침({slug}): 27B NF4 2×T4 — fold 식별(4행/프롬프트) + closest-fold0 fold0 BA + 스텝0 일치 + 마이크로배치 4→2→1 학습 초/행·메모리 + 저장 왕복. 쿼터 ≤ 0.6h(자체 멈춤 0.55h)",
            job_id=f"v20_t_{tag.replace('-', '_')}", kernel_dir=str(kdir.relative_to(ROOT)), download_dir=f"out/v20/T/{tag}_out",
            outputs=[f"out/v20/T/{tag}_out/probe.json"], done_marker="== T PROBE PASS", fail_marker="T PROBE FAIL", timeout_h=1.5)
    print("built", kdir, "req", r["job_id"])


def make_probe_lite(slug="ntl-v20-t-probe3"):
    kdir = build(slug, PROBE_MD + "\n**K0b (lite)**: no scoring; 8 real updates at LR 2.5e-5 to check the optimizer steps under fp16 GradScaler.\n",
                 "probe", ["--lite", "--updates", "8", "--mb", "4", "--init-scale", "512"], hard_h=0.3)
    tag = slug.replace("ntl-v20-t-", "")
    r = req(f"{tag}.json", title=f"v20-T K0b 가벼운 탐침({slug}): 채점 없이 학습 8업데이트(16행, mb 4, LR 2.5e-5, GradScaler 시작 512) — 실제 스텝 수·초/행·메모리·가중치 움직임. 쿼터 ≤ 0.25h",
            job_id=f"v20_t_{tag}", kernel_dir=str(kdir.relative_to(ROOT)), download_dir=f"out/v20/T/{tag}_out",
            outputs=[f"out/v20/T/{tag}_out/probe_lite.json"], done_marker="== T PROBE PASS", fail_marker="T PROBE FAIL", timeout_h=1.0)
    print("built", kdir, "req", r["job_id"])


def make_diag(slug="ntl-v20-t-diag"):
    kdir = build(slug, PROBE_MD + "\n**K0c (diagnosis)**: why every fp16 update overflowed in K0b — unscaled backward per case (mb 4 padded, mb 1, "
                 "GC off, pad zeroing, anomaly mode) and the exact GradScaler path; no optimizer step.\n",
                 "probe", ["--diag", "--stop-h", "0.07"], hard_h=0.085)
    tag = slug.replace("ntl-v20-t-", "")
    r = req(f"{tag}.json", title=f"v20-T K0c 진단({slug}): K0b 8업데이트 모두 건너뜀(스케일 512→2)의 원인 — 경우별 역전파 비유한 위치(mb4 패딩·mb1·GC 끔·패딩 0·anomaly)와 GradScaler 경로. 쿼터 ≤ 0.09h(K0 합 ≤ 0.6h)",
            job_id=f"v20_t_{tag}", kernel_dir=str(kdir.relative_to(ROOT)), download_dir=f"out/v20/T/{tag}_out",
            outputs=[f"out/v20/T/{tag}_out/probe_diag.json"], done_marker="== T DIAG DONE", fail_marker="T DIAG FAIL", timeout_h=2.0)
    print("built", kdir, "req", r["job_id"])


def k2_stages(n_pool_updates_rows=8000):
    return [dict(name="pool", data="pool", eff_batch=32, epochs=1, lr=5e-5, head_lr=1.5e-4, curve=True, save_as="ckpt_pool", seed=0),
            dict(name="off14", data="off14", eff_batch=16, epochs=1, lr=2.5e-5, head_lr=1e-4, ema=0.95, seed=100)]


K2_MD = """# v20-T K2 session {n}: Run 6A-closest (fold 0) -> new Open Pool rows (8,000) -> official folds 1-4, then fold-0 evaluation

Ours (private). Resumes from the previous session's checkpoint when one is attached, stops itself at 8.3 h with a checkpoint.
Settings follow the adapter's dataset card (pool stage LR 5e-5 / head 1.5e-4, batch 32; official stage LR 2.5e-5 / head 1e-4, batch 16,
EMA 0.95; LoRA dropout 0.05, weight decay 0.01, gradient checkpointing). Rows: blkbeansoymilk/ntl-v20t-data (Open Pool, CC BY-SA 4.0).
"""


def make_k2(probe_path, n_sessions=2, stop_hs=None):
    stop_hs = list(stop_hs or []) + [8.3] * n_sessions   # R46: per-session self-stop (s1 short on the vanishing quota)
    pr = json.loads(Path(probe_path).read_text())
    assert pr.get("stage") == "pass", pr.get("stage")
    fi = pr["fold_ident"]
    base = dict(mb=int(pr["mb"]), stop_h=8.3, init_scale=float(pr.get("init_scale", 512.0)), fold0_prompts=fi["prompts"], fold0_rows=int(pr["fold0_rows"]),
                fold_ident=dict(method=fi["method"], cand=fi["cand"], fold=fi["fold"]), eval_fold0=True, final_export=False,
                stages=k2_stages())
    prev = []
    for n in range(1, n_sessions + 1):
        slug = f"ntl-v20-t-s{n}"
        sh = float(stop_hs[n - 1])
        cfg = dict(base, slug=slug, session=n, stop_h=sh)
        kdir = build(slug, K2_MD.format(n=n).replace("8.3 h", f"{sh} h"), "train", [], hard_h=round(sh + (0.3 if sh < 6 else 0.6), 2), config=cfg, kernel_sources=prev)
        req(f"s{n}.json", title=f"v20-T K2 세션 {n}({slug}): closest-fold0 → 새 풀 8,000행 → 공식 fold1-4 1 epoch(EMA 0.95) → fold0 23프롬프트 414행 평가, {sh}h 자체 저장·종료" + (f", 앞 세션 {prev[-1]} 이어감" if prev else "") + (". 12-12 09:0x 뒤에만" if n > 1 or sh > 6 else ". R46 사라지는 쿼터 짧은 세션"),
            job_id=f"v20_t_s{n}", kernel_dir=str(kdir.relative_to(ROOT)), download_dir=f"out/v20/T/s{n}_out",
            outputs=[f"out/v20/T/s{n}_out/train.json"], done_marker="== T SESSION END ==", fail_marker="T FAIL", timeout_h=round(sh + 1.5, 1))
        prev = prev + [slug]
        print("built", kdir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["probe", "probe2", "probe3", "probe4", "probe5", "probe6", "diag", "probe7", "probe8", "k2"])
    ap.add_argument("--probe")
    ap.add_argument("--sessions", type=int, default=2)
    ap.add_argument("--stop-h", default="", help="comma list of per-session self-stop hours, e.g. 4.0,8.3")
    a = ap.parse_args()
    if a.what == "probe":
        make_probe()
    elif a.what == "probe2":
        make_probe("ntl-v20-t-probe2")
    elif a.what == "probe3":
        make_probe_lite()
    elif a.what == "probe4":
        make_probe_lite("ntl-v20-t-probe4")
    elif a.what == "probe5":
        make_probe_lite("ntl-v20-t-probe5")
    elif a.what == "probe6":
        make_probe_lite("ntl-v20-t-probe6")
    elif a.what == "diag":
        make_diag()
    elif a.what == "probe7":
        make_probe_lite("ntl-v20-t-probe7")
    elif a.what == "probe8":
        make_probe_lite("ntl-v20-t-probe8")
    else:
        make_k2(a.probe, a.sessions, [float(x) for x in a.stop_h.split(",") if x])
