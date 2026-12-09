"""v20-H1 1.1: build the kernel that scores A's GSQ-27B slot on K2's fold-0 rows (23 prompts, 414 rows) + its expq request. No push.

    .venv/bin/python analysis_v20/H1_k2mount/build_gsqf0.py

Cells: markdown | Av20c cells 16-21 byte for byte (gsq_infer_model.py, gsq_infer_layers.py, delta_turing.py, adapter.py,
gsq_infer.py, gsq_stage.py) | run cell: fold-0 rows from train.csv -> gsq_stage.run(assets, ids, texts, groups = prompt codes)
-> npz (ids, y, logits = log of A's GSQ probabilities in alphabetical label order, labels) the same form as K2's k2_fold0_v20t.npz.
Inputs: competition + lightningv08/ntl-olmo2-native24-final-inference-assets (A already attaches it). Private, internet off, T4 x2.
GSQ was trained on all 2,699 official rows (official_holdout_rows 0): this score is in-sample, biased in GSQ's favour (design 1.1).
"""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AV = ROOT / "analysis_v19/H3_pool20/kernel_Av20c/ntl-v19-h3-av20c.ipynb"
SLUG = "ntl-v20-h1-gsqf0"
CELLS = [(16, "gsq_infer_model.py"), (17, "gsq_infer_layers.py"), (18, "delta_turing.py"), (19, "adapter.py"),
         (20, "gsq_infer.py"), (21, "gsq_stage.py")]

RUN = '''# === v20-H1 GSQ fold-0 run cell (ours) ===
import glob, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
T_NB = time.time()
FOLD0_PROMPTS = {prompts!r}
FOLD0_ROWS = {rows!r}
LABELS = {labels!r}
try:
    comp = Path(next(p for p in sorted(glob.glob('/kaggle/input/**/train.csv', recursive=True)) if p.endswith('/name-that-llm/train.csv'))).parent
    fin = sorted(glob.glob('/kaggle/input/**/gsq120k-trained/gsq120k-inference/gsq/final.safetensors', recursive=True))
    assert fin, 'GSQ assets not attached'
    assets = Path(fin[0]).parents[3]
    tr = pd.read_csv(comp / 'train.csv')
    f0 = tr[tr.prompt_id.isin(FOLD0_PROMPTS)].reset_index(drop=True)
    assert len(f0) == FOLD0_ROWS and f0.prompt_id.nunique() == len(FOLD0_PROMPTS), (len(f0), f0.prompt_id.nunique())
    groups = pd.factorize(f0.prompt_id, sort=True)[0]
    sys.path.insert(0, os.getcwd())
    import gsq_stage
    probs = gsq_stage.run(assets, f0.id.astype(str).tolist(), f0.text.tolist(), groups, '/kaggle/temp/gsqf0', LABELS,
                          lambda *a: print(*a, flush=True), 3 * 3600)
    y = f0.model.map({{l: i for i, l in enumerate(LABELS)}}).to_numpy()
    pred = probs.argmax(1)
    ba = float(np.mean([(pred[y == k] == k).mean() for k in range(18) if (y == k).any()]))
    np.savez('/kaggle/working/gsq_fold0.npz', ids=f0.id.astype(str).values.astype('U'), y=y, logits=np.log(np.clip(probs, 1e-12, 1)),
             labels=np.asarray(LABELS, dtype='U'), prompt_id=f0.prompt_id.values.astype('U'))
    Path('/kaggle/working/gsqf0.json').write_text(json.dumps(dict(rows=len(f0), ba=round(ba, 4), hours=round((time.time() - T_NB) / 3600, 3),
                                                                 in_sample=True, assets=str(assets))))
    print(f'== GSQF0 DONE BA={{ba:.4f}} rows={{len(f0)}} h={{(time.time() - T_NB) / 3600:.3f}} ==', flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
    print(f'== GSQF0 FAIL {{e!r}} ==', flush=True)
'''


def main():
    av = json.loads(AV.read_text())
    cells = []
    for i, name in CELLS:
        src = "".join(av["cells"][i]["source"])
        assert src.startswith(f"%%writefile {name}\n"), (i, src[:60])
        cells.append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=src))
    s1 = json.loads((ROOT / "analysis_v20/T_train_path/kernel_s1/ntl-v20-t-s1.ipynb").read_text())
    line = next(l for l in "".join(s1["cells"][3]["source"]).splitlines() if l.startswith("CONFIG = "))
    cfg = ast.literal_eval(line[len("CONFIG = "):])
    labels = sorted(["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "gemini-3.1-pro-preview",
                     "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna",
                     "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "kimi-k3", "qwen3.8-max"])
    run = RUN.format(prompts=cfg["fold0_prompts"], rows=cfg["fold0_rows"], labels=labels)
    compile(run, "run", "exec")
    md = ("# v20-H1: A's GSQ-27B slot on K2's fold-0 rows (23 prompts, 414 rows)\n\nOurs (private). The six GSQ cells are copied byte for byte "
          "from lightningv08's public notebook (via our Av20c copy); assets: lightningv08/ntl-olmo2-native24-final-inference-assets. "
          "GSQ was trained on all official rows, so this is an in-sample score.\n")
    nb = dict(nbformat=4, nbformat_minor=5,
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python")),
              cells=[dict(cell_type="markdown", metadata={}, source=md)] + cells
              + [dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=run)])
    kdir = HERE / "kernel_gsqf0"
    kdir.mkdir(exist_ok=True)
    (kdir / f"{SLUG}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    meta = dict(id=f"blkbeansoymilk/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb", language="python", kernel_type="notebook",
                is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False, keywords=[],
                dataset_sources=["lightningv08/ntl-olmo2-native24-final-inference-assets"], kernel_sources=[],
                competition_sources=["name-that-llm"], model_sources=[], machine_shape="NvidiaTeslaT4")
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    r = dict(requester_name="T1 v20-H1", requester_dispatch="ctx_2d6afaa7bf8f", kind="kaggle_kernel",
             title=f"v20-H1 GSQ fold0({SLUG}): A의 GSQ-27B 칸을 K2 fold0 23프롬프트 414행에 채점(학습 안 점수, R47 비교용), GPU ≤ 0.3h(추정). K2 P0 결과 뒤 S1 결정 때만",
             job_id="v20_h1_gsqf0", kernel_dir=str(kdir.relative_to(ROOT)), download_dir="out/v20/H1/gsqf0_out",
             outputs=["out/v20/H1/gsqf0_out/gsq_fold0.npz"], done_marker="== GSQF0 DONE", fail_marker="GSQF0 FAIL", timeout_h=2.0)
    (HERE / "req").mkdir(exist_ok=True)
    (HERE / "req/gsqf0.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("built", kdir)


if __name__ == "__main__":
    main()
