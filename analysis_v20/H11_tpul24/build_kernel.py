"""v20-H11: src/*.py -> Kaggle TPU notebook kernel_tpul24/ (cl6 꼴: %%writefile cl6_load.py, ntl_tpu.py + 큐 셀 3개).
    python3 analysis_v20/H11_tpul24/build_kernel.py [--slug ntl-v20-h11-tpul24] [--time-limit-h 8.3]
"""
import argparse, hashlib, json, os
from pathlib import Path
H = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument('--slug', default='ntl-v20-h11-tpul24'); ap.add_argument('--time-limit-h', type=float, default=8.3); a = ap.parse_args()
src = lambda f: (H / 'src' / f).read_text()
prep = src('main_prep.py').replace("TIME_LIMIT_H = float(ENV('H11_TIME_LIMIT_H', '8.3'))", "TIME_LIMIT_H = float(ENV('H11_TIME_LIMIT_H', '%s'))" % a.time_limit_h)
assert ("'%s'))" % a.time_limit_h) in prep
md = ("# v20-H11 (ours): Qwen3-8B-Base first 24 layers, LoRA r16 on every layer, q8v5 format, B0 folds, TPU v5e-8\n"
      "Code: aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public (apache-2.0, 12-08 version; LoRA24 parts from elevenp1gff/name-that-llm-research, MIT), "
      "knobs changed per analysis_v20/H11_tpul24/design.md. Base Qwen3-8B-Base (Apache 2.0). Pool: Open Pool v20 unseen rows (CC BY-SA 4.0).\n"
      "Jobs f0..f4 (B0 folds) + full, one chip each. Output: ntl_h11_tpu/ (job npz, oof.npz, logs), ntl_h11_weights/qwen3_8b/q8v5_f0..f4, q8v5 (A l24 format).")
cell = lambda t, s: dict(cell_type=t, metadata={}, source=s.splitlines(True), **({'outputs': [], 'execution_count': None} if t == 'code' else {}))
cells = [cell('markdown', md), cell('code', '%%writefile cl6_load.py\n' + src('cl6_load.py')), cell('code', '%%writefile ntl_tpu.py\n' + src('ntl_tpu.py')),
         cell('code', prep), cell('code', src('main_queue.py')), cell('code', src('main_results.py'))]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
d = H / 'kernel_tpul24'; d.mkdir(exist_ok=True)
for f in d.glob('*.ipynb'): f.unlink()
nbp = d / (a.slug + '.ipynb'); json.dump(nb, open(nbp, 'w'), indent=1)
meta = {"id": "blkbeansoymilk/" + a.slug, "title": a.slug, "code_file": a.slug + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_tpu": True, "enable_internet": True, "keywords": [], "dataset_sources": ["blkbeansoymilk/ntl-v20h11-data"],
        "kernel_sources": [], "competition_sources": ["name-that-llm"], "model_sources": ["qwen-lm/qwen-3/Transformers/8b-base/1"], "machine_shape": "TpuV5E8"}
json.dump(meta, open(d / 'kernel-metadata.json', 'w'), indent=2)
print(nbp, 'sha256', hashlib.sha256(nbp.read_bytes()).hexdigest()[:16], '| time limit', a.time_limit_h)
