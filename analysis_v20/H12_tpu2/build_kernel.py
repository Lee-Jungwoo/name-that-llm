"""v20-H12: src/*.py -> Kaggle TPU notebook kernel_tpu2/ (cl6 꼴: %%writefile cl6_load.py, ntl_tpu.py, ntl_dp.py + 큐 셀 3개).
    python3 analysis_v20/H12_tpu2/build_kernel.py [--slug ntl-v20-h12-tpu2] [--time-limit-h 8.3]
"""
import argparse, hashlib, json
from pathlib import Path
H = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument('--slug', default='ntl-v20-h12-tpu2'); ap.add_argument('--time-limit-h', type=float, default=8.3); a = ap.parse_args()
src = lambda f: (H / 'src' / f).read_text()
prep = src('main_prep.py').replace("TIME_LIMIT_H = float(ENV('H12_TIME_LIMIT_H', '8.3'))", "TIME_LIMIT_H = float(ENV('H12_TIME_LIMIT_H', '%s'))" % a.time_limit_h)
assert ("'%s'))" % a.time_limit_h) in prep
md = ("# v20-H12 TPU2 (ours): q8v5 + ll8v5 cells from the base, stage 1 once (8-chip data parallel) on all usable Open Pool v20 rows, B0 folds\n"
      "Code: aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public (apache-2.0, 12-08 version; LoRA24 parts from elevenp1gff/name-that-llm-research, MIT), "
      "changed per analysis_v20/H12_tpu2/design.md (stage 1 data parallel: ntl_dp.py). Bases: Qwen3-8B-Base (Apache 2.0), Llama-3.1-8B (Llama 3.1 Community License). "
      "Pool: Open Pool v20 (CC BY-SA 4.0), 155,836 rows.\n"
      "Runs: q8v5 -> ll8v5 (if >= 3 h left) -> q8v5e2 (q8v5 stage 1 continued, if >= 1.5 h left); per run stage 2 jobs f0..f4 (B0) + full, one chip each. "
      "Output: ntl_h12_tpu/<run>/ (s1 npz, job npz, oof.npz), logs; ntl_h12_weights/<run>/<A name>_f0..f4, <A name> (A l24 format).")
cell = lambda t, s: dict(cell_type=t, metadata={}, source=s.splitlines(True), **({'outputs': [], 'execution_count': None} if t == 'code' else {}))
cells = [cell('markdown', md), cell('code', '%%writefile cl6_load.py\n' + src('cl6_load.py')), cell('code', '%%writefile ntl_tpu.py\n' + src('ntl_tpu.py')),
         cell('code', '%%writefile ntl_dp.py\n' + src('ntl_dp.py')), cell('code', prep), cell('code', src('main_queue.py')), cell('code', src('main_results.py'))]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
d = H / 'kernel_tpu2'; d.mkdir(exist_ok=True)
for f in d.glob('*.ipynb'): f.unlink()
nbp = d / (a.slug + '.ipynb'); json.dump(nb, open(nbp, 'w'), indent=1)
meta = {"id": "blkbeansoymilk/" + a.slug, "title": a.slug, "code_file": a.slug + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_tpu": True, "enable_internet": True, "keywords": [], "dataset_sources": ["blkbeansoymilk/ntl-v20h12-data"],
        "kernel_sources": [], "competition_sources": ["name-that-llm"],
        "model_sources": ["qwen-lm/qwen-3/Transformers/8b-base/1", "alexchilton/llama-3-1-8b-base/Transformers/default/1"], "machine_shape": "TpuV5E8"}
json.dump(meta, open(d / 'kernel-metadata.json', 'w'), indent=2)
print(nbp, 'sha256', hashlib.sha256(nbp.read_bytes()).hexdigest()[:16], '| time limit', a.time_limit_h)
