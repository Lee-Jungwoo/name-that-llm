"""v20-H13: src/*.py -> Kaggle TPU notebook kernel_tpu3/ (cl6 꼴: %%writefile cl6_load.py, ntl_spmd.py + 큐 셀 3개).
    python3 analysis_v20/H13_tpu3/build_kernel.py [--slug ntl-v20-h13-tpu3] [--time-limit-h 8.3]
"""
import argparse, hashlib, json
from pathlib import Path
H = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument('--slug', default='ntl-v20-h13-tpu3'); ap.add_argument('--time-limit-h', type=float, default=8.3); a = ap.parse_args()
src = lambda f: (H / 'src' / f).read_text()
prep = src('main_prep.py').replace("TIME_LIMIT_H = float(ENV('H12_TIME_LIMIT_H', '8.3'))", "TIME_LIMIT_H = float(ENV('H12_TIME_LIMIT_H', '%s'))" % a.time_limit_h)
assert ("'%s'))" % a.time_limit_h) in prep
md = ("# v20-H13 TPU3 (ours): the q14v5 cell (Qwen3-14B-Base, first 24 of 40 layers) from the base, split over 2 chips with torch_xla SPMD (mesh 4 data x 2 model), "
      "stage 1 once on all usable Open Pool v20 rows (155,836), B0 folds\n"
      "Code: aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public (apache-2.0, 12-08 version; LoRA24 parts from elevenp1gff/name-that-llm-research, MIT), "
      "changed per analysis_v20/H12_tpu2 and analysis_v20/H13_tpu3/design.md (ntl_spmd.py). Base: Qwen3-14B-Base (Apache 2.0, Kaggle qwen-lm/qwen-3/Transformers/14b-base/1). "
      "Pool: Open Pool v20 (crtproduction, CC BY-SA 4.0).\n"
      "Runs: q14v5 -> q14v5e2 (q14v5 stage 1 continued, if >= 2 h left); per run stage 1 + stage-2 jobs f0..f4 (B0) + full, one after the other on all chips. "
      "Output: ntl_h13_tpu/<run>/ (s1 npz, job npz, oof.npz), logs; ntl_h13_weights/<run>/<A name>_f0..f4, <A name> (A l24 format; A's q14v5 line keep 27).")
cell = lambda t, s: dict(cell_type=t, metadata={}, source=s.splitlines(True), **({'outputs': [], 'execution_count': None} if t == 'code' else {}))
cells = [cell('markdown', md), cell('code', '%%writefile cl6_load.py\n' + src('cl6_load.py')), cell('code', '%%writefile ntl_spmd.py\n' + src('ntl_spmd.py')),
         cell('code', prep), cell('code', src('main_queue.py')), cell('code', src('main_results.py'))]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
d = H / 'kernel_tpu3'; d.mkdir(exist_ok=True)
for f in d.glob('*.ipynb'): f.unlink()
nbp = d / (a.slug + '.ipynb'); json.dump(nb, open(nbp, 'w'), indent=1)
meta = {"id": "blkbeansoymilk/" + a.slug, "title": a.slug, "code_file": a.slug + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_tpu": True, "enable_internet": True, "keywords": [], "dataset_sources": ["blkbeansoymilk/ntl-v20h12-data"],
        "kernel_sources": [], "competition_sources": ["name-that-llm"],
        "model_sources": ["qwen-lm/qwen-3/Transformers/14b-base/1"], "machine_shape": "TpuV5E8"}
json.dump(meta, open(d / 'kernel-metadata.json', 'w'), indent=2)
print(nbp, 'sha256', hashlib.sha256(nbp.read_bytes()).hexdigest()[:16], '| time limit', a.time_limit_h)
