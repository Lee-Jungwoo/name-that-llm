"""v20-H16: src/*.py -> Kaggle TPU notebook kernel_tpuws/ (%%writefile cl6_load.py, ntl_ws.py + prep / queue / results cells). push 없음(S1, R59).
    python3 analysis_v20/H16_tpuws/build_kernel.py [--slug ntl-v20-h16-tpuws] [--time-limit-h 8.3] [--k0 q8v5=0.999,0.98 ...]
--k0: design 3.2 bf16 여유(K0류) — 실가중치 CPU 점검 (r) 뒤에만, 커밋에 적고 바꿈. 기본은 design 값(0.999, 0.98).
"""
import argparse, hashlib, json
from pathlib import Path
H = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument('--slug', default='ntl-v20-h16-tpuws'); ap.add_argument('--time-limit-h', type=float, default=8.3)
ap.add_argument('--k0', nargs='*', default=[]); ap.add_argument('--runs', default='')
a = ap.parse_args()
src = lambda f: (H / 'src' / f).read_text()
prep = src('main_prep.py')
old = "TIME_LIMIT_H = float(ENV('H12_TIME_LIMIT_H', '8.3'))"; assert old in prep
prep = prep.replace(old, "TIME_LIMIT_H = float(ENV('H12_TIME_LIMIT_H', '%s'))" % a.time_limit_h)
envs = []
for kv in a.k0:
    cell, v = kv.split('='); c_, g_ = (float(x) for x in v.split(',')); assert cell in ('q8v5', 'll8v5', 'q14v5') and 0.995 <= c_ <= 0.999 and 0.90 <= g_ <= 0.98, kv   # design 3.2 floor
    envs.append("os.environ['H16_K0_%s'] = '%s,%s'" % (cell, c_, g_))
if a.runs: envs.append("os.environ['H16_RUNS'] = '%s'" % a.runs)
if envs: prep = prep.replace("ENV = os.environ.get\n", "\n".join(envs) + "   # baked at build (design 3.2 / 5)\nENV = os.environ.get\n", 1)
md = ("# v20-H16 TPU warm start (ours): A's L24 cells q8v5 / ll8v5 / q14v5, fold adapters f0..f4 (B0) + full, from the public v5 adapters\n"
      "Recipe = v20-H10 #4: public <cell>_fk -> extra rows (5,004, Open Pool v20) x 1 -> competition rows of B0 folds != k x 1; then the same with the extra rows x 2. "
      "A K0 gate per job (before any update, vs the public honest B0 OOF). 8B cells: one process per chip; q14v5: SPMD mesh 4 data x 2 model.\n"
      "Inputs: public adapters dhruvtibarewal/nlm-l24-adapters-v5 (MIT, 10-25 version); bases Qwen3-8B-Base / Qwen3-14B-Base (Apache 2.0), "
      "Llama 3.1 8B base (alexchilton/llama-3-1-8b-base, Llama 3.1 Community License); extra rows Open Pool v20 (crtproduction, CC BY-SA 4.0); "
      "public OOF bank (amanatar, CC BY-SA 4.0). Code base: aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public (apache-2.0) via v20-H11..H13.\n"
      "Output: ntl_h16_tpu/<run>/ (job json/npz, k0 json, oof.npz), logs; ntl_h16_weights/<run>/<cell>_f0..f4, <cell> (the public file set, A reads it as is).")
cell = lambda t, s: dict(cell_type=t, metadata={}, source=s.splitlines(True), **({'outputs': [], 'execution_count': None} if t == 'code' else {}))
cells = [cell('markdown', md), cell('code', '%%writefile cl6_load.py\n' + src('cl6_load.py')), cell('code', '%%writefile ntl_ws.py\n' + src('ntl_ws.py')),
         cell('code', prep), cell('code', src('main_queue.py')), cell('code', src('main_results.py'))]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
d = H / 'kernel_tpuws'; d.mkdir(exist_ok=True)
for f in d.glob('*.ipynb'): f.unlink()
nbp = d / (a.slug + '.ipynb'); json.dump(nb, open(nbp, 'w'), indent=1)
meta = {"id": "blkbeansoymilk/" + a.slug, "title": a.slug, "code_file": a.slug + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_tpu": True, "enable_internet": True, "keywords": [],
        "dataset_sources": ["blkbeansoymilk/ntl-v20h16-data", "dhruvtibarewal/nlm-l24-adapters-v5"], "kernel_sources": [], "competition_sources": ["name-that-llm"],
        "model_sources": ["qwen-lm/qwen-3/Transformers/8b-base/1", "alexchilton/llama-3-1-8b-base/Transformers/default/1", "qwen-lm/qwen-3/Transformers/14b-base/1"],
        "machine_shape": "TpuV5E8"}
json.dump(meta, open(d / 'kernel-metadata.json', 'w'), indent=2)
# the model / adapter inputs must be A's own (Av20c kernel-metadata): same bytes as the inference notebook
am = json.loads((H.parents[1] / 'analysis_v19/H3_pool20/kernel_Av20c/kernel-metadata.json').read_text())
assert set(meta['model_sources']) <= set(am['model_sources']) and 'dhruvtibarewal/nlm-l24-adapters-v5' in am['dataset_sources']
for c in cells[1:3]: compile(''.join(c['source']).split('\n', 1)[1], 'cell', 'exec')
compile(''.join(cells[3]['source']) + ''.join(cells[4]['source']) + ''.join(cells[5]['source']), 'main', 'exec')
print(nbp, 'sha256', hashlib.sha256(nbp.read_bytes()).hexdigest()[:16], '| time limit', a.time_limit_h, '| baked', envs)
