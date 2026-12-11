"""v20-H18: H16 src(analysis_v20/H16_tpuws/src/*.py, 빌드 23681b8 = S1 04:22 push 바이트의 src)를 읽어 문자열 바꿈만 하고 TPU 노트북 kernel_tpuws/를 짓는다.
H16 src는 복사 · 고치지 않음(design 9ce1e92 5장). 바뀌는 것: 추가 행 파일 · 데이터셋 이름, q8v5 est_h(G3), runs = q8v5(굽기), 머리 markdown, 결과 셀의 다음 커널 이름.
push 없음(R59 고침: S1이 H16 첫 결과 뒤).
    python3 analysis_v20/H18_newdata/build_kernel.py [--time-limit-h 8.3] [--rows rows_h18_adisak.parquet] [--stage DIR(CPU 시험용 src 사본만)]
"""
import argparse, difflib, hashlib, json
from pathlib import Path
H = Path(__file__).resolve().parent; H16 = H.parent / 'H16_tpuws'; ROOT = H.parents[1]
SLUG = 'ntl-v20-h18-tpunew'; DATA = 'blkbeansoymilk/ntl-v20h18-data'
ap = argparse.ArgumentParser(); ap.add_argument('--time-limit-h', type=float, default=8.3); ap.add_argument('--rows', default='rows_h18_adisak.parquet')
ap.add_argument('--est-h', type=float, default=0.0, help='0 = logs/g3_time.json est_h_bake'); ap.add_argument('--stage', default=''); a = ap.parse_args()
est = a.est_h or json.loads((H / 'logs/g3_time.json').read_text())['est_h_bake']
SRC_SHA = {'cl6_load.py': None, 'ntl_ws.py': None, 'main_prep.py': None, 'main_queue.py': None, 'main_results.py': None}
orig = {f: (H16 / 'src' / f).read_text() for f in SRC_SHA}

def sub(s, old, new):
    assert s.count(old) == 1, (old[:80], s.count(old)); return s.replace(old, new)

new = dict(orig)
p = new['main_prep.py']
p = sub(p, "EX = pd.read_parquet(one('rows_nq8_p0.parquet', 'blkbeansoymilk/ntl-v20h16-data'), columns=['text', 'model', 'prompt_group'])",
        "EX = pd.read_parquet(one('%s', '%s'), columns=['text', 'model', 'prompt_group'])   # v20-H18: new data (adisak, CC BY 4.0) instead of the 5,004 Open Pool v20 rows" % (a.rows, DATA))
p = sub(p, "dict(name='q8v5', cell='q8v5', model='qwen3_8b', a_name='q8v5', extra_epochs=1, mode='xla1', est_h=0.60),",
        "dict(name='q8v5', cell='q8v5', model='qwen3_8b', a_name='q8v5', extra_epochs=1, mode='xla1', est_h=%.2f),   # v20-H18 G3" % est)
p = sub(p, "TIME_LIMIT_H = float(ENV('H12_TIME_LIMIT_H', '8.3'))", "TIME_LIMIT_H = float(ENV('H12_TIME_LIMIT_H', '%s'))" % a.time_limit_h)
p = sub(p, "ENV = os.environ.get\n", "os.environ.setdefault('H16_RUNS', 'q8v5')   # v20-H18: the q8v5 cell only (baked)\nENV = os.environ.get\n")
new['main_prep.py'] = p
new['main_results.py'] = sub(new['main_results.py'], "next: kernel ntl-v20-h16-astyle", "next: kernel ntl-v20-h18-astyle")
diff = ''.join(''.join(difflib.unified_diff(orig[f].splitlines(True), new[f].splitlines(True), 'H16/src/' + f, 'H18/' + f)) for f in SRC_SHA)
(H / 'logs/src_diff.txt').write_text(diff)
if a.stage:   # CPU test: staged src/ (H16 cpu_test reads HERE/src)
    d = Path(a.stage) / 'src'; d.mkdir(parents=True, exist_ok=True)
    for f, s in new.items(): (d / f).write_text(s)
    print('staged', d); raise SystemExit
md = ("# v20-H18 TPU warm start on new data (ours): A's L24 cell q8v5, fold adapters f0..f4 (B0) + full, from the public v5 adapters\n"
      "Recipe = v20-H10 #4 / v20-H16 code: public q8v5_fk -> extra rows x 1 -> competition rows of B0 folds != k x 1. Only the extra rows differ from v20-H16: "
      "~109k passages of adisak/name-that-llm-generated-passages-18-models (CC BY 4.0, 2026-12-03 version; rows of the v20-H17 strict count, reroute-flagged rows removed) "
      "instead of 5,004 Open Pool v20 rows. A K0 gate per job (before any update, vs the public honest B0 OOF). One process per TPU chip.\n"
      "Inputs: public adapters dhruvtibarewal/nlm-l24-adapters-v5 (MIT, 10-25 version); base Qwen3-8B-Base (Apache 2.0); public OOF bank (amanatar, CC BY-SA 4.0) via our ntl-v20h16-data. "
      "Code base: aikhmelnytskyy/name-that-llm-cl6-llama3b-lora24-tpu-public (apache-2.0) via v20-H11..H16.\n"
      "Output: ntl_h16_tpu/q8v5/ (job json/npz, k0 json, oof.npz), logs; ntl_h16_weights/q8v5/q8v5_f0..f4, q8v5 (the public file set, A reads it as is).")
cell = lambda t, s: dict(cell_type=t, metadata={}, source=s.splitlines(True), **({'outputs': [], 'execution_count': None} if t == 'code' else {}))
cells = [cell('markdown', md), cell('code', '%%writefile cl6_load.py\n' + new['cl6_load.py']), cell('code', '%%writefile ntl_ws.py\n' + new['ntl_ws.py']),
         cell('code', new['main_prep.py']), cell('code', new['main_queue.py']), cell('code', new['main_results.py'])]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python')), nbformat=4, nbformat_minor=5)
d = H / 'kernel_tpuws'; d.mkdir(exist_ok=True)
for f in d.glob('*.ipynb'): f.unlink()
nbp = d / (SLUG + '.ipynb'); json.dump(nb, open(nbp, 'w'), indent=1)
meta = {"id": "blkbeansoymilk/" + SLUG, "title": SLUG, "code_file": SLUG + ".ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_tpu": True, "enable_internet": True, "keywords": [],
        "dataset_sources": ["blkbeansoymilk/ntl-v20h16-data", DATA, "dhruvtibarewal/nlm-l24-adapters-v5"], "kernel_sources": [], "competition_sources": ["name-that-llm"],
        "model_sources": ["qwen-lm/qwen-3/Transformers/8b-base/1"], "machine_shape": "TpuV5E8"}
json.dump(meta, open(d / 'kernel-metadata.json', 'w'), indent=2)
am = json.loads((ROOT / 'analysis_v19/H3_pool20/kernel_Av20c/kernel-metadata.json').read_text())
assert set(meta['model_sources']) <= set(am['model_sources']) and 'dhruvtibarewal/nlm-l24-adapters-v5' in am['dataset_sources']
for c in cells[1:3]: compile(''.join(c['source']).split('\n', 1)[1], 'cell', 'exec')
compile(''.join(cells[3]['source']) + ''.join(cells[4]['source']) + ''.join(cells[5]['source']), 'main', 'exec')
same = [f for f in SRC_SHA if new[f] == orig[f]]
print(nbp, 'sha256', hashlib.sha256(nbp.read_bytes()).hexdigest()[:16], '| time limit', a.time_limit_h, '| est_h q8v5', est, '| rows', a.rows,
      '| src byte-identical to H16:', same, '| diff lines', sum(1 for l in diff.splitlines() if l[:1] in '+-' and l[:3] not in ('+++', '---')))
