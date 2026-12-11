"""v20-H18 A 꼴 fp16 확인 커널(design 9ce1e92 4장 주 입력, R61): H16 빌드된 astyle 노트북(kernel_astyle/ntl-v20-h16-astyle.ipynb, sha256 2fd6fdae…, 빌드 23681b8)
바이트에서 머리 주석 · runs(q8v5만) · slug · 입력 커널만 바꿈. astyle 몸통(A 셀 23 l24_predict 옮김)은 바이트 그대로. push 없음(S1, TPU COMPLETE 뒤).
    python3 analysis_v20/H18_newdata/build_astyle.py
"""
import hashlib, json
from pathlib import Path
H = Path(__file__).resolve().parent; H16 = H.parent / 'H16_tpuws'
SRC = H16 / 'kernel_astyle/ntl-v20-h16-astyle.ipynb'; SRC_SHA = '2fd6fdae74c1aa4b49b1cfe91758ded2597be14ca23e0219eb997a13a4f082fb'
SLUG = 'blkbeansoymilk/ntl-v20-h18-astyle'; TPU_SLUG = 'blkbeansoymilk/ntl-v20-h18-tpunew'
raw = SRC.read_bytes(); assert hashlib.sha256(raw).hexdigest() == SRC_SHA
nb = json.loads(raw); c0 = ''.join(nb['cells'][0]['source']); c3 = ''.join(nb['cells'][3]['source'])
def sub(s, old, new):
    assert s.count(old) == 1, old; return s.replace(old, new)
c0 = sub(c0, '# v20-H16 (ours): A-style fp16 OOF of the TPU warm-start adapters (ntl-v20-h16-tpuws output), design analysis_v20/H16_tpuws/design.md 6.',
         '# v20-H18 (ours): A-style fp16 OOF of the TPU warm-start adapters on new data (ntl-v20-h18-tpunew output), design analysis_v20/H18_newdata/design.md 4; code = v20-H16 astyle.')
c3 = sub(c3, "'--runs', 'q8v5,ll8v5,q14v5,q8v5x2,ll8v5x2,q14v5x2'", "'--runs', 'q8v5'")
nb['cells'][0]['source'] = c0.splitlines(True); nb['cells'][3]['source'] = c3.splitlines(True)
K = H / 'kernel_astyle'; K.mkdir(exist_ok=True); name = SLUG.split('/')[1]
for f in K.glob('*.ipynb'): f.unlink()
(K / f'{name}.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
meta = json.loads((H16 / 'kernel_astyle/kernel-metadata.json').read_text())
assert meta['kernel_sources'] == ['blkbeansoymilk/ntl-v20-h16-tpuws']
meta.update(id=SLUG, title=name, code_file=f'{name}.ipynb', kernel_sources=[TPU_SLUG])
(K / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
same = [i for i in range(len(nb['cells'])) if nb['cells'][i]['source'] == json.loads(raw)['cells'][i]['source']]
print('kernel_astyle', hashlib.sha256((K / f'{name}.ipynb').read_bytes()).hexdigest()[:16], '| cells byte-identical to H16:', same, '| kernel_sources', meta['kernel_sources'])
