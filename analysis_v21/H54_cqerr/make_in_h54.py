"""v21-H54 K2 · K4 행 목록: 무리 f의 참 라벨 행 ∪ Cq top1이 f인 행(무리 안 head 학습 · 적용 행).
  .venv/bin/python -I analysis_v21/H54_cqerr/make_in_h54.py → analysis_v21/H54_cqerr/rows/{rows_h54_gg.txt, rows_h54_ck.txt}(Colab in/은 여기서 링크)"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import cq_base  # noqa: E402
c = cq_base.load(); y, ids, L = c['y'], c['ids'], c['LABELS']; p = c['Cq'].argmax(1)
fam = np.array([l.split('-')[0] for l in L]); OUT = HERE / "rows"; OUT.mkdir(parents=True, exist_ok=True)
for nm, fs in (('gg', ('gemini', 'gpt')), ('ck', ('claude', 'glm', 'kimi', 'qwen3.8'))):
    m = np.isin(fam[y], fs) | np.isin(fam[p], fs); (OUT / f'rows_h54_{nm}.txt').write_text('\n'.join(ids[m]) + '\n')
    print(nm, fs, 'rows', int(m.sum()), 'true', int(np.isin(fam[y], fs).sum()))
