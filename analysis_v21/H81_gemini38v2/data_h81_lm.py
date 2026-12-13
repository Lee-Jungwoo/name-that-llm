"""v21-H81 R3f-05 second scale panel (judge only, never trained): lechmazur/writing stories_wc gemini-3.7-flash-high
(commit f52b0a948b, 2026-08-14, before 3.8 existed) and gemini-3.8-flash-high (commit e512dc2e4a, 09-27), same 400 prompts.
Chunks from R3 6th round parse_lm.py (sentence-bounded ~110 words, [n] word-count marks removed, 30..300 words).
Kept: the first 3 chunks of every story (story score = mean of its chunks; GPU time ~3 min per scoring pass on the 3060).
Overlap: exact normalised text / first-25-word key vs train+test and vs h77 training rows -> drop. No LICENSE in the repos
-> internal judge use only, never in a clean (R77/H52) version.
  .venv/bin/python -I -W ignore analysis_v21/H81_gemini38v2/data_h81_lm.py out/v21/H81/raw/lm_gemini.parquet -> out/v21/H81/data/h81_lm.parquet
"""
import hashlib, re, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / 'out/v21/H81/data'; OUT.mkdir(parents=True, exist_ok=True)
norm = lambda t: re.sub(r'\s+', ' ', str(t)).strip().lower(); key25 = lambda t: ' '.join(norm(t).split()[:25])
d = pd.read_parquet(sys.argv[1]); d = d[d.src == 'lm_writing'].copy()
print('sha256 lm_gemini', hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()[:16], 'writing rows', len(d))
d['k'] = d.groupby(['label', 'group']).cumcount(); d = d[d.k < 3]
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); te = pd.read_csv(ROOT / 'data/name-that-llm/test.csv')
h = pd.read_parquet(ROOT / 'out/v21/H77/data/h77_train.parquet')
cn = set(pd.concat([tr.text, te.text, h.text]).map(norm)); ck = set(pd.concat([tr.text, te.text, h.text]).map(key25))
ex = d.text.map(norm).isin(cn); kk = d.text.map(key25).isin(ck); print('overlap exact', int(ex.sum()), 'key25', int(kk.sum()))
d = d[~ex & ~kk]
L = pd.DataFrame(dict(id=['lm_%05d' % i for i in range(len(d))], text=d.text.values, y=(d.label == 'gemini-3.8-flash').astype(int).values,
                      group=(d.label.str[7:10] + ':' + d.group).values, src='lechmazur/writing'))
L.to_parquet(OUT / 'h81_lm.parquet', index=False)
print('rows', len(L), 'stories', L.group.nunique(), dict(L.y.value_counts()), 'sha256', hashlib.sha256((OUT / 'h81_lm.parquet').read_bytes()).hexdigest())
