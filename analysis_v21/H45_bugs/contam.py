"""v21-H45 경보 2: olegzholobov 응답 corpus(로컬 short 보기)와 A · 우리 카드 자료의 글 키 겹침 (design 5797755 1.5).

    nice -n 10 .venv/bin/python -I analysis_v21/H45_bugs/contam.py > analysis_v21/H45_bugs/logs/contam.log
"""
import hashlib, json, time, unicodedata
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / 'out/v21/H45'; OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def key(t):   # v20-H17 scan.key와 같은 식
    return hashlib.sha256(" ".join(unicodedata.normalize("NFKC", str(t)).split()).casefold().encode()).hexdigest()


def log(*x):
    print(f'[{time.time() - T0:6.1f}s]', *x, flush=True)


w = pd.read_parquet(ROOT / 'data/response-corpus/external_short_wide.parquet')
o = w.melt(id_vars=['id', 'prompt'], var_name='model', value_name='text').dropna(subset=['text'])
OK = {key(t): m for t, m in zip(o.text, o.model)}
log('olegzholobov short 칸', len(o), '고유 키', len(OK))

SRC = [
    ('A 학습 · train.csv', 'data/name-that-llm/train.csv', 'text'),
    ('A 학습 · Open Pool 판 20 (blkbeansoymilk/ntl-open-pool-v20)', 'out/v20/T/pool20/ntl_open_pool.parquet', 'text'),
    ('A 학습 · nlm_matched_clean (dhruvtibarewal/nlm-matched-clean)', 'data/nlm-matched-clean/nlm_matched_clean.parquet', 'text'),
    ('H17 · H19 · H26 D0 · adisak', 'out/v20/H18/ds/rows_h18_adisak.parquet', 'text'),
    ('H26 D1 strict(adisak 외 8곳)', 'out/v20/H17/strict_new_rows.parquet', 'text'),
    ('H26 D2 · Open Pool 판 22', 'out/v20/T/pool22/ntl_open_pool.parquet', 'text'),
    ('H26 D5 · kaanefekeles', 'out/v21/H26/ext_kaanef/claude_generations.parquet', 'text'),
]
rows = []
for name, rel, col in SRC:
    p = ROOT / rel
    d = pd.read_parquet(p, columns=[col]) if p.suffix == '.parquet' else pd.read_csv(p, usecols=[col])
    ks = set(key(t) for t in d[col].fillna(''))
    hit = ks & set(OK)
    by = pd.Series([OK[k] for k in hit]).value_counts().to_dict() if hit else {}
    rows.append(dict(source=name, path=rel, rows=len(d), keys=len(ks), overlap_keys=len(hit), overlap_by_oleg_label=by))
    log(name, len(d), 'keys', len(ks), 'overlap', len(hit), by)
(OUT / 'contam.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1))
log('== H45 CONTAM DONE')
