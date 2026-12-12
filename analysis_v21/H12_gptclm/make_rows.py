"""v21-H12 · H13 학습 행 만들기 (CPU).

    nice -n 10 .venv/bin/python analysis_v21/H12_gptclm/make_rows.py h12   # adisak GPT 넷 완전 패널: dev 200 + train 4,000 묶음
    nice -n 10 .venv/bin/python analysis_v21/H12_gptclm/make_rows.py h13   # gpt-5.5 · kimi-k3 짝: adisak + pool 판 20, dev 150 + train 5,000 묶음

출력 parquet 열: text · model · split(train/dev) · cands('|' 클래스) · group · src. 대회 train 글은 넣지 않음.
거름: 묶음 안 어느 글이든 train 2,699글과 TF-IDF(단어 1–2gram) cos ≥ 0.3이면 그 묶음을 뺌(sanpier 규칙의 글 cos 쪽).
pool은 flag_kb_proxy_after_ruling · max_cos_train ≥ 0.3 · max_sim_train_prompt ≥ 0.3 행을 먼저 뺌.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
GPT4 = ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra']
PAIR = ['gpt-5.5', 'kimi-k3']


def full_groups(df, keys, ms, src):
    q = df[df.model.isin(ms)].drop_duplicates(keys + ['model'])            # 묶음 안 클래스당 한 글
    n = q.groupby(keys).model.transform('nunique'); q = q[n == len(ms)].copy()
    q['group'] = src + '::' + q[keys].astype(str).agg('::'.join, axis=1); q['src'] = src
    return q[['text', 'model', 'group', 'src']]


def cos_filter(q, log):
    tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv').text.fillna('').astype(str)
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit(pd.concat([tr, q.text]))
    A, B = v.transform(q.text), v.transform(tr)
    mx = np.zeros(len(q))
    for s in range(0, len(q), 2000):
        mx[s:s + 2000] = (A[s:s + 2000] @ B.T).max(1).toarray().ravel()
    bad = set(q.group.values[mx >= 0.3]); log['cos_ge_0.3_texts'] = int((mx >= 0.3).sum()); log['groups_dropped'] = len(bad)
    log['cos_max_p99'] = round(float(np.percentile(mx, 99)), 4)
    return q[~q.group.isin(bad)]


def main(which):
    log = {'which': which}
    ad = pd.read_parquet(ROOT / 'out/v20/H18/ds/rows_h18_adisak.parquet', columns=['text', 'model', 'prompt_group'])
    if which == 'h12':
        ms, n_dev, n_tr = GPT4, 200, 4000
        q = full_groups(ad, ['prompt_group'], ms, 'adisak')
        out = ROOT / 'out/v21/H12/ds/rows_gpt4.parquet'
    else:
        ms, n_dev, n_tr = PAIR, 150, 5000
        pool = pd.read_parquet(ROOT / 'data/aug_pairs/open_pool_20261130/ntl_open_pool.parquet',
                               columns=['text', 'model', 'prompt_group', 'source_dataset', 'flag_kb_proxy_after_ruling', 'max_cos_train', 'max_sim_train_prompt'])
        pool = pool[(~pool.flag_kb_proxy_after_ruling.fillna(False).astype(bool)) & (pool.max_cos_train.fillna(0) < 0.3) & (pool.max_sim_train_prompt.fillna(0) < 0.3)]
        q = pd.concat([full_groups(ad, ['prompt_group'], ms, 'adisak'), full_groups(pool, ['source_dataset', 'prompt_group'], ms, 'pool20')])
        out = ROOT / 'out/v21/H13/ds/rows_pair.parquet'
    q['text'] = q.text.fillna('').astype(str)
    log['groups_full'] = int(q.group.nunique()); log['groups_by_src'] = q.drop_duplicates('group').src.value_counts().to_dict()
    q = cos_filter(q, log)
    G = np.array(sorted(q.group.unique())); np.random.RandomState(0).shuffle(G)
    dev, trn = set(G[:n_dev]), set(G[n_dev:n_dev + n_tr])
    q = q[q.group.isin(dev | trn)].copy(); q['split'] = np.where(q.group.isin(dev), 'dev', 'train'); q['cands'] = '|'.join(ms)
    q = q.sort_values(['split', 'group', 'model']).reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True); q.to_parquet(out, index=False)
    log.update(rows=len(q), per_split=q.split.value_counts().to_dict(), per_class_train=q[q.split == 'train'].model.value_counts().to_dict(),
               train_groups_by_src=q[q.split == 'train'].drop_duplicates('group').src.value_counts().to_dict(),
               sha256=hashlib.sha256(out.read_bytes()).hexdigest(), out=str(out.relative_to(ROOT)))
    print(json.dumps(log, indent=1)); (Path(__file__).parent.parent / ('H12_gptclm' if which == 'h12' else 'H13_kimipair') / 'logs' / f'rows_{which}.json').write_text(json.dumps(log, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
