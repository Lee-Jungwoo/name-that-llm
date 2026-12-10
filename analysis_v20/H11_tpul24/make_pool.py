"""v20-H11 stage 1 풀: Open Pool 판 20 중 nlm_pool_v2·v5·train·test와 글 키가 안 겹치는 행(v20-H2 rows_nq8.py 규칙),
flag_kb_proxy·flag_train_prompt_regen 뺌, 키 중복 뺌, 클래스마다 closest-first(max_sim_train_prompt 높은 순) 앞 PER_CLASS행.
+ fold_B0.csv 복사. 출력 폴더는 비공개 데이터셋 blkbeansoymilk/ntl-v20h11-data로 올림(upload_data.sh). CPU 1분.

    .venv/bin/python -I analysis_v20/H11_tpul24/make_pool.py --per-class 10000
"""
import argparse, hashlib, shutil, sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H2_cellretrain'))
from pool_overlap import key  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--per-class', type=int, default=10000)
    p.add_argument('--pool', default=str(ROOT / 'out/v20/H11/dl/ntl_open_pool.parquet'))
    p.add_argument('--out', default=str(ROOT / 'out/v20/H11/ds'))
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print('pool sha256', hashlib.sha256(open(a.pool, 'rb').read()).hexdigest())
    p20 = pd.read_parquet(a.pool, columns=['text', 'model', 'prompt_group', 'source_dataset', 'max_sim_train_prompt',
                                           'flag_kb_proxy', 'flag_train_prompt_regen'])
    assert len(p20) == 245586
    tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); te = pd.read_csv(ROOT / 'data/name-that-llm/test.csv')
    seen = set(pd.read_parquet(ROOT / 'data/nlm-matched-clean/nlm_pool_v5.parquet').text.map(key))
    seen |= set(pd.read_parquet(ROOT / 'data/nlm-matched-clean/nlm_pool_v2.parquet').text.map(key))
    k_tr = set(tr.text.map(key)); k_te = set(te.text.map(key))
    seen |= k_tr | k_te
    p20['key'] = p20.text.map(key)
    cand = p20[~p20.key.isin(seen) & ~p20.flag_kb_proxy.astype(bool) & ~p20.flag_train_prompt_regen.astype(bool)]
    cand = cand[cand.text.astype(str).str.strip().str.len() > 0].drop_duplicates('key')
    assert not cand.source_dataset.astype(str).str.contains('ystsuji').any()
    assert set(cand.model) == set(tr.model), set(cand.model) ^ set(tr.model)
    print('candidates', len(cand))
    pick = (cand.sort_values(['model', 'max_sim_train_prompt', 'key'], ascending=[True, False, True])
            .groupby('model', group_keys=False).head(a.per_class))
    pick['prompt_group'] = pick.prompt_group.fillna('').astype(str).str.strip()
    pick.loc[pick.prompt_group.isin(['', 'nan', 'None']), 'prompt_group'] = 'solo:' + pick.key
    pick = pick[['text', 'model', 'prompt_group', 'source_dataset', 'max_sim_train_prompt', 'key']].reset_index(drop=True)
    # 점검: train·test 글 겹침 0 (키·완전 일치)
    assert not pick.key.isin(k_tr | k_te).any() and not pick.text.isin(set(tr.text) | set(te.text)).any()
    pick.to_parquet(out / 'pool_h11.parquet', index=False)
    fb = pd.read_csv(ROOT / 'out/v20/H7/judge/fold_B0.csv')
    assert len(fb) == 2699 and set(fb.id) == set(tr.id) and 'text' not in fb.columns
    shutil.copy(ROOT / 'out/v20/H7/judge/fold_B0.csv', out / 'fold_B0.csv')
    g = pick.prompt_group.value_counts()
    print(f'saved {out}/pool_h11.parquet: {len(pick)} rows | per class:\n{pick.model.value_counts().to_string()}')
    print(f'prompt groups {len(g)} | size>=2: {int((g >= 2).sum())} groups / {int(g[g >= 2].sum())} rows | '
          f'max_sim median {pick.max_sim_train_prompt.median():.3f} min {pick.max_sim_train_prompt.min():.3f}')
    print('sources:', pick.source_dataset.value_counts().head(8).to_dict())
    for f in ('pool_h11.parquet', 'fold_B0.csv'):
        print(f, 'sha256', hashlib.sha256(open(out / f, 'rb').read()).hexdigest())


if __name__ == '__main__':
    main()
