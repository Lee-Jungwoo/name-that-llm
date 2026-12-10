"""v20-H2 P0 추가 행: Open Pool 판 20 중 native 외부 풀(nlm_pool_v2)·L24 풀(nlm_pool_v5)·train에 없는 행을
closest-first(`max_sim_train_prompt` 높은 순, R52)로 라벨마다 같은 수. `flag_kb_proxy` 행은 뺌(뺀 대조 없이 섞지 않음).
판 22·ystsuji 행 없음(판 20 고정). CPU 1분.

    .venv/bin/python analysis_v20/H2_cellretrain/rows_nq8.py --per-label 278
출력: out/v20/H2/rows_nq8_p0.parquet (text, model, prompt_group, source_dataset, max_sim_train_prompt, key)
"""
import argparse
from pathlib import Path

import pandas as pd

from pool_overlap import ROOT, key


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--per-label', type=int, default=278)
    p.add_argument('--out', default=str(ROOT / 'out/v20/H2/rows_nq8_p0.parquet'))
    a = p.parse_args()
    p20 = pd.read_parquet(ROOT / 'out/v20/T/pool20/ntl_open_pool.parquet',
                          columns=['text', 'model', 'prompt_group', 'source_dataset', 'max_sim_train_prompt', 'flag_kb_proxy',
                                   'flag_train_prompt_regen'])
    assert len(p20) == 245586
    seen = set(pd.read_parquet(ROOT / 'data/nlm-matched-clean/nlm_pool_v5.parquet').text.map(key))
    seen |= set(pd.read_parquet(ROOT / 'data/nlm-matched-clean/nlm_pool_v2.parquet').text.map(key))
    seen |= set(pd.read_csv(ROOT / 'data/name-that-llm/train.csv').text.map(key))
    p20['key'] = p20.text.map(key)
    cand = p20[~p20.key.isin(seen) & ~p20.flag_kb_proxy.astype(bool) & ~p20.flag_train_prompt_regen.astype(bool)]
    cand = cand.drop_duplicates('key')
    assert not cand.source_dataset.astype(str).str.contains('ystsuji').any()
    print('candidates', len(cand), 'per label min', cand.model.value_counts().min())
    pick = (cand.sort_values(['model', 'max_sim_train_prompt'], ascending=[True, False])
            .groupby('model', group_keys=False).head(a.per_label))
    assert pick.model.nunique() == 18 and pick.model.value_counts().min() == a.per_label, pick.model.value_counts().to_dict()
    pick['prompt_group'] = pick.prompt_group.fillna('').astype(str)
    pick.loc[pick.prompt_group == '', 'prompt_group'] = 'solo:' + pick.key
    pick = pick.drop(columns=['flag_kb_proxy', 'flag_train_prompt_regen']).reset_index(drop=True)
    pick.to_parquet(a.out)
    g = pick.prompt_group.value_counts()
    print(f'saved {a.out}: {len(pick)} rows, {pick.model.nunique()} labels x {a.per_label}, prompt groups {len(g)} '
          f'(size >= 2: {int((g >= 2).sum())} groups / {int(g[g >= 2].sum())} rows), max_sim median {pick.max_sim_train_prompt.median():.3f} '
          f'min {pick.max_sim_train_prompt.min():.3f}')
    print('sources:', pick.source_dataset.value_counts().head(10).to_dict())


if __name__ == '__main__':
    main()
