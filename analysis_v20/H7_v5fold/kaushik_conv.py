"""참고 대조(design '미리 정한 대조'): kaushik oof_dump_<reader>.npz(lp 5×2699×18) → judge.py 입력 꼴(done 모두 True, 쿼터 = 우리와 같은 순열)."""
import sys
import numpy as np, pandas as pd
src, dst = sys.argv[1], sys.argv[2]
LABELS = ['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','gemini-3.1-pro-preview','gemini-3.6-flash',
 'gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash','gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max']
d = np.load(src, allow_pickle=False)
assert list(d['labels']) == LABELS and int(d['folds_done']) == 5
tr = pd.read_csv('data/name-that-llm/train.csv')
assert (d['ids'] == tr.id.astype(str).values).all()
y = tr.model.map({l: i for i, l in enumerate(LABELS)}).values
N = len(y); perm = np.random.RandomState(0).permutation(N); q = np.empty(N, np.int64)
for i, r in enumerate(np.array_split(perm, 4)): q[r] = i
np.savez(dst, ids=d['ids'], y=y, prompt_id=tr.prompt_id.astype(str).values, lp=d['lp'], quarter=q, done=np.ones((5, 4), bool))
print('ok', dst)
