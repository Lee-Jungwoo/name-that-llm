"""v21-H38: v1_stage 예정 덮개 식(prefix_variant_stage.py 215-219 그대로)을 V1_COST 상수로 CPU에서 셈.
창 = 160캡 예정 덮개가 A 실측 계획 0.247이 되는 left_s(test 4,000글). 같은 창에서 384캡 덮개. 순서 셋: test 무작위, train A 근사 GLM 질량 순(행 수 2699 → 비율), test 길이 긴 순(최악)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm'))
from judge_h20 import load_base, LABELS
C = dict(fixed_s_flash=638.4, row_s_flash=0.01172, fixed_s_glm53=1325.7, row_s_glm53=0.019489)
LL = json.load(open(ROOT / 'out/v20/H5/payload/ll_model.json')); TPC, PFX = LL['tok_per_char'], LL['prefix_rows']


def cover(lens, order, cap, left):
    rows = np.minimum(lens * TPC * 1.05, cap) + PFX; cum = np.cumsum(rows[order])
    fits = 1.1 * (C['fixed_s_flash'] + C['fixed_s_glm53'] + (C['row_s_flash'] + C['row_s_glm53']) * cum) <= left
    return min(fits.sum(), int(0.40 * len(lens))) / len(lens), float(rows.mean())


te = pd.read_csv(ROOT / 'data/name-that-llm/test.csv'); lt = te.text.fillna('').str.len().to_numpy()
tr, logA, y, fold = load_base(); ltr = tr.text.fillna('').str.len().to_numpy()
g = [LABELS.index('glm-5.3'), LABELS.index('glm-5.3-flash')]; otr = np.argsort(-np.exp(logA)[:, g].sum(1), kind='stable')
orand = np.random.RandomState(0).permutation(len(lt)); olong = np.argsort(-lt, kind='stable')
res = {}
for name, lens, order in (('test_random', lt, orand), ('train_glm_order', ltr, otr), ('test_longest_first', lt, olong)):
    lo, hi = 0.0, 4e4
    for _ in range(60):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if cover(lens, order, 160, mid)[0] < 0.247 else (lo, mid)
    res[name] = {cap: dict(zip(('cover', 'mean_rows'), cover(lens, order, cap, hi))) for cap in (160, 256, 384)}
    res[name]['left_s'] = round(hi, 1)
    res[name]['ratio_384_160'] = round(res[name][384]['cover'] / res[name][160]['cover'], 4)
print(json.dumps(res, indent=1)); json.dump(res, open(ROOT / 'analysis_v21/H38_v1cap/logs/plan_cover.json', 'w'), indent=1)
