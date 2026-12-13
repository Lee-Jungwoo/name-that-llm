"""v21-H58 P0-a 판정 (design.md 1장, 결과 전 커밋): H35 커널 출력(584행) + H58 kimi2 커널 출력(다른 584행)을 이어 붙여
analysis_v21/H35_kimi/judge_h35.run을 그대로 부름(문턱 · 팔 · 합친 B 모두 H35 design 6 · 9.2 그대로, 1,168행).
judge_h35.run은 ids를 H35 ids.json에서 읽으므로 그 한 곳만 두 판 ids를 이은 목록으로 바꿔 줌(모듈의 json.load 대리).
장부 관문: summary.stage_s = 두 판 중 큰 값(둘 다 ≤ 2,400 s여야 PASS), 읽은 행 ≥ 95 % × 1,168.

    .venv/bin/python analysis_v21/H58_kagglefill/judge_h58.py <h35_kernel_out/h35> <h58_kernel_out/h58> <out_dir>
    .venv/bin/python analysis_v21/H58_kagglefill/judge_h58.py --selftest <out_dir>   # 둘째 판을 '못 읽음'으로 → H35 숫자 재현
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'analysis_v21/H35_kimi'))
import judge_h35 as J35  # noqa: E402

IDS35 = json.load(open(ROOT / 'analysis_v21/H35_kimi/ids.json'))['ids']
IDS58 = json.load(open(HERE / 'ids_kimi2.json'))['ids']
IDS = IDS35 + IDS58
assert len(set(IDS)) == len(IDS) == 1168


class _JsonShim:
    def __getattr__(self, k):
        return getattr(json, k)

    def load(self, f):
        name = getattr(f, 'name', '')
        if str(name).endswith('H35_kimi/ids.json'):
            return {'ids': IDS}
        return json.load(f)


def main(k35, k58, out, fake_second=False):
    K1, P1 = J35.read_kernel(k35, IDS35); s1 = json.load(open(k35 / 'summary.json'))
    if fake_second:
        K2, P2 = np.full((len(IDS58), K1.shape[1]), np.nan), np.full((len(IDS58), P1.shape[1]), np.nan); s2 = {'stage_s': s1['stage_s']}
    else:
        K2, P2 = J35.read_kernel(k58, IDS58); s2 = json.load(open(k58 / 'summary.json'))
    summ = {'stage_s': max(s1['stage_s'], s2['stage_s']), 'stage_s_h35': s1['stage_s'], 'stage_s_h58': s2['stage_s'],
            'n_out_h35': s1.get('n_out'), 'n_out_h58': s2.get('n_out')}
    J35.json = _JsonShim()
    try:
        res = J35.run(None, out, K=np.r_[K1, K2], Pz=np.r_[P1, P2], summ=summ)
    finally:
        J35.json = json
    line = (open(out / 'verdict_line.txt').read().strip()
            .replace('== 판정 입력 (v21-H35 P0', '== 판정 입력 (v21-H58 P0-a = H35 584 + 다른 584행')
            .replace(' ==', f' | 두 판 kimi_stage {s1["stage_s"]} · {s2["stage_s"]} s ==') if not fake_second else
            open(out / 'verdict_line.txt').read().strip())
    (out / 'verdict_line.txt').write_text(line + '\n'); print(line)
    return res


if __name__ == '__main__':
    if sys.argv[1] == '--selftest':
        out = Path(sys.argv[2])
        res = main(ROOT / 'out/v21/H35/kernel_out_p0/h35', None, out, fake_second=True)
        ref = json.load(open(ROOT / 'analysis_v21/H35_kimi/judge/judge.json'))
        a, b = res['arms']['F1'], ref['arms']['F1']
        same = (a['delta'] == b['delta'] and a['auc_cand'] == b['auc_cand']
                and res['combined_B']['combined']['delta'] == ref['combined_B']['combined']['delta'])
        print('SELFTEST second half unread → F1 Δ', a['delta'], 'vs H35', b['delta'], '| AUC', a['auc_cand'], 'vs', b['auc_cand'],
              '| 합친 B', res['combined_B']['combined']['delta'], 'vs', ref['combined_B']['combined']['delta'],
              '| ledger', res['ledger_gate'], '(읽은 행 584/1168 → FAIL 기대)', '→', 'OK' if same and res['ledger_gate'] == 'FAIL' else 'MISMATCH')
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
