"""v21-H24 R2-04 판정: judge_h20.run(H17 계열 A 근사 OOF · B0 · 무리 안 결정, W 0.5 · MAXCH 0.25) 을 classes = [3.7, 3.8]로 그대로 + 조사 카드 문턱.
PASS = fold 0 Δ ≥ max(+0.005, 2 SD) ∧ 고침 > 1.5 × 망침 ∧ head 단독 2-way BA ≥ 0.78. 묶음 0 < Δ. FAIL Δ ≤ 0.
  .venv/bin/python analysis_v21/H24_colab/judge_r204.py out/v21/H24/r204/enc/train_feats.npz out/v21/H24/r204/judge"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis_v20/H20_sibclm'))
import judge_h20 as J  # noqa: E402
J.MAXCH = 0.40   # 2-way(A 무리 안 BA 0.63): 0.25면 BA 0.78 head도 바뀐 비율로 건너뜀(누설 selftest Δ 0) → 결과 전 0.40
F = dict(np.load(sys.argv[1], allow_pickle=False)); out = Path(sys.argv[2])
res = J.run(F, out, ['gemini-3.7-flash', 'gemini-3.8-flash'])
p0 = res['p0_fold0']; ha = res.get('head_alone_ba_k')
ok = p0['delta'] >= max(0.005, p0['two_sd']) and p0['fix'] > 1.5 * p0['brk'] and ha is not None and ha >= 0.78
v = 'PASS' if ok else ('FAIL' if p0['delta'] <= 0 else '묶음')
line = (f"판정 입력 R2-04: {v} — fold 0 Δ {p0['delta']:+.4f} [{p0['ci95'][0]:+.4f}, {p0['ci95'][1]:+.4f}] (2 SD {p0['two_sd']:.4f}), 고침 {p0['fix']} / 망침 {p0['brk']}; "
        f"head 단독 3.7↔3.8 BA {ha} (문턱 0.78) vs A {res.get('A_within_ba_k')}; 바뀜 {p0['share']:.1%} 적용 {p0['applied']}; 참고 5 fold Δ {res['ref_5fold']['delta']:+.4f} [{res['ref_5fold']['ci95'][0]:+.4f}, {res['ref_5fold']['ci95'][1]:+.4f}]")
print(line); (out / 'verdict_r204.txt').write_text(line + '\n')
