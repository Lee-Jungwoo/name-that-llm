"""v21-H24 ATLAS 관문: VM 16행 점수(ref_gpt.npy · ref_claude.npy) vs 공개 atl_ref16_t4.npz. 출력 한 줄 'GATE PASS|FAIL|WAIT raw … centered …'.
관문(결과 전): 행 중심화(5 source 평균 뺌) max|Δ| < 0.01 → PASS(퓨전은 중심화 특징만 씀). 원값 max|Δ|(H34 관문 꼴)도 적음."""
import sys, numpy as np
ref = np.load(sys.argv[1]); d = sys.argv[2]
out = []
for f in ('gpt', 'claude'):
    try: v = np.load(f'{d}/ref_{f}.npy')
    except Exception: print('GATE WAIT', f); sys.exit(0)
    if not np.isfinite(v).all(): print('GATE WAIT', f, int(np.isfinite(v[:, 0]).sum())); sys.exit(0)
    r = ref[f]; raw = float(np.abs(v - r).max()); cen = float(np.abs((v - v.mean(1, keepdims=True)) - (r - r.mean(1, keepdims=True))).max()); out.append((f, raw, cen))
ok = all(c < 0.01 for _, _, c in out)
print('GATE', 'PASS' if ok else 'FAIL', ' '.join(f'{f} raw {r:.4f} centered {c:.4f}' for f, r, c in out))
