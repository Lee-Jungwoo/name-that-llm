"""참고 대조: 우리 커널 lp vs kaushik oof_dump_q8v5 lp (같은 어댑터·같은 행). 판정과 독립."""
import numpy as np
a = np.load('out/v20/H7/v5fold2_out/v5fold/v5fold_lp.npz', allow_pickle=True)
b = np.load('out/v20/H7/kaushik/oof_dump_q8v5.npz', allow_pickle=False)
assert (a['ids'] == b['ids']).all() and [str(x) for x in a['labels']] == [str(x) for x in b['labels']]
for k in range(5):
    x, z = a['lp'][k], b['lp'][k]
    px, pz = np.exp(x), np.exp(z)
    print(f'f{k}: argmax 일치 {(x.argmax(1) == z.argmax(1)).mean():.4f}, 확률 최대 차 {np.abs(px - pz).max():.4f}, 평균 차 {np.abs(px - pz).mean():.5f}, lp 상관 {np.corrcoef(x.ravel(), z.ravel())[0, 1]:.5f}')
