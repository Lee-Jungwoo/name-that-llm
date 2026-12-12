"""v21-H24 참고: 두 12열 로짓 npz(H22 large · H24a base)를 무리마다 log-softmax 뒤 평균(= 확률 기하평균) → 같은 꼴 npz.
  python ens_logits.py <a/train_logits.npz> <b/train_logits.npz> <out_dir>
measure_h22.py <out_dir> 가 그대로 읽음(무리마다 softmax라 무리 안 순위는 기하평균과 같음)."""
import sys
from pathlib import Path
import numpy as np


def fam_logsm(lg, classes):
    out = np.zeros_like(lg, dtype=np.float64)
    for f in ('gpt', 'claude', 'glm'):
        j = [i for i, c in enumerate(classes) if str(c).startswith(f)]
        z = lg[:, j].astype(np.float64); z = z - z.max(1, keepdims=True); out[:, j] = z - np.log(np.exp(z).sum(1, keepdims=True))
    return out


a, b = np.load(sys.argv[1], allow_pickle=True), np.load(sys.argv[2], allow_pickle=True)
assert list(a['classes']) == list(b['classes']) and (a['ids'] == b['ids']).all()
lg = 0.5 * fam_logsm(a['logits'], a['classes']) + 0.5 * fam_logsm(b['logits'], b['classes'])
o = Path(sys.argv[3]); o.mkdir(parents=True, exist_ok=True)
np.savez_compressed(o / 'train_logits.npz', ids=a['ids'], logits=lg.astype(np.float32), classes=a['classes'])
print('ens saved', o / 'train_logits.npz', lg.shape)
