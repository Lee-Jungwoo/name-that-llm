"""v21-H24 R2-03 서버: 임베딩(emb_train.npy) → B0 fold 교차 공식 train k-NN 12열 log 확률(train_logits.npz, measure_h24.py가 읽음).
행 i, 무리 F: fold ≠ fold(i)이고 정답이 F인 train 행 중 코사인 top-15, 가중 exp(cos/0.1) 표 + 0.5 평활. 정직 OOF(자기 fold 안 씀).
  python knn_head.py <enc_dir> [emb 파일 이름, 기본 emb_train.npy]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from supcon import knn_scores, within_ba, b0_fold, CLASSES  # noqa: E402
ROOT = Path(__file__).resolve().parents[2]
d = Path(sys.argv[1]); name = sys.argv[2] if len(sys.argv) > 2 else 'emb_train.npy'
tr = pd.read_csv(ROOT / 'data/name-that-llm/train.csv'); fold = b0_fold(tr)
y = tr.model.map({c: i for i, c in enumerate(CLASSES)}); infam = y.notna().values; y = y.fillna(-1).astype(int).values
E = np.load(d / name).astype(np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True)
lg = knn_scores(E, y, lambda i: fold != fold[i])
np.savez_compressed(d / 'train_logits.npz', ids=tr.id.astype(str).values, logits=lg, classes=np.array(CLASSES))
print('knn within BA (official, B0 교차)', within_ba(lg[infam], y[infam]), '→', d / 'train_logits.npz')
