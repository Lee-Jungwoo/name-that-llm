"""v20-H16: 데이터셋 폴더 out/v20/H16/ds (비공개 blkbeansoymilk/ntl-v20h16-data로 올림, upload_data.sh).
  rows_nq8_p0.parquet : out/v20/H2/rows_nq8_p0.parquet 바이트 그대로(#4 · H14 · H15 추가 행 5,004, Open Pool 판 20, CC BY-SA 4.0)
  fold_B0.csv         : out/v20/H7/judge/fold_B0.csv 바이트 그대로(id · prompt_id · fold, train 글 없음)
  pub_oof_B0.npz      : 공개 정직 B0 OOF 세 칸(H7 q8v5 · kaushik_ref ll8v5 · q14v5 = bank m_*), 열을 ntl_eval 순서 → **A LABELS 순서**로 바꾼 log-prob
    .venv/bin/python analysis_v20/H16_tpuws/make_data.py
"""
import hashlib, shutil
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; DS = ROOT / 'out/v20/H16/ds'; DS.mkdir(parents=True, exist_ok=True)
A_LABELS = ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5', 'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash',
            'gemini-3.8-flash', 'glm-5.3', 'glm-5.3-flash', 'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra', 'kimi-k3', 'qwen3.8-max']
SRC = {'q8v5': 'out/v20/H7/judge/q8v5_oof_B0.npz', 'll8v5': 'out/v20/H7/kaushik_ref/judge_ll8v5/ll8v5_oof_B0.npz', 'q14v5': 'out/v20/H7/kaushik_ref/judge_q14v5/q14v5_oof_B0.npz'}
def wba(y, p, k=18):
    sup = np.bincount(y, minlength=k); hit = np.bincount(y, weights=(p == y).astype(float), minlength=k); m = sup > 0; return float(np.mean(hit[m] / sup[m]))
out = {}; ids0 = None
for c, f in SRC.items():
    d = np.load(ROOT / f); labs = list(d['labels']); perm = [labs.index(l) for l in A_LABELS]
    z = d['logits'].astype(np.float64); z = z - z.max(1, keepdims=True); lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    lpA = lp[:, perm].astype(np.float32); ids = d['ids'].astype(str)
    if ids0 is None: ids0 = ids
    assert (ids == ids0).all()
    yA = np.array([A_LABELS.index(labs[v]) for v in d['y']])
    b1, b2 = wba(d['y'], d['logits'].argmax(1)), wba(yA, lpA.argmax(1)); assert abs(b1 - b2) < 1e-12, (c, b1, b2)
    out['lp_' + c] = lpA; print(c, 'BA %.4f (ntl_eval order) = %.4f (A order), fold 0 %.4f' % (b1, b2, wba(yA[d['fold'] == 0], lpA[d['fold'] == 0].argmax(1))))
np.savez(DS / 'pub_oof_B0.npz', ids=ids0, labels=np.array(A_LABELS), y_A=yA, **out)
for src, dst in (('out/v20/H2/rows_nq8_p0.parquet', 'rows_nq8_p0.parquet'), ('out/v20/H7/judge/fold_B0.csv', 'fold_B0.csv')): shutil.copyfile(ROOT / src, DS / dst)
for f in sorted(DS.iterdir()):
    if f.suffix != '.json': print(f.name, f.stat().st_size, hashlib.sha256(f.read_bytes()).hexdigest()[:16])
