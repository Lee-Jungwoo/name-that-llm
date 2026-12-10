"""v20-H10 K0 판정(design 4장): 커널 출력 probe.json·probe_lp.npz + 공개 정직 OOF(out/v20/H7/judge/q8v5_oof_B0.npz).

    .venv/bin/python analysis_v20/H10_q8v5ws/judge_k0.py <kernel out dir (q8ws/)>
(a) 업데이트 전 우리 lp vs 공개 OOF 같은 행: 행 중심 cos 최소 > 0.999 (라벨은 문자열로 맞춤: A LABELS ≠ ntl_eval 순서)
(b) 4업데이트 건너뜀 0, 손실 유한  (c) LoRA·머리 변화 > 0, 파일 키·shape·dtype·값, config 바이트, A식 cos 최소 > 0.999
(d) P0 stop = 0.12 + 7,163 × 학습 s/행 × 1.15 + 6 × 540 × 추론 s/행 × 1.2 + 0.1 (h), 소수 둘째 자리 올림
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1])
pj = json.loads((out / 'probe.json').read_text())
z = np.load(out / 'probe_lp.npz', allow_pickle=False)
ref = np.load(ROOT / 'out/v20/H7/judge/q8v5_oof_B0.npz', allow_pickle=False)
ref_ids = ref['ids'].astype(str)
pos = {i: k for k, i in enumerate(ref_ids)}
idx = np.array([pos[i] for i in z['ids'].astype(str)])
assert (ref['fold'][idx] == 0).all(), 'probe rows must be B0 fold 0'
perm = [list(z['labels']).index(l) for l in ref['labels']]   # ours (A order) -> ntl_eval order
ours = z['lp'][:, perm]
pub = ref['logits'][idx]
assert (np.array(ref['labels'])[ref['y'][idx]] == z['y'].astype(str)).all(), 'label strings differ'


def cc(p, q):
    p = p - p.mean(1, keepdims=True)
    q = q - q.mean(1, keepdims=True)
    return (p * q).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1) + 1e-12)


c = cc(ours, pub)
a = dict(rows=len(idx), cos_centered_min=float(c.min()), cos_centered_median=float(np.median(c)),
         argmax_same=float((ours.argmax(1) == pub.argmax(1)).mean()),
         prob_maxabs=float(np.abs(np.exp(ours) - np.exp(pub)).max()), lp_maxabs=float(np.abs(ours - pub).max()))
a['pass'] = a['cos_centered_min'] > 0.999
b = pj.get('b', {})
b_pass = bool(b) and b['skipped'] == 0 and all(np.isfinite(b['loss'])) and b['updates'] == pj['cfg']['probe_updates']
cc_ = pj.get('c', {})
c_pass = bool(cc_) and cc_['lora_b_delta'] > 0 and cc_['head_delta'] > 0 and cc_['files_ok'] and cc_['values_ok'] \
    and cc_['config_bytes_same'] and cc_['astyle_cos_min'] > 0.999
verdict = 'PASS' if (a['pass'] and b_pass and c_pass) else ('미결' if not (b and cc_) else 'FAIL')
tr_s, inf_s = b.get('train_s_per_row'), pj.get('infer_s_per_row')
stop = None
if tr_s and inf_s:
    stop = math.ceil((0.12 + 7163 * tr_s * 1.15 / 3600 + 6 * 540 * inf_s * 1.2 / 3600 + 0.1) * 100) / 100
res = dict(verdict=verdict, a=a, b_pass=b_pass, c_pass=c_pass, b=b, c=cc_, load_s=pj.get('load_s'), hours_in_script=pj.get('hours'),
           train_s_per_row=tr_s, infer_s_per_row=inf_s, p0_stop_h=stop)
(out / 'judge_k0.json').write_text(json.dumps(res, indent=1, default=float))
print(f"(a) rows {a['rows']} cos_centered min {a['cos_centered_min']:.6f} median {a['cos_centered_median']:.6f} | argmax same {a['argmax_same']:.4f} "
      f"| prob maxabs {a['prob_maxabs']:.4f} | lp maxabs {a['lp_maxabs']:.4f} -> {'PASS' if a['pass'] else 'FAIL'}")
print(f"(b) updates {b.get('updates')} rows {b.get('rows')} skipped {b.get('skipped')} loss {b.get('loss')} train {tr_s} s/row "
      f"peak {b.get('peak_gib')} -> {'PASS' if b_pass else 'FAIL'}")
print(f"(c) lora_b_delta {cc_.get('lora_b_delta')} head_delta {cc_.get('head_delta')} files_ok {cc_.get('files_ok')} values_ok {cc_.get('values_ok')} "
      f"config_same {cc_.get('config_bytes_same')} tensors {cc_.get('n_lora_tensors')}/{cc_.get('n_head_tensors')} astyle cos min {cc_.get('astyle_cos_min')} "
      f"argmax {cc_.get('astyle_argmax_same')} -> {'PASS' if c_pass else 'FAIL'}")
print(f"(d) load {pj.get('load_s')} s, infer {inf_s} s/row, train {tr_s} s/row -> P0 stop {stop} h (first cell)")
print(f'== K0 {verdict}')
