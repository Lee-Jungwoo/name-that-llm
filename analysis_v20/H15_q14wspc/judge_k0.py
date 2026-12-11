"""v20-H15 K0-PC 판정(design 4장, 결과 전 고정): q14ws.py probe 출력(probe.json · probe_lp.npz) + 공개 정직 OOF.

    .venv/bin/python analysis_v20/H15_q14wspc/judge_k0.py <probe out dir> [--ref out/v20/H7/kaushik_ref/judge_q14v5/q14v5_oof_B0.npz]
(a)  학습 4 업데이트 peak(max_memory_allocated) ≤ 11.3 GiB
(b)  fp16 A 꼴(공개 f0, npz `lp`) vs 기준 같은 행: 행 중심 cos 최소 ≥ 0.999 (라벨은 문자열로 맞춤: A LABELS ≠ ntl_eval 순서)
(b′) 업데이트 전 학습 꼴(npz `lp_train`) vs 기준: nf4면 cos 중앙값 ≥ 0.999 이고 argmax 일치 ≥ 0.95, fp16(부록 B)이면 cos 최소 ≥ 0.999
(c)  건너뜀 0 · 손실 유한 · LoRA B · 머리 변화 > 0 · 파일(키 · shape · dtype) · 값 · config 바이트 · keep 밖 층 바이트 그대로
(d)  P0 stop = 적재 + 7,163 × 학습 s/행 × 1.15 + 6 × 540 × 학습 꼴 추론 s/행 × 1.2 + 2 × 540 × fp16 A 꼴 s/행 × 1.2 + 0.1 (h),
     소수 둘째 자리 올림, hard = stop + 0.1. stop > 3.5h면 S1 결정 요청.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument('out')
p.add_argument('--ref', default=str(ROOT / 'out/v20/H7/kaushik_ref/judge_q14v5/q14v5_oof_B0.npz'))
a = p.parse_args()
out = Path(a.out)
pj = json.loads((out / 'probe.json').read_text())
z = np.load(out / 'probe_lp.npz', allow_pickle=False)
ref = np.load(a.ref, allow_pickle=False)
quant = pj.get('opt', {}).get('quant', 'nf4')
ref_ids = ref['ids'].astype(str)
pos = {i: k for k, i in enumerate(ref_ids)}
idx = np.array([pos[i] for i in z['ids'].astype(str)])
assert (ref['fold'][idx] == pj['fold']).all(), 'probe rows must be B0 fold rows of the probe fold'
perm = [list(z['labels'].astype(str)).index(l) for l in ref['labels'].astype(str)]   # ours (A order) -> ntl_eval order
pub = ref['logits'][idx]
assert (np.array(ref['labels']).astype(str)[ref['y'][idx]] == z['y'].astype(str)).all(), 'label strings differ'


def cc(p_, q):
    p_ = p_ - p_.mean(1, keepdims=True)
    q = q - q.mean(1, keepdims=True)
    return (p_ * q).sum(1) / (np.linalg.norm(p_, axis=1) * np.linalg.norm(q, axis=1) + 1e-12)


def compare(lp):
    ours = lp[:, perm]
    c = cc(ours, pub)
    return dict(rows=len(idx), cos_min=float(c.min()), cos_p05=float(np.percentile(c, 5)), cos_median=float(np.median(c)),
                argmax_same=float((ours.argmax(1) == pub.argmax(1)).mean()), prob_maxabs=float(np.abs(np.exp(ours) - np.exp(pub)).max()),
                lp_maxabs=float(np.abs(ours - pub).max()))


tr = pj.get('train', {})
peak = max(tr.get('peak_gib') or [float('nan')])
ra = dict(peak_gib=peak, gpu_after_load_gib=pj.get('gpu_after_load_gib'), pass_=bool(peak <= 11.3))
rb = compare(z['lp'])
rb['pass_'] = rb['cos_min'] >= 0.999
rb2 = compare(z['lp_train'])
rb2['quant'] = quant
rb2['pass_'] = (rb2['cos_median'] >= 0.999 and rb2['argmax_same'] >= 0.95) if quant == 'nf4' else rb2['cos_min'] >= 0.999
c_ = pj.get('c', {})
c_pass = bool(tr) and bool(c_) and tr['skipped'] == 0 and all(np.isfinite(tr['loss'])) and tr['updates'] == pj['cfg']['probe_updates'] and \
    c_['lora_b_delta'] > 0 and c_['head_delta'] > 0 and c_['files_ok'] and c_['values_ok'] and c_['config_bytes_same'] and c_['passive_same']
measured = bool(tr) and bool(c_) and 'astyle' in pj.get('b', {})
if not measured:
    verdict = '미결(못 잰 항목 있음)'
elif ra['pass_'] and rb['pass_'] and rb2['pass_'] and c_pass:
    verdict = 'PASS'
else:
    fails = [n for n, ok in (('a', ra['pass_']), ('b', rb['pass_']), ("b'", rb2['pass_']), ('c', c_pass)) if not ok]
    nxt = {'a': 'micro 3 → 2(accum 9)로 K0 한 번 더', 'b': '코드 고침 → K0 한 번 더(K0류)', "b'": 'nf4 학습판 버림 → 부록 B(#5 ll8v5 fp16)',
           'c': '원인 고침 → K0 한 번 더'}
    verdict = 'FAIL ' + ','.join(fails) + ' → ' + ' / '.join(nxt[f] for f in fails)
tr_s, inf_s = tr.get('train_s_per_row'), pj.get('infer_s_per_row')
ast = pj.get('b', {}).get('astyle', {})
fp_s = ast.get('s_per_row')
stop = hard = None
if tr_s and inf_s and fp_s:
    stop = math.ceil((pj['load_s'] / 3600 + 7163 * tr_s * 1.15 / 3600 + 6 * 540 * inf_s * 1.2 / 3600 + 2 * 540 * fp_s * 1.2 / 3600 + 0.1) * 100) / 100
    hard = round(stop + 0.1, 2)
res = dict(verdict=verdict, a=ra, b=rb, b_prime=rb2, c_pass=c_pass, train=tr, c=c_, load_s=pj.get('load_s'), hours_in_script=pj.get('hours'),
           train_s_per_row=tr_s, infer_s_per_row=inf_s, astyle=ast, p0_stop_h=stop, p0_hard_h=hard,
           ask_s1=bool(stop and stop > 3.5))
(out / 'judge_k0.json').write_text(json.dumps(res, indent=1, default=float))
print(f"(a) peak {peak:.2f} GiB (after load {ra['gpu_after_load_gib']}) -> {'PASS' if ra['pass_'] else 'FAIL'}")
print(f"(b) fp16 A-style public vs ref: rows {rb['rows']} cos min {rb['cos_min']:.6f} median {rb['cos_median']:.6f} argmax same "
      f"{rb['argmax_same']:.4f} lp maxabs {rb['lp_maxabs']:.4f} -> {'PASS' if rb['pass_'] else 'FAIL'}")
print(f"(b') train form ({quant}) vs ref: cos min {rb2['cos_min']:.6f} p05 {rb2['cos_p05']:.6f} median {rb2['cos_median']:.6f} argmax same "
      f"{rb2['argmax_same']:.4f} -> {'PASS' if rb2['pass_'] else 'FAIL'}")
print(f"(c) updates {tr.get('updates')} skipped {tr.get('skipped')} loss {tr.get('loss')} lora_b_delta {c_.get('lora_b_delta')} "
      f"head_delta {c_.get('head_delta')} files {c_.get('files_ok')} values {c_.get('values_ok')} config {c_.get('config_bytes_same')} "
      f"passive {c_.get('n_passive')} same {c_.get('passive_same')} | probe fp16 vs train cos median {c_.get('astyle_cos_median')} -> "
      f"{'PASS' if c_pass else 'FAIL'}")
print(f"(d) load {pj.get('load_s')} s, train {tr_s} s/row, train-form infer {inf_s} s/row, fp16 A-style {fp_s} s/row "
      f"-> P0 stop {stop} h, hard {hard} h" + (' (> 3.5h: S1 결정 요청)' if res['ask_s1'] else ''))
print(f'== K0 {verdict}')
