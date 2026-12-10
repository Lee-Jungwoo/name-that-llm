"""v20-H3 check_swap: 바꿔 끼울 native Q8 폴더(후보)가 A(Av20c)가 읽는 꼴과 같은지 CPU로 대조.

    .venv/bin/python analysis_v20/H3_prep/check_swap.py --ref <공개 native 폴더> --cand <후보 폴더>
    .venv/bin/python analysis_v20/H3_prep/check_swap.py --ref <공개 native 폴더> --selftest   # 일부러 망친 사본 4개가 FAIL인지

A가 이 폴더에서 읽는 것(셀 8 assert, 셀 14 native_q8.py, 셀 22 qwen_groups.py, 셀 23 infer.py native_stage):
  manifest.json['classes'], base/ 작은 파일 6개, fold{0..4}/trainables.safetensors(키 집합 = NativeQ8.expected 524개, 각 fp32·shape·유한),
  calibration/fold{k}.json['models']['qwen8'](plain_scale > 0, centered_scale > 0, 0 ≤ selected_centered_weight ≤ 0.5,
  centered_head_trained true, outer_labels_used false).
주의: infer.py는 native 단계 예외를 'NATIVE SKIPPED'로 삼키고 native 없이 제출을 만든다 → 바꿔 끼운 판은 이 점검 PASS가 먼저다.
safetensors 머리(8바이트 길이 + JSON)를 직접 읽음(torch·safetensors 패키지 필요 없음).
"""
import argparse
import hashlib
import json
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

SMALL = ['config.json', 'model.safetensors.index.json', 'tokenizer.json', 'tokenizer_config.json', 'merges.txt', 'vocab.json']
DEPTHS = 8
SUFFIXES = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
RANK = 16
DT = {'F32': np.float32, 'F16': np.float16, 'BF16': None, 'F64': np.float64}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def st_header(p):
    with open(p, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop('__metadata__', None)
    return n, h


def st_finite(p, n, h):
    data = np.memmap(p, dtype=np.uint8, mode='r', offset=8 + n)
    bad = []
    for k, v in h.items():
        if DT.get(v['dtype']) is None:
            bad.append(k)
            continue
        a, b = v['data_offsets']
        x = np.frombuffer(data[a:b], dtype=DT[v['dtype']])
        if not np.isfinite(x).all():
            bad.append(k)
    return bad


def expected_from_config(cfg):
    """NativeQ8.expected 꼴을 base/config.json만으로 다시 셈(공개 파일과 독립인 기준)."""
    H, I, L = cfg['hidden_size'], cfg['intermediate_size'], cfg['num_hidden_layers']
    hd = cfg.get('head_dim') or H // cfg['num_attention_heads']
    q, kv = cfg['num_attention_heads'] * hd, cfg['num_key_value_heads'] * hd
    io = dict(q_proj=(H, q), k_proj=(H, kv), v_proj=(H, kv), o_proj=(q, H), gate_proj=(H, I), up_proj=(H, I), down_proj=(I, H))
    exp = {}
    for i in range(L):
        for s in SUFFIXES:
            blk = 'self_attn' if s.endswith(('q_proj', 'k_proj', 'v_proj', 'o_proj')) else 'mlp'
            name = f'encoder.backbone.base_model.model.layers.{i}.{blk}.{s}'
            fin, fout = io[s]
            exp[f'{name}.lora_A.default.weight'] = [RANK, fin]
            exp[f'{name}.lora_B.default.weight'] = [fout, RANK]
    for d in range(DEPTHS):
        exp[f'norms.{d}.weight'] = [H]
        exp[f'norms.{d}.bias'] = [H]
    for m in ('plain', 'centered'):
        exp[f'{m}.weight'] = [18, H * DEPTHS]
        exp[f'{m}.bias'] = [18]
    assert len(exp) == 2 * L * len(SUFFIXES) + 2 * DEPTHS + 4
    return exp


def check(ref, cand, finite=True, out=print):
    ref, cand = Path(ref), Path(cand)
    fails, warns, same = [], [], []

    def need(cond, msg):
        if not cond:
            fails.append(msg)
        return cond

    # 1. 파일 이름
    rf = sorted(str(p.relative_to(ref)) for p in ref.rglob('*') if p.is_file())
    cf = sorted(str(p.relative_to(cand)) for p in cand.rglob('*') if p.is_file())
    required = ['manifest.json'] + [f'base/{s}' for s in SMALL] + [f'fold{k}/trainables.safetensors' for k in range(5)] + \
               [f'calibration/fold{k}.json' for k in range(5)]
    miss_req = [f for f in required if f not in cf]
    need(not miss_req, f'required files missing: {miss_req}')
    miss_opt = sorted(set(rf) - set(cf) - set(required))
    ref_weights = all((ref / f'fold{k}' / 'trainables.safetensors').is_file() for k in range(5))
    extra = sorted(set(cf) - set(rf) - (set() if ref_weights else {f'fold{k}/trainables.safetensors' for k in range(5)}))
    if not ref_weights:
        out('ref has no fold weights: shapes from base/config.json, byte identity from ref manifest file_hashes')
    if miss_opt:
        warns.append(f'not-read files missing vs ref ({len(miss_opt)}): {miss_opt[:6]}')
    if extra:
        warns.append(f'extra files vs ref ({len(extra)}): {extra[:6]}')
    out(f'files: ref {len(rf)}, cand {len(cf)}, required {len(required)} missing {len(miss_req)}, not-read missing {len(miss_opt)}, extra {len(extra)}')
    if miss_req:
        return fails, warns, same

    # 2. manifest classes
    mr, mc = (json.loads((d / 'manifest.json').read_text()) for d in (ref, cand))
    need(mc.get('classes') == mr.get('classes') and len(mr['classes']) == 18, 'manifest classes differ')
    eq = sha(ref / 'manifest.json') == sha(cand / 'manifest.json')
    (same if eq else warns).append('manifest.json bytes ' + ('same' if eq else 'differ (classes same)'))
    out(f'manifest: classes {"same" if mc.get("classes") == mr.get("classes") else "DIFFER"} ({len(mc.get("classes", []))}), bytes {"same" if eq else "differ"}')

    # 3. base/ 작은 파일
    for s in SMALL:
        a, b = sha(ref / 'base' / s), sha(cand / 'base' / s)
        need(a == b, f'base/{s} differs')
    out(f'base small files: {sum(sha(ref / "base" / s) == sha(cand / "base" / s) for s in SMALL)}/{len(SMALL)} byte-identical')
    cfg = json.loads((cand / 'base' / 'config.json').read_text())
    need(cfg.get('num_hidden_layers') == 36, 'base config num_hidden_layers != 36')
    exp = expected_from_config(cfg)

    # 4. fold 가중치 머리
    for k in range(5):
        p_r, p_c = ref / f'fold{k}' / 'trainables.safetensors', cand / f'fold{k}' / 'trainables.safetensors'
        nc, hc = st_header(p_c)
        if ref_weights:
            nr, hr = st_header(p_r)
        else:   # 공개 가중치를 지운 뒤: config에서 셈한 꼴이 공개 머리와 같음을 12-10 확인(logs/check_swap_public.log)
            hr = {x: dict(shape=v, dtype='F32') for x, v in exp.items()}
        keys_ok = need(set(hc) == set(hr), f'fold{k} key set differs from ref: -{sorted(set(hr) - set(hc))[:2]} +{sorted(set(hc) - set(hr))[:2]}')
        need(set(hc) == set(exp), f'fold{k} key set differs from config-derived expected ({len(hc)} vs {len(exp)})')
        bad_shape = [x for x in hc if x in hr and (hc[x]['shape'] != hr[x]['shape'] or hc[x]['dtype'] != hr[x]['dtype'])]
        need(not bad_shape, f'fold{k} shape/dtype differs from ref: {bad_shape[:3]}')
        bad_exp = [x for x in hc if x in exp and (hc[x]['shape'] != exp[x] or hc[x]['dtype'] != 'F32')]
        need(not bad_exp, f'fold{k} shape/dtype differs from expected (fp32): {bad_exp[:3]}')
        nonfin = st_finite(p_c, nc, hc) if finite else []
        need(not nonfin, f'fold{k} non-finite tensors: {nonfin[:3]}')
        if ref_weights:
            eqb = p_r.stat().st_size == p_c.stat().st_size and sha(p_r) == sha(p_c)
        else:
            fh = mr.get('file_hashes', {}).get(f'fold{k}/trainables.safetensors')
            fh = fh if isinstance(fh, str) else (fh or {}).get('sha256')
            need(bool(fh), f'ref manifest has no file_hashes for fold{k}')
            eqb = sha(p_c) == fh
        (same if eqb else warns).append(f'fold{k} trainables bytes ' + ('same as ref (not swapped)' if eqb else 'differ (= swapped weights)'))
        out(f'fold{k}: keys {len(hc)} (ref {len(hr)}, expected {len(exp)}) keyset {"same" if keys_ok else "DIFF"}, shape/dtype diffs {len(bad_shape)}, '
            f'vs expected {len(bad_exp)}, non-finite {len(nonfin) if finite else "skipped"}, size {p_c.stat().st_size}, bytes {"same" if eqb else "differ"}')

    # 5. calibration
    def paths(o, pre=''):
        if isinstance(o, dict):
            return {q for k, v in o.items() for q in paths(v, f'{pre}/{k}')} | {pre or '/'}
        return {pre}
    for k in range(5):
        jr, jc = (json.loads((d / 'calibration' / f'fold{k}.json').read_text()) for d in (ref, cand))
        need(paths(jc) == paths(jr), f'calibration fold{k} key structure differs: -{sorted(paths(jr) - paths(jc))[:3]} +{sorted(paths(jc) - paths(jr))[:3]}')
        st = jc.get('models', {}).get('qwen8')
        if not need(isinstance(st, dict), f'calibration fold{k} has no models.qwen8'):
            continue
        try:
            ok = (not st['outer_labels_used'] and st['centered_head_trained'] and st['plain_scale'] > 0 and st['centered_scale'] > 0
                  and 0 <= float(st['selected_centered_weight']) <= 0.5)
        except KeyError as e:
            ok = False
            fails.append(f'calibration fold{k} models.qwen8 missing {e}')
        need(ok, f'calibration fold{k} models.qwen8 fails A asserts')
        eqc = sha(ref / 'calibration' / f'fold{k}.json') == sha(cand / 'calibration' / f'fold{k}.json')
        (same if eqc else warns).append(f'calibration fold{k} bytes ' + ('same' if eqc else 'differ'))
        out(f'calibration fold{k}: plain_scale {st.get("plain_scale")}, centered_scale {st.get("centered_scale")}, '
            f'w {st.get("selected_centered_weight")}, A asserts {"ok" if ok else "FAIL"}, bytes {"same" if eqc else "differ"}')
    return fails, warns, same


def report(fails, warns, same, out=print):
    for w in warns:
        out('WARN', w)
    for f in fails:
        out('FAIL', f)
    out(f'same-as-ref items: {len(same)}')
    verdict = 'PASS' if not fails else 'FAIL'
    out(f'== CHECK_SWAP {verdict} ({len(fails)} fails, {len(warns)} warns) ==')
    return verdict


def selftest(ref):
    """공개 폴더를 하드 링크로 베낀 뒤 하나씩 망쳐 FAIL이 나는지 본다(망친 파일만 새로 씀)."""
    ref = Path(ref)
    from_ref = lambda d: shutil.copytree(ref, d, copy_function=lambda s, t: Path(t).hardlink_to(s))  # noqa: E731
    _, h0 = st_header(ref / 'fold2' / 'trainables.safetensors')

    def rewrite_st(path, drop=None, reshape=None):
        n, h = st_header(path)
        src = np.memmap(path, dtype=np.uint8, mode='r', offset=8 + n)
        keys = [k for k in sorted(h, key=lambda k: h[k]['data_offsets'][0]) if k != drop]
        hdr, chunks, off = {}, [], 0
        for k in keys:
            a, b = h[k]['data_offsets']
            buf = src[a:b]
            shape = h[k]['shape']
            if k == reshape:   # 같은 바이트 수로 shape만 바꿈(머리 꼴 오류 흉내)
                shape = [shape[1], shape[0]] if len(shape) == 2 else shape + [1]
            hdr[k] = dict(dtype=h[k]['dtype'], shape=shape, data_offsets=[off, off + (b - a)])
            chunks.append(buf)
            off += b - a
        js = json.dumps(hdr).encode()
        js += b' ' * (-len(js) % 8)
        path.unlink()
        with open(path, 'wb') as f:
            f.write(struct.pack('<Q', len(js)) + js)
            for c in chunks:
                f.write(c.tobytes())

    def drop_cal_key(path):
        j = json.loads(path.read_text())
        j['models']['qwen8'].pop('plain_scale')
        path.unlink()
        path.write_text(json.dumps(j))

    def reorder_classes(path):
        j = json.loads(path.read_text())
        j['classes'] = j['classes'][1:] + j['classes'][:1]
        path.unlink()
        path.write_text(json.dumps(j))

    lora_b = next(k for k in sorted(h0) if k.endswith('lora_B.default.weight'))
    cases = [('drop key fold2', lambda d: rewrite_st(d / 'fold2' / 'trainables.safetensors', drop='plain.bias')),
             ('shape fold2', lambda d: rewrite_st(d / 'fold2' / 'trainables.safetensors', reshape=lora_b)),
             ('calibration key fold3', lambda d: drop_cal_key(d / 'calibration' / 'fold3.json')),
             ('manifest classes order', lambda d: reorder_classes(d / 'manifest.json'))]
    res = []
    with tempfile.TemporaryDirectory(dir=Path(ref).parents[1]) as tmp:
        for name, broke in cases:
            d = Path(tmp) / name.replace(' ', '_')
            from_ref(d)
            broke(d)
            fails, warns, same = check(ref, d, finite=False, out=lambda *x: None)
            v = 'PASS' if not fails else 'FAIL'
            print(f'selftest {name}: {v} (expected FAIL) first: {fails[:1]}')
            res.append(v == 'FAIL')
            shutil.rmtree(d)
    print(f'== SELFTEST {"OK" if all(res) else "BROKEN"} ({sum(res)}/{len(res)} broken copies caught) ==')
    return all(res)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ref', required=True)
    p.add_argument('--cand')
    p.add_argument('--selftest', action='store_true')
    p.add_argument('--no-finite', action='store_true')
    a = p.parse_args()
    if a.selftest:
        sys.exit(0 if selftest(a.ref) else 1)
    print(f'ref {a.ref}\ncand {a.cand}')
    v = report(*check(a.ref, a.cand, finite=not a.no_finite))
    sys.exit(0 if v == 'PASS' else 1)


if __name__ == '__main__':
    main()
