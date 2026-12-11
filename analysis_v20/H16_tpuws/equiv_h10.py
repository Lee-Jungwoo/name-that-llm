"""v20-H16 design 5장 (b) H10 식 일치: 같은 seed · 같은 micro 순서 · fp32 · dropout 0(LoRA · 머리)에서
ntl_ws.py(backend cpu)의 조각 · accum 학습 — 8B 꼴 3 micro(9행) × 2, 재시도 꼴 2 micro(6행) × 3, SPMD 꼴 6 micro(18행 + 덧댐 2 = 20행) × 1 —
의 extra 단계 첫 3 업데이트 뒤 LoRA · 머리를, H10 식(micro마다 CE(plain) 평균 + [≥2행] CE(centered, micro 평균 뺌) 평균, / 업데이트 micro 수,
6 micro 합 뒤 clip 1.0 · AdamW 한 걸음, lr warm-up → cosine)을 micro 하나씩 직접 돌린 값과 비교. 문턱 최대 |Δ| < 1e-4.
    python equiv_h10.py --work <cpu_test work_pos> --run_dir <cpu_test run_pos (cl6_load.py, ntl_ws.py 복사본 쓰지 않음: src를 씀)> --scratch <dir>
"""
import argparse, json, math, os, shutil, subprocess, sys, copy
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument('--work', required=True); ap.add_argument('--scratch', required=True); a = ap.parse_args()
S = Path(a.scratch); shutil.rmtree(S, ignore_errors=True); S.mkdir(parents=True)
W = S / 'work'; shutil.copytree(a.work, W, ignore=shutil.ignore_patterns('logs', '*_done'))
for f in ('cl6_load.py', 'ntl_ws.py'): shutil.copy(HERE / 'src' / f, S / f)
C = json.load(open(W / 'cfg.json')); C.update(WORK=str(W), OUT=str(S / 'out'), WSTAGE=str(S / 'ws'), LORA_DROPOUT=0.0, HEAD_DROP=0.0, MAX_MICROS=0, DEADLINE=1e12, REQUIRE_XLA=False)
json.dump(C, open(S / 'cfg.json', 'w'))
CASES = [('eq_q8_c3', 'q8v5', 3, 1, 1), ('eq_q8_c2', 'q8v5', 3, 1, 2), ('eq_q14_c6', 'q14v5', 6, 4, 1)]   # name, cell, CHUNK_MICROS, PAD_MULT, try
sys.path.insert(0, str(S)); import cl6_load as CL
torch.set_num_threads(4)
rep = {}
for name, cell, cm, padm, tr in CASES:
    R = json.load(open(W / 'runs' / ('%s.json' % cell))); R.update(CHUNK_MICROS=cm, CHUNK_MICROS_RETRY=2, PAD_MULT=padm); json.dump(R, open(W / 'runs' / ('%s.json' % name), 'w'))
    dump = S / ('%s.pt' % name)
    r = subprocess.run([sys.executable, '-u', 'ntl_ws.py', str(S / 'cfg.json'), name, 'f0', str(tr), 'cpu'], cwd=S, capture_output=True, text=True,
                       env=dict(os.environ, H16_EQUIV_DUMP=str(dump), H12_THREADS='4'))
    (S / ('%s.log' % name)).write_text(r.stdout + r.stderr)
    assert r.returncode == 0 and dump.exists(), (name, (r.stdout + r.stderr)[-3000:])
    Dm = torch.load(dump)
    # ---- the reference: H10 formula, one micro at a time ----
    MC = json.load(open(W / 'models' / ('%s.json' % R['MODEL']))); M = np.load(W / ('meta_%s.npz' % R['MODEL']))
    IDS, LEN, OFF, YALL, PAD = M['ids'], M['LEN'], M['OFF'], M['YALL'], MC['PAD']
    torch.manual_seed(C['SEED'])
    model = CL.load_base(MC['MODEL_PATH'], MC['END'], dtype=torch.float32)
    net, _ = CL.make_net(model, MC['START'], MC['END'], MC['DEPTHS'], MC['D'], C['NC'], C['LORA_R'], C['LORA_ALPHA'], 0.0, MC['DROP_FIRST'], final_norm=MC.get('FINAL_NORM', False))
    sd, H, _ = CL.read_public(R['PUB']['f0']); CL.load_public(net, sd, H, MC['START'], MC['END'])
    P_LORA, P_TOP, P_HEAD = CL.param_groups(net, MC['START'], MC['END']); P_ALL = P_LORA + P_HEAD
    start = [p.detach().clone() for p in P_ALL]
    opt = torch.optim.AdamW([{'params': P_LORA, 'lr': C['LR_LORA']}, {'params': P_HEAD, 'lr': C['LR_HEAD']}], weight_decay=C['WD'])
    base = [C['LR_LORA'], C['LR_HEAD']]; updates, warm = Dm['updates'], Dm['warm']; mic = Dm['micros']; ACC = C['ACCUM']; net.train(); losses = []
    for u in range(3):
        f = (u + 1) / warm if u < warm else 0.5 * (1 + math.cos(math.pi * (u - warm) / max(1, updates - warm)))
        for g_, b_ in zip(opt.param_groups, base): g_['lr'] = b_ * f
        grp = mic[u * ACC:(u + 1) * ACC]; nm = len(grp); opt.zero_grad(set_to_none=True); tot = 0.0
        for m in grp:
            L = max(LEN[j] for j in m); ids = torch.full((len(m), L), PAD, dtype=torch.long); am = torch.zeros((len(m), L), dtype=torch.long)
            for r_, j in enumerate(m): ids[r_, :LEN[j]] = torch.from_numpy(IDS[OFF[j]:OFF[j] + LEN[j]]); am[r_, :LEN[j]] = 1
            z = net.pool(net.hidden(ids, am), am); yb = torch.from_numpy(YALL[m].astype(np.int64))
            loss = F.cross_entropy(net.plain(z), yb)
            if len(m) >= 2: loss = loss + F.cross_entropy(net.centred(z - z.mean(0, keepdim=True)), yb)
            (loss / nm).backward(); tot += float(loss) / nm
        torch.nn.utils.clip_grad_norm_(P_ALL, 1.0); opt.step(); losses.append(tot)
    dl = max(float((p.detach() - q).abs().max()) for p, q in zip(P_LORA, Dm['lora'])); dh = max(float((p.detach() - q).abs().max()) for p, q in zip(P_HEAD, Dm['head']))
    rep[name] = dict(cell=cell, chunk_micros=Dm['chunk'], padm=Dm['padm'], rows_per_chunk=Dm['chunk'] * 3, max_dlora=dl, max_dhead=dh, moved=max(float((p.detach() - q).abs().max()) for p, q in zip(P_ALL, start)), loss_ws=Dm['loss'], loss_ref=losses,
                     pass_=bool(max(dl, dh) < 1e-4), micro_sizes=[len(m) for m in mic[:3 * ACC]])
    print(name, json.dumps(rep[name]), flush=True)
    del net, model, opt
ok = all(v['pass_'] for v in rep.values()); json.dump(rep, open(S / 'equiv_h10.json', 'w'), indent=1)
print('EQUIVALENCE (H10 formula)', 'PASS' if ok else 'FAIL')
