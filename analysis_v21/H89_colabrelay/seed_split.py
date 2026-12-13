"""v21-H89 design A2: seed a second runner (PC) that does folds from the shared Stage-1 weights. Server CPU, seconds.
    .venv/bin/python -I analysis_v21/H89_colabrelay/seed_split.py out/v21/H89/state out/v21/H89/pc_in 3,4
Needs the Colab Stage 1 finished and pulled (ledger phase f* and s1_lora_head.pt sha256 = ledger). Writes <out>/{ledger.json, s1_lora_head.pt, folds.txt}."""
import hashlib, json, shutil, sys
from pathlib import Path
S, O, folds = Path(sys.argv[1]), Path(sys.argv[2]), [int(x) for x in sys.argv[3].split(',')]
L = json.loads((S / 'ledger.json').read_text()); assert L['phase'] != 's1' and 's1_lora_head.pt' in L['files'], f"stage 1 not done (phase {L['phase']})"
h = hashlib.sha256((S / 's1_lora_head.pt').read_bytes()).hexdigest(); assert h == L['files']['s1_lora_head.pt'], 's1_lora_head sha256'
O.mkdir(parents=True, exist_ok=True); shutil.copyfile(S / 's1_lora_head.pt', O / 's1_lora_head.pt')
N = dict(phase=f'f{folds[0]}', step=0, s1_total=L['s1_total'], s1_fitted=True, r1_exit=L['r1_exit'], sps=L['sps'], curve_s1=L['curve_s1'], curve_f={},
         ckpt_seq=0, ckpt_sha=None, ckpt_phase=None, ckpt_step=None, files={'s1_lora_head.pt': h}, chunks=[], nonfinite=0, seeded_from=str(S))
(O / 'ledger.json').write_text(json.dumps(N, indent=1)); (O / 'folds.txt').write_text(','.join(map(str, folds)) + '\n')
print('seeded', O, 'folds', folds, 's1_lora_head', h[:12], '== H89 SEED DONE')
