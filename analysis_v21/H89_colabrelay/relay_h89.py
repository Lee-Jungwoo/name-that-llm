"""v21-H89 server relay for one held Colab T4 session (design.md §4). Run detached by whoever holds the session (H24 worker):
    nohup .venv/bin/python -u analysis_v21/H89_colabrelay/relay_h89.py <session> >> out/v21/H89/relay/relay.log 2>&1 &
1. push code + data + server state (ledger.json, ckpt.pt, s1_lora_head.pt) to /content/h89 unless the VM already holds a state at least as new;
   sha256 checked on the VM, uploads retried 3x.
2. launch vm_run_h89.sh detached (one chunk <= 52 min + 5 min hard), poll every 3 min, pull every changed file listed in the VM ledger
   (sha256 verified before replacing the server copy; the ledger is replaced last, only when all its files are consistent).
3. chunk_end -> next chunk on the same VM while the session budget allows (sum over sessions.tsv <= --budget_min, default 480 = 8h).
   done -> assemble_h89.py -> '== H89 RELAY ALL DONE'. fail -> '== H89 RELAY FAIL'. session lost (3 failed polls) -> '== H89 RELAY LOST'.
   The session is never stopped here (the holder decides). Exit codes: 0 done, 2 budget, 3 lost, 1 fail.
COLAB env var overrides the colab binary (dry-run fake). H89_VM_ROOT overrides /content/h89 (dry-run only).
"""
import argparse, hashlib, json, os, shlex, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument('session'); ap.add_argument('--budget_min', type=float, default=480)
ap.add_argument('--chunk_min', type=int, default=52); ap.add_argument('--poll_s', type=int, default=180)
ap.add_argument('--state', default=str(ROOT / 'out/v21/H89/state')); ap.add_argument('--vm_env', default='', help='extra KEY=VAL;KEY=VAL for vm_run (dry-run)')
A = ap.parse_args()
SES = A.session; COLAB = os.environ.get('COLAB', 'colab'); VR = os.environ.get('H89_VM_ROOT', '/content/h89')
S = Path(A.state); S.mkdir(parents=True, exist_ok=True); RL = S.parent / 'relay'; RL.mkdir(parents=True, exist_ok=True)
SESS = RL / 'sessions.tsv'; T_START = time.time()
DATA = {'data/train.csv': ROOT / 'data/name-that-llm/train.csv', 'data/h85_s1.parquet': ROOT / 'out/v21/H85/data/h85_s1.parquet',
        'data/q8v5_oof_B0.npz': ROOT / 'out/v20/H7/kaushik_ref/judge_q8v5/q8v5_oof_B0.npz',
        'h89_train.py': HERE / 'h89_train.py', 'vm_run_h89.sh': HERE / 'vm_run_h89.sh'}
STATE_UP = ('ckpt.pt', 's1_lora_head.pt', 'ledger.json')     # ledger last


def log(*a):
    print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)


def sha(fn):
    h = hashlib.sha256()
    with open(fn, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def used_min():
    tot = 0.0
    if SESS.exists():
        for ln in SESS.read_text().splitlines():
            p = ln.split('\t')
            if len(p) >= 4 and p[0] != SES + '@' + str(int(T_START)):
                tot += float(p[3])
    return tot + (time.time() - T_START) / 60


def book():
    key = SES + '@' + str(int(T_START)); lines = [l for l in (SESS.read_text().splitlines() if SESS.exists() else []) if not l.startswith(key + '\t')]
    lines.append(f"{key}\t{time.strftime('%m-%d %H:%M', time.localtime(T_START))}\t{time.strftime('%m-%d %H:%M')}\t{(time.time() - T_START) / 60:.1f}")
    SESS.write_text('\n'.join(lines) + '\n')


LOST = ('appears to be lost', '(404/401)', 'No active session')


def run(args, timeout=900, stdin=None):
    try:
        p = subprocess.run([COLAB] + args, input=stdin, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return 124, 'timeout'


def cx(code, timeout=120):
    rc, out = run(['exec', '-s', SES, '--timeout', str(timeout)], timeout=timeout + 60, stdin=code)
    return rc, out


def finish(msg, code):
    book(); log(msg, f'session minutes this relay {(time.time() - T_START) / 60:.1f}, all sessions {used_min():.1f}'); sys.exit(code)


def vm_sha(paths):
    code = ("import hashlib, json, os\nr={}\nfor p in %r:\n    f=os.path.join(%r,p)\n    r[p]=hashlib.sha256(open(f,'rb').read()).hexdigest() if os.path.exists(f) else None\n"
            "print('H89SHA', json.dumps(r))\n") % (list(paths), VR)
    rc, out = cx(code)
    for ln in out.splitlines():
        if ln.startswith('H89SHA '):
            return json.loads(ln[7:])
    raise RuntimeError(f'vm_sha failed rc {rc}: {out[-300:]}')


def upload(local, remote):
    want = sha(local)
    for t in range(3):
        rc, out = run(['upload', '-s', SES, str(local), f'{VR}/{remote}'], timeout=1200)
        got = vm_sha([remote]).get(remote)
        if got == want:
            log(f'up {remote} ok ({os.path.getsize(local) / 2**20:.1f} MiB)'); return
        log(f'up {remote} try {t + 1} rc {rc} sha {got} != {want[:12]}: {out[-200:]!r}')
        if any(s in out for s in LOST):
            finish('== H89 RELAY LOST during upload', 3)
    finish(f'== H89 RELAY FAIL upload {remote}', 1)


def stat():
    code = ("import json, os\nd=%r\nst=open(d+'/status.txt').read().strip() if os.path.exists(d+'/status.txt') else 'none'\n"
            "L=json.load(open(d+'/ledger.json')) if os.path.exists(d+'/ledger.json') else {}\n"
            "t=open(d+'/train.log').read().splitlines()[-2:] if os.path.exists(d+'/train.log') else []\n"
            "print('H89STAT', json.dumps(dict(status=st, phase=L.get('phase'), step=L.get('step'), seq=L.get('ckpt_seq'), s1_total=L.get('s1_total'), "
            "sps=L.get('sps'), files=L.get('files', {}), tail=t)))\n") % (VR + '/out',)
    rc, out = cx(code, timeout=60)
    for ln in out.splitlines():
        if ln.startswith('H89STAT '):
            return json.loads(ln[8:]), out
    return None, out


def pull(st):
    """download files whose sha differs from the server copy, verify, then the ledger (only when every file matched)."""
    ok = True
    for name, h in sorted(st['files'].items(), key=lambda kv: kv[0] == 'ckpt.pt'):
        if (S / name).exists() and sha(S / name) == h:
            continue
        tmp = S / (name + '.dl'); rc, out = run(['download', '-s', SES, f'{VR}/out/{name}', str(tmp)], timeout=1200)
        if rc == 0 and tmp.exists() and sha(tmp) == h:
            os.replace(tmp, S / name); log(f'pulled {name} ({os.path.getsize(S / name) / 2**20:.1f} MiB)')
        else:
            ok = False; tmp.unlink(missing_ok=True); log(f'pull {name} not consistent yet (rc {rc}) {out[-150:]!r}')
    tmp = S / 'ledger.json.dl'; rc, out = run(['download', '-s', SES, f'{VR}/out/ledger.json', str(tmp)], timeout=300)
    if rc != 0 or not tmp.exists():
        log(f'pull ledger failed rc {rc}'); return False
    L = json.loads(tmp.read_text())
    if all((S / n).exists() and sha(S / n) == h for n, h in L['files'].items()):
        os.replace(tmp, S / 'ledger.json'); return ok
    tmp.unlink(missing_ok=True); log('ledger newer than pulled files -> keep server ledger, retry next poll'); return False


def pull_logs(tag):
    for n in ('run.log', 'train.log', 'pip.log'):
        run(['download', '-s', SES, f'{VR}/out/{n}', str(RL / f'{tag}_{n}')], timeout=300)


def main():
    log(f'== H89 RELAY START session {SES} vm {VR} budget {A.budget_min} min, used before {used_min():.1f} min')
    book()
    if used_min() > A.budget_min - 10:
        finish('== H89 RELAY BUDGET (no chunk launched)', 2)
    srv = json.loads((S / 'ledger.json').read_text()) if (S / 'ledger.json').exists() else None
    if srv and srv['phase'] == 'done':
        finish('== H89 RELAY ALL DONE (already)', 0)
    rc, out = cx(f"import os\nos.makedirs({VR + '/out'!r}, exist_ok=True); os.makedirs({VR + '/data'!r}, exist_ok=True)\nprint('H89MK ok')")
    if 'H89MK ok' not in out:
        finish(f'== H89 RELAY LOST at mkdir rc {rc}: {out[-200:]!r}', 3)
    have = vm_sha(list(DATA))
    for remote, local in DATA.items():
        if have.get(remote) != sha(local):
            upload(local, remote)
    vst, _ = stat(); vst = vst or {}; vseq = vst.get('seq') or 0
    if srv and (vseq < srv['ckpt_seq'] or not vst.get('phase')):
        log(f'fresh VM state (vm seq {vseq}, server seq {srv["ckpt_seq"]}) -> push server state')
        for n in STATE_UP:
            if (S / n).exists() and (n != 'ckpt.pt' or srv.get('ckpt_phase') == srv['phase']):
                upload(S / n, f'out/{n}')
        code = "import os\nf=%r\nos.path.exists(f) and os.remove(f)\nprint('H89RM ok')" % (VR + '/out/status.txt',); cx(code)
    elif srv:
        log(f'VM already holds state seq {vseq} >= server {srv["ckpt_seq"]}')
    chunk = 0; stuck = 0; last_prog = None
    while True:
        if used_min() > A.budget_min - (A.chunk_min + 8):
            finish('== H89 RELAY BUDGET (next chunk would pass the 8h session sum)', 2)
        chunk += 1; env = {'H89_CHUNK_MIN': str(A.chunk_min)}
        for kv in filter(None, A.vm_env.split(';')):
            k, v = kv.split('=', 1); env[k] = v
        code = ("import subprocess, os\nr=%r\nopen(r+'/out/status.txt','w').write('launching')\n"
                "p=subprocess.Popen(['bash', r+'/vm_run_h89.sh'], cwd=r, stdout=open(r+'/out/vm_stdout.log','ab'), stderr=subprocess.STDOUT, "
                "start_new_session=True, env={**os.environ, **%r, 'H89_ROOT': r})\nprint('H89PID', p.pid)\n") % (VR, env)
        rc, out = cx(code)
        if 'H89PID' not in out:
            finish(f'== H89 RELAY LOST at launch rc {rc}: {out[-200:]!r}', 3)
        tl = time.time(); log(f'chunk {chunk} launched ({out.strip().splitlines()[-1]})'); bad = 0; last_seq = None
        while True:
            time.sleep(A.poll_s)
            st, out = stat()
            if st is None:
                bad += 1; log(f'poll failed {bad}/3: {out[-200:]!r}')
                if bad >= 3 or any(s in out for s in LOST):
                    finish(f'== H89 RELAY LOST chunk {chunk} (server state = last pulled ckpt)', 3)
                continue
            bad = 0
            if st['seq'] != last_seq or st['status'] in ('chunk_end', 'done', 'fail'):
                log(f"chunk {chunk} {st['status']} phase {st['phase']} step {st['step']} seq {st['seq']} s1_total {st['s1_total']} sps {st['sps']} | "
                    f"{' / '.join(x[-120:] for x in st['tail'])}")
                if st['files']:
                    pull(st)
                last_seq = st['seq']
            if st['status'] in ('chunk_end', 'done', 'fail'):
                for _ in range(3):
                    if pull(st):
                        break
                    st, _o = stat(); time.sleep(5)
                pull_logs(f'chunk{chunk}_{time.strftime("%m%d-%H%M")}'); book()
                break
            if time.time() - tl > (A.chunk_min + 10) * 60:
                pull_logs(f'chunk{chunk}_stalled'); finish(f'== H89 RELAY FAIL chunk {chunk} stalled (> {A.chunk_min + 10} min)', 1)
        prog = (st['phase'], st['step'])
        if st['status'] == 'chunk_end':
            stuck = stuck + 1 if prog == last_prog else 0; last_prog = prog
            if stuck >= 2:
                finish(f'== H89 RELAY FAIL no progress in 3 chunks at {prog}', 1)
        if st['status'] == 'fail':
            finish(f'== H89 RELAY FAIL chunk {chunk} (see relay/chunk{chunk}_*run.log)', 1)
        if st['status'] == 'done':
            p = subprocess.run([str(ROOT / '.venv/bin/python'), '-I', str(HERE / 'assemble_h89.py'), str(S)], capture_output=True, text=True)
            log(p.stdout.strip()[-400:], p.stderr.strip()[-400:])
            finish('== H89 RELAY ALL DONE' if '== H89 ASSEMBLE DONE' in p.stdout else '== H89 RELAY FAIL assemble', 0 if p.returncode == 0 else 1)


if __name__ == '__main__':
    main()
