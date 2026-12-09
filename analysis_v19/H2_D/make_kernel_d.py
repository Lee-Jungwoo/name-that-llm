"""v19-H2: build kernel_D / kernel_D2 / kernel_D30 / kernel_Dsmoke and their expq requests (no network, no push).

- kernel_D*: kernel_A's notebook with every A cell kept byte for byte; three cells of ours go in front of A's cell 33
  (the FAST_COMMIT preview), right after cell 32 (APEX post-processing, which leaves OUT and P_final):
  %%writefile d27b.py, %%writefile d_blend.py, the D run cell (D_W the only difference between D and D30).
- kernel_Dsmoke: the same two %%writefile cells + a smoke cell (40 official train rows, 27B only).
- metadata: A's + the six new public datasets (lightningv08 is already in A); no docker_image; private; no internet.
- checks (printed PASS/FAIL, exit 1 on any FAIL): A cells identical, only our three cells added, D vs D30 = one line,
  metadata diffs, request diffs vs commit_A.json, expq validate now (12-10 00:00 lock: source error expected) and with
  the lock opened (no error).

Use: .venv/bin/python analysis_v19/H2_D/make_kernel_d.py   (log: analysis_v19/H2_D/logs/make_kernel_d.log via tee)
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/exp_queue"))
import expq  # noqa: E402

A_DIR = ROOT / "analysis_v18/H6_public/kernel_A"
A_REQ = ROOT / "analysis_v18/H6_public/req/commit_A.json"
OWNER = "blkbeansoymilk"
NEW_DATASETS = ["tarunnn123/ntl-run6a-closest-fold0", "nischaydnk/ntl-27b-nf4-shard1", "nischaydnk/ntl-27b-nf4-shard2",
                "nischaydnk/ntl-27b-nf4-shard3", "nischaydnk/ntl-27b-nf4-shard4", "takasuh168/qwen38-27b-nf4-name-that-llm"]
WHEEL_DATASET = "lightningv08/ntl-olmo2-native24-final-inference-assets"
REQUESTER = dict(requester_name="실험 v19-H2", requester_dispatch="ctx_faf133d0b51f")
VARIANTS = {"D": dict(slug="ntl-v19-h2-d", w=0.15), "D2": dict(slug="ntl-v19-h2-d2", w=0.15), "D30": dict(slug="ntl-v19-h2-d30", w=0.30)}
SMOKE_SLUG = "ntl-v19-h2-dsmoke"
# A's mount-check cells (2, 5, 6: the '_SLUGS' lists) still name the withdrawn jamesliebel GLM mirrors, while the metadata
# attaches jinghengwu's datasets (mounted under other names), so the commit run stops at once. Same change as S1's
# analysis_v19/H3_pool20/fix_glm_names.py: only list entries (followed by ',', ']' or a newline) in '_SLUGS' cells.
GLM_MAP = {'"glm53-iq3xxs-segs-a-mirror"': '"ntl-glm53-iq3xxs-segs-a"',
           '"glm53-iq3xxs-segs-b-mirror"': '"ntl-glm53-iq3xxs-segs-b"',
           '"glm53-flash-iq3xxs-segs-mirror"': '"ntl-flash-iq3xxs-segs"'}
GLM_SOURCES = ["jinghengwu/ntl-glm53-iq3xxs-segs-a", "jinghengwu/ntl-glm53-iq3xxs-segs-b", "jinghengwu/ntl-flash-iq3xxs-segs"]
ANCHOR = "# Verify a real predictions file on Kaggle's visible sample."
V1_ANCHOR = "    # ---- ours, V1: likelihood under GLM-5.3-Flash and GLM-5.3"   # A cell 27: V1 constants (V1_DEADLINE_H)
# D-prime (S1 msg_b10063e60ed4, S8 reflection 15 §3.2): the 27B runs before V1 instead of after APEX, so a slow A cannot
# skip it; pool = our private copy of Open Pool Kaggle version 20 (v19-H3, same change as analysis_v19/H3_pool20/make_v20.py)
DP = dict(v="Dv20p", slug="ntl-v19-h2-dv20p", w=0.15)
# D-double-prime (S1 msg_0320b70fbb53): 27B before V1 on a 0.25 h budget, rows outside V1's picks, lowest margin first
BUNDLE_DATASET = "blkbeansoymilk/ntl-27b-run6a-bundle"   # our private byte copy of NEW_DATASETS (input limit 50, S1 msg_8fbe412ebf50)
DPP = dict(v="Dv20pp", slug="ntl-v19-h2-dv20pp", w=0.15, budget=0.25, new=[BUNDLE_DATASET], job="v19_h2_dv20pp_commit_r2")
DP_REQUESTER = dict(requester_name="S1", requester_dispatch="ctx_e33261833b1a")

D_RUN_CELL = '''# === v19-H2 D (our cell, not part of the original notebook) ===
# A's final probabilities (cell 32's P_final, made to agree with the labels A wrote) x (1 - D_W) + the public Qwen3.8-27B
# reader "Run 6A closest, fold 0" (tarunnn123, Apache 2.0) x D_W. The 27B starts only while the run is younger than
# D_LIMIT_H - D_GUARD_H and stops scoring at D_LIMIT_H - D_STOP_H; unscored rows and any failure keep A's answer.
import json as _d_json, os as _d_os, sys as _d_sys, time as _d_time
D_W = {w!r}
D_LIMIT_H = 9.0     # Kaggle's run limit for this competition's notebooks
D_GUARD_H = 1.6     # the 27B needs about 1.1 h for 4,000 texts (0.9 s each + about 0.1 h to load)
D_STOP_H = 0.3      # the 27B stops scoring this long before the limit
_d_sys.path.insert(0, _d_os.getcwd())
import d_blend as _d_blend
_d_rec = dict(w=D_W, limit_h=D_LIMIT_H, guard_h=D_GUARD_H, stop_h=D_STOP_H, applied=False)
if FAST_COMMIT:
    _d_rc, _d_to = _d_blend.run_stream([_d_sys.executable, 'd27b.py', '--check-only'], 1800)
    _d_rec.update(check_rc=_d_rc, selftest=_d_blend.selftest())
    print('D record', _d_json.dumps(_d_rec, default=str), flush=True)
    if _d_rc != 0:
        print('== D FAIL: 27B input check failed (exit %s) ==' % _d_rc, flush=True)
        raise RuntimeError('D: 27B input check failed')
    print('== D CHECK OK ==', flush=True)
else:
    try:
        _d_t0 = _d_blend.kernel_t0(globals().get('NB_T0'), _d_blend.proc_start_epoch())
        _d_el = _d_time.time() - _d_t0
        _d_rec.update(t0=_d_t0, elapsed_h=round(_d_el / 3600, 3))
        _d_pf = globals().get('P_final')
        _d_labels = [str(_x) for _x in (globals().get('labels') or [])]
        if not _d_blend.guard_ok(_d_el, D_LIMIT_H, D_GUARD_H):
            _d_rec['skip'] = 'guard: elapsed %.2f h >= %.2f h' % (_d_el / 3600, D_LIMIT_H - D_GUARD_H)
        elif _d_pf is None or not _d_os.path.exists(OUT):
            _d_rec['skip'] = 'no P_final or OUT from cell 32'
        elif len(_d_labels) != 18 or _d_labels != sorted(set(_d_labels)):
            _d_rec['skip'] = 'cell 32 labels not the 18 sorted labels: %r' % (_d_labels,)
        else:
            _d_ids = pd.read_csv(V1_TEST_CSV, dtype={{'id': str}}).id.astype(str).tolist()
            _d_dl = _d_t0 + (D_LIMIT_H - D_STOP_H) * 3600
            try:
                import subprocess as _d_sp
                _d_rec['gpu_before'] = _d_sp.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total', '--format=csv,noheader'],
                                                 capture_output=True, text=True, timeout=60).stdout.strip()
            except Exception as _d_e2:
                _d_rec['gpu_before'] = repr(_d_e2)[:200]
            print('D: 27B starts at %.2f h, scoring deadline %.2f h' % (_d_el / 3600, D_LIMIT_H - D_STOP_H), _d_rec['gpu_before'], flush=True)
            _d_npz = '/kaggle/temp/d27b_test.npz'
            if _d_os.path.exists(_d_npz):
                _d_os.remove(_d_npz)
            _d_rc, _d_to = _d_blend.run_stream([_d_sys.executable, 'd27b.py', '--rows-csv', V1_TEST_CSV, '--out', _d_npz,
                                                '--deadline-epoch', repr(_d_dl)], _d_blend.sub_timeout(_d_dl, _d_time.time()))
            _d_rec.update(rc=_d_rc, timed_out=_d_to)
            if _d_rc == 0 and _d_os.path.exists(_d_npz):
                import numpy as _d_np
                with _d_np.load(_d_npz, allow_pickle=False) as _d_z:
                    _d_rec['d27b'] = _d_json.loads(str(_d_z['rec'])).get('score')
                _d_rec.update(_d_blend.apply_to_submission(OUT, _d_ids, _d_pf, _d_labels, _d_npz, D_W))
            else:
                _d_rec['skip'] = 'd27b exit %s, timed out %s' % (_d_rc, _d_to)
    except Exception as _d_e:
        _d_rec['error'] = repr(_d_e)[:600]
    _d_rec['end_elapsed_h'] = round((_d_time.time() - _d_rec.get('t0', _d_time.time())) / 3600, 3)
    print('D record', _d_json.dumps(_d_rec, default=str)[:4000], flush=True)
    print('== D APPLIED ==' if _d_rec.get('applied') else '== D SKIPPED (A kept) ==', flush=True)
'''

DP_STAGE_CELL = '''# === v19-H2 D-prime 27B stage (our cell, not part of the original notebook) ===
# Scores the test with the public Qwen3.8-27B reader "Run 6A closest, fold 0" (tarunnn123, Apache 2.0) BEFORE V1 (GLM
# likelihood), right after the reader stack wrote OUT (that stack ran in subprocesses, so the GPUs are free here).
# No start guard: it always starts and stops scoring D27_STOP_H after the kernel started; rows it did not reach keep
# A's answer. V1 then plans on the time left (its own deadline V1_DEADLINE_H = 8.8 h after NB_T0, at most 40 % of the
# test, back to S10 when fewer than 50 texts fit). The blend itself happens after APEX (the D-prime blend cell).
import json as _d_json, os as _d_os, shutil as _d_sh, subprocess as _d_sp, sys as _d_sys, time as _d_time
D27_STOP_H = 8.0     # the 27B stops scoring this many hours after the kernel started (V1 keeps >= 0.8 h)
D27_NPZ = '/kaggle/temp/d27b_test.npz'
D27_LOCAL = '/kaggle/tmp/d27b_nf4'
_d_sys.path.insert(0, _d_os.getcwd())
import d_blend as _d_blend


def _d_gpu():
    try:
        return _d_sp.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total', '--format=csv,noheader'],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as _e:
        return repr(_e)[:200]


D27_REC = dict(stop_h=D27_STOP_H, rc=None, npz=False)
if FAST_COMMIT:
    _d_rc, _d_to = _d_blend.run_stream([_d_sys.executable, 'd27b.py', '--check-only'], 1800)
    D27_REC.update(check_rc=_d_rc, selftest=_d_blend.selftest())
    print('D27 record', _d_json.dumps(D27_REC, default=str), flush=True)
    if _d_rc != 0:
        print('== D FAIL: 27B input check failed (exit %s) ==' % _d_rc, flush=True)
        raise RuntimeError('D: 27B input check failed')
    print('== D CHECK OK ==', flush=True)
else:
    try:
        _d_t0 = _d_blend.kernel_t0(globals().get('NB_T0'), _d_blend.proc_start_epoch())
        _d_dl = _d_t0 + D27_STOP_H * 3600
        D27_REC.update(t0=_d_t0, start_elapsed_h=round((_d_time.time() - _d_t0) / 3600, 3), gpu_before=_d_gpu())
        print('D27: 27B starts at %.2f h, scoring deadline %.2f h' % (D27_REC['start_elapsed_h'], D27_STOP_H), D27_REC['gpu_before'], flush=True)
        if _d_os.path.exists(D27_NPZ):
            _d_os.remove(D27_NPZ)
        _d_rc, _d_to = _d_blend.run_stream([_d_sys.executable, 'd27b.py', '--rows-csv', V1_TEST_CSV, '--out', D27_NPZ,
                                            '--deadline-epoch', repr(_d_dl), '--local', D27_LOCAL],
                                           _d_blend.sub_timeout(_d_dl, _d_time.time()))
        D27_REC.update(rc=_d_rc, timed_out=_d_to, npz=_d_os.path.exists(D27_NPZ))
        if _d_rc == 0 and D27_REC['npz']:
            import numpy as _d_np
            with _d_np.load(D27_NPZ, allow_pickle=False) as _d_z:
                D27_REC['d27b'] = _d_json.loads(str(_d_z['rec'])).get('score')
    except Exception as _d_e:
        D27_REC['error'] = repr(_d_e)[:600]
    finally:
        _d_sh.rmtree(D27_LOCAL, ignore_errors=True)   # a killed child would leave its local shard copy behind
        D27_REC['gpu_after'] = _d_gpu()
    D27_REC['end_elapsed_h'] = round((_d_time.time() - D27_REC.get('t0', _d_time.time())) / 3600, 3)
    print('D27 record', _d_json.dumps(D27_REC, default=str)[:4000], flush=True)
    print('== D27 DONE ==' if D27_REC['rc'] == 0 and D27_REC['npz'] else '== D27 FAILED (A will be kept) ==', flush=True)
'''

DP_BLEND_CELL = '''# === v19-H2 D-prime blend (our cell, not part of the original notebook) ===
# A's final probabilities (APEX's P_final, made to agree with the labels A wrote) x (1 - D_W) + the 27B probabilities
# from the D-prime 27B stage (run before V1) x D_W. A failed or missing 27B stage, unscored rows, any error: A's answer.
import json as _d_json, os as _d_os, time as _d_time
D_W = @@W@@
if FAST_COMMIT:
    print('D-prime blend: commit run, nothing to blend', flush=True)
else:
    _d_r27 = globals().get('D27_REC') or {}
    _d_rec = dict(w=D_W, applied=False, d27_rc=_d_r27.get('rc'), d27_npz=_d_r27.get('npz'), d27_end_h=_d_r27.get('end_elapsed_h'))
    try:
        _d_pf = globals().get('P_final')
        _d_labels = [str(_x) for _x in (globals().get('labels') or [])]
        if not (_d_r27.get('rc') == 0 and _d_r27.get('npz') and _d_os.path.exists(D27_NPZ)):
            _d_rec['skip'] = '27B stage did not finish: %r' % ({k: _d_r27.get(k) for k in ('rc', 'timed_out', 'npz', 'error')},)
        elif _d_pf is None or not _d_os.path.exists(OUT):
            _d_rec['skip'] = 'no P_final or OUT from APEX'
        elif len(_d_labels) != 18 or _d_labels != sorted(set(_d_labels)):
            _d_rec['skip'] = 'APEX labels not the 18 sorted labels: %r' % (_d_labels,)
        else:
            _d_ids = pd.read_csv(V1_TEST_CSV, dtype={'id': str}).id.astype(str).tolist()
            _d_rec.update(_d_blend.apply_to_submission(OUT, _d_ids, _d_pf, _d_labels, D27_NPZ, D_W))
    except Exception as _d_e:
        _d_rec['error'] = repr(_d_e)[:600]
    if 't0' in _d_r27:
        _d_rec['end_elapsed_h'] = round((_d_time.time() - _d_r27['t0']) / 3600, 3)
    print('D record', _d_json.dumps(_d_rec, default=str)[:4000], flush=True)
    print('== D APPLIED ==' if _d_rec.get('applied') else '== D SKIPPED (A kept) ==', flush=True)
'''

DPP_STAGE_CELL = '''# === v19-H2 D-double-prime 27B stage (our cell, not part of the original notebook) ===
# The public Qwen3.8-27B reader "Run 6A closest, fold 0" (tarunnn123, Apache 2.0) BEFORE V1 (GLM likelihood), on a time
# budget: D27_BUDGET_H from this cell's start (install + copy + load + scoring), then it stops; the GPUs go back to V1.
# Rows, most important first: not among the texts V1 would pick (its own rule on the reader stack's final logits, counted
# as if V1 started now), then smallest top1 - top2 margin first. Only the rows it reaches are blended (after APEX, the
# D-prime blend cell, 0.15); every other row and any failure keep A's answer.
import json as _d_json, os as _d_os, shutil as _d_sh, subprocess as _d_sp, sys as _d_sys, time as _d_time
D27_BUDGET_H = @@BUDGET@@    # chosen before results (design 14): the lowest-margin rows hold nearly all the blend's changes
D27_V1_DEADLINE_H = 8.8      # = V1_DEADLINE_H (A cell 27, checked when the kernel is built)
D27_NPZ = '/kaggle/temp/d27b_test.npz'
D27_PRI = '/kaggle/temp/d27b_priority.txt'
D27_LOCAL = '/kaggle/tmp/d27b_nf4'
_d_sys.path.insert(0, _d_os.getcwd())
import d_blend as _d_blend


def _d_gpu():
    try:
        return _d_sp.run(['nvidia-smi', '--query-gpu=index,memory.used,memory.total', '--format=csv,noheader'],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as _e:
        return repr(_e)[:200]


D27_REC = dict(budget_h=D27_BUDGET_H, rc=None, npz=False)
if FAST_COMMIT:
    _d_rc, _d_to = _d_blend.run_stream([_d_sys.executable, 'd27b.py', '--check-only'], 1800)
    D27_REC.update(check_rc=_d_rc, selftest=_d_blend.selftest())
    print('D27 record', _d_json.dumps(D27_REC, default=str), flush=True)
    if _d_rc != 0:
        print('== D FAIL: 27B input check failed (exit %s) ==' % _d_rc, flush=True)
        raise RuntimeError('D: 27B input check failed')
    print('== D CHECK OK ==', flush=True)
else:
    try:
        _d_start = _d_time.time()
        _d_t0 = _d_blend.kernel_t0(globals().get('NB_T0'), _d_blend.proc_start_epoch())
        _d_dl = _d_start + D27_BUDGET_H * 3600
        D27_REC.update(t0=_d_t0, start_elapsed_h=round((_d_start - _d_t0) / 3600, 3), gpu_before=_d_gpu())
        for _d_p in (D27_NPZ, D27_PRI):
            if _d_os.path.exists(_d_p):
                _d_os.remove(_d_p)
        import numpy as _d_np
        _d_test = pd.read_csv(V1_TEST_CSV, dtype={'id': str})
        with _d_np.load(FINAL_LOGITS, allow_pickle=False) as _d_f:
            _d_fids, _d_flab, _d_z = _d_f['ids'].astype(str).tolist(), _d_f['labels'].astype(str).tolist(), _d_f['logits'].astype(_d_np.float64)
        if _d_fids != _d_test.id.astype(str).tolist() or _d_z.shape != (len(_d_fids), 18) or not _d_np.isfinite(_d_z).all():
            D27_REC['skip'] = 'final logits do not match the test (%s rows vs %s)' % (len(_d_fids), len(_d_test))
        else:
            # V1's time left if it started now (NB_T0: the same clock V1 uses), minus its 180 s reserve
            _d_left = NB_T0 + D27_V1_DEADLINE_H * 3600 - _d_time.time() - _d_blend.V1_SEL['reserve_s']
            _d_pri, _d_info = _d_blend.dpp_priority(_d_z, _d_flab, _d_test.text.fillna('').astype(str).str.len().to_numpy(), _d_left)
            D27_REC['select'] = _d_info
            with open(D27_PRI, 'w') as _d_fh:
                _d_fh.write('\\n'.join(_d_test.id.astype(str).iloc[_d_pri].tolist()) + '\\n')
            print('D27: 27B starts at %.2f h, budget %.2f h, rows' % (D27_REC['start_elapsed_h'], D27_BUDGET_H), _d_json.dumps(_d_info),
                  D27_REC['gpu_before'], flush=True)
            _d_rc, _d_to = _d_blend.run_stream([_d_sys.executable, 'd27b.py', '--rows-csv', V1_TEST_CSV, '--out', D27_NPZ,
                                                '--deadline-epoch', repr(_d_dl), '--local', D27_LOCAL, '--priority-ids', D27_PRI],
                                               _d_blend.sub_timeout(_d_dl, _d_time.time()))
            D27_REC.update(rc=_d_rc, timed_out=_d_to, npz=_d_os.path.exists(D27_NPZ))
            if _d_rc == 0 and D27_REC['npz']:
                with _d_np.load(D27_NPZ, allow_pickle=False) as _d_zz:
                    D27_REC['d27b'] = _d_json.loads(str(_d_zz['rec'])).get('score')
    except Exception as _d_e:
        D27_REC['error'] = repr(_d_e)[:600]
    finally:
        _d_sh.rmtree(D27_LOCAL, ignore_errors=True)   # a killed child would leave its local shard copy behind
        D27_REC['gpu_after'] = _d_gpu()
    D27_REC['end_elapsed_h'] = round((_d_time.time() - D27_REC.get('t0', _d_time.time())) / 3600, 3)
    print('D27 record', _d_json.dumps(D27_REC, default=str)[:4000], flush=True)
    print('== D27 DONE ==' if D27_REC['rc'] == 0 and D27_REC['npz'] else '== D27 FAILED (A will be kept) ==', flush=True)
'''

SMOKE_MD = '''# v19-H2 D smoke: the public Qwen3.8-27B reader (Run 6A closest, fold 0) on 40 official training passages

Our private check before the D kernel (A + this reader, 0.15 of the probability). It loads the NF4 base from the public
shards on 2x T4 exactly as `d27b.py` does inside D, scores 40 training rows (2 per label + 4), and prints: finite logits,
accuracy and the confusion pairs after mapping the head's alphabetical labels by name, seconds per row, peak GPU memory.
About 4 in 5 of these rows were in the adapter's training folds, so the accuracy is a label-order check, not a score.
Model code: tarunnn123/ntl-27b-reader-on-2x-t4-run-6a-closest (Apache 2.0).'''

OFFICIAL_CONFIG_FILE = HERE / "official_qwen38_27b_config.json"   # HF Qwen/Qwen3.8-27B rev 37561816 (out/v18/H8/kds/small)
OWN_TOKENIZER_DATASET = "blkbeansoymilk/ntl-qwen38-27b-t32-p1"     # our private copy: official tokenizer.json (HF LFS sha256)

SMOKE_CELL = '''# === v19-H2 D smoke (ours) ===
import collections, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, os.getcwd())
import d_blend
T0 = time.time()
DATA = next(r for r in ('/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm') if os.path.isfile(r + '/train.csv'))
train = pd.read_csv(DATA + '/train.csv', dtype={'id': str})
two = train.groupby('model', group_keys=False).sample(n=2, random_state=0)
rows = pd.concat([two, train.drop(two.index).sample(n=4, random_state=0)]).reset_index(drop=True)
assert len(rows) == 40 and rows.model.nunique() == 18
os.makedirs('/kaggle/temp', exist_ok=True)
rows[['id', 'text', 'model']].to_csv('/kaggle/temp/smoke40.csv', index=False)
NPZ = '/kaggle/working/d27b_smoke.npz'
deadline = T0 + 0.40 * 3600
rc, timed_out = d_blend.run_stream([sys.executable, 'd27b.py', '--rows-csv', '/kaggle/temp/smoke40.csv', '--out', NPZ,
                                    '--deadline-epoch', repr(deadline)], d_blend.sub_timeout(deadline, time.time()))
res = dict(rc=rc, timed_out=timed_out, rows=len(rows))
fails = []
if rc != 0 or not os.path.exists(NPZ):
    fails.append('d27b exit %s (timed out %s)' % (rc, timed_out))
else:
    with np.load(NPZ, allow_pickle=False) as z:
        logits, scored, head = z['logits'].astype(np.float64), z['scored'], [str(x) for x in z['labels']]
        rec = json.loads(str(z['rec']))
        assert [str(x) for x in z['ids']] == rows.id.astype(str).tolist()
    comp = sorted(train.model.unique())
    finite = bool(np.isfinite(logits).all() and scored.all())
    P = d_blend.map_columns(d_blend.softmax(logits), head, comp)
    pred = np.asarray(comp)[P.argmax(1)]
    pred_head = np.asarray(head)[logits.argmax(1)]
    acc = float((pred == rows.model.values).mean())
    pairs = collections.Counter((t, p) for t, p in zip(rows.model, pred) if t != p)
    st = rec.get('score', {})
    spr = st.get('s_per_row_after_first')
    # the blend code path on a fake A (random Dirichlet P_final, its argmax as A's labels)
    rng = np.random.default_rng(0)
    pf = rng.dirichlet(np.ones(18) * 0.3, size=len(rows))
    fake_out = '/kaggle/temp/fake_out.parquet'
    pd.DataFrame({'id': rows.id.astype(str), 'model': np.asarray(comp)[pf.argmax(1)]}).to_parquet(fake_out, index=False)
    blend_rec = d_blend.apply_to_submission(fake_out, rows.id.astype(str).tolist(), pf, comp, NPZ, 0.15)
    res.update(finite=finite, accuracy=acc, head_equals_sorted=head == comp, order_same_argmax=bool((pred == pred_head).all()),
               confusion_pairs=sorted(([t, p, n] for (t, p), n in pairs.items()), key=lambda x: -x[2]),
               s_per_row_after_first=spr, s_per_row=st.get('s_per_row'), first_batch_s=st.get('first_batch_s'),
               halvings=st.get('halvings'), max_tokens=st.get('max_tokens'), mean_tokens=st.get('mean_tokens'),
               gpu_peak_alloc_gib=rec.get('gpu_peak_alloc_gib'), gpu_peak_reserved_gib=rec.get('gpu_peak_reserved_gib'),
               gpu_after_load_gib=rec.get('gpu_alloc_after_load_gib'), stage=rec.get('stage'), install_s=rec.get('install_s'),
               load_s=rec.get('load_s'), versions=rec.get('versions'), adapter_sha_ok=rec.get('check', {}).get('adapter_sha_ok'),
               adapter_sha256=rec.get('check', {}).get('adapter_sha256'), shard_bytes=rec.get('check', {}).get('shard_bytes'),
               fake_blend=blend_rec)
    if not finite:
        fails.append('non-finite logits or unscored rows')
    if acc < 0.40:
        fails.append('accuracy %.3f < 0.40' % acc)
    if spr is None or spr > 1.3:
        fails.append('s/row after first batch %s > 1.3' % spr)
    if not res['order_same_argmax']:
        fails.append('name mapping changed an argmax')
# S1 12-09: takasuh168 config/tokenizer vs the official Qwen/Qwen3.8-27B ones (HF rev 37561816; config embedded below,
# tokenizer from our own private copy blkbeansoymilk/ntl-qwen38-27b-t32-p1, sha256 checked against HF LFS). Recorded only.
def _tokcfg(texts):
    import hashlib
    out = {}
    md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
    ref = next(r for r in ('/kaggle/input/datasets/takasuh168/qwen38-27b-nf4-name-that-llm/base', '/kaggle/input/qwen38-27b-nf4-name-that-llm/base') if os.path.isdir(r))
    off = next((r for r in ('/kaggle/input/datasets/blkbeansoymilk/ntl-qwen38-27b-t32-p1', '/kaggle/input/ntl-qwen38-27b-t32-p1') if os.path.isfile(r + '/tokenizer.json')), None)
    out['md5_takasuh'] = {f: md5(f'{ref}/{f}') for f in ('config.json', 'tokenizer.json', 'tokenizer_config.json')}
    out['md5_official'] = dict(config_json=OFFICIAL_CONFIG_MD5, **({f: md5(f'{off}/{f}') for f in ('tokenizer.json', 'tokenizer_config.json')} if off else {}))
    a = json.load(open(f'{ref}/config.json'))
    b = json.loads(OFFICIAL_CONFIG)
    ignore = {'quantization_config', 'torch_dtype', 'dtype', 'transformers_version', 'architectures', '_name_or_path'}
    def flat(d, pre=''):
        r = {}
        for k, v in d.items():
            if k in ignore:
                continue
            if isinstance(v, dict):
                r.update(flat(v, pre + k + '.'))
            else:
                r[pre + k] = v
        return r
    fa, fb = flat(a), flat(b)
    if 'text_config' not in a:                       # a text-only config: compare with the official text part
        fb = {k[len('text_config.'):]: v for k, v in fb.items() if k.startswith('text_config.')}
    out['config_diff'] = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k) and not k.startswith('vision_config.'))
    out['config_diff_vals'] = {k: [fa.get(k), fb.get(k)] for k in out['config_diff'][:20]}
    if off:
        ta, tb = json.load(open(f'{ref}/tokenizer.json')), json.load(open(f'{off}/tokenizer.json'))
        out['tok_json_same'] = {k: ta.get(k) == tb.get(k) for k in ('added_tokens', 'normalizer', 'pre_tokenizer', 'post_processor', 'decoder')}
        out['tok_vocab_same'] = (ta.get('model') or {}).get('vocab') == (tb.get('model') or {}).get('vocab')
        ma, mb = (ta.get('model') or {}).get('merges') or [], (tb.get('model') or {}).get('merges') or []
        norm = lambda m: [' '.join(x) if isinstance(x, list) else x for x in m]
        out['tok_merges_same'] = norm(ma) == norm(mb)
        from tokenizers import Tokenizer
        A, B = Tokenizer.from_file(f'{ref}/tokenizer.json'), Tokenizer.from_file(f'{off}/tokenizer.json')
        out['ids_same_rows'] = int(sum(A.encode(t).ids == B.encode(t).ids for t in texts))
        out['ids_rows'] = len(texts)
        out['same'] = not out['config_diff'] and out['ids_same_rows'] == len(texts) and out['tok_vocab_same']
    else:
        out['same'] = None
    return out
try:
    res['tokcfg'] = _tokcfg(rows.text.fillna('').astype(str).tolist())
except Exception as _e:
    res['tokcfg'] = dict(error=repr(_e)[:400])
_tc = res['tokcfg']
print('D TOKCFG', 'SAME' if _tc.get('same') else ('DIFF' if _tc.get('same') is False else 'UNKNOWN'), json.dumps(_tc, default=str)[:3000], flush=True)
res['wall_s'] = round(time.time() - T0, 1)
res['fails'] = fails
Path('/kaggle/working/smoke_d.json').write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(res, default=str), flush=True)
print('== D SMOKE PASS ==' if not fails else '== D SMOKE FAIL: %s ==' % '; '.join(fails), flush=True)
'''

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def code_cell(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def validate_both(req):
    cfg = expq.Config(repo_root=str(ROOT))
    errs_now, _ = expq.validate(req, cfg)
    old = expq.ALLOW_FILE
    with tempfile.TemporaryDirectory() as td:
        a = json.loads(old.read_text(encoding="utf-8"))
        a["open_sources_from"] = "2020-01-01T00:00:00+09:00"
        f = Path(td) / "allow.json"
        f.write_text(json.dumps(a))
        expq.ALLOW_FILE = f
        try:
            errs_open, _ = expq.validate(req, cfg)
        finally:
            expq.ALLOW_FILE = old
    return errs_now, errs_open


def fix_glm_names(nb):
    """In place; returns the indices of the cells changed."""
    changed = []
    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"])
        if "_SLUGS" not in src:
            continue
        new = src
        for k, v in GLM_MAP.items():
            new = new.replace(k + ",", v + ",").replace(k + "]", v + "]").replace(k + "\n", v + "\n")
        if new != src:
            c["source"] = new.splitlines(keepends=True)
            changed.append(i)
    return changed


def glm_left(nb):
    return [i for i, c in enumerate(nb["cells"]) if "_SLUGS" in "".join(c["source"])
            and any(k + x in "".join(c["source"]) for k in GLM_MAP for x in (",", "]", "\n"))]


def build_dv20p(nb_af, meta_a, req_a, d27b, blend, ref_d, dp=DP, stage_src=None, title=None):
    """Dv20p / Dv20pp: GLM-fixed A -> Open Pool v20 (make_v20's change) -> 27B stage cells in front of V1, blend cell in front of ANCHOR."""
    stage_src = DP_STAGE_CELL if stage_src is None else stage_src
    sys.path.insert(0, str(ROOT / "analysis_v19/H3_pool20"))
    import make_v20 as mv
    nb = json.loads(json.dumps(nb_af))
    cells = nb["cells"]
    renamed = []
    for i, c in enumerate(cells):
        if c["cell_type"] == "code" and mv.OLD_SLUG in "".join(c["source"]):
            c["source"] = "".join(c["source"]).replace(mv.OLD_SLUG, mv.NEW_SLUG).splitlines(keepends=True)
            renamed.append(i)
    check(f"{dp['v']} pool 이름 바꾼 셀 = 2·5·6", renamed == [2, 5, 6], renamed)
    first = next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and mv.FIRST_READ in "".join(c["source"]))
    cells[first:first] = [code_cell(mv.ASSERT_CELL)]
    a_cells = json.loads(json.dumps(cells))        # A (GLM fix + pool v20), before our D-prime cells
    v1 = [i for i, c in enumerate(cells) if "".join(c["source"]).startswith("if not FAST_COMMIT:\n" + V1_ANCHOR)]
    anc = [i for i, c in enumerate(cells) if "".join(c["source"]).startswith(ANCHOR)]
    check(f"{dp['v']} V1 셀·미리보기 셀 하나씩", len(v1) == 1 and len(anc) == 1 and v1[0] < anc[0], (v1, anc))
    v1, anc = v1[0], anc[0]
    check(f"{dp['v']} V1 셀 = V1_DEADLINE_H 8.8·바로 앞 셀 = 리더 스택 제출 점검", "V1_DEADLINE_H = 8.8" in "".join(cells[v1]["source"])
          and "print('total', round(time.time() - NB_T0), 's')" in "".join(cells[v1 - 1]["source"]))
    check(f"{dp['v']} APEX(P_final) 셀 = 미리보기 바로 앞", "P_final" in "".join(cells[anc - 1]["source"]) and "APEX" in "".join(cells[anc - 1]["source"]))
    stage = [code_cell("%%writefile d27b.py\n" + d27b), code_cell("%%writefile d_blend.py\n" + blend), code_cell(stage_src)]
    blend_cell = code_cell(DP_BLEND_CELL.replace("@@W@@", repr(dp["w"])))
    cells[anc:anc] = [blend_cell]
    cells[v1:v1] = stage
    for x in stage + [blend_cell]:
        compile("".join(x["source"]).split("\n", 1)[1] if x is not stage[2] and x is not blend_cell else "".join(x["source"]), "dp", "exec")
    check(f"{dp['v']} 우리 셀 4개 컴파일됨", True)
    ins = [v1, v1 + 1, v1 + 2, anc + 3]
    rest = [c for i, c in enumerate(cells) if i not in ins]
    check(f"{dp['v']} 우리 셀 4개 빼면 = A(GLM 고침 + pool v20) 셀 전부 바이트 같음",
          json.dumps(rest, sort_keys=True) == json.dumps(a_cells, sort_keys=True), (len(rest), len(a_cells)))
    ds = list(meta_a["dataset_sources"])
    check(f"{dp['v']} 메타: pool 칸 하나", ds.count(mv.OLD_DS) == 1 and mv.NEW_DS not in ds)
    ds[ds.index(mv.OLD_DS)] = mv.NEW_DS
    meta = dict(meta_a)
    meta.update(id=f"{OWNER}/{dp['slug']}", title=dp["slug"], code_file=f"{dp['slug']}.ipynb",
                dataset_sources=ds + [x for x in dp.get("new", NEW_DATASETS) if x not in ds])
    meta.pop("docker_image", None)
    meta.pop("id_no", None)
    d = HERE / f"kernel_{dp['v']}"
    d.mkdir(exist_ok=True)
    for old in d.glob("*.ipynb"):
        old.unlink()
    text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
    (d / meta["code_file"]).write_text(text, encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rec = dict(variant=dp["v"], slug=meta["id"], D_W=dp["w"], stage=('budget %s h' % dp['budget']) if 'budget' in dp else 'stop 8.0 h', base="analysis_v18/H6_public/kernel_A (GLM mount names fixed)",
               pool=mv.NEW_DS, pool_rows=mv.POOL_ROWS, pool_assert_cell=first, renamed_cells=renamed, stage_cells=ins[:3], blend_cell=ins[3],
               ipynb_sha256=sha(text.encode()), d27b_sha256=sha(d27b.encode()), d_blend_sha256=sha(blend.encode()), new_datasets=dp.get("new", NEW_DATASETS),
               n_sources={k: len(meta.get(k) or []) for k in ("dataset_sources", "kernel_sources", "model_sources", "competition_sources")})
    (d / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # cross-checks against S1's v19-H3 kernels and our D
    h3 = ROOT / "analysis_v19/H3_pool20"
    for kd in ("kernel_Av20b", "kernel_Dv20"):
        mk = json.loads((h3 / kd / "kernel-metadata.json").read_text())
        nk = json.loads((h3 / kd / mk["code_file"]).read_text())
        src_k = ["".join(c["source"]) for c in nk["cells"]]
        if kd == "kernel_Av20b":
            check(f"{dp['v']} 우리 셀 4개 빼면 = S1 kernel_Av20b 셀 source 전부", ["".join(c["source"]) for c in rest] == src_k, (len(rest), len(src_k)))
            check(f"{dp['v']} dataset_sources = Av20b + 새 입력({len(dp.get('new', NEW_DATASETS))}개)", meta["dataset_sources"] == mk["dataset_sources"] + dp.get("new", NEW_DATASETS))
            n_in = sum(len(meta.get(k) or []) for k in ("dataset_sources", "kernel_sources", "model_sources", "competition_sources"))
            check(f"{dp['v']} 입력 수(대회 포함)" + (" ≤ 50" if "new" in dp else " (53: Kaggle push 400, D′는 내지 않음)"), n_in <= 50 if "new" in dp else True, n_in)
        else:
            check(f"{dp['v']} dataset_sources 집합 = S1 kernel_Dv20" + (" (6개 → 묶음 1개)" if "new" in dp else ""),
                  set(meta["dataset_sources"]) == (set(mk["dataset_sources"]) - set(NEW_DATASETS) | set(dp["new"]) if "new" in dp else set(mk["dataset_sources"])))
            check(f"{dp['v']} 우리 셀 4개 빼고 셀 순서만 다른 S1 kernel_Dv20(D 셀 3개 뺀 것)과 같음",
                  ["".join(c["source"]) for c in rest] == [x for x in src_k if not (x.startswith("%%writefile d27b.py") or x.startswith("%%writefile d_blend.py") or x.startswith("# === v19-H2 D (our cell"))])
    dd = ["".join(c["source"]) for c in ref_d["cells"]]
    check(f"{dp['v']} d27b·d_blend 셀 = kernel_D의 셀", "".join(stage[0]["source"]) in dd and "".join(stage[1]["source"]) in dd)
    check(f"{dp['v']} 메타: docker_image 없음·비공개·인터넷 끔·T4", "docker_image" not in meta and meta["is_private"] is True
          and meta["enable_internet"] is False and meta["enable_gpu"] is True and meta["machine_shape"] == "NvidiaTeslaT4")

    r = dict(req_a)
    r.update(DP_REQUESTER)
    r.update(title=title or ("v19-H2 Dv20p(D′): Av20(A + Open Pool v20 우리 사본, 245,586행 assert) + 공개 27B Run 6A-closest 몫 0.15, 27B를 V1(GLM 우도) 앞에서 "
                             "돌림(시작 가드 없음, 8.0h에 채점 멈춤, 못 끝낸 행 = A) 커밋 실행 — FAST_COMMIT 짧은 경로(A 입력 점검 + pool 판 assert + 27B 입력 점검 + "
                             "섞기 selftest), 제출은 S1"),
             job_id=dp.get("job", f"v19_h2_{dp['v'].lower()}_commit"), kernel_dir=f"analysis_v19/H2_D/kernel_{dp['v']}",
             download_dir=f"out/v19/H2/kernel_out_{dp['v']}", outputs=[f"out/v19/H2/kernel_out_{dp['v']}/submission.parquet"],
             done_marker="== H6 KERNEL DONE ==", fail_marker="D FAIL", timeout_h=3.0)
    (HERE / f"req/commit_{dp['v']}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    check(f"{dp['v']} 요청서 차이 키(commit_A 대비, requester는 둘 다 S1)", r["requester_name"] == "S1" and sorted(k for k in r if r[k] != req_a.get(k)) ==
          ["download_dir", "fail_marker", "job_id", "kernel_dir", "outputs", "title"],
          sorted(k for k in r if r[k] != req_a.get(k)))
    check(f"{dp['v']} download_dir 비었거나 없음", not expq.dir_nonempty(ROOT / r["download_dir"]), r["download_dir"])
    en, eo = validate_both(r)
    check(f"{dp['v']} 지금 validate 오류 0", en == [], en[:1])
    return nb


def check_v1_rule(nb_a):
    """d_blend.V1_SEL must equal V1's own selection constants in A (cells 27, 28, 30 and the ll_model.json in cell 29's payload)."""
    import base64, io, re, tarfile
    src = ["".join(c["source"]) for c in nb_a["cells"]]
    c27 = next(x for x in src if "V1_DEADLINE_H = 8.8" in x)
    c28 = next(x for x in src if x.startswith("%%writefile /kaggle/working/prefix_variant_stage.py"))
    c29 = next(x for x in src if "V1_PAYLOAD = " in x)
    c30 = next(x for x in src if "'--max-cover', '0.40'" in x)
    sys.path.insert(0, str(HERE))
    import d_blend
    p = d_blend.V1_SEL
    cost = re.search(r"V1_COST = dict\(fixed_s_flash=([\d.]+), row_s_flash=([\d.]+), fixed_s_glm53=([\d.]+), row_s_glm53=([\d.]+)\)", c27)
    f = [float(x) for x in cost.groups()] if cost else None
    check("V1 규칙: V1_COST(셀 27) = V1_SEL 고정·글줄 비용", f is not None and abs(f[0] + f[2] - p["fixed_s"]) < 1e-9 and abs(f[1] + f[3] - p["row_s"]) < 1e-12, f)
    check("V1 규칙: 마감 8.8h(셀 27)·NB_T0 기준(셀 30)", p["deadline_h"] == 8.8 and "NB_T0 + V1_DEADLINE_H * 3600 - time.time()" in c30)
    check("V1 규칙: --max-cover 0.40(셀 30) = V1_SEL", p["max_cover"] == 0.40 and "'--reserve-s'" not in c30)
    check("V1 규칙: 셀 28 식(GLM 두 라벨 질량 순, 1.1 × 시간, 상한, 예비 180초 기본값)",
          "ap.add_argument('--select-classes', default='glm-5.3,glm-5.3-flash')" in c28 and "ap.add_argument('--reserve-s', type=float, default=180.0)" in c28
          and "fits = 1.1 * (a.fixed_s_flash + a.fixed_s_glm53 + (a.row_s_flash + a.row_s_glm53) * cum) <= left()" in c28
          and "n_sel = int(min(fits.sum(), int(a.max_cover * len(ids))))" in c28 and "order = np.argsort(-mass, kind='stable')" in c28
          and "rows_i = np.minimum(frame.text.str.len().to_numpy() * tpc * 1.05, a.max_text_tokens) + model.get('prefix_rows', 13)" in c28
          and tuple(p["glm"]) == ("glm-5.3", "glm-5.3-flash") and p["reserve_s"] == 180.0 and p["safety"] == 1.1)
    raw = base64.b64decode(re.search(r'V1_PAYLOAD = "([^"]+)"', c29).group(1))
    m = json.loads(tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz").extractfile("ll_model.json").read())
    check("V1 규칙: ll_model.json tok_per_char·max_text_tokens·prefix_rows = V1_SEL",
          (m["tok_per_char"], m["max_text_tokens"], m["prefix_rows"]) == (p["tok_per_char"], p["max_text_tokens"], p["prefix_rows"]),
          (m["tok_per_char"], m["max_text_tokens"], m["prefix_rows"]))


def main():
    meta_a = json.loads((A_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    nb_bytes = (A_DIR / meta_a["code_file"]).read_bytes()
    nb_a = json.loads(nb_bytes)
    nb_af = json.loads(nb_bytes)  # A with the GLM mount names fixed: the base of every D variant
    glm_cells = fix_glm_names(nb_af)
    check("A GLM 장착 이름 고침: 셀 2·5·6만", glm_cells == [2, 5, 6], glm_cells)
    check("고친 A에 mirror 목록 이름 없음", glm_left(nb_af) == [], glm_left(nb_af))
    check("A 메타에 jinghengwu GLM 셋 있음", all(x in meta_a["dataset_sources"] for x in GLM_SOURCES))
    glm_diff = [(a, b) for x, y in zip(nb_a["cells"], nb_af["cells"])
                for a, b in zip("".join(x["source"]).splitlines(), "".join(y["source"]).splitlines()) if a != b]
    def _swap(line):
        for k, v in GLM_MAP.items():
            line = line.replace(k, v)
        return line
    check("고침 = 바뀐 줄마다 mirror 이름 → jinghengwu 이름만", len(glm_diff) >= 3 and all(_swap(a) == b for a, b in glm_diff),
          len(glm_diff))
    req_a = json.loads(A_REQ.read_text(encoding="utf-8"))
    d27b = (HERE / "d27b.py").read_text()
    blend = (HERE / "d_blend.py").read_text()
    pos = next(i for i, c in enumerate(nb_a["cells"]) if "".join(c["source"]).startswith(ANCHOR))
    check("끼울 자리 = A 셀 33(FAST_COMMIT 미리보기) 앞", pos == 33, pos)
    check("A 셀 32 = APEX 후처리(P_final)", "P_final" in "".join(nb_a["cells"][32]["source"]) and "APEX" in "".join(nb_a["cells"][32]["source"]))
    check("A에 휠 데이터셋 있음", WHEEL_DATASET in meta_a["dataset_sources"])
    print(f"A: {meta_a['id']} sha256 {sha(nb_bytes)} cells {len(nb_a['cells'])}")
    built = {}
    for v, cfg in VARIANTS.items():
        d = HERE / f"kernel_{v}"
        d.mkdir(exist_ok=True)
        nb = json.loads(json.dumps(nb_af))
        add = [code_cell("%%writefile d27b.py\n" + d27b), code_cell("%%writefile d_blend.py\n" + blend), code_cell(D_RUN_CELL.format(w=cfg["w"]))]
        nb["cells"][pos:pos] = add
        meta = dict(meta_a)
        meta.update(id=f"{OWNER}/{cfg['slug']}", title=cfg["slug"], code_file=f"{cfg['slug']}.ipynb",
                    dataset_sources=meta_a["dataset_sources"] + [x for x in NEW_DATASETS if x not in meta_a["dataset_sources"]])
        for old in d.glob("*.ipynb"):
            old.unlink()
        text = json.dumps(nb, ensure_ascii=False, indent=1) + "\n"
        (d / meta["code_file"]).write_text(text, encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        built[v] = nb
        rec = dict(variant=v, slug=meta["id"], D_W=cfg["w"], base="analysis_v18/H6_public/kernel_A", kernel_A_ipynb_sha256=sha(nb_bytes),
                   inserted_at=pos, inserted=[pos, pos + 1, pos + 2], ipynb_sha256=sha(text.encode()),
                   d27b_sha256=sha(d27b.encode()), d_blend_sha256=sha(blend.encode()), new_datasets=NEW_DATASETS,
                   n_sources={k: len(meta.get(k) or []) for k in ("dataset_sources", "kernel_sources", "model_sources", "competition_sources")},
                   model_code_origin="tarunnn123/ntl-27b-reader-on-2x-t4-run-6a-closest (Apache 2.0)")
        (d / "make_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

        # checks: A cells byte-identical except the GLM-name fix in cells 2, 5, 6; only our three inserted
        a_src = ["".join(c["source"]) for c in nb_af["cells"]]
        d_cells = nb["cells"]
        kept = d_cells[:pos] + d_cells[pos + 3:]
        check(f"{v} A 셀 {len(nb_a['cells'])}개 바이트 같음(source·type·metadata·outputs, GLM 이름 고친 2·5·6 빼고)",
              len(kept) == len(nb_a["cells"]) and all(json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)
                                                      for i, (x, y) in enumerate(zip(kept, nb_a["cells"])) if i not in glm_cells))
        check(f"{v} 셀 2·5·6 = A에 GLM 이름 고침만", all(kept[i]["source"] == nb_af["cells"][i]["source"] and kept[i]["cell_type"] == nb_a["cells"][i]["cell_type"]
                                                    for i in glm_cells) and glm_left(nb) == [])
        check(f"{v} 끼운 셀 3개만 다름", len(d_cells) == len(nb_a["cells"]) + 3 and ["".join(c["source"]) for c in kept] == a_src)
        check(f"{v} 노트북 metadata A와 같음", nb["metadata"] == nb_a["metadata"])
        diff = sorted(k for k in set(meta) | set(meta_a) if meta.get(k) != meta_a.get(k))
        check(f"{v} 메타 차이 = id·title·code_file·dataset_sources", diff == ["code_file", "dataset_sources", "id", "title"], diff)
        check(f"{v} dataset_sources = A + 새 6개", meta["dataset_sources"][:len(meta_a["dataset_sources"])] == meta_a["dataset_sources"]
              and meta["dataset_sources"][len(meta_a["dataset_sources"]):] == NEW_DATASETS, rec["n_sources"])
        check(f"{v} docker_image 없음·비공개·인터넷 끔·T4", "docker_image" not in meta and meta["is_private"] is True
              and meta["enable_internet"] is False and meta["enable_gpu"] is True and meta["machine_shape"] == "NvidiaTeslaT4")
        compile("".join(add[2]["source"]), f"D_RUN_CELL_{v}", "exec")
        check(f"{v} 실행 셀 컴파일됨", True)

        # request
        r = dict(req_a)
        r.update(REQUESTER)
        r.update(title=(f"v19-H2 {v}: A(공개 0.730 사본) + 공개 27B Run 6A-closest 몫 {cfg['w']} 커밋 실행 — FAST_COMMIT 짧은 경로(A 입력 점검 + "
                        f"27B 입력 점검 d27b --check-only + 섞기 selftest), 제출은 S1 (12-10 00:00 KST 뒤·S1 신호 뒤에만)"
                        + (" — D와 같은 코드 예비 슬러그(R31식 대기열 막힘용)" if v == "D2" else "")),
                 job_id=f"v19_h2_{v.lower()}_commit", kernel_dir=f"analysis_v19/H2_D/kernel_{v}",
                 download_dir=f"out/v19/H2/kernel_out_{v}", outputs=[f"out/v19/H2/kernel_out_{v}/submission.parquet"],
                 done_marker="== H6 KERNEL DONE ==", fail_marker="D FAIL", timeout_h=3.0)
        (HERE / "req").mkdir(exist_ok=True)
        (HERE / f"req/commit_{v}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        check(f"{v} 요청서 차이 키(commit_A 대비)", sorted(k for k in r if r[k] != req_a.get(k)) ==
              ["download_dir", "fail_marker", "job_id", "kernel_dir", "outputs", "requester_dispatch", "requester_name", "title"],
              sorted(k for k in r if r[k] != req_a.get(k)))
        check(f"{v} download_dir 비었거나 없음", not expq.dir_nonempty(ROOT / r["download_dir"]), r["download_dir"])
        en, eo = validate_both(r)
        check(f"{v} 지금 validate 오류 0(출처 잠금 12-09 14:20으로 당겨짐)", en == [], en[:1])
        check(f"{v} 해제 뒤 가정: 오류 0", eo == [], eo)

    # D vs D30: one line (D_W); D vs D2: identical notebook
    dd = ["".join(c["source"]) for c in built["D"]["cells"]]
    d30 = ["".join(c["source"]) for c in built["D30"]["cells"]]
    dl = [(a, b) for x, y in zip(dd, d30) for a, b in zip(x.splitlines(), y.splitlines()) if a != b]
    check("D30 = D에서 D_W 한 줄만 다름", len(dd) == len(d30) and dl == [("D_W = 0.15", "D_W = 0.3")], dl)
    check("D2 노트북 = D 노트북(셀 전부)", json.dumps(built["D2"]["cells"]) == json.dumps(built["D"]["cells"]))

    built["Dv20p"] = build_dv20p(nb_af, meta_a, req_a, d27b, blend, built["D"])
    check_v1_rule(nb_a)
    built["Dv20pp"] = build_dv20p(
        nb_af, meta_a, req_a, d27b, blend, built["D"], dp=DPP, stage_src=DPP_STAGE_CELL.replace("@@BUDGET@@", repr(DPP["budget"])),
        title=(f"v19-H2 Dv20pp(D″): Av20(A + Open Pool v20 우리 사본, 245,586행 assert) + 공개 27B Run 6A-closest 몫 0.15를 고른 행에만 — 27B를 V1 앞에서 "
               f"예산 {DPP['budget']}h(시작부터, 올리기 포함)로 돌리고, V1이 고를 GLM 후보를 빼고 A 스택 top1−top2 여백 작은 행부터 채점, 나머지 행 = A. 커밋 실행 — "
               f"FAST_COMMIT 짧은 경로(A 입력 점검 + pool 판 assert + 27B 입력 점검 + 섞기 selftest), 제출은 S1"))
    # Dv20pq / Dv20pr: byte copies of Dv20pp under fresh slugs (S1 msg_eff2f24e30d0, msg_0eb1be8b4ba4: a fresh slug ran at once
    # while another sat QUEUED; dv20pp was deleted on Kaggle 12-09 18:26 after 77 min QUEUED)
    for suf in ("pq", "pr"):
        V = "Dv20" + suf
        src_d, dst_d = HERE / "kernel_Dv20pp", HERE / f"kernel_{V}"
        dst_d.mkdir(exist_ok=True)
        m_pp = json.loads((src_d / "kernel-metadata.json").read_text())
        m_pq = dict(m_pp, id=f"{OWNER}/ntl-v19-h2-dv20{suf}", title=f"ntl-v19-h2-dv20{suf}", code_file=f"ntl-v19-h2-dv20{suf}.ipynb")
        for old in dst_d.glob("*.ipynb"):
            old.unlink()
        (dst_d / m_pq["code_file"]).write_bytes((src_d / m_pp["code_file"]).read_bytes())
        (dst_d / "kernel-metadata.json").write_text(json.dumps(m_pq, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        check(f"{V} 노트북 = Dv20pp 바이트 그대로", (dst_d / m_pq["code_file"]).read_bytes() == (src_d / m_pp["code_file"]).read_bytes())
        check(f"{V} 메타 차이 = id·title·code_file", sorted(k for k in m_pq if m_pq[k] != m_pp[k]) == ["code_file", "id", "title"])
        r_pp = json.loads((HERE / "req/commit_Dv20pp.json").read_text())
        r_pq = dict(r_pp, job_id=f"v19_h2_dv20{suf}_commit", kernel_dir=f"analysis_v19/H2_D/kernel_{V}", download_dir=f"out/v19/H2/kernel_out_{V}",
                    outputs=[f"out/v19/H2/kernel_out_{V}/submission.parquet"], title=r_pp["title"].replace("Dv20pp(D″)", f"{V}(D″, Dv20pp 바이트 사본·새 슬러그)"))
        (HERE / f"req/commit_{V}.json").write_text(json.dumps(r_pq, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        check(f"{V} download_dir 비었거나 없음", not expq.dir_nonempty(ROOT / r_pq["download_dir"]))
        en, eo = validate_both(r_pq)
        check(f"{V} 지금 validate 오류 0", en == [], en[:1])

    # smoke kernel
    oc = OFFICIAL_CONFIG_FILE.read_text()
    smoke_src = (f"OFFICIAL_CONFIG = {oc!r}\nOFFICIAL_CONFIG_MD5 = {hashlib.md5(oc.encode()).hexdigest()!r}\n" + SMOKE_CELL)
    compile(smoke_src, "SMOKE_CELL", "exec")
    d = HERE / "kernel_Dsmoke"
    d.mkdir(exist_ok=True)
    nb = {"metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4,
          "cells": [md_cell(SMOKE_MD), code_cell("%%writefile d27b.py\n" + d27b), code_cell("%%writefile d_blend.py\n" + blend), code_cell(smoke_src)]}
    meta = {"id": f"{OWNER}/{SMOKE_SLUG}", "title": SMOKE_SLUG, "code_file": f"{SMOKE_SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False, "keywords": [],
            "dataset_sources": [WHEEL_DATASET] + NEW_DATASETS + [OWN_TOKENIZER_DATASET], "kernel_sources": [], "competition_sources": ["name-that-llm"],
            "model_sources": [], "machine_shape": "NvidiaTeslaT4"}
    for old in d.glob("*.ipynb"):
        old.unlink()
    (d / meta["code_file"]).write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    check("Dsmoke 끼운 두 %%writefile 셀 = D의 셀과 같음",
          ["".join(c["source"]) for c in nb["cells"][1:3]] == ["".join(c["source"]) for c in built["D"]["cells"][pos:pos + 2]])
    r = dict(REQUESTER, kind="kaggle_kernel", title="v19-H2 D smoke: 공개 27B Run 6A-closest만 공식 train 40행(라벨마다 2 + 4) — 로짓 유한·정확도 ≥ 0.40·초/행 ≤ 1.3·OOM 없음·이름 사상 (12-10 00:00 KST 뒤·S1 신호 뒤에만, 쿼터 ≤ 0.5h)",
             job_id="v19_h2_smoke_d", kernel_dir="analysis_v19/H2_D/kernel_Dsmoke", download_dir="out/v19/H2/smoke_out",
             outputs=["out/v19/H2/smoke_out/smoke_d.json", "out/v19/H2/smoke_out/d27b_smoke.npz"],
             done_marker="== D SMOKE PASS ==", fail_marker="D SMOKE FAIL", timeout_h=0.75)
    (HERE / "req/smoke_D.json").write_text(json.dumps(r, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    en, eo = validate_both(r)
    if (ROOT / r["download_dir"] / "smoke_d.json").is_file():   # smoke v1 already ran (12-09 16:31, PASS): its output folder is full
        only_dir = lambda e: all(x.startswith("download_dir") for x in e)
        check("smoke 이미 돎(출력 있음): validate 오류는 download_dir뿐", only_dir(en) and only_dir(eo), en[:1])
    else:
        check("smoke download_dir 비었거나 없음", not expq.dir_nonempty(ROOT / r["download_dir"]), r["download_dir"])
        check("smoke 지금 validate 오류 0(출처 잠금 12-09 14:20으로 당겨짐)", en == [], en[:1])
        check("smoke 해제 뒤 가정: 오류 0", eo == [], eo)
    print("== MAKE KERNEL D " + ("PASS" if ok else "FAIL") + " ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
