"""v24-H3 R80 CPU smoke: run the moved V54 steps (1)(2)(3) from the BUILT notebook on synthetic data.
Checks: no exception on consistent inputs, (1) changes only queue rows, never locked, <= N/100, (2)(3) only remove switches.
Use: .venv/bin/python -I analysis_v24/H3_knob/smoke_h3.py [key] | tee analysis_v24/H3_knob/logs/smoke_<key>.log
"""
import json, sys, tempfile, textwrap
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
KEY = sys.argv[1] if len(sys.argv) > 1 else "r1k01"
nb = json.loads((HERE / f"kernel_{KEY}" / f"ntl-v24-h3-{KEY}.ipynb").read_bytes())
tmp = Path(tempfile.mkdtemp(prefix="h3smoke-"))
for c in nb["cells"]:
    s = c["source"]
    if c["cell_type"] == "code" and s.startswith("%%writefile"):
        first, _, body = s.partition("\n"); (tmp / Path(first.split()[-1]).name).write_text(body)
sys.path.insert(0, str(tmp))
import availability, collision, duel_apply, sibling_variant, atlas_rules  # noqa: E402

rng = np.random.default_rng(0)
N, L = 2400, [f"m{i:02d}" for i in range(18)]
# prompt groups of 6..18 replies, each reply by a distinct author (the 'one author per prompt' structure)
groups, truth, texts = [], [], []
g = 0
while len(groups) < N:
    k = int(rng.integers(6, 19)); auth = rng.permutation(18)[:k]
    for a in auth:
        groups.append(g); truth.append(a)
        texts.append(" ".join([f"topic{g}w{j}" for j in range(8)] + [f"style{a}x{int(rng.integers(0, 3))}"] +
                              [f"filler{int(rng.integers(0, 4000))}" for _ in range(20)]))
    g += 1
groups, truth, texts = np.array(groups[:N]), np.array(truth[:N]), texts[:N]
frame = pd.DataFrame({"id": [f"r{i:05d}" for i in range(N)], "text": texts})
logits = rng.normal(0, 1, (N, 18)); logits[np.arange(N), truth] += 2.0

# collision z: true structure (distinct authors per group) -> positive deficit; shuffled groups -> near 0
p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
z_true = collision.evidence(p, groups); z_shuf = collision.evidence(p, rng.permutation(groups))
print(f"collision z: real groups {z_true:.2f}, shuffled {z_shuf:.2f}")
scores = {k: logits * w for k, w in (("q14v5", 3), ("q8v5", 2), ("ll8v5", 1))}
peers = availability.save_peers(scores, groups, True)
print("save_peers keys", sorted(peers), "collision_deficit", float(peers["collision_deficit"]))
assert availability.save_peers(scores, groups, False) == {}

# ATLAS queue: top-2 rows with small gap, current = top1 or (after ATLAS) the challenger
order = np.argsort(-logits, 1)[:, :2]; gap_all = logits[np.arange(N), order[:, 0]] - logits[np.arange(N), order[:, 1]]
locked = np.zeros(N, bool); locked[rng.choice(N, 100, replace=False)] = True
rows = np.flatnonzero((gap_all < 1.0) & ~locked)[:400]; pairs = order[rows]; gaps = gap_all[rows]
votes = rng.normal(-0.5, 1.5, len(rows))  # ~15 % ATLAS switches (under the 25 % pair limit)
margin = atlas_rules.WEIGHT * votes - gaps
prior_ids = logits.argmax(1)
cur = prior_ids.copy(); cur[rows] = pairs[np.arange(len(rows)), (margin > 0).astype(int)]
print("queue", len(rows), "ATLAS switches", int((margin > 0).sum()))
gf = tmp / "final-logits.npz"
np.savez(gf, ids=frame.id.values.astype("U"), labels=np.array(L), logits=logits, **peers)
ch, stage = availability.final_claims(gf, frame, L, logits, cur, rows, pairs, margin, locked, np.zeros(len(rows), bool))
print("final_claims stage", stage, "changes", int(ch.sum()), "limit", N // 100)
assert ch.dtype == bool and ch.shape == (len(rows),) and int(ch.sum()) <= N // 100
np.savez(gf.with_name("weak.npz"), ids=frame.id.values.astype("U"), labels=np.array(L), logits=logits,
         prompt_group=groups, collision_deficit=np.float64(1.0))
ch2, st2 = availability.final_claims(gf.with_name("weak.npz"), frame, L, logits, cur, rows, pairs, margin, locked, np.zeros(len(rows), bool))
assert st2 == "weak group evidence" and not ch2.any(); print("weak evidence ->", st2)

# (2) style veto: only removes changes
first = margin > 0; review = first.copy(); flip = rng.random(len(rows)) < 0.05; review[flip] = ~review[flip]
style = rng.normal(0, 1, (N, 18))
allowed = duel_apply.confirm_challenger(frame, L, rows, pairs, first, review, (tuple(frame.id), tuple(L), style))
assert not (allowed & ~(first != review)).any()
print(f"confirm_challenger: review changes {int((first != review).sum())}, allowed {int(allowed.sum())}")
assert (duel_apply.confirm_challenger(frame, L, rows, pairs, first, review, None) == (first != review)).all()

# (1) end to end through check_neighbors with a saved prediction file
out = tmp / "submission.parquet"
def validate(path):
    f = pd.read_parquet(path); assert f.columns.tolist() == ["id", "model"] and f.id.tolist() == frame.id.tolist(); return f
prior = pd.DataFrame({"id": frame.id, "model": np.array(L)[prior_ids]})
pd.DataFrame({"id": frame.id, "model": np.array(L)[cur]}).to_parquet(out, index=False)
report = {}
old = margin > 0
duel_apply.check_neighbors(gf, frame, str(out), validate, L, logits, locked, prior, False, (tuple(frame.id), tuple(L), style),
                           rows, pairs, gaps, votes, old, old.copy(), margin.copy(), report)
after = np.array([L.index(x) for x in validate(out).model])
nchg = int((after != cur).sum())
print("check_neighbors report", report, "| changed rows", nchg)
assert nchg == report["peer_changes"] <= N // 100 and set(np.flatnonzero(after != cur)) <= set(rows) and not (after != cur)[locked].any()

# sibling_variant.choose(return_margin=True) keeps the old choice output
trn = pd.DataFrame({"prompt_id": np.repeat(np.arange(N // 18 + 1), 18)[:N]})
ll = -np.abs(rng.normal(2, 0.3, (N, 18))); lens = rng.integers(50, 380, N)
sz = rng.integers(50, 380, len(rows)); vals = -np.abs(rng.normal(2, 0.3, (len(rows), 2)))
c1 = sibling_variant.choose(trn, ll, truth, lens, L, pairs, gaps, sz, vals, votes)
c2, rv = sibling_variant.choose(trn, ll, truth, lens, L, pairs, gaps, sz, vals, votes, return_margin=True)
assert (c1 == c2).all() and rv.shape == (len(rows),); print("sibling choose return_margin ok")

# (3) GPT-5.6 consensus: exec corroborate_gpt from the CLM cell
cell = next((c["source"] for c in nb["cells"] if "def corroborate_gpt" in c["source"]), None)
if cell is None:
    assert "record_gpt_views" not in "".join(c["source"] for c in nb["cells"]); print("(3) not in this build: skipped"); print("SMOKE OK", KEY); sys.exit(0)
lines = cell.split("\n"); i0 = next(i for i, l in enumerate(lines) if "def corroborate_gpt" in l)
ind = len(lines[i0]) - len(lines[i0].lstrip()); body = [lines[i0]]
for l in lines[i0 + 1:]:
    if l.strip() and len(l) - len(l.lstrip()) <= ind: break
    body.append(l)
ns = {"np": np}; exec(textwrap.dedent("\n".join(body)), ns)
G4 = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]
m = 300; ixr = rng.choice(N, m, replace=False)
blend = rng.normal(0, 1, (N, 4)); native = rng.normal(0, 1, (N, 4)); valid = rng.random(N) > 0.05
fl = tmp / "fl.npz"; np.savez(str(fl) + ".gpt-views.npz", ids=np.asarray(frame.id.tolist(), dtype=str), names=np.array(G4), blend=blend, native=native, valid=valid)
pri = rng.normal(0, 1, (m, 4)); tag = rng.dirichlet(np.ones(4), m)
oldg = np.array(G4)[pri.argmax(1)]; full = np.array(G4)[(pri + 0.60 * np.log(tag + 1e-9)).argmax(1)]
res = ns["corroborate_gpt"](fl, frame.id, G4, ixr, pri, tag, oldg, full)
assert np.all((res == full) | (res == oldg)) and ((res != full) <= (oldg != full)).all()
print(f"corroborate_gpt: tag reversals {int((oldg != full).sum())}, kept incumbents {int((res != full).sum())}")
print("SMOKE OK", KEY)
# positive case: both saved views rank the incumbent first -> some tag reversals are cancelled
blend[ixr] = pri * 5; native[ixr] = pri * 5
np.savez(str(fl) + ".gpt-views.npz", ids=np.asarray(frame.id.tolist(), dtype=str), names=np.array(G4), blend=blend, native=native, valid=valid)
res = ns["corroborate_gpt"](fl, frame.id, G4, ixr, pri, tag, oldg, full)
assert np.all((res == full) | (res == oldg)) and ((res != full) <= (oldg != full)).all() and (res != full).any()
print(f"corroborate_gpt (views agree): tag reversals {int((oldg != full).sum())}, kept incumbents {int((res != full).sum())} (5.5 rows untouched:",
      bool(((res != full) & ((oldg == 'gpt-5.5') | (full == 'gpt-5.5'))).sum() == 0), ")")
print("SMOKE OK positive", KEY)
