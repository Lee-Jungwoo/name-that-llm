"""v24-H8 CPU rehearsal (design input, no GPU): den42pin's own kimi_worker.prepare_pass + stream_author.balanced_splits + kimi_reader.Tok
(real Kimi-K3 tiktoken.model, python-regex fallback) on train texts as a stand-in for the hidden test queue (random order, seed 0).
Counts how many whole passages one Kimi pass reads at KIMI_POSITIONS = 104k / 140k / 160k / 250k and checks the two-card split guard.
    out/venv_torch/venv/bin/python -I analysis_v24/H8_kimicov/rehearse_h8.py | tee analysis_v24/H8_kimicov/logs/rehearse_h8.log
"""
import json, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
NB = ROOT / "analysis_v23/H4_pinned/kernel_den42pin/ntl-v23-h4-den42pin.ipynb"
TOK = ROOT / "out/v21/H35/ext/kimi_meta/int3-t4-p0/tiktoken.model"
cs = ["".join(c["source"]) for c in json.loads(NB.read_text())["cells"] if c["cell_type"] == "code"]
mods = {s.split("\n", 1)[0].split()[1]: s.split("\n", 1)[1] for s in cs if s.startswith("%%writefile")}
tmp = Path(tempfile.mkdtemp())
for m in ("kimi_reader.py", "kimi_worker.py", "kimi_plan.py", "stream_author.py"):
    (tmp / m).write_text(mods[m])
sys.path.insert(0, str(tmp))
import kimi_reader, kimi_worker, kimi_plan  # noqa: E402

print("den42pin KIMI_POSITIONS", kimi_plan.KIMI_POSITIONS, "GLM_POSITIONS_FOR_KIMI", kimi_plan.GLM_POSITIONS_FOR_KIMI)
tok = kimi_reader.Tok(TOK)
print("tokenizer kind", tok.kind)
tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv", dtype={"id": str})
frame = tr[["id", "text"]].copy(); frame["text"] = frame.text.fillna("").astype(str)
order = np.random.default_rng(0).permutation(len(frame))
lens = np.array([min(len(tok.encode(t)), 512) for t in frame.text])
print(f"train rows {len(frame)}; Kimi tokens/row (cap 512): median {int(np.median(lens))}, mean {lens.mean():.1f}, p90 {int(np.percentile(lens, 90))}, "
      f"rows <=16 tokens {int((lens <= 16).sum())}")
prefix = [163589]  # only prefix[-1] is used by prepare_pass
class T:  # prepare_pass calls tokenizer.encode(text)
    encode = staticmethod(tok.encode)
res = {}
for limit in (104_000, 140_000, 160_000, 250_000):
    try:
        rows, seqs, splits = kimi_worker.prepare_pass(frame, order, T, prefix, ["cuda:0", "cuda:1"], limit)
        loads = [int(sum(len(seqs[j]) for j in part)) for _, part in splits]
        pos = int(sum(map(len, seqs)))
        test_rows = len(rows) * 4052 / len(frame) if False else len(rows)
        print(f"KIMI_POSITIONS {limit:>7,}: rows {len(rows):5d} = {len(rows)/4052:.1%} of 4,052 test rows (if the queue is that long), "
              f"positions {pos:,}, per-card loads {loads} (guard <= {limit//2:,}) OK")
        res[limit] = dict(rows=len(rows), positions=pos, loads=loads)
    except Exception as e:
        print(f"KIMI_POSITIONS {limit:>7,}: RAISES {e!r}")
        res[limit] = dict(error=repr(e))
(Path(__file__).parent / "logs/rehearse_h8.json").write_text(json.dumps(res, indent=1) + "\n")
print("REHEARSE H8 DONE")
