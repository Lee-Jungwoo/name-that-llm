"""v24-H3 R1k-01: den42pin (R100 pinned) + kirilltym V54 steps (1) neighbor vote (2) style veto on ATLAS sibling switches
(3) GPT-5.6 consensus. V54 = den42 v42 + these + ntl_budget (shared deadline) + Kimi head cleanup; only (1)(2)(3) are moved,
ntl_budget lines are reverted to den42's. Writes kernel dir, cell diff log, expq requests. No network.
Use: .venv/bin/python -I analysis_v24/H3_knob/make_h3.py | tee analysis_v24/H3_knob/logs/make_h3.log
"""
import ast, difflib, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
DEN = ROOT / "analysis_v23/H4_pinned/kernel_den42pin"
DEN_SHA = "10eb5a5316372824178991aea7239a1299ac84431576c9ca9410d8d0b3a390b8"
KIR = ROOT / "out/v24/H3/pull_kir54/glm-kimi-atlas-which-vote-changed-the-score.ipynb"
KIR_SHA = "6fa16b696e74e04610d2cf5837971337010c9166c676b513f5778f49def35072"
DISPATCH = "ctx_7688be42c3f5"
KEY = sys.argv[1] if len(sys.argv) > 1 else "r1k01"
STEPS = {"r1k01": "123", "r1k02": "1"}[KEY]        # r1k02 = (1) only (verdict '= 0.744' follow-up)
SLUG = f"ntl-v24-h3-{KEY}"
sha = lambda b: hashlib.sha256(b).hexdigest()

db = (DEN / "ntl-v23-h4-den42pin.ipynb").read_bytes(); assert sha(db) == DEN_SHA
kb = KIR.read_bytes(); assert sha(kb) == KIR_SHA, sha(kb)
den = json.loads(db); kir = json.loads(kb)
assert json.dumps(den, separators=(",", ":"), ensure_ascii=False).encode() == db   # byte round trip
src = lambda nb, i: nb["cells"][i]["source"]
head = lambda s: s.split("\n", 1)[0]

# den42 cell index -> V54 cell index (checked by first line / content)
D = dict(qwen=6, pngy=10, infer=19, clm=42, sib=46, duel=47, atlas=48)
K = dict(avail=12, coll=13, pngy=21, infer=31, clm=59, sib=64, duel=65, atlas=66)
for k in ("pngy", "infer", "sib", "duel"):
    assert head(src(den, D[k])) == head(src(kir, K[k])) and head(src(den, D[k])).startswith("%%writefile"), k
assert head(src(den, D["qwen"])) == "%%writefile qwen_groups.py"
assert head(src(kir, K["avail"])) == "%%writefile availability.py" and head(src(kir, K["coll"])) == "%%writefile collision.py"
assert "def corroborate_gpt" in src(kir, K["clm"]) and "_clm_member(" in src(den, D["clm"])
assert "compare_final_pairs(" in src(den, D["atlas"]) and "style_hint=" in src(kir, K["atlas"])


def tail(s):
    return s[len(s.rstrip("\n")):]


def revert_budget(s, pairs):
    for a, b in pairs:
        assert a in s, a
        s = s.replace(a, b)
    s = "\n".join(l for l in s.split("\n") if l.strip() != "ntl_budget.check()")
    assert "ntl_budget" not in s
    return s


def keep_den_tail(new, old):
    return new.rstrip("\n") + tail(old)


new = {}
# (1)+(3) infer.py: save_peers (prompt_group, collision z) and record_gpt_views; V54 file has no ntl_budget
inf = src(kir, K["infer"]); assert "ntl_budget" not in inf
# (2) pngy_residual.style_evidence; (2) sibling_variant.choose(return_margin)
pn = src(kir, K["pngy"]); sb = src(kir, K["sib"]); assert "ntl_budget" not in pn + sb
duel = revert_budget(src(kir, K["duel"]), [
    ("import ntl_budget\n", "import subprocess\n"),
    ("process = ntl_budget.start(", "process = subprocess.Popen("),
    ("if ntl_budget.finish(process) != 0:", "if process.wait() != 0:"),
    ("ntl_budget.release(process)", "process.wait()"),
])
clm = revert_budget(src(kir, K["clm"]), [
    (", timeout=min(20., ntl_budget.check())", ""),
    ("if CLM_W == 0 or ntl_budget.remaining() <= 0:", "if CLM_W == 0:"),
    ("ntl_budget.start(", "subprocess.Popen("),
    ("ntl_budget.finish(_p)", "_p.wait()"),
    ("ntl_budget.release(_p)\n                    _lg.close()", "if _p.poll() is None:\n                        _p.wait()"),
])
atl = revert_budget(src(kir, K["atlas"]), [("if USE_ATLAS and ntl_budget.remaining() > 0:", "if USE_ATLAS:")])



def patch_only(a, b, keep):
    """Apply only the den42 -> V54 replace/insert blocks whose new text passes keep(text)."""
    al, bl = a.split("\n"), b.split("\n"); out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, al, bl, autojunk=False).get_opcodes():
        if op == "equal" or not keep("\n".join(bl[j1:j2])):
            out += al[i1:i2]
        else:
            out += bl[j1:j2]
    return "\n".join(out)


if STEPS == "123":
    new = dict(infer=inf, pngy=pn, sib=sb, duel=duel, clm=clm, atlas=atl)
else:   # (1) only: neighbor vote; no style_hint (confirm_challenger(None) = den42 sibling review), no GPT views, CLM/pngy = den42
    inf1 = patch_only(src(den, D["infer"]), inf, lambda t: "gpt" not in t and "early_blend" not in t)
    assert "save_peers" in inf1 and "record_gpt_views" not in inf1 and "early_blend" not in inf1
    atl1 = "\n".join(l for l in atl.split("\n") if "style_hint=" not in l); assert "group_file=FINAL_LOGITS" in atl1
    new = dict(infer=inf1, sib=sb, duel=duel, atlas=atl1)
new = {k: keep_den_tail(v, src(den, D[k])) for k, v in new.items()}

out_nb = json.loads(db)
for k, v in new.items():
    out_nb["cells"][D[k]]["source"] = v
ids = {c.get("id") for c in den["cells"]}
ins = []
for k in ("avail", "coll"):
    c = dict(den["cells"][D["qwen"]])          # same keys/metadata as a den42 %%writefile cell
    c["source"] = keep_den_tail(src(kir, K[k]), src(den, D["qwen"]))
    c["id"] = hashlib.sha1(c["source"].encode()).hexdigest()[:8]; assert c["id"] not in ids
    c["outputs"] = []; c["execution_count"] = None
    ins.append(c)
out_nb["cells"][D["qwen"] + 1:D["qwen"] + 1] = ins

kd = HERE / f"kernel_{KEY}"; kd.mkdir(exist_ok=True)
ob = json.dumps(out_nb, separators=(",", ":"), ensure_ascii=False).encode()
(kd / f"{SLUG}.ipynb").write_bytes(ob)
meta = json.loads((DEN / "kernel-metadata.json").read_text())
old_meta = dict(meta)
meta.update(id=f"blkbeansoymilk/{SLUG}", title=SLUG, code_file=f"{SLUG}.ipynb")
(kd / "kernel-metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

# ---- R80 CPU check ----
print(f"===== {KEY}: den42pin (sha {DEN_SHA[:12]}) + kirilltym V54 (sha {KIR_SHA[:12]}) steps {STEPS} -> blkbeansoymilk/{SLUG}")
print("ipynb sha256", sha(ob), "bytes", len(ob), "cells", len(den["cells"]), "->", len(out_nb["cells"]))
assert {k: meta[k] for k in meta if k not in ("id", "title", "code_file")} == {k: old_meta[k] for k in old_meta if k not in ("id", "title", "code_file")}
print("kernel-metadata: only id/title/code_file changed; docker", meta["docker_image"][-12:], "pinning", meta["docker_image_pinning_type"],
      "| sources", len(meta["dataset_sources"]), len(meta["kernel_sources"]), len(meta["model_sources"]))
oc = out_nb["cells"]; dc = den["cells"]
shifted = [i if i <= D["qwen"] else i + 2 for i in range(len(dc))]
same = [i for i in range(len(dc)) if oc[shifted[i]] == dc[i]]
print("den42 cells byte-equal in output:", len(same), "of", len(dc), "| changed den cells:",
      [i for i in range(len(dc)) if i not in same], "| inserted at", D["qwen"] + 1, D["qwen"] + 2)
assert sorted(set(range(len(dc))) - set(same)) == sorted(D[k] for k in new)
nok = 0
for c in oc:
    if c["cell_type"] != "code": continue
    s = c["source"]
    if s.startswith("%%writefile"):
        if head(s).endswith(".py"): ast.parse(s.split("\n", 1)[1]); nok += 1
        continue
    ast.parse("\n".join(l for l in s.split("\n") if not l.lstrip().startswith(("!", "%")))); nok += 1
print("python cells parsed OK:", nok)
t = "\n".join(c["source"] for c in oc if c["cell_type"] == "code")
assert "ntl_budget" not in t and "FAST_COMMIT" in t
ld = HERE / "logs"; ld.mkdir(exist_ok=True)
with open(ld / f"cell_diff_{KEY}.log", "w") as f:
    for k in new:
        a, b = src(den, D[k]).split("\n"), new[k].split("\n")
        d = list(difflib.unified_diff(a, b, f"den42pin cell {D[k]}", f"{SLUG} cell {shifted[D[k]]}", lineterm="", n=1))
        f.write("\n".join(d) + "\n")
        print(f"cell {D[k]} ({head(src(den, D[k]))[:40]}): +{sum(1 for l in d if l[:1] == '+' and not l.startswith('+++'))} "
              f"-{sum(1 for l in d if l[:1] == '-' and not l.startswith('---'))} lines")
    for c in ins:
        f.write(f"+++ inserted cell {head(c['source'])} ({len(c['source'].splitlines())} lines, verbatim V54)\n")
print("diff log:", ld / f"cell_diff_{KEY}.log")

REQ = HERE / "req"; REQ.mkdir(exist_ok=True)
common = dict(requester_name="T1 v24-H3", requester_dispatch=DISPATCH)
nsha = sha(ob)
(REQ / f"{KEY}.json").write_text(json.dumps(dict(common, kind="kaggle_kernel",
    title=f"v24-H3 {KEY}: R101 den42pin(R100 고정) + kirilltym V54 단계 {dict(r1k01="①이웃 투표 ②문체 거름 ③GPT-5.6 합의", r1k02="①이웃 투표만")[KEY]}(ntl_budget 제외), ipynb sha {nsha[:12]}, "
          f"docker 2757e0c7 pinning original, 입력 판 고정 = den42pin. FAST_COMMIT 짧은 경로, T4×2, 제출은 watch_h3.sh",
    job_id=f"v24_h3_{KEY}", kernel_dir=f"analysis_v24/H3_knob/kernel_{KEY}", download_dir=f"out/v24/H3/kernel_out_{KEY}",
    outputs=[f"out/v24/H3/kernel_out_{KEY}/submission.parquet"], fail_marker="Traceback (most recent call last)", timeout_h=0.5),
    indent=2, ensure_ascii=False) + "\n")
print("request:", REQ / f"{KEY}.json")
