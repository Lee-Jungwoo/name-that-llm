"""v22-H9: v22-H8 diff_h8.py 꼴 — areebbb fingerprint v36 · v40을 Avkir · banany V4 · V27과 셀 · %%writefile 모듈 단위로 대조."""
import difflib, hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
NB = {"V27": ROOT / "analysis_v21/H41_kirilltym/src/lora-glm-exact-prompt-matching-in-2-18-sets.ipynb",
      "Avkir": ROOT / "analysis_v21/H41_kirilltym/kernel_Avkir/ntl-v21-h41-avkir.ipynb",
      "banany4": ROOT / "out/v22/H8/pull/banany4_v4/name-that-llm-0-738-explained-readers-glm-kimi.ipynb",
      "H8": ROOT / "analysis_v22/H8_banany4/kernel_H8/ntl-v22-h8-banany4.ipynb",
      "v36": ROOT / "out/v22/H9/pull/v36/0-737-every-model-leaves-a-fingerprint.ipynb",
      "v40": ROOT / "out/v22/H9/pull/v40/0-737-every-model-leaves-a-fingerprint.ipynb"}
NB = {k: v for k, v in NB.items() if v.exists()}
def parts(p):
    nb = json.loads(p.read_text()); files, code, md = {}, [], []
    for c in nb["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] != "code": md.append(s); continue
        if s.startswith("%%writefile"):
            name = s.split("\n", 1)[0].split()[-1].split("/")[-1]; files[name] = s.split("\n", 1)[1] if "\n" in s else ""
        else: code.append(s)
    return nb, files, code, md
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
P = {k: parts(v) for k, v in NB.items()}
for k, (nb, f, c, m) in P.items():
    print(f"{k}: sha {sha(NB[k])[:16]}, cells {len(nb['cells'])}, code {sum(x['cell_type']=='code' for x in nb['cells'])}, md {len(m)}, writefile {len(f)}, other code {len(c)}")
def code_src(nb): return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
for tgt in ("v36", "v40"):
    for base in ("Avkir", "H8", "banany4", "V27"):
        if base not in P: continue
        bf, tf = P[base][1], P[tgt][1]
        same = sorted(n for n in tf if n in bf and tf[n] == bf[n]); chg = sorted(n for n in tf if n in bf and tf[n] != bf[n])
        new = sorted(n for n in tf if n not in bf); gone = sorted(n for n in bf if n not in tf)
        print(f"\n== {tgt} vs {base}: modules same {len(same)}, changed {len(chg)}, new {len(new)}, gone {len(gone)}")
        print("  changed:", chg); print("  new:", new); print("  gone:", gone)
        d = list(difflib.unified_diff("\n".join(P[base][2]).split("\n"), "\n".join(P[tgt][2]).split("\n"), lineterm="", n=0))
        mod_add = sum(sum(l.startswith('+') and not l.startswith('+++') for l in difflib.unified_diff(bf.get(n, "").split("\n"), tf[n].split("\n"), lineterm="", n=0)) for n in chg + new)
        mod_del = sum(sum(l.startswith('-') and not l.startswith('---') for l in difflib.unified_diff(bf[n].split("\n"), tf.get(n, "").split("\n"), lineterm="", n=0)) for n in chg + gone)
        print(f"  module lines +{mod_add} -{mod_del}; non-writefile code: +{sum(l.startswith('+') and not l.startswith('+++') for l in d)} -{sum(l.startswith('-') and not l.startswith('---') for l in d)}")
        out = ROOT / f"analysis_v22/H9_areebbb/logs/diff_{tgt}_vs_{base}.diff"
        with out.open("w") as fh:
            for n in chg + new:
                fh.write(f"### module {n}\n" + "\n".join(difflib.unified_diff(bf.get(n, "").split("\n"), tf[n].split("\n"), lineterm="", n=1)) + "\n")
            fh.write("### non-writefile code\n" + "\n".join(d) + "\n")
for k in ("v36", "v40"):
    m = P[k][0]["metadata"].get("kaggle", {})
    print(k, "metadata.kaggle:", json.dumps({x: m.get(x) for x in ("accelerator", "isInternetEnabled", "isGpuEnabled")}), "dataSources", len(m.get("dataSources", [])))
