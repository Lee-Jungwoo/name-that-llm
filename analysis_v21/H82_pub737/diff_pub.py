"""v21-H82: kozykappa · aikhmelnytskyy 노트북을 kirilltym V31(=H41 src_v31) · V27(H41 src)와 셀 · %%writefile 모듈 단위로 대조."""
import difflib, hashlib, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
NB = {"V31": ROOT / "analysis_v21/H41_kirilltym/src_v31/lora-glm-exact-prompt-matching-in-2-18-sets.ipynb",
      "V27": ROOT / "analysis_v21/H41_kirilltym/src/lora-glm-exact-prompt-matching-in-2-18-sets.ipynb",
      "V46": ROOT / "analysis_v20/H19_av734/src/0-734-qwen3-8-27b-glm-gpt-style-pairs.ipynb",
      "kozy": ROOT / "out/v21/H82/pull/kozy/ntl-atlas-pair-review-0-737-baseline.ipynb",
      "aikh": ROOT / "out/v21/H82/pull/aikh/0-737-glm-kimi-atlas-tiebreak-lora24-cl5.ipynb"}
def parts(p):
    nb = json.loads(p.read_text()); files, code = {}, []
    for c in nb["cells"]:
        if c["cell_type"] != "code": continue
        s = "".join(c["source"])
        if s.startswith("%%writefile"):
            name = s.split("\n", 1)[0].split()[-1].split("/")[-1]; files[name] = s.split("\n", 1)[1] if "\n" in s else ""
        else: code.append(s)
    return nb, files, code
P = {k: parts(v) for k, v in NB.items()}
h = lambda s: hashlib.sha256(s.encode()).hexdigest()[:8]
for k, (nb, f, c) in P.items(): print(f"{k}: cells {len(nb['cells'])}, code {sum(x['cell_type']=='code' for x in nb['cells'])}, writefile {len(f)}, other code {len(c)}")
for tgt in ("kozy", "aikh"):
    for base in ("V31", "V27"):
        bf, tf = P[base][1], P[tgt][1]
        same = sorted(n for n in tf if n in bf and tf[n] == bf[n]); chg = sorted(n for n in tf if n in bf and tf[n] != bf[n])
        new = sorted(n for n in tf if n not in bf); gone = sorted(n for n in bf if n not in tf)
        print(f"\n== {tgt} vs {base}: modules same {len(same)}, changed {len(chg)}, new {len(new)}, gone {len(gone)}")
        print("  same:", same); print("  new:", new); print("  gone:", gone)
        for n in chg:
            d = list(difflib.unified_diff(bf[n].split("\n"), tf[n].split("\n"), lineterm="", n=0))
            a = sum(l.startswith("+") and not l.startswith("+++") for l in d); r = sum(l.startswith("-") and not l.startswith("---") for l in d)
            print(f"  changed {n}: +{a} -{r}")
        # other code cells: diff whole joined text
        d = list(difflib.unified_diff("\n".join(P[base][2]).split("\n"), "\n".join(P[tgt][2]).split("\n"), lineterm="", n=0))
        print(f"  non-writefile code: +{sum(l.startswith('+') and not l.startswith('+++') for l in d)} -{sum(l.startswith('-') and not l.startswith('---') for l in d)}")
        out = ROOT / f"analysis_v21/H82_pub737/logs/diff_{tgt}_vs_{base}.diff"
        with out.open("w") as fh:
            for n in chg + new:
                fh.write(f"### module {n}\n" + "\n".join(difflib.unified_diff(bf.get(n, "").split("\n"), tf[n].split("\n"), lineterm="", n=1)) + "\n")
            fh.write("### non-writefile code\n" + "\n".join(d) + "\n")
