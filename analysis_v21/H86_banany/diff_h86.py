"""v21-H86: banany338 노트북을 kirilltym V27(H41 src) · Avkir와 셀 · %%writefile 모듈 단위로 대조 (H82 diff_pub.py 꼴)."""
import difflib, hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
NB = {"V27": ROOT / "analysis_v21/H41_kirilltym/src/lora-glm-exact-prompt-matching-in-2-18-sets.ipynb",
      "Avkir": ROOT / "analysis_v21/H41_kirilltym/kernel_Avkir/ntl-v21-h41-avkir.ipynb",
      "V31": ROOT / "analysis_v21/H41_kirilltym/src_v31/lora-glm-exact-prompt-matching-in-2-18-sets.ipynb",
      "banany": ROOT / "out/v21/H86/pull/banany/name-that-llm-0-737-explained-readers-glm-kimi.ipynb"}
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
for base in ("V27", "V31"):
    bf, tf = P[base][1], P["banany"][1]
    same = sorted(n for n in tf if n in bf and tf[n] == bf[n]); chg = sorted(n for n in tf if n in bf and tf[n] != bf[n])
    new = sorted(n for n in tf if n not in bf); gone = sorted(n for n in bf if n not in tf)
    print(f"\n== banany vs {base}: modules same {len(same)}, changed {len(chg)}, new {len(new)}, gone {len(gone)}")
    print("  changed:", chg); print("  new:", new); print("  gone:", gone)
    d = list(difflib.unified_diff("\n".join(P[base][2]).split("\n"), "\n".join(P["banany"][2]).split("\n"), lineterm="", n=0))
    print(f"  non-writefile code: +{sum(l.startswith('+') and not l.startswith('+++') for l in d)} -{sum(l.startswith('-') and not l.startswith('---') for l in d)}")
    print(f"  code cells list identical (order+bytes): {code_src(P[base][0]) == code_src(P['banany'][0])}")
    out = ROOT / f"analysis_v21/H86_banany/logs/diff_banany_vs_{base}.diff"
    with out.open("w") as fh:
        for n in chg + new:
            fh.write(f"### module {n}\n" + "\n".join(difflib.unified_diff(bf.get(n, "").split("\n"), tf[n].split("\n"), lineterm="", n=1)) + "\n")
        fh.write("### non-writefile code\n" + "\n".join(d) + "\n")
print("\nbanany vs Avkir code cells identical:", code_src(P["Avkir"][0]) == code_src(P["banany"][0]))
print("banany markdown cells:", len(P["banany"][3]), "chars", sum(map(len, P["banany"][3])), "| V27 md chars", sum(map(len, P["V27"][3])))
print("banany metadata.kaggle:", json.dumps(P["banany"][0]["metadata"].get("kaggle", {}))[:300])
