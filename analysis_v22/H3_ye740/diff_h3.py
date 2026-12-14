"""v22-H3: ye070301 W17 노트북을 aikh(현재 V31 · H82 받은 V28) · kirilltym V27 · V31 · Avkir와 셀 · %%writefile 모듈 단위로 대조 (H86 diff_h86.py 꼴)."""
import difflib, hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; LOG = ROOT / "analysis_v22/H3_ye740/logs"
NB = {"V27": ROOT / "analysis_v21/H41_kirilltym/src/lora-glm-exact-prompt-matching-in-2-18-sets.ipynb",
      "Avkir": ROOT / "analysis_v21/H41_kirilltym/kernel_Avkir/ntl-v21-h41-avkir.ipynb",
      "V31": ROOT / "analysis_v21/H41_kirilltym/src_v31/lora-glm-exact-prompt-matching-in-2-18-sets.ipynb",
      "aikhV28": ROOT / "out/v21/H82/pull/aikh/0-737-glm-kimi-atlas-tiebreak-lora24-cl5.ipynb",
      "aikhV31": ROOT / "out/v22/H3/pull/aikh/0-737-glm-kimi-atlas-tiebreak-lora24-cl5.ipynb",
      "ye": ROOT / "out/v22/H3/pull/ye/ntl-w17-tiebreak737.ipynb"}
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
for base in ("aikhV31", "aikhV28", "V31", "V27", "Avkir"):
    bf, tf = P[base][1], P["ye"][1]
    same = sorted(n for n in tf if n in bf and tf[n] == bf[n]); chg = sorted(n for n in tf if n in bf and tf[n] != bf[n])
    new = sorted(n for n in tf if n not in bf); gone = sorted(n for n in bf if n not in tf)
    d = list(difflib.unified_diff("\n".join(P[base][2]).split("\n"), "\n".join(P["ye"][2]).split("\n"), lineterm="", n=0))
    print(f"\n== ye vs {base}: modules same {len(same)}, changed {len(chg)}, new {len(new)}, gone {len(gone)}")
    print("  changed:", chg); print("  new:", new); print("  gone:", gone)
    print(f"  non-writefile code: +{sum(l.startswith('+') and not l.startswith('+++') for l in d)} -{sum(l.startswith('-') and not l.startswith('---') for l in d)}")
    print(f"  code cells list identical (order+bytes): {code_src(P[base][0]) == code_src(P['ye'][0])}")
    with (LOG / f"diff_ye_vs_{base}.diff").open("w") as fh:
        for n in chg + new:
            fh.write(f"### module {n}\n" + "\n".join(difflib.unified_diff(bf.get(n, "").split("\n"), tf[n].split("\n"), lineterm="", n=1)) + "\n")
        fh.write("### non-writefile code\n" + "\n".join(d) + "\n")
ka, ky = P["aikhV31"][0]["metadata"].get("kaggle", {}), P["ye"][0]["metadata"].get("kaggle", {})
print("\nye md cells:", len(P["ye"][3]), "| ye md[0] new vs aikhV31:", P["ye"][3][0] not in P["aikhV31"][3])
print("metadata.kaggle dataSources same as aikhV31:", ka.get("dataSources") == ky.get("dataSources"), "| n", len(ky.get("dataSources", [])))
print("ye metadata.kaggle keys:", sorted(ky))
