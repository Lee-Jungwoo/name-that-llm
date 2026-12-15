"""v22-H10: v22-H9 diff_h9.py 꼴 — banany338 small-experiments-explained v2(실측 0.740) · v6(지금 판)을
kozykappa V51(우리 kernel_H9 59891383) · H8(banany V4 사본) · Avkir · V27과 셀 · %%writefile 모듈 단위로 대조. 네트워크 없음.
사용: .venv/bin/python -I analysis_v22/H10_banany2/diff_h10.py | tee analysis_v22/H10_banany2/logs/diff_h10.log
"""
import difflib, hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; LOG = ROOT / "analysis_v22/H10_banany2/logs"
NB = {"V27": ROOT / "analysis_v21/H41_kirilltym/src/lora-glm-exact-prompt-matching-in-2-18-sets.ipynb",
      "Avkir": ROOT / "analysis_v21/H41_kirilltym/kernel_Avkir/ntl-v21-h41-avkir.ipynb",
      "H8": ROOT / "analysis_v22/H8_banany4/kernel_H8/ntl-v22-h8-banany4.ipynb",
      "V51": ROOT / "out/v22/H9/pull/koz51/name-that-llm-5-post-processing-experiments.ipynb",
      "H9": ROOT / "analysis_v22/H9_areebbb/kernel_H9/ntl-v22-h9-koz51.ipynb",
      "v2": ROOT / "out/v22/H10/pull/v2/name-that-llm-0-738-small-experiments-explained.ipynb",
      "v6": ROOT / "out/v22/H10/pull/cur/name-that-llm-0-738-small-experiments-explained.ipynb"}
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
cnt = lambda d, ch: sum(l.startswith(ch) and not l.startswith(ch * 3) for l in d)
for tgt in ("v2", "v6"):
    for base in ("V51", "H9", "H8", "Avkir", "V27"):
        bf, tf = P[base][1], P[tgt][1]
        same = sorted(n for n in tf if n in bf and tf[n] == bf[n]); chg = sorted(n for n in tf if n in bf and tf[n] != bf[n])
        new = sorted(n for n in tf if n not in bf); gone = sorted(n for n in bf if n not in tf)
        print(f"\n== {tgt} vs {base}: modules same {len(same)}, changed {len(chg)}, new {len(new)}, gone {len(gone)}")
        print("  changed:", chg); print("  new:", new); print("  gone:", gone)
        for n in chg + new + gone:
            dd = list(difflib.unified_diff(bf.get(n, "").split("\n"), tf.get(n, "").split("\n"), lineterm="", n=0))
            print(f"    {n}: +{cnt(dd, '+')} -{cnt(dd, '-')}")
        d = list(difflib.unified_diff("\n".join(P[base][2]).split("\n"), "\n".join(P[tgt][2]).split("\n"), lineterm="", n=0))
        print(f"  non-writefile code: +{cnt(d, '+')} -{cnt(d, '-')}")
        with (LOG / f"diff_{tgt}_vs_{base}.diff").open("w") as fh:
            for n in chg + new + gone:
                fh.write(f"### module {n}\n" + "\n".join(difflib.unified_diff(bf.get(n, "").split("\n"), tf.get(n, "").split("\n"), lineterm="", n=1)) + "\n")
            fh.write("### non-writefile code\n" + "\n".join(d) + "\n")
for k in ("v2", "v6", "V51"):
    m = P[k][0]["metadata"].get("kaggle", {})
    print(k, "metadata.kaggle:", json.dumps({x: m.get(x) for x in ("accelerator", "isInternetEnabled", "isGpuEnabled")}),
          "dataSources", len(m.get("dataSources", [])))
ds = lambda k: sorted((x["sourceType"], x.get("sourceId")) for x in P[k][0]["metadata"]["kaggle"]["dataSources"])
for k in ("v2", "v6"):  # H8 metadata.kaggle = 5 keys only (no dataSources)
    print(f"pinned sourceIds {k} == V51:", ds(k) == ds("V51"), "| diff:", sorted(set(ds(k)) ^ set(ds("V51"))))
