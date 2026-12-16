"""v23-H4: build two pinned byte copies (R100): ipynb = pulled original file bytes, kernel-metadata = original + docker_image pin
+ versioned sources (the versions the scored run mounted, design.md 1-2). R80 CPU check, expq requests. No network.
Use: .venv/bin/python -I analysis_v23/H4_pinned/make_h4.py | tee analysis_v23/H4_pinned/logs/make_h4.log
"""
import ast, hashlib, json, shutil, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
AP = ROOT / "out/v22/autopilot"
DISPATCH = "ctx_c425bb64b62e"
IMG = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
DS_VER = {"lightningv08/ntl-olmo2-native24-final-inference-assets": 34}   # every other dataset has only v1 (logs/ds_versions.log)
KSRC = {"estopadilla/ntl-glm-prefix-ab": 2}                                   # kernelVersion 369866875 = v2
OLD_K5 = AP / "kalidenaiarys__dual-family-prompt-matching-kimi-atlas_v5/kernel/ntl-r98-kalidenaia-dualfamilypr-v5.ipynb"
CARDS = [
    dict(key="kalv5pin", src=AP / "kalidenaiarys__dual-family-prompt-matching-kimi-atlas_v5/pull", ref="kalidenaiarys/dual-family-prompt-matching-kimi-atlas",
         ver=5, run=383039501, score="0.743", sha="453d7a2823c3a6f6378c8efe0ba4bbb9904b462653e88ab89f52b1e686392513", ncode=56),
    dict(key="den42pin", src=AP / "dennis6886__name-that-llm-glm-review-and-sibling-odds_v42/pull", ref="dennis6886/name-that-llm-glm-review-and-sibling-odds",
         ver=42, run=383139218, score="0.744", sha="10eb5a5316372824178991aea7239a1299ac84431576c9ca9410d8d0b3a390b8", ncode=51),
]
sha = lambda b: hashlib.sha256(b).hexdigest()
code = lambda n: ["".join(c["source"]) for c in n["cells"] if c["cell_type"] == "code"]
REQ = HERE / "req"; REQ.mkdir(exist_ok=True)
for c in CARDS:
    slug = f"ntl-v23-h4-{c['key']}"
    om = json.loads((c["src"] / "kernel-metadata.json").read_text())
    nbf = c["src"] / om["code_file"]; b = nbf.read_bytes()
    assert sha(b) == c["sha"], (c["key"], sha(b))
    assert om["docker_image"] == IMG, om["docker_image"]
    d = HERE / f"kernel_{c['key']}"; d.mkdir(exist_ok=True)
    out = d / f"{slug}.ipynb"; shutil.copyfile(nbf, out)
    meta = dict(om)
    meta.pop("id_no", None)
    meta.update(id=f"blkbeansoymilk/{slug}", title=slug, code_file=f"{slug}.ipynb", is_private=True, docker_image_pinning_type="original")
    meta["dataset_sources"] = [f"{s}/{DS_VER.get(s, 1)}" for s in om["dataset_sources"]]
    meta["kernel_sources"] = [f"{s}/{KSRC[s]}" for s in om["kernel_sources"]]
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")

    # ---- R80 CPU check ----
    print(f"===== {c['key']}: {c['ref']} v{c['ver']} (run {c['run']}, public {c['score']}) -> blkbeansoymilk/{slug}")
    ob = out.read_bytes(); assert ob == b; print("ipynb bytes == original pull, sha256", sha(ob))
    nb = json.loads(ob); cc = code(nb); assert len(cc) == c["ncode"]; print("code cells", len(cc))
    same = {k: meta[k] == om[k] for k in om if k not in ("id", "id_no", "title", "code_file", "is_private", "dataset_sources", "kernel_sources")}
    assert all(same.values()), same; print("unchanged keys:", sorted(same))
    print("changed keys: id, title, code_file, is_private(true), -id_no, +docker_image_pinning_type=original, sources versioned")
    assert [s.rsplit("/", 1)[0] for s in meta["dataset_sources"]] == om["dataset_sources"]
    assert [s.rsplit("/", 1)[0] for s in meta["kernel_sources"]] == om["kernel_sources"]
    assert all(s.count("/") == 4 for s in meta["model_sources"])     # model sources already carry version numbers
    print("dataset_sources:", meta["dataset_sources"]); print("kernel_sources:", meta["kernel_sources"])
    print("docker_image:", meta["docker_image"], "| machine", meta["machine_shape"], "| gpu", meta["enable_gpu"], "| internet", meta["enable_internet"])
    print("notebook metadata.kaggle:", json.dumps({k: v for k, v in nb["metadata"].get("kaggle", {}).items() if k != "dataSources"}),
          "dataSources", len(nb["metadata"].get("kaggle", {}).get("dataSources", [])))
    nok = 0
    for s in cc:
        if s.startswith("%%writefile"):
            if s.split("\n", 1)[0].endswith(".py"): ast.parse(s.split("\n", 1)[1]); nok += 1
            continue
        ast.parse("\n".join(l for l in s.split("\n") if not l.lstrip().startswith(("!", "%")))); nok += 1
    print("python cells parsed OK:", nok)
    t = "\n".join(cc)
    pip = [l.strip()[:120] for l in t.split("\n") if "pip install" in l]; print("pip lines:", pip)
    assert "FAST_COMMIT" in t
    if c["key"] == "kalv5pin":
        assert code(json.loads(OLD_K5.read_bytes())) == cc
        print("code cells == our old 0.730 copy ntl-r98-kalidenaia-dualfamilypr-v5 (only env differs)")
    nsha = sha(ob)
    common = dict(requester_name="T1 v23-H4", requester_dispatch=DISPATCH)
    (REQ / f"{c['key']}.json").write_text(json.dumps(dict(common, kind="kaggle_kernel",
        title=f"v23-H4 {c['key']}: R100 고정 사본 — {c['ref']} v{c['ver']}(공개 실측 {c['score']}, run {c['run']}) ipynb 바이트 그대로 sha {nsha[:12]}, "
              f"docker_image 2757e0c7(31481) pinning original, 입력 판 고정(olmo2 v34 · 나머지 v1 · estopadilla v2). FAST_COMMIT 짧은 경로, T4×2, 제출은 watch_h4.sh",
        job_id=f"v23_h4_{c['key']}", kernel_dir=f"analysis_v23/H4_pinned/kernel_{c['key']}", download_dir=f"out/v23/H4/kernel_out_{c['key']}",
        outputs=[f"out/v23/H4/kernel_out_{c['key']}/submission.parquet"], fail_marker="Traceback (most recent call last)", timeout_h=1.0),
        indent=2, ensure_ascii=False) + "\n")
    (REQ / f"submit_{c['key']}.json").write_text(json.dumps(dict(common, kind="kaggle_submit",
        title=f"v23-H4 {c['key']} 제출(R100 가르는 시험, S1 12-16 15:1x 승인 ≤ 2): {slug} v1 = {c['ref']} v{c['ver']} 바이트 사본 + 환경 고정",
        job_id=f"v23_h4_{c['key']}_submit", s1_decision=True, competition="name-that-llm", kernel=f"blkbeansoymilk/{slug}", kernel_version=1,
        file="submission.parquet",
        message=f"R100 pinned copy: byte copy of {c['ref']} v{c['ver']} (public {c['score']}), docker 2757e0c7 (31481) pinned, sources pinned to the scored run's versions"),
        indent=2, ensure_ascii=False) + "\n")
print("requests written:", sorted(p.name for p in REQ.iterdir()))
