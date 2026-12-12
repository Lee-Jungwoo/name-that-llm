"""v21-H18 build: (1) 데이터셋 폴더 out/v21/H18/ds (H11 manifest + prm_q14v5 바이트 그대로 + prm_q8v5_oof, fit_src) (2) kernel_Av734oof
(H15 Av734tp에서 셀 3 슬러그 한 곳 + kernel-metadata id · title · dataset_sources 한 항목 + ipynb metadata.kaggle T4 깨끗한 블록) + 점검 + expq 요청서.
    .venv/bin/python -I analysis_v21/H18_q8oof/make_h18.py --prm out/v21/H18/pc/prm_q8v5_oof.npz --prm-json out/v21/H18/pc/oof_prm.json | tee analysis_v21/H18_q8oof/logs/make_h18.log
"""
import argparse, hashlib, json, shutil, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / "analysis_v21/H18_q8oof"
SRC = ROOT / "analysis_v21/H15_av734tp/kernel_Av734tp"; SRC_NB = SRC / "ntl-v21-h11-av734tp.ipynb"; SHA_SRC = "1a7a4139b77e1410403968881096fcc057431ac95196bfa086b3c2f514a4a9c3"
H11DS = ROOT / "out/v21/H11/ds"; DS = ROOT / "out/v21/H18/ds"
OLD, NEW = "ntl-v21-h11-trpre-ds", "ntl-v21-h18-oofprm-ds"; SLUG = "blkbeansoymilk/ntl-v21-h18-oofprm-av734"; DSLUG = "blkbeansoymilk/" + NEW
DISPATCH = "ctx_66459cc38db2"
KAGGLE_META = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": False, "language": "python", "sourceType": "notebook", "isGpuEnabled": True}
KEYS = ("anchor", "mx", "sx", "W", "m", "lam")
ok = True


def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""), flush=True)


sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
src_txt = lambda c: "".join(c["source"])
ap = argparse.ArgumentParser(); ap.add_argument("--prm", required=True); ap.add_argument("--prm-json", required=True); a = ap.parse_args()

# ---- (1) dataset folder ----
pj = json.loads(Path(a.prm_json).read_text())
check("PC 대 T4 점검 PASS(design 2장, argmax ≥ 0.995)", pj["pc_t4_check"] == "PASS" and pj["insample_prm_pc_vs_t4_argmax_agree"] >= 0.995, pj["insample_prm_pc_vs_t4_argmax_agree"])
check("prm_q8v5_oof sha = PC json", sha(a.prm) == pj["prm_oof_sha256"], sha(a.prm)[:12])
z = np.load(a.prm); z4 = np.load(H11DS / "prm_q8v5.npz")
check("prm 꼴 = H11 꼴(키 · shape · dtype)", set(z.files) == set(KEYS) and all(z[k].shape == z4[k].shape and z[k].dtype == z4[k].dtype for k in KEYS),
      {k: (z[k].shape, str(z[k].dtype)) for k in KEYS})
check("prm 유한", all(np.isfinite(z[k]).all() for k in KEYS))
check("prm은 H11 in-sample과 다름(바꾼 것이 실제로 바뀜)", float(np.abs(z["W"] - z4["W"]).max()) > 0, float(np.abs(z["m"] - z4["m"]).max()))
man = json.loads((H11DS / "trpre_manifest.json").read_text())
check("H11 manifest sha 그대로(prm 둘)", all(sha(H11DS / e["prm"]) == e["prm_sha256"] for e in man["readers"].values()))
if DS.exists(): shutil.rmtree(DS)
DS.mkdir(parents=True)
shutil.copy2(H11DS / "prm_q14v5.npz", DS / "prm_q14v5.npz"); shutil.copy2(a.prm, DS / "prm_q8v5_oof.npz")
m2 = json.loads(json.dumps(man)); m2["format"] = man.get("format", "ntl-v21-h11-trpre-v1"); m2["v21_h18"] = "q8v5 prm fit on honest OOF train features (fold adapters q8v5_f0..f4 on their own B0 fold rows, PC RTX 3060 fp16); q14v5 = H11 in-sample prm unchanged; keys unchanged (H11 T4 env)"
e8 = m2["readers"]["q8v5"]; e8.update(prm="prm_q8v5_oof.npz", prm_sha256=sha(DS / "prm_q8v5_oof.npz"), info=pj["info_oof"], fit_src="oof", fit_env="PC RTX 3060 fp16 (feats) + CPU gauss.fit")
m2["readers"]["q14v5"]["fit_src"] = "insample"
(DS / "trpre_manifest.json").write_text(json.dumps(m2, indent=1, default=str))
(DS / "dataset-metadata.json").write_text(json.dumps({"title": NEW, "id": DSLUG, "licenses": [{"name": "CC0-1.0"}], "isPrivate": True}, indent=1) + "\n")
m3 = json.loads((DS / "trpre_manifest.json").read_text())
check("새 manifest: 키 둘 = H11, q14v5 항목 = H11 + fit_src, q8v5 prm · sha · info · fit_src만 다름",
      all(m3["readers"][n]["key"] == man["readers"][n]["key"] for n in ("q14v5", "q8v5"))
      and {k: v for k, v in m3["readers"]["q14v5"].items() if k != "fit_src"} == man["readers"]["q14v5"]
      and {k for k in m3["readers"]["q8v5"] if m3["readers"]["q8v5"][k] != man["readers"]["q8v5"].get(k)} == {"prm", "prm_sha256", "info", "fit_src", "fit_env"})
check("새 데이터셋 prm sha = manifest", all(sha(DS / e["prm"]) == e["prm_sha256"] for e in m3["readers"].values()))
print("ds files", sorted(p.name for p in DS.iterdir()), round(sum(p.stat().st_size for p in DS.iterdir()) / 1e6, 1), "MB")

# ---- (2) kernel ----
check("H15 Av734tp sha", sha(SRC_NB) == SHA_SRC, sha(SRC_NB)[:12])
nb = json.loads(SRC_NB.read_text(encoding="utf-8")); out = json.loads(json.dumps(nb))
c3 = src_txt(nb["cells"][3]); check("셀 3에 옛 슬러그 정확히 한 번", c3.count(OLD) == 1)
out["cells"][3]["source"] = c3.replace(OLD, NEW).splitlines(keepends=True)
out["metadata"]["kaggle"] = dict(KAGGLE_META)
diff = [i for i, (x, y) in enumerate(zip(nb["cells"], out["cells"])) if x != y]
check("vs Av734tp: 셀 3만, 셀 수 같음", diff == [3] and len(out["cells"]) == len(nb["cells"]), diff)
check("셀 3 차이 = 슬러그 한 곳", src_txt(out["cells"][3]).replace(NEW, OLD) == c3)
check("셀 24(infer.py) · 27(채점 cmd) 바이트 같음", src_txt(out["cells"][24]) == src_txt(nb["cells"][24]) and src_txt(out["cells"][27]) == src_txt(nb["cells"][27]))
check("셀 27 TRPRE glob이 trpre_manifest.json(새 데이터셋 이름 그대로)", "glob.glob('/kaggle/input/**/trpre_manifest.json'" in src_txt(out["cells"][27]) and (DS / "trpre_manifest.json").is_file())
check("ipynb metadata.kaggle = T4 깨끗한 블록", out["metadata"]["kaggle"] == KAGGLE_META)
compile(src_txt(out["cells"][3]).replace("if FAST_COMMIT:", "if True:", 1), "cell3", "exec"); check("셀 3 compiles", True)
dst = HERE / "kernel_Av734oof"; dst.mkdir(exist_ok=True)
for f in dst.iterdir(): f.unlink()
nbname = SLUG.split("/")[1] + ".ipynb"
(dst / nbname).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
meta = json.loads((SRC / "kernel-metadata.json").read_text()); old_meta = json.loads(json.dumps(meta))
meta.update(id=SLUG, title=SLUG.split("/")[1], code_file=nbname)
meta["dataset_sources"] = [DSLUG if s == "blkbeansoymilk/" + OLD else s for s in meta["dataset_sources"]]
(dst / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
dk = {k for k in set(meta) | set(old_meta) if meta.get(k) != old_meta.get(k)}
check("metadata 차이 = id · title · code_file · dataset_sources(한 항목)", dk == {"id", "title", "code_file", "dataset_sources"}
      and len(meta["dataset_sources"]) == len(old_meta["dataset_sources"]) and sum(x != y for x, y in zip(meta["dataset_sources"], old_meta["dataset_sources"])) == 1, sorted(dk))
check("비공개 · T4 · docker 고정 없음 · 새 데이터셋 하나만", meta["is_private"] and meta["machine_shape"] == "NvidiaTeslaT4" and "docker_image" not in meta
      and DSLUG in meta["dataset_sources"] and "blkbeansoymilk/" + OLD not in meta["dataset_sources"])
nsha = sha(dst / nbname)
req = dict(requester_name="T1 v21-H18", requester_dispatch=DISPATCH, kind="kaggle_kernel",
           title=f"v21-H18 Av734oof: Av734tp(H15) + q8v5 gauss prm 정직 OOF 맞춤(데이터셋 {NEW}, q14v5 in-sample 그대로; 키 다르면 live). FAST_COMMIT 짧은 경로, hard 1.0h, T4×2. 제출은 S1 / T1 v21-H18 ({DISPATCH})",
           job_id="v21_h18_av734oof", kernel_dir=str(dst.relative_to(ROOT)), download_dir="out/v21/H18/kernel_out_Av734oof",
           outputs=["out/v21/H18/kernel_out_Av734oof/submission.parquet", "out/v21/H18/kernel_out_Av734oof/variant-proof.json"],
           done_marker="rows: [245586] (v20 = 245,586)", fail_marker="H3 FAIL", timeout_h=1.0)
sub = dict(title="v21-H18 Av734oof 제출 (S1 결정 때만): Av734tp + q8v5 gauss prm 정직 OOF 맞춤. 문턱(결과 전): ≥0.736 채택 · 0.735 v22 · 0.733~0.734 묶음 · ≤0.732 닫음",
           requester_name="S1", requester_dispatch="ctx_e33261833b1a", kind="kaggle_submit", job_id="v21_h18_av734oof_submit", s1_decision=True,
           competition="name-that-llm", kernel=SLUG, kernel_version=1, file="submission.parquet",
           message="v21-H18 Av734oof: Av734p20 (public 0.734 copy) + precomputed gauss train pass; q8v5 gauss prm fit on honest OOF train features")
(HERE / "req").mkdir(exist_ok=True)
(HERE / "req/av734oof.json").write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n"); (HERE / "req/submit_av734oof.json").write_text(json.dumps(sub, ensure_ascii=False, indent=2) + "\n")
sys.path.insert(0, str(ROOT / "tools/exp_queue")); import expq
cfg = expq.Config(repo_root=str(ROOT))
errs = [e for f in ("av734oof.json", "submit_av734oof.json") for e in expq.validate(json.loads((HERE / "req" / f).read_text()), cfg)[0]]
check("expq.validate 0 errors (both)", not errs, errs)
json.dump(dict(base=str(SRC_NB.relative_to(ROOT)), base_sha=SHA_SRC, ipynb_sha256=nsha, changed_cells=diff, dataset=DSLUG,
               prm_q8v5_oof_sha256=sha(DS / "prm_q8v5_oof.npz"), prm_q14v5_sha256=sha(DS / "prm_q14v5.npz")), open(dst / "make_record.json", "w"), indent=1)
print("ipynb sha", nsha); print("== MAKE H18 PASS ==" if ok else "== MAKE H18 FAIL =="); sys.exit(0 if ok else 1)
