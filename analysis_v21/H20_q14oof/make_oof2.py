"""v21-H20 대리 PASS 뒤 빌드(design 4장): (1) prm_q14v5_oof = gauss.fit(Zoof14, y(A 순서), prompt_id, 셀 24 cfg) (2) 데이터셋 폴더
(H18 manifest + prm_q8v5_oof 바이트 그대로 + prm_q14v5_oof, q14v5 항목 prm · sha · info · fit_src · fit_env만) (3) kernel_Av734oof2
(H18 Av734oof에서 셀 3 슬러그 한 곳 + kernel-metadata id · title · code_file · dataset_sources 한 항목) + expq · 제출 요청서.
    nice -n 10 .venv/bin/python -I analysis_v21/H20_q14oof/make_oof2.py FEATDIR PROXY_JSON [--test OUTROOT]
--test: 대리 판정 검사를 건너뛰고 OUTROOT 아래에만 씀(smoke)."""
import hashlib, json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; HERE = ROOT / "analysis_v21/H20_q14oof"
sys.path.insert(0, str(ROOT / "analysis_v21/H11_s10pre/src")); import gauss as ga  # noqa: E402
A_LABELS = ['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','gemini-3.1-pro-preview','gemini-3.6-flash',
            'gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash','gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max']
CFG = dict(red='wpca', d=128, se_shrink='lw', sp_shrink='lw', lam_floor=1e-4, n_exact=5, inj=True, iters=5, repel=True, sp_scale=1.0)
KEYS = ("mx", "sx", "W", "m", "lam")
H18DS = ROOT / "out/v21/H18/ds"; H11DS = ROOT / "out/v21/H11/ds"
SRC = ROOT / "analysis_v21/H18_q8oof/kernel_Av734oof"; SRC_NB = SRC / "ntl-v21-h18-oofprm-av734.ipynb"; SHA_SRC = "59c85251"
OLD, NEW = "ntl-v21-h18-oofprm-ds", "ntl-v21-h20-oofprm2-ds"; SLUG = "blkbeansoymilk/ntl-v21-h20-oofprm2-av734"; DSLUG = "blkbeansoymilk/" + NEW
DISPATCH = "ctx_ba8df7aac4b3"
KAGGLE_META = {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": False, "language": "python", "sourceType": "notebook", "isGpuEnabled": True}
fd, pj = Path(sys.argv[1]), Path(sys.argv[2]); TEST = "--test" in sys.argv; PC = "--pc" in sys.argv   # design 6장: 특징이 H21 PC(RTX 3060 fp16)에서 옴
OR = Path(sys.argv[sys.argv.index("--test") + 1]) if TEST else ROOT
DS = OR / "out/v21/H20/ds"; KDIR = (OR / "kernel_Av734oof2") if TEST else HERE / "kernel_Av734oof2"; REQ = (OR / "req") if TEST else HERE / "req"
ok = True


def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""), flush=True)


sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
src_txt = lambda c: "".join(c["source"])
if not TEST:
    v = json.loads(pj.read_text()); check("대리 판정 PASS(design 3.2)", v.get("verdict") == "PASS", v.get("verdict"))
    if not ok: print("== MAKE OOF2 FAIL (proxy not PASS) =="); sys.exit(1)

# ---- (1) prm ----
tr = pd.read_csv(ROOT / "data/name-that-llm/train.csv"); tr["text"] = tr.text.fillna("")
yA = tr.model.map({l: i for i, l in enumerate(A_LABELS)}).values; Gtr = tr.prompt_id.values   # infer.py 68행 · oof_prm.py 그대로
Z = np.load(fd / "Zown_q14v5.npy").astype(np.float64); check("Zoof14 꼴 · 유한 · 빈 행 없음", Z.shape[0] == len(tr) and np.isfinite(Z).all() and (np.abs(Z).sum(1) > 0).all(), Z.shape)
man = json.loads((H18DS / "trpre_manifest.json").read_text()); check("H18 manifest q14v5 cfg = 셀 24 cfg", man["readers"]["q14v5"]["cfg"] == CFG)
p = ga.fit(Z, yA, Gtr, CFG)
DS.mkdir(parents=True, exist_ok=True)
for f in DS.iterdir(): f.unlink()
pth = DS / "prm_q14v5_oof.npz"
np.savez(pth, anchor=np.asarray(Z[[0, 1]], np.float32), **{k: np.asarray(p[k], np.float64) for k in KEYS})   # infer.py _prm_save 꼴
z = np.load(pth); z11 = np.load(H11DS / "prm_q14v5.npz")
check("prm 꼴 = H11 q14v5 꼴(키 · shape · dtype)", set(z.files) == set(z11.files) and all(z[k].shape == z11[k].shape and z[k].dtype == z11[k].dtype for k in z.files),
      {k: z[k].shape for k in z.files})
check("prm 유한", all(np.isfinite(z[k]).all() for k in z.files))
t3 = lambda q: dict(q, T1=3.0, Tg=3.0)
q = ga.scores(z["anchor"], np.zeros(2, dtype=int), t3({**{k: z[k] for k in KEYS}, "cfg": CFG})); check("anchor scores 합 1(infer.py 479행 점검)", np.allclose(np.exp(q).sum(1), 1))
lab = np.unique(Gtr, return_inverse=True)[1]
p11 = {k: z11[k] for k in KEYS}; p11["cfg"] = CFG
so, s11 = ga.scores(Z, lab, t3(p)), ga.scores(Z, lab, t3(p11))
info = dict(oof_vs_h11_insample_argmax_agree_on_Zoof=round(float((so.argmax(1) == s11.argmax(1)).mean()), 4), acc_oof=round(float((so.argmax(1) == yA).mean()), 4),
            acc_h11=round(float((s11.argmax(1) == yA).mean()), 4), changed_W=float(np.abs(z["W"] - z11["W"]).max()))
print("prm info", json.dumps(info), json.dumps(p["info"]))
check("prm은 H11 in-sample과 다름", info["changed_W"] > 0)
# ---- (2) 데이터셋 ----
shutil.copy2(H18DS / "prm_q8v5_oof.npz", DS / "prm_q8v5_oof.npz")
check("prm_q8v5_oof = H18 바이트", sha(DS / "prm_q8v5_oof.npz") == man["readers"]["q8v5"]["prm_sha256"])
m2 = json.loads(json.dumps(man)); m2["v21_h20"] = "q14v5 prm fit on honest OOF train features (fold adapters q14v5_f0..f4 on their own B0 fold rows, " + ("PC RTX 3060 fp16, v21-H21" if PC else "Kaggle T4 fp16, kernel ntl-v21-h20-q14oof") + "); q8v5 = H18 OOF prm unchanged; keys unchanged (H11 T4 env)"
e = m2["readers"]["q14v5"]; e.update(prm="prm_q14v5_oof.npz", prm_sha256=sha(pth), info=p["info"], fit_src="oof", fit_env=("PC RTX 3060 fp16 12+12 split (feats, v21-H21 run_pc21.sh) + server CPU gauss.fit" if PC else "Kaggle T4 fp16 (feats, ntl-v21-h20-q14oof) + server CPU gauss.fit"))
(DS / "trpre_manifest.json").write_text(json.dumps(m2, indent=1, default=str))
(DS / "dataset-metadata.json").write_text(json.dumps({"title": NEW, "id": DSLUG, "licenses": [{"name": "CC0-1.0"}], "isPrivate": True}, indent=1) + "\n")
m3 = json.loads((DS / "trpre_manifest.json").read_text())
check("manifest: 키 둘 = H18(= H11), q8v5 항목 = H18, q14v5는 prm · sha · info · fit_src · fit_env만 다름, 둘 다 fit_src oof",
      all(m3["readers"][n]["key"] == man["readers"][n]["key"] for n in ("q14v5", "q8v5")) and m3["readers"]["q8v5"] == man["readers"]["q8v5"]
      and {k for k in m3["readers"]["q14v5"] if m3["readers"]["q14v5"][k] != man["readers"]["q14v5"].get(k)} <= {"prm", "prm_sha256", "info", "fit_src", "fit_env"}
      and all(m3["readers"][n]["fit_src"] == "oof" for n in ("q14v5", "q8v5")))
check("데이터셋 prm sha = manifest", all(sha(DS / x["prm"]) == x["prm_sha256"] for x in m3["readers"].values()))
print("ds files", sorted(f.name for f in DS.iterdir()), round(sum(f.stat().st_size for f in DS.iterdir()) / 1e6, 1), "MB")
# ---- (3) 커널 ----
check("H18 Av734oof sha", sha(SRC_NB).startswith(SHA_SRC), sha(SRC_NB)[:12])
nb = json.loads(SRC_NB.read_text(encoding="utf-8")); out = json.loads(json.dumps(nb))
c3 = src_txt(nb["cells"][3]); check("셀 3에 옛 슬러그 정확히 한 번", c3.count(OLD) == 1)
out["cells"][3]["source"] = c3.replace(OLD, NEW).splitlines(keepends=True); out["metadata"]["kaggle"] = dict(KAGGLE_META)
diff = [i for i, (x, y) in enumerate(zip(nb["cells"], out["cells"])) if x != y]
check("vs Av734oof: 셀 3만, 셀 수 같음", diff == [3] and len(out["cells"]) == len(nb["cells"]), diff)
check("셀 24 · 27 바이트 같음", src_txt(out["cells"][24]) == src_txt(nb["cells"][24]) and src_txt(out["cells"][27]) == src_txt(nb["cells"][27]))
check("셀 27 TRPRE glob이 trpre_manifest.json", "glob.glob('/kaggle/input/**/trpre_manifest.json'" in src_txt(out["cells"][27]))
check("ipynb metadata.kaggle = T4 깨끗한 블록", out["metadata"]["kaggle"] == KAGGLE_META)
compile(src_txt(out["cells"][3]).replace("if FAST_COMMIT:", "if True:", 1), "cell3", "exec"); check("셀 3 compiles", True)
KDIR.mkdir(parents=True, exist_ok=True)
for f in KDIR.iterdir(): f.unlink()
nbname = SLUG.split("/")[1] + ".ipynb"; (KDIR / nbname).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
meta = json.loads((SRC / "kernel-metadata.json").read_text()); old = json.loads(json.dumps(meta))
meta.update(id=SLUG, title=SLUG.split("/")[1], code_file=nbname); meta["dataset_sources"] = [DSLUG if s == "blkbeansoymilk/" + OLD else s for s in meta["dataset_sources"]]
(KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
dk = {k for k in set(meta) | set(old) if meta.get(k) != old.get(k)}
check("metadata 차이 = id · title · code_file · dataset_sources(한 항목)", dk == {"id", "title", "code_file", "dataset_sources"}
      and len(meta["dataset_sources"]) == len(old["dataset_sources"]) and sum(x != y for x, y in zip(meta["dataset_sources"], old["dataset_sources"])) == 1, sorted(dk))
check("비공개 · T4 · docker 고정 없음 · 새 데이터셋만", meta["is_private"] and meta["machine_shape"] == "NvidiaTeslaT4" and "docker_image" not in meta
      and DSLUG in meta["dataset_sources"] and "blkbeansoymilk/" + OLD not in meta["dataset_sources"])
nsha = sha(KDIR / nbname)
kd = str(KDIR.relative_to(ROOT)) if not TEST else str(KDIR)
req = dict(requester_name="T1 v21-H20", requester_dispatch=DISPATCH, kind="kaggle_kernel",
           title=f"v21-H20 Av734oof2: Av734oof(H18) + q14v5 gauss prm 정직 OOF 맞춤(데이터셋 {NEW}; q8v5 H18 OOF 그대로; 키 다르면 live). FAST_COMMIT 짧은 경로, T4×2. 제출은 S1 / T1 v21-H20 ({DISPATCH})",
           job_id="v21_h20_av734oof2", kernel_dir=kd, download_dir="out/v21/H20/kernel_out_Av734oof2",
           outputs=["out/v21/H20/kernel_out_Av734oof2/submission.parquet", "out/v21/H20/kernel_out_Av734oof2/variant-proof.json"],
           done_marker="rows: [245586] (v20 = 245,586)", fail_marker="H3 FAIL", timeout_h=1.0)
sub = dict(title="v21-H20 Av734oof2 제출 (S1 결정 때만): Av734oof + q14v5 gauss prm 정직 OOF 맞춤. 문턱(결과 전 1eaeb07): ≥0.736 채택 · 0.735 v22 · 0.733~0.734 묶음 · ≤0.732 닫음",
           requester_name="S1", requester_dispatch="ctx_e33261833b1a", kind="kaggle_submit", job_id="v21_h20_av734oof2_submit", s1_decision=True,
           competition="name-that-llm", kernel=SLUG, kernel_version=1, file="submission.parquet",
           message="v21-H20 Av734oof2: Av734p20 (public 0.734 copy) + precomputed gauss train pass; q14v5 and q8v5 gauss prm fit on honest OOF train features")
REQ.mkdir(parents=True, exist_ok=True)
(REQ / "av734oof2.json").write_text(json.dumps(req, ensure_ascii=False, indent=2) + "\n"); (REQ / "submit_av734oof2.json").write_text(json.dumps(sub, ensure_ascii=False, indent=2) + "\n")
if not TEST:
    sys.path.insert(0, str(ROOT / "tools/exp_queue")); import expq
    errs = [x for f in ("av734oof2.json", "submit_av734oof2.json") for x in expq.validate(json.loads((REQ / f).read_text()), expq.Config(repo_root=str(ROOT)))[0]]
    check("expq.validate 0 errors (both)", not errs, errs)
json.dump(dict(base=str(SRC_NB.relative_to(ROOT)), ipynb_sha256=nsha, changed_cells=diff, dataset=DSLUG, prm_q14v5_oof_sha256=sha(pth),
               prm_q8v5_oof_sha256=sha(DS / "prm_q8v5_oof.npz"), prm_info=info), open(KDIR / "make_record.json", "w"), indent=1)
print("ipynb sha", nsha); print("== MAKE OOF2 PASS ==" if ok else "== MAKE OOF2 FAIL =="); sys.exit(0 if ok else 1)
