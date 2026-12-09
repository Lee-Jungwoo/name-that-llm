"""v20-H1 CPU build checks for the K2b kernels (no Kaggle, no GPU). Run with a python that has torch (CPU):
    out/venv_torch/venv/bin/python analysis_v20/H1_k2mount/test_build.py

A. static: the built notebooks (cells compile, d27b/t27b/k2b_launch byte copies, CONFIG control fields, inputs <= 50, private,
   kernel_sources ours), the expq requests, the real rows_k2b.parquet (first 8,000 = K2's list, extra ids md5).
B. end to end with v20-T's tiny fake reader (analysis_v20/T_train_path/test_t27b.py, imported): a K2 run exports ckpt_pool;
   K2b-s1 (real launcher, real built CONFIG control fields) starts from that ckpt_pool on rows order >= 64 only and stops at once;
   K2b-s2 resumes from s1's state.pt, finishes pool2 + off14, exports ckpt_pool, writes the fold-0 npz; K2b-fin starts from
   K2b's ckpt_pool and exports the final adapter.
"""
import ast
import hashlib
import json
import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T = ROOT / "analysis_v20/T_train_path"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(T))
import test_t27b as tt  # noqa: E402  (puts d27b, t27b on the path and sets them to CPU)
import torch  # noqa: E402
t27b = tt.t27b
import k2b_launch  # noqa: E402

ok = tt.ok
K2B_ROWS = ROOT / "out/v20/H1/rows/rows_k2b.parquet"
K2_ROWS = ROOT / "out/v20/T/data/rows_v20t.parquet"


def md5b(b):
    return hashlib.md5(b).hexdigest()


def nb_of(kdir):
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    nb = json.loads((kdir / meta["code_file"]).read_text())
    return meta, nb


def run_cfg(nb):
    src = "".join(nb["cells"][4]["source"])
    line = next(l for l in src.splitlines() if l.startswith("CONFIG = "))
    launch = next(l for l in src.splitlines() if l.startswith("LAUNCH, HARD_H = "))
    return ast.literal_eval(line[len("CONFIG = "):]), ast.literal_eval(launch[len("LAUNCH, HARD_H = "):])


def test_static():
    d27b = (ROOT / "analysis_v19/H2_D/d27b.py").read_text()
    t27 = (T / "t27b.py").read_text()
    la = (HERE / "k2b_launch.py").read_text()
    summ = json.loads((ROOT / "out/v20/H1/rows/rows_k2b_summary.json").read_text())
    for name in ("k2b_s1", "k2b_s2", "k2b_fin"):
        kdir = HERE / f"kernel_{name}"
        meta, nb = nb_of(kdir)
        c = nb["cells"]
        ok(c[1]["source"] == "%%writefile d27b.py\n" + d27b and c[2]["source"] == "%%writefile t27b.py\n" + t27
           and c[3]["source"] == "%%writefile k2b_launch.py\n" + la, f"{name}: d27b/t27b/k2b_launch cells are byte copies")
        for i in (1, 2, 3):
            compile(c[i]["source"].split("\n", 1)[1], f"{name}-cell{i}", "exec")
        compile("".join(c[4]["source"]), f"{name}-run", "exec")
        ok(True, f"{name}: every code cell compiles")
        n_in = len(meta["dataset_sources"]) + len(meta["kernel_sources"]) + len(meta["competition_sources"]) + len(meta["model_sources"])
        ok(meta["is_private"] is True and meta["enable_internet"] is False and "docker_image" not in json.dumps(meta) and n_in <= 50
           and all(k.startswith("blkbeansoymilk/") for k in meta["kernel_sources"])
           and "blkbeansoymilk/ntl-v20t-data" in meta["dataset_sources"], f"{name}: private, no internet, no docker pin, {n_in} inputs, our kernel_sources")
        cfg, (launch, hard_h) = run_cfg(nb)
        ok(launch[launch.index("--k2b-min-order") + 1] == "8000" and launch[launch.index("--k2b-md5") + 1] == summ["file_md5"],
           f"{name}: launcher takes rows order >= 8000 of rows_k2b md5 {summ['file_md5']}")
        ok(cfg["fold0_rows"] == 414 and len(cfg["fold0_prompts"]) == 23 and cfg["mb"] == 4 and cfg["stop_h"] == 8.3 and hard_h == 8.9,
           f"{name}: K2's fold 0 (23 prompts, 414 rows), mb 4, 8.3 h self-stop, 8.9 h hard limit")
        yield name, meta, cfg, launch
    rows = pd.read_parquet(K2B_ROWS)
    k2 = pd.read_parquet(K2_ROWS).sort_values("order").reset_index(drop=True)
    ok(len(rows) == 20000 and (rows.order.to_numpy() == np.arange(20000)).all() and rows.id.is_unique, "rows_k2b: 20,000 rows, order 0..19,999, unique ids")
    ok(rows.iloc[:8000].reset_index(drop=True).equals(k2[rows.columns.tolist()]), "rows_k2b: first 8,000 rows = K2's rows_v20t (values and order)")
    ext = rows.iloc[8000:]
    ok(md5b("\n".join(ext.id.astype(str)).encode()) == summ["extra_ids_md5"] and set(ext.model) == set(t27b.LABELS),
       "rows_k2b: extra 12,000 ids md5 matches the summary, all 18 labels present")


def make_k2b_inputs(root):
    tr = tt.make_inputs(root)
    data = root / "ntl-v20t-data"
    k2 = pd.read_parquet(data / "rows_v20t.parquet")
    rng = np.random.default_rng(1)
    py = rng.integers(0, 18, 96)
    extra = pd.DataFrame(dict(order=np.arange(64, 160), id=[f"x{i}" for i in range(96)],
                              text=[f"t{k}a t{k}b m{i % 7}" for i, k in enumerate(py)], model=[t27b.LABELS[k] for k in py], part="new"))
    pd.concat([k2, extra], ignore_index=True).to_parquet(data / "rows_k2b.parquet", index=False)
    return tr, hashlib.md5((data / "rows_k2b.parquet").read_bytes()).hexdigest()


def launch(argv_own, cfg, cpath, tmp, work, inp):
    cpath.write_text(json.dumps(cfg))
    lines = []
    real_log = t27b.log
    t27b.log = lambda *a: (lines.append(" ".join(map(str, a))), real_log(*a))
    t27b.T0 = __import__("time").time()
    try:
        rc = k2b_launch.main(argv_own + ["--input-root", str(inp), "--work", str(work), "--",
                                         "train", "--config", str(cpath), "--temp", str(tmp / "t"), "--local", str(tmp / "l")])
    finally:
        t27b.log = real_log
    return rc, lines


def test_end_to_end(built):
    torch.manual_seed(0)
    tmp = Path(tempfile.mkdtemp())
    try:
        inp = tmp / "input"
        tr, md5k = make_k2b_inputs(inp)
        f0p = sorted(tr.prompt_id.unique()[:3].tolist())
        f0n = int(tr.prompt_id.isin(f0p).sum())
        model, tok = tt.Fake(), tt.Tok()
        st, acfg = tt.fake_adapter(model)
        ad = tmp / "adapter"
        ad.mkdir()
        from safetensors.torch import save_file, load_file
        save_file(st, str(ad / "adapter_model.safetensors"))
        (ad / "adapter_config.json").write_text(json.dumps(acfg))
        t27b.gpu_load = lambda *a: (model, tok, dict(adapter=ad), [])
        small = lambda s: dict(s, eff_batch=8 if s["data"] == "pool" else 64, lr=1e-2, head_lr=3e-2)
        fake = dict(fold0_prompts=f0p, fold0_rows=f0n)
        cpath = tmp / "c.json"
        # K2 (v20-T's path, plain t27b): pool on rows_v20t (64 rows) -> exports ckpt_pool
        k2cfg = dict(slug="k2", mb=4, stop_h=10.0, eval_fold0=False, final_export=False, **fake,
                     stages=[dict(name="pool", data="pool", eff_batch=8, epochs=1, lr=1e-2, head_lr=3e-2, save_as="ckpt_pool")])
        cpath.write_text(json.dumps(k2cfg))
        wk2 = tmp / "wk2"
        t27b.T0 = __import__("time").time()
        t27b.run_train(types.SimpleNamespace(config=str(cpath), input_root=str(inp), temp=str(tmp / "t"), work=str(wk2), local=str(tmp / "l")))
        k2pool = load_file(str(wk2 / "ckpt_pool/adapter_model.safetensors"))
        # K2b-s1: attach K2's output (ckpt_pool), real built CONFIG control fields, stop at once
        cfg1 = dict(built["k2b_s1"]["cfg"], **fake, stop_h=0.0)
        cfg1["stages"] = [small(s) for s in cfg1["stages"]]
        ok(cfg1["resume"] is False and cfg1["start_adapter"] == "ckpt_pool" and [s["name"] for s in cfg1["stages"]] == ["pool2", "off14"]
           and cfg1["stages"][0]["save_as"] == "ckpt_pool" and built["k2b_s1"]["meta"]["kernel_sources"] == ["blkbeansoymilk/ntl-v20-t-s2"],
           "k2b-s1 CONFIG: resume off, start from K2 ckpt_pool (kernel source ntl-v20-t-s2), stages pool2 -> off14")
        (inp / "ntl-v20-t-s2").mkdir()
        shutil.copytree(wk2 / "ckpt_pool", inp / "ntl-v20-t-s2/ckpt_pool")
        (inp / "ntl-v20-t-s2/ckpt").mkdir()                     # a stale K2 state.pt must be ignored (resume off)
        torch.save(dict(junk=1), inp / "ntl-v20-t-s2/ckpt/state.pt")
        w1 = tmp / "w1"
        own = ["--k2b-min-order", "64", "--k2b-md5", md5k]
        rc, lines = launch(own, cfg1, cpath, tmp, w1, inp)
        ok(rc == 0 and any("started from" in l and "ntl-v20-t-s2/ckpt_pool" in l for l in lines), "k2b-s1 starts from K2's ckpt_pool, ignores K2's state.pt")
        rows_local = pd.read_parquet(w1 / "k2b_data/rows_v20t.parquet")
        ok(len(rows_local) == 96 and rows_local.order.min() == 64 and rows_local.id.str.startswith("x").all(),
           "launcher hands t27b only the extra rows (order >= 64 here, >= 8000 in the kernel)")
        s1 = torch.load(w1 / "ckpt/state.pt", weights_only=False)
        lo = s1["lora"]
        same = all(torch.equal(lo[k].float(), k2pool[k].float()) for k in k2pool if k in lo)
        ok(same and len(set(k2pool) & set(lo)) == len(k2pool), "k2b-s1 checkpoint weights = K2 ckpt_pool (nothing trained before the stop)")
        ok(s1["prog"]["stage_i"] == 0 and s1["trainer"]["step_i"] == 0, "k2b-s1 stops with a resumable checkpoint at pool2 update 0")
        # K2b-s2: attach K2b-s1 only, resume
        shutil.rmtree(inp / "ntl-v20-t-s2")
        cfg2 = dict(built["k2b_s2"]["cfg"], **fake)
        cfg2["stages"] = [small(s) for s in cfg2["stages"]]
        ok(cfg2["resume"] is True and "start_adapter" not in cfg2 and built["k2b_s2"]["meta"]["kernel_sources"] == ["blkbeansoymilk/ntl-v20-h1-k2b-s1"],
           "k2b-s2 CONFIG: resume from ntl-v20-h1-k2b-s1")
        (inp / "ntl-v20-h1-k2b-s1").mkdir()
        shutil.copytree(w1 / "ckpt", inp / "ntl-v20-h1-k2b-s1/ckpt")
        w2 = tmp / "w2"
        rc, lines = launch(own, cfg2, cpath, tmp, w2, inp)
        res = json.loads((w2 / "train.json").read_text())
        ok(rc == 0 and any("resumed from" in l for l in lines) and any("stage pool2: 96 rows" in l for l in lines),
           "k2b-s2 resumes from s1's state.pt, pool2 stage has the 96 extra rows")
        ok(res["finished"] and res["prog"]["done_stages"] == ["pool2", "off14"] and len(res["prog"]["curve"]) == 4,
           "k2b-s2 finishes pool2 + off14 with 4 curve points")
        z = np.load(w2 / "k2_fold0_v20t.npz")
        ok((w2 / "ckpt_pool/adapter_model.safetensors").is_file() and "fold0_ba" in res and len(z["ids"]) == f0n
           and res["rec"]["k2b_rows"]["rows"] == 96, "k2b-s2 exports ckpt_pool, writes the fold-0 npz, records the row pick")
        # K2b-fin: attach K2b-s2 only, start from its ckpt_pool, all official rows, final export
        shutil.rmtree(inp / "ntl-v20-h1-k2b-s1")
        cfgf = dict(built["k2b_fin"]["cfg"], **fake)
        cfgf["stages"] = [small(s) for s in cfgf["stages"]]
        ok(cfgf["final_export"] is True and cfgf["start_adapter"] == "ckpt_pool" and cfgf["stages"][0]["data"] == "all"
           and cfgf["stages"][0]["ema"] == 0.95 and built["k2b_fin"]["meta"]["kernel_sources"] == ["blkbeansoymilk/ntl-v20-h1-k2b-s2"],
           "k2b-fin CONFIG: from K2b ckpt_pool (ntl-v20-h1-k2b-s2), all 2,699 official rows, EMA 0.95, final export")
        (inp / "ntl-v20-h1-k2b-s2").mkdir()
        shutil.copytree(w2 / "ckpt_pool", inp / "ntl-v20-h1-k2b-s2/ckpt_pool")
        wf = tmp / "wf"
        rc, lines = launch(own, cfgf, cpath, tmp, wf, inp)
        resf = json.loads((wf / "train.json").read_text())
        ex = load_file(str(wf / "final_adapter/adapter_model.safetensors"))
        ok(rc == 0 and resf["finished"] and len(resf["final_sha256"]) == 64 and set(ex) == set(st),
           "k2b-fin exports the final adapter in the PEFT key layout")
        # a wrong md5 must stop the launcher before t27b runs
        try:
            k2b_launch.pick_rows(inp, tmp / "bad", 64, 10 ** 9, "0" * 32)
            ok(False, "md5 guard")
        except AssertionError:
            ok(True, "launcher refuses a rows_k2b.parquet with another md5")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_gsqf0():
    """kernel_gsqf0: six GSQ cells = Av20c cells 16-21 byte for byte; run cell on fake inputs with a stub gsq_stage."""
    av = json.loads((ROOT / "analysis_v19/H3_pool20/kernel_Av20c/ntl-v19-h3-av20c.ipynb").read_text())
    meta, nb = nb_of(HERE / "kernel_gsqf0")
    ok(all(nb["cells"][1 + j]["source"] == "".join(av["cells"][16 + j]["source"]) for j in range(6)),
       "gsqf0: GSQ cells are Av20c cells 16-21 byte for byte")
    for j in range(6):
        compile(nb["cells"][1 + j]["source"].split("\n", 1)[1], f"gsq{j}", "exec")
    n_in = len(meta["dataset_sources"]) + len(meta["kernel_sources"]) + len(meta["competition_sources"])
    ok(meta["is_private"] is True and meta["enable_internet"] is False and n_in == 2, "gsqf0: private, no internet, 2 inputs")
    run = "".join(nb["cells"][7]["source"])
    tmp = Path(tempfile.mkdtemp())
    try:
        inp = tmp / "input"
        tr = tt.make_inputs(inp)
        os_dirs = {"/kaggle/input": str(inp), "/kaggle/working": str(tmp / "w"), "/kaggle/temp": str(tmp / "t")}
        (tmp / "w").mkdir()
        fin = inp / "assets/gsq120k-trained/gsq120k-inference/gsq"
        fin.mkdir(parents=True)
        (fin / "final.safetensors").write_bytes(b"x")
        (inp / "assets/name-that-llm-artifacts/x").mkdir(parents=True)          # a decoy train.csv inside the assets
        tr.head(3).to_csv(inp / "assets/name-that-llm-artifacts/x/train.csv", index=False)
        cfg = json.loads(json.dumps(run_cfg_gsq(run)))
        f0p = sorted(tr.prompt_id.unique()[:3].tolist())
        src = run
        for k, v in os_dirs.items():
            src = src.replace(k, v)
        src = src.replace(repr(cfg["prompts"]), repr(f0p)).replace(f"FOLD0_ROWS = {cfg['rows']}", f"FOLD0_ROWS = {int(tr.prompt_id.isin(f0p).sum())}")
        seen = {}

        def fake_run(assets, ids, texts, groups, work, labels, log, timeout):
            seen.update(assets=Path(assets), n=len(ids), groups=np.asarray(groups))
            p = np.full((len(ids), 18), 1 / 18)
            return p
        sys.modules["gsq_stage"] = types.SimpleNamespace(run=fake_run)
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(compile(src, "gsqf0-run", "exec"), {})
        out = buf.getvalue()
        z = np.load(tmp / "w/gsq_fold0.npz")
        ok("== GSQF0 DONE" in out and seen["assets"] == inp / "assets" and seen["n"] == int(tr.prompt_id.isin(f0p).sum())
           and len(set(seen["groups"])) == 3 and len(z["ids"]) == seen["n"] and z["logits"].shape == (seen["n"], 18),
           "gsqf0 run cell: finds assets + competition train.csv (not the decoy), scores fold-0 rows with prompt groups, writes npz")
    finally:
        sys.modules.pop("gsq_stage", None)
        shutil.rmtree(tmp, ignore_errors=True)


def run_cfg_gsq(run):
    lines = run.splitlines()
    pr = next(l for l in lines if l.startswith("FOLD0_PROMPTS = "))
    rw = next(l for l in lines if l.startswith("FOLD0_ROWS = "))
    p = ast.literal_eval(pr[len("FOLD0_PROMPTS = "):])
    r = int(rw[len("FOLD0_ROWS = "):])
    assert len(p) == 23 and r == 414
    return dict(prompts=p, rows=r)


if __name__ == "__main__":
    built = {name: dict(meta=meta, cfg=cfg, launch=la) for name, meta, cfg, la in test_static()}
    test_end_to_end(built)
    test_gsqf0()
    print(f"== K2B BUILD TESTS PASS ({tt.N_OK}) ==")
