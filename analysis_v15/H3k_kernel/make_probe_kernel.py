"""v15-H3k 추론 방식 재기 커널 만들기 (design.md 3장, R5b 합침).

H3m fold 0 어댑터로 fold 0 검증 540행과 공개 test 3행을 세 방식(fp16 몸통 / nf4 + fp16 계산 / nf4 + bf16 계산)으로 추론해
PC OOF(out/v15/H3/oof.npz fold 0)와의 1순위 일치율, 최대 로짓 차이, 행당 시간을 잽니다. 제출 파일은 만들지 않습니다.
판독기 코드는 제출 커널과 같은 원문(h3k_common.reader_source)입니다.

사용: .venv/bin/python -I analysis_v15/H3k_kernel/make_probe_kernel.py > analysis_v15/H3k_kernel/logs/make_probe_kernel.log
  -> analysis_v15/H3k_kernel/probe/ntl-v15-h3k-probe.ipynb, probe/kernel-metadata.json
"""
import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import h3k_common as C  # noqa: E402

KERNEL = HERE / "probe/ntl-v15-h3k-probe.ipynb"
META = HERE / "probe/kernel-metadata.json"
KID = f"{C.OWN}/ntl-v15-h3k-probe"
META_SRC = ROOT / "analysis_v14/H41_test_folds/kernel/kernel-metadata.json"  # docker_image, machine_shape를 v15 커널과 같게

CELL_SETUP = '''import gc, glob, hashlib, json, math, os, re, time, traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

T0 = time.time()
INPUT_ROOT = Path(os.environ.get("NTL_INPUT", "/kaggle/input"))
WORK_DIR = Path(os.environ.get("NTL_WORK", "."))

CFG = dict(
    seed=42,
    **__READER_CFG__,
    probe_modes=["fp16", "nf4-fp16", "nf4-bf16"],  # 이 순서로. fp16(양자화 없음)을 먼저
    probe_fold=0, probe_seed=42,
    probe_adapter="ntl_lora_v15h3_fold{k}_s{seed}.pt",
    probe_piece="ntl_lora_v15h3_oof_fold{k}_s{seed}.npz",
    probe_oof_file="ntl_lora_v15h3m_s42_oof.npz",   # PC가 저장한 OOF (out/v15/H3/oof.npz)
    probe_stop_min=22,           # 이 시각(분)을 넘길 것 같으면 남은 방식을 건너뜀 (GPU 0.5시간 안)
    probe_pre_rows=32,           # 방식마다 먼저 이만큼(길이 고르게)으로 속도를 재고 540행 예상이 남은 시간을 넘으면 이 값만 적음
    probe_sha=True,              # 베이스 파일 sha256을 PC 값과 대조
    base_sha256=__BASE_SHA__,
)
CFG.update(json.loads(os.environ.get("NTL_CFG", "{}")))  # 로컬 점검용 덮어쓰기
np.random.seed(CFG["seed"])

LABELS = __LABELS__
L2I = {name: i for i, name in enumerate(LABELS)}
K = len(LABELS)
P = dict(modes={}, notes=[])  # h3k_probe.json


def elapsed():
    return f"{(time.time() - T0) / 60:.1f}분"


def find_optional(name):
    hits = sorted(glob.glob(str(INPUT_ROOT / f"**/{name}"), recursive=True))
    return Path(hits[0]) if hits else None


def p_save():
    with open(WORK_DIR / "h3k_probe.json", "w", encoding="utf-8") as f:
        json.dump(P, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def sha256_file(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()
'''

CELL_RUN = '''try:
    import transformers
    device = pick_device()
    base_dir = h3k_find_base()
    assert base_dir is not None, "Qwen3-8B 베이스 입력이 없습니다."
    P["env"] = dict(torch=torch.__version__, transformers=transformers.__version__, numpy=np.__version__, device=str(device), base=str(base_dir))
    if device.type == "cuda":
        P["env"].update(gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                        gpu_total_gib=torch.cuda.get_device_properties(0).total_memory / 2**30, n_gpu=torch.cuda.device_count(),
                        bf16_supported=bool(torch.cuda.is_bf16_supported()))
    print("[H3K] 환경:", P["env"], flush=True)

    # 입력: 대회 train·test, PC OOF, fold 0 조각, fold 0 어댑터
    _hits = sorted(glob.glob(str(INPUT_ROOT / "**/train.csv"), recursive=True))
    assert _hits, "대회 train.csv가 입력에 없습니다."
    COMP = Path(_hits[0]).parent
    train = pd.read_csv(COMP / "train.csv")
    test = pd.read_csv(COMP / "test.csv")
    train["text"] = train["text"].astype(str)
    test["text"] = test["text"].fillna("").astype(str)
    k, seed = CFG["probe_fold"], CFG["probe_seed"]
    _oof_path = find_optional(CFG["probe_oof_file"])
    assert _oof_path is not None, f"{CFG['probe_oof_file']}가 입력에 없습니다."
    z = np.load(_oof_path)
    assert (z["ids"] == train.id.astype(str).values).all() and (z["y"] == train.model.map(L2I).values).all(), "PC OOF의 지문 순서가 train과 다릅니다."
    assert [str(v) for v in z["labels"]] == LABELS
    rows = np.where(z["fold"] == k)[0]
    _piece_path = find_optional(CFG["probe_piece"].format(k=k, seed=seed))
    assert _piece_path is not None, "fold 조각이 입력에 없습니다."
    piece = np.load(_piece_path)
    assert (piece["idx"] == rows).all() and np.array_equal(piece["oof"], z["oof"][rows]), "fold 조각과 PC OOF의 fold 행이 다릅니다."
    texts, ref, y_f = train.text.values[rows], z["oof"][rows].astype(np.float32), z["y"][rows]
    ref_test = piece["test"] if "test" in piece.files and (piece["test_ids"] == test.id.astype(str).values).all() else None
    adapter = find_optional(CFG["probe_adapter"].format(k=k, seed=seed))
    assert adapter is not None, "fold 어댑터가 입력에 없습니다."
    P["input"] = dict(fold=k, seed=seed, rows=int(len(rows)), test_rows=int(len(test)), adapter=str(adapter),
                      adapter_md5=hashlib.md5(Path(adapter).read_bytes()).hexdigest(), oof_md5=hashlib.md5(Path(_oof_path).read_bytes()).hexdigest(),
                      ba_pc=float(balanced_accuracy_score(y_f, ref.argmax(1))), ref_test=ref_test is not None)
    print(f"[H3K] 입력: fold {k} 검증 {len(rows)}행, PC fold BA {P['input']['ba_pc']:.4f} | 어댑터 {Path(adapter).name} md5 {P['input']['adapter_md5']} | "
          f"PC OOF md5 {P['input']['oof_md5']} | {elapsed()}", flush=True)

    # 베이스 파일 sha256 (PC의 HF 원본과 같은 파일인지)
    if CFG["probe_sha"]:
        _t = time.time()
        P["sha256"] = {}
        for name, want in CFG["base_sha256"].items():
            fp = Path(base_dir) / name
            got = sha256_file(fp) if fp.exists() else None
            P["sha256"][name] = dict(got=got, want=want, same=got == want, bytes=fp.stat().st_size if fp.exists() else None)
            print(f"[H3K] sha256 {name}: {got} {'같음' if got == want else '다름'} ({P['sha256'][name]['bytes']}바이트)", flush=True)
        P["sha256_all_same"] = all(v["same"] for v in P["sha256"].values())
        P["base_files"] = sorted(p.name for p in Path(base_dir).iterdir())
        print(f"[H3K] 베이스 sha256 모두 같음: {P['sha256_all_same']} ({time.time() - _t:.0f}초) | 폴더 파일 {P['base_files']} | {elapsed()}", flush=True)
    p_save()

    logits = {}
    for mode in CFG["probe_modes"]:
        r = P["modes"][mode] = dict(done=False, reason=None)
        if (time.time() - T0) / 60 > CFG["probe_stop_min"]:
            r["reason"] = f"시간 부족 (경과 {elapsed()} > 멈춤 {CFG['probe_stop_min']}분)"
            print(f"[H3K] {mode}: {r['reason']}", flush=True)
            continue
        model = None
        try:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            model, tok, info = h3k_build(base_dir, device, mode)
            r["build"] = info
            h3k_load_adapter(model, adapter, seed=seed, fold=k)
            pre = np.unique(np.linspace(0, len(texts) - 1, min(CFG["probe_pre_rows"], len(texts))).astype(int))
            _o, _s = h3k_timed_predict(model, tok, device, texts[pre], f"{mode}_pre")  # 첫 호출: 준비 시간이 섞임
            _o, _s = h3k_timed_predict(model, tok, device, texts[pre], f"{mode}_pre2")
            r["pre"] = dict(rows=int(len(pre)), s=_s, s_per_row=_s / len(pre), top1_agree=float((_o.argmax(1) == ref[pre].argmax(1)).mean()),
                            maxdiff=float(np.abs(_o - ref[pre]).max()), finite=bool(np.isfinite(_o).all()))
            _left = CFG["probe_stop_min"] * 60 - (time.time() - T0)
            _est = r["pre"]["s_per_row"] * len(texts)
            print(f"[H3K] {mode} 먼저 {len(pre)}행: {_s:.1f}초 ({r['pre']['s_per_row']:.4f}초/행), PC OOF와 1순위 일치 {r['pre']['top1_agree']:.4f}, "
                  f"최대 차이 {r['pre']['maxdiff']:.3g} | {len(texts)}행 예상 {_est:.0f}초, 남은 시간 {_left:.0f}초", flush=True)
            if _est > _left:
                r["reason"] = f"{len(texts)}행 예상 {_est:.0f}초 > 남은 시간 {_left:.0f}초 (먼저 잰 {len(pre)}행 값만 적음)"
            else:
                out, s = h3k_timed_predict(model, tok, device, texts, mode)
                d = np.abs(out - ref)
                r.update(rows=int(len(texts)), s=s, s_per_row=s / len(texts), top1_agree=float((out.argmax(1) == ref.argmax(1)).mean()),
                         n_top1_diff=int((out.argmax(1) != ref.argmax(1)).sum()), maxdiff=float(d.max()), meandiff=float(d.mean()),
                         p99_rowmax_diff=float(np.percentile(d.max(1), 99)), ba=float(balanced_accuracy_score(y_f, out.argmax(1))),
                         zero_rows=int(BAD_LOGITS.get(mode, 0)))
                logits[mode] = out
                tst, s_t = h3k_timed_predict(model, tok, device, test.text.values, f"{mode}_test")
                logits[mode + "_test"] = tst
                r.update(test_rows=int(len(test)), test_s=s_t)
                if ref_test is not None:
                    r.update(test_top1_same=bool((tst.argmax(1) == ref_test.argmax(1)).all()), test_maxdiff=float(np.abs(tst - ref_test).max()))
                if device.type == "cuda":
                    r.update(peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30, peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
                r["longest"] = h3k_longest_probe(model, tok, device, CFG["predict_batch_size"])
                r["done"] = True
                print(f"[H3K] {mode}: {len(texts)}행 {s:.1f}초 ({r['s_per_row']:.4f}초/행) | PC OOF와 1순위 일치 {r['top1_agree']:.4f} "
                      f"(다른 행 {r['n_top1_diff']}) | 로짓 최대 차이 {r['maxdiff']:.4g}, 평균 차이 {r['meandiff']:.4g} | fold BA {r['ba']:.4f} "
                      f"(PC {P['input']['ba_pc']:.4f}) | test 1순위 같음 {r.get('test_top1_same')}, test 최대 차이 {r.get('test_maxdiff')} | {elapsed()}", flush=True)
        except Exception as e:  # noqa: BLE001
            r["reason"] = f"{type(e).__name__}: {str(e)[:400]}"
            print(f"[H3K] {mode} 실패: {r['reason']}", flush=True)
            traceback.print_exc()
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        p_save()

    # 입력 길이 (접두 + echo 뒤 토큰 수)
    try:
        _ids, _st = tokenize_all(tok, texts, tag="probe_fold")
        _len = np.array([len(s) for s in _ids])
        P["tokens"] = dict(TOK_STATS["probe_fold"], mean=float(_len.mean()), p95=float(np.percentile(_len, 95)), max=int(_len.max()))
    except Exception as e:  # noqa: BLE001
        P["notes"].append(f"토큰 통계 실패: {type(e).__name__}: {str(e)[:200]}")
    # 방식끼리의 1순위 일치
    _done = [m for m in CFG["probe_modes"] if m in logits]
    P["pairs"] = {f"{a}|{b}": dict(top1_agree=float((logits[a].argmax(1) == logits[b].argmax(1)).mean()), maxdiff=float(np.abs(logits[a] - logits[b]).max()))
                  for i, a in enumerate(_done) for b in _done[i + 1:]}
    np.savez(WORK_DIR / "h3k_probe_logits.npz", ref=ref, rows=rows, ids=train.id.astype(str).values[rows].astype("U"), y=y_f, labels=np.array(LABELS),
             **({"ref_test": ref_test} if ref_test is not None else {}), **{m.replace("-", "_"): v for m, v in logits.items()})
    P["minutes"] = (time.time() - T0) / 60
    p_save()
    print("[H3K] 요약 (방식: 1순위 일치율 / 최대 로짓 차이 / 초·행 / fold BA):")
    for mode, r in P["modes"].items():
        print(f"[H3K]   {mode}: " + (f"{r['top1_agree']:.4f} / {r['maxdiff']:.4g} / {r['s_per_row']:.4f} / {r['ba']:.4f}" if r["done"] else f"끝내지 못함: {r['reason']}"
                                       + (f" | 먼저 잰 {r['pre']['rows']}행 {r['pre']['top1_agree']:.4f} / {r['pre']['maxdiff']:.4g} / {r['pre']['s_per_row']:.4f}" if "pre" in r else "")))
    print(f"[H3K] 방식끼리: {P['pairs']} | 합 {elapsed()}")
    print("== H3K PROBE DONE ==", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"== H3K PROBE FAIL == {type(e).__name__}: {e}", flush=True)
    raise
'''


def code(src):
    ast.parse(src)
    return dict(cell_type="code", metadata={}, source=src.splitlines(keepends=True), outputs=[], execution_count=None)


setup = (CELL_SETUP.replace("__READER_CFG__", repr(C.READER_CFG)).replace("__BASE_SHA__", json.dumps(C.BASE_SHA256, indent=8))
         .replace("__LABELS__", json.dumps(C.LABELS)))
md = dict(cell_type="markdown", metadata={}, source=[
    "> **v15-H3k 추론 방식 재기 (R5b 합침).** H3m(Qwen3-8B-Base 앞 18층 L18A, PC에서 nf4 몸통으로 학습) fold 0 어댑터를 Kaggle T4에서 "
    "fp16 몸통 / nf4 몸통(계산 fp16) / nf4 몸통(계산 bf16)으로 추론해 PC OOF와 비교합니다. 제출하지 않습니다.\n",
    ">\n> 만든 스크립트: `analysis_v15/H3k_kernel/make_probe_kernel.py`. 설계: `analysis_v15/H3k_kernel/design.md` 3장.\n"])
nb = dict(cells=[md, code(setup), code(C.reader_source()), code(CELL_RUN)],
          metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python")),
          nbformat=4, nbformat_minor=5)
KERNEL.parent.mkdir(parents=True, exist_ok=True)
KERNEL.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("저장:", KERNEL.relative_to(ROOT), C.md5(KERNEL), "| train_h3.py md5", C.md5(C.TRAIN_H3))

src_meta = json.load(open(META_SRC, encoding="utf-8"))
meta = dict(src_meta, id=KID, title=KID.split("/")[1], code_file=KERNEL.name,
            dataset_sources=[f"{C.OWN}/ntl-v15-h3k-weights"], kernel_sources=[], model_sources=[C.BASE_MODEL])
assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is False
assert all(d.split("/")[0] == C.OWN for d in meta["dataset_sources"]) and meta["kernel_sources"] == [] and meta["model_sources"] == [C.BASE_MODEL]
assert meta["competition_sources"] == ["name-that-llm"]
META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("메타데이터:", META.relative_to(ROOT))
print(json.dumps(meta, indent=2, ensure_ascii=False))
print("make_probe_kernel 끝")
