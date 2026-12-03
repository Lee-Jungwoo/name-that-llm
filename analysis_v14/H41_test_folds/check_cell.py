"""v14-H41 로컬 점검 (CPU, 가짜 로짓). spec 4번.

노트북 name_that_llm_v14_H41.ipynb의 바뀐 셀(10 전체, 16의 바뀐 부분, 18의 cv_from_saved·full_test_logits, 19 전체, 22 전체)을
가짜 모델·가짜 로짓으로 exec해서 확인합니다.
- A 대리 있음 (커밋 실행): 죽지 않음, h41_test_logits.npz(lora_full, lora_folds[5,3,18], lora_test, ids),
  h41_proxy_logits.npz(ng, lora_full, lora_folds[5,N,18], deb, ids) 저장, 제출에 쓰는 lora_test = lora_folds.mean(0)(차이 0),
  lora_full과 다름, LORA_OOF_FILE의 test도 fold 평균, 대리 로짓이 각각 맞는 가중치에서 나옴.
- B 대리 데이터셋 없음: 건너뜀 문구, 대리 npz 없음, 제출 경로(lora_test = fold 평균) 그대로.
- C 채점 재실행(KAGGLE_IS_COMPETITION_RERUN): 대리 계산 안 함. D test ≥ sinkhorn_min_rows: 대리 계산 안 함.
- E 대리 예측이 fold 2에서 실패: "H41 PROXY FAILED" 찍고, 뒤 대리 계산은 건너뛰고, 제출 경로는 그대로.
- F lora_test="full"로 바꾸면 lora_test = full (분기 논리 확인).
- G 하류 smoke: 실제 v11 OOF로 셀 24·26·30·32·34를 exec (test 3행). 커널 로그 OOF 값(블렌드 0.6342, 게이트 로컬 0.6420(커널 0.6427, 특화 LR 수치 차이),
  Sinkhorn 0.35 0.6446, 온도 0.2·1·1)이 재현되는지, submission.parquet 3행.
- 노트북 JSON이 유효하고 두 사본(md5)이 같은지.

사용: .venv/bin/python -I -W ignore analysis_v14/H41_test_folds/check_cell.py > analysis_v14/H41_test_folds/logs/check_cell.log
"""
import ast
import contextlib
import gc
import hashlib
import io
import json
import os
import re
import sys
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h41lib import CFG, K, L2I, LABELS, NB, OUT, ROOT, SRC, load_base, run_path  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402

T0 = time.time()
CHK = OUT / "check"
KNB = ROOT / "analysis_v14/H41_test_folds/kernel/name-that-llm-v14-h41.ipynb"
PROXY = OUT / "proxy/h41_proxy.parquet"
all_ok = True


def check(name, cond, detail=""):
    global all_ok
    all_ok &= bool(cond)
    print(f"  [{'통과' if cond else '실패'}] {name}{(' | ' + detail) if detail else ''}")


# 노트북 JSON
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
nbj = json.load(open(NB, encoding="utf-8"))
print(f"노트북 {NB.name}: 셀 {len(nbj['cells'])}개, nbformat {nbj.get('nbformat')}, md5 {md5(NB)} | 커널 사본 md5 {md5(KNB)}")
check("노트북 JSON 유효, 커널 사본과 같음", len(nbj["cells"]) == 36 and md5(NB) == md5(KNB))
for i, c in enumerate(nbj["cells"]):
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
check("코드 셀 모두 ast.parse 통과, CFG lora_test == 'folds'", CFG["lora_test"] == "folds", f"lora_test={CFG['lora_test']!r}")

base = load_base()
train, y, cv_folds = base["train"], base["y"], base["cv_folds"]

# 셀 16의 바뀐 부분과 셀 18의 함수
s16 = SRC[16]
i0, i1 = s16.index("ng_full_svc = fit_svc("), s16.index("del ng_full_svc\n") + len("del ng_full_svc\n")
SEG16 = s16[i0:i1]
t18 = ast.parse(SRC[18])
FN18 = "\n\n".join(ast.get_source_segment(SRC[18], n) for n in t18.body
                   if isinstance(n, ast.FunctionDef) and n.name in ("cv_from_saved", "full_test_logits"))
CONST18 = "\n".join(l for l in SRC[18].splitlines() if re.match(r"^(FOLD_FILES|FULL_FILE|STAGE1_FILE|LORA_OOF_FILE) = ", l))
CONST21 = "\n".join(l for l in SRC[21].splitlines() if l.startswith(("DEB_STAGE1_FILE, DEB_FULL_FILE", "DEB_STAGE1_CKPT,", "DEB_FOLD_FILES")))
print(f"셀 16 바뀐 부분 {len(SEG16.splitlines())}줄, 셀 18 함수 {len(FN18.splitlines())}줄 추출")


def fake_logits(tag, texts):
    """가중치 이름 tag와 본문으로 정해지는 가짜 로짓 (같은 입력이면 같은 값)."""
    return np.stack([np.random.default_rng(zlib.crc32(f"{tag}|{t}".encode())).normal(size=K).astype(np.float32)
                     for t in texts]) if len(texts) else np.zeros((0, K), np.float32)


def scenario(name, test, proxy_present=True, rerun=False, lora_test="folds", fail_at=None):
    print(f"\n[{name}] test {len(test)}행, 대리 데이터셋 {'있음' if proxy_present else '없음'}, 재실행 {rerun}, "
          f"lora_test={lora_test!r}, 대리 실패 fold {fail_at}")
    work = CHK / name
    work.mkdir(parents=True, exist_ok=True)
    for f in work.glob("*.npz"):
        f.unlink()
    cfg = dict(CFG, lora_test=lora_test, force_lora=True)
    calls = []

    def find_optional(n):
        if n == "h41_proxy.parquet":
            return PROXY if proxy_present else None
        if n == "ntl_open_pool.parquet":
            return None
        return Path("/fake/input") / n

    def predict_logits(model, tok, device, texts):
        texts = list(texts)
        proxy_call = len(texts) > 0 and texts[0] == ns.get("_PX0")
        if fail_at is not None and proxy_call and model["w"] == f"ntl_lora_v9_fold{fail_at}.pt":
            raise RuntimeError("가짜 CUDA OOM")
        calls.append((model["w"], "proxy" if proxy_call else len(texts)))
        return fake_logits(model["w"], texts)

    def deb_from_saved(model, tok, device, p):
        model["w"] = "ntl_deb_v11h4_full.pt"
        return base["deb_oof"], fake_logits(model["w"], test.text.values)

    ns = dict(
        np=np, pd=pd, re=re, os=os, time=time, gc=gc, Path=Path, CFG=cfg, LABELS=LABELS, L2I=L2I, K=K, WORK_DIR=work,
        balanced_accuracy_score=balanced_accuracy_score, elapsed=lambda: f"{(time.time() - T0) / 60:.1f}분",
        locate_competition_dir=lambda: ROOT / "data/name-that-llm", find_optional=find_optional,
        cv_folds=cv_folds, torch=SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None, reset_peak_memory_stats=lambda: None)),
        # LoRA
        find_base_model=lambda: "base", pick_device=lambda: SimpleNamespace(type="cpu"),
        build_classifier=lambda b, d: ({"w": "base"}, "tok"),
        load_lora=lambda m, p: m.__setitem__("w", Path(p).name), predict_logits=predict_logits,
        # n-gram (셀 16 바뀐 부분)
        fit_svc=lambda idx, w: {"w": "svc_full"}, svc_scores=lambda m, X, S: fake_logits(m["w"], ns["test"].text.values if X is None else X),
        vectorizer=SimpleNamespace(transform=lambda t: list(t)), stylo_raw=lambda t: None, use_stylo=True,
        X_test=None, S_test=None, ngram_w=12.0,
        # DeBERTa
        find_deberta=lambda: "deb", build_deberta=lambda d, dev: ({"w": "deb_base"}, "dtok"),
        deb_from_saved=deb_from_saved, deb_predict=lambda m, t, d, texts: fake_logits(m["w"], list(texts)),
    )
    env_old = os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
    if rerun:
        os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"
    buf = io.StringIO()
    err = None
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(SRC[10], "<cell 10>", "exec"), ns)
            ns["test"] = test  # 셀 10이 대회 test.csv(3행)를 읽음. 시나리오 test로 바꾸고 대리 조건을 다시 셈
            exec(compile(SRC[10][SRC[10].index("# v14-H41: 대리 test 행"):], "<cell 10 H41 part>", "exec"), ns)
            if ns["H41_PROXY"] is not None:
                ns["_PX0"] = ns["H41_PROXY"].text.iat[0]
            exec(compile(SEG16, "<cell 16 part>", "exec"), ns)
            exec(compile(CONST18 + "\n\n" + FN18, "<cell 18 fns>", "exec"), ns)
            exec(compile(SRC[19], "<cell 19>", "exec"), ns)
            exec(compile(CONST21, "<cell 21 consts>", "exec"), ns)
            exec(compile(SRC[22], "<cell 22>", "exec"), ns)
    except Exception as e:  # noqa: BLE001
        err = e
    finally:
        os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
        if env_old is not None:
            os.environ["KAGGLE_IS_COMPETITION_RERUN"] = env_old
    out = buf.getvalue()
    for l in out.splitlines():
        if "H41" in l or "테스트 로짓" in l:
            print("   >", l)
    check("셀이 죽지 않음", err is None, f"{type(err).__name__}: {err}" if err else "")
    if err:
        return ns, out
    folds_t = np.stack([fake_logits(f"ntl_lora_v9_fold{k}.pt", test.text.values) for k in range(5)])
    full_t = fake_logits("ntl_lora_v9_full.pt", test.text.values)
    exp = folds_t.mean(0) if lora_test == "folds" else full_t
    d_sub = float(np.abs(ns["lora_test"] - exp).max())
    check(f"제출에 쓰는 lora_test = {'fold 5개 평균' if lora_test == 'folds' else 'full'}", d_sub == 0.0,
          f"최대 차이 {d_sub:.3g}, full과의 최대 차이 {np.abs(ns['lora_test'] - full_t).max():.3g}")
    zo = np.load(work / "ntl_lora_v9_oof.npz")
    check("LORA_OOF_FILE의 test = 제출 lora_test", np.array_equal(zo["test"], ns["lora_test"]))
    zt = np.load(work / "h41_test_logits.npz")
    ok_t = (zt["lora_folds"].shape == (5, len(test), K) and np.array_equal(zt["lora_full"], full_t)
            and np.array_equal(zt["lora_folds"], folds_t) and np.array_equal(zt["lora_test"], ns["lora_test"])
            and list(zt["ids"]) == test.id.astype(str).tolist())
    check("h41_test_logits.npz 키·모양·값", ok_t, f"키 {sorted(zt.files)}, lora_folds {zt['lora_folds'].shape}")
    px_file = work / "h41_proxy_logits.npz"
    want_px = proxy_present and not rerun and len(test) < CFG["sinkhorn_min_rows"] and fail_at is None
    check(f"h41_proxy_logits.npz {'있음' if want_px else '없음'}", px_file.exists() == want_px)
    if want_px:
        zp = np.load(px_file)
        P = pd.read_parquet(PROXY)
        txt = P.text.fillna("").astype(str).values
        ok_p = (zp["lora_folds"].shape == (5, len(P), K)
                and all(np.array_equal(zp["lora_folds"][k], fake_logits(f"ntl_lora_v9_fold{k}.pt", txt)) for k in range(5))
                and np.array_equal(zp["lora_full"], fake_logits("ntl_lora_v9_full.pt", txt))
                and np.array_equal(zp["deb"], fake_logits("ntl_deb_v11h4_full.pt", txt))
                and np.array_equal(zp["ng"], fake_logits("svc_full", txt)) and list(zp["ids"]) == P.id.astype(str).tolist())
        check("대리 npz 키·모양·출처 가중치(fold k / full / deb full / svc full)", ok_p, f"키 {sorted(zp.files)}, 행 {len(P)}")
    if fail_at is not None:
        check("실패가 H41 PROXY FAILED로 찍힘", "H41 PROXY FAILED (lora_folds)" in out)
    if not proxy_present:
        check("대리 데이터셋 없음 문구", "입력에 h41_proxy.parquet이 없어" in out)
    if rerun or len(test) >= CFG["sinkhorn_min_rows"]:
        check("대리 계산 안 함 문구", "대리 계산을 하지 않습니다" in out and not any(c[1] == "proxy" for c in calls))
    check("v11과 같은 LoRA 로그 문구", ("테스트 로짓: fold 모델 5개 평균" if lora_test == "folds" else "테스트 로짓: train 전체로 학습한 모델 1개") in out)
    return ns, out


tst3 = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
tst3["text"] = tst3["text"].fillna("").astype(str)
big = pd.DataFrame(dict(id=train.id.values[:250], text=train.text.values[:250]))
scenario("A_proxy", tst3)
scenario("B_no_proxy", tst3, proxy_present=False)
scenario("C_rerun", tst3, rerun=True)
scenario("D_big_test", big)
scenario("E_fail_fold2", tst3, fail_at=2)
scenario("F_full", tst3, lora_test="full")

# G 하류 smoke: 실제 v11 OOF, test 3행 (test 로짓은 OOF 3행을 대신 씀)
print("\n[G 하류 smoke] v11 OOF + 셀 24·26·30·32·34, test 3행 (test 로짓 = OOF 0~2행)")
try:
    ns, out = run_path(base, tst3, base["oof_ng"][:3], base["lora_oof"][:3], base["deb_oof"][:3], CHK / "G_smoke",
                       cells=(24, 26, 30, 32, 34))
    keys = ["n-gram 온도: 0.2", "LoRA 온도: 1", "DeBERTa 온도: 1", "최종 검증 BA (OOF, n=2699): 0.6342",
            "OOF BA: 블렌드 0.6342 -> 게이트 0.6420", "rho=0.35: BA 0.6446"]
    # 게이트: 로컬 0.6420 (커널 0.6427). 특화 LR 수치 차이로 로컬은 늘 0.6420 (H24·H29 result R1과 같음)
    for k in keys:
        check(f"커널 로그 값 재현: {k!r}", k in out)
    sub = pd.read_parquet(CHK / "G_smoke/submission.parquet")
    check("submission.parquet 3행, 열 id·model", sub.shape == (3, 2) and list(sub.columns) == ["id", "model"], str(sub.to_dict("records")))
except Exception as e:  # noqa: BLE001
    check("하류 smoke 실행", False, f"{type(e).__name__}: {e}")

print(f"\ncheck_cell 결과: {'모두 통과' if all_ok else '실패 있음'} [{(time.time() - T0) / 60:.1f}분]")
sys.exit(0 if all_ok else 1)
