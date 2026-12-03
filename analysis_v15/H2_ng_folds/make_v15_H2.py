"""v15-H2 노트북: v15(v14-H41) + n-gram test 점수 출처를 full SVC 1개 → fold SVC 5개 평균으로 (design.md 5장).

바탕: name_that_llm_v14_H41.ipynb (고치지 않음). 바꾸는 것은 다음뿐입니다.
1. 셀 0 머리말 한 줄 (마크다운)
2. 셀 8 CFG: ngram_test="folds" (한 줄 추가)
3. 셀 16
   - fold 루프(ngram_oof)가 그 fold SVC의 test 점수(커밋 실행에서는 대리 행 점수도)를 OOF와 함께 모음. fit 횟수·순서는 그대로
     (fold 5번 → train 전체 1번). LinearSVC에 random_state가 없어 fit 순서가 시드를 정하므로 fit을 더하거나 옮기지 않음.
   - train 전체 SVC(full)도 지금처럼 늘 맞춤. ngram_test가 "folds"면 ng_test = fold 점수 평균, "full"이면 v15와 같음.
   - h2_test_logits.npz (ng_full, ng_folds[5,N,18], ng_test, ids) 저장.
   - 대리 행(H41 조건 그대로: 채점 재실행이 아니고 test < sinkhorn_min_rows, 입력에 h41_proxy.parquet 있음): n-gram ng_full·ng_folds만
     h2_proxy_logits.npz (ng_full, ng_folds, ids)에 저장하고, 그 뒤 H41_PROXY = None으로 두어 뒤 셀(18·19·22)의 h41_proxy(...) 호출과
     h41_proxy_logits.npz 저장을 건너뜀 (LoRA·DeBERTa 대리 로짓은 v14-H41 커널 출력과 모델이 같아 다시 계산하지 않음).
     대리 쪽은 모두 try/except이고 실패해도 제출 경로는 그대로 감.
마지막에 기준 노트북과 코드 셀을 줄 단위로 비교해 바뀐 줄을 출력합니다(R4). 셀 14·24·26·30·32·34는 글자 그대로입니다.

사용: .venv/bin/python -I analysis_v15/H2_ng_folds/make_v15_H2.py > analysis_v15/H2_ng_folds/logs/make_v15_H2.log
  -> name_that_llm_v15_H2.ipynb, analysis_v15/H2_ng_folds/kernel/name-that-llm-v15-h2.ipynb, kernel/kernel-metadata.json
"""
import ast
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SRC = ROOT / "name_that_llm_v14_H41.ipynb"
OUT = ROOT / "name_that_llm_v15_H2.ipynb"
KERNEL = HERE / "kernel/name-that-llm-v15-h2.ipynb"
META_SRC = ROOT / "analysis_v14/H41_test_folds/kernel/kernel-metadata.json"
META = HERE / "kernel/kernel-metadata.json"
SAME_CELLS = (14, 24, 26, 30, 32, 34)

src_bytes = SRC.read_bytes()
src = json.loads(src_bytes)
nb = json.loads(json.dumps(src))
cells = nb["cells"]


def get(i):
    return "".join(cells[i]["source"])


def put(i, text):
    cells[i]["source"] = text.splitlines(keepends=True)


def sub(i, old, new):
    s = get(i)
    assert s.count(old) == 1, (i, old[:70], s.count(old))
    put(i, s.replace(old, new))


assert len(cells) == 36
assert cells[0]["cell_type"] == "markdown" and get(0).startswith("> **v14-H41 · v11 + LoRA test 로짓 출처를")
assert get(8).startswith("import gc, glob, json")
assert get(16).startswith("FUNCTION_WORDS = set(")
assert 'lora_test="folds",' in get(8) and "ngram_test" not in get(8)

# 1. 셀 0: 머리말 한 줄
put(0, "> **v15-H2 · v15(v14-H41) + n-gram test 점수 출처를 train 전체 + 풀 표본 SVC 1개(full) → fold SVC 5개 평균으로 "
    "(`ngram_test=\"folds\"`). 커밋 실행에서만 대리 test 행의 n-gram 점수를 함께 저장(제출에는 영향 없음)** · 제출 전\n>\n"
    "> 만든 스크립트: `analysis_v15/H2_ng_folds/make_v15_H2.py` (v14-H41 노트북 + CFG 한 줄 + 셀 16). "
    "설계: `analysis_v15/H2_ng_folds/design.md` 5장.\n>\n> ---\n>\n" + get(0))

# 2. 셀 8: CFG ngram_test (한 줄 추가)
OLD8 = "    svc_c=0.1,\n"
NEW8 = ("    svc_c=0.1,\n"
        '    ngram_test="folds",          # v15-H2: n-gram 테스트 점수. "folds" = fold SVC 5개 평균(OOF를 만든 모델들), '
        '"full" = train 전체 + 풀 표본으로 맞춘 SVC 1개(v15까지). full 점수도 계산해 h2_test_logits.npz에 저장(비교용)\n')
sub(8, OLD8, NEW8)

# 3-1. 셀 16: fold 루프가 test 점수(와 대리 행 점수)를 함께 모음
OLD16A = '''def ngram_oof(train_weight):
    oof = np.zeros((len(train), K))
    for a, b in cv_folds:
        oof[b] = svc_scores(fit_svc(a, train_weight), X_train[b], S_train[b] if use_stylo else None)
    return oof
'''
NEW16A = '''# v15-H2: fold SVC의 test 점수(커밋 실행에서는 대리 행 점수도)를 OOF와 함께 모읍니다. fit 횟수·순서는 v15와 같습니다
# (fold 5번 → train 전체 1번. LinearSVC에 random_state가 없어 fit 순서가 시드를 정함). 대리 쪽은 실패해도 제출 경로는 그대로 갑니다.
assert CFG["ngram_test"] in ("folds", "full"), CFG["ngram_test"]
H2_FOLD_TEST, H2_FOLD_PROXY = {}, {}
H2_XP, H2_SP = None, None
if H41_PROXY is not None:
    try:
        _t = time.time()
        H2_XP = vectorizer.transform(H41_PROXY.text)
        H2_SP = stylo_raw(H41_PROXY.text) if use_stylo else None
        print(f"H2 대리: {H2_XP.shape[0]:,}행 벡터화 {H2_XP.shape} ({time.time() - _t:.0f}초)")
    except Exception as e:  # noqa: BLE001
        H2_XP, H2_SP = None, None
        print(f"H2 PROXY FAILED (벡터화): {type(e).__name__}: {e}")


def h2_proxy_scores(model):
    """대리 행 n-gram 점수 [N, K]. 대리 계산이 꺼져 있거나 실패하면 None (제출 경로에는 쓰지 않음)."""
    global H2_XP
    if H2_XP is None:
        return None
    try:
        out = np.asarray(svc_scores(model, H2_XP, H2_SP), dtype=np.float64)
        assert out.shape == (H2_XP.shape[0], K), out.shape
        return out
    except Exception as e:  # noqa: BLE001
        H2_XP = None
        print(f"H2 PROXY FAILED (점수): {type(e).__name__}: {e}")
        return None


def ngram_oof(train_weight):
    oof = np.zeros((len(train), K))
    tests, proxies = [], []
    for a, b in cv_folds:
        model = fit_svc(a, train_weight)
        oof[b] = svc_scores(model, X_train[b], S_train[b] if use_stylo else None)
        tests.append(svc_scores(model, X_test, S_test))  # v15-H2: 이 fold SVC의 test 점수
        proxies.append(h2_proxy_scores(model))            # v15-H2: 이 fold SVC의 대리 행 점수 (없으면 None)
        del model
    H2_FOLD_TEST[train_weight], H2_FOLD_PROXY[train_weight] = np.stack(tests), proxies
    return oof
'''
sub(16, OLD16A, NEW16A)

# 3-2. 셀 16: ng_test 출처 고르기, 저장, 대리 저장, 뒤 셀의 H41 대리 호출 건너뛰기
OLD16B = '''ng_test = svc_scores(ng_full_svc, X_test, S_test)
h41_proxy("ng", lambda: svc_scores(ng_full_svc, vectorizer.transform(H41_PROXY.text),
                                    stylo_raw(H41_PROXY.text) if use_stylo else None))  # v14-H41
del ng_full_svc
del oof_by_weight
del X_pool, ng_pool, S_pool, w_pool  # Qwen과 DeBERTa를 올리기 전에 풀 행렬을 지웁니다.
'''
NEW16B = '''ng_full_test = svc_scores(ng_full_svc, X_test, S_test)  # v15-H2: full SVC 점수 (v15까지의 ng_test). 늘 계산해 저장
ng_folds_test = H2_FOLD_TEST[ngram_w]                    # v15-H2: fold SVC별 test 점수 [n_folds, N, K]
if CFG["ngram_test"] == "full":
    ng_test = ng_full_test
    print("n-gram 테스트 점수: train 전체로 맞춘 SVC 1개")
else:
    ng_test = ng_folds_test.mean(0)
    print(f"n-gram 테스트 점수: fold SVC {len(ng_folds_test)}개 평균")
try:  # v15-H2: test 행의 n-gram full·fold별 점수 저장
    np.savez(WORK_DIR / "h2_test_logits.npz", ng_full=ng_full_test, ng_folds=ng_folds_test, ng_test=ng_test,
             ids=test.id.astype(str).values.astype("U"))
    print(f"H2 저장: {WORK_DIR / 'h2_test_logits.npz'} ng_folds {ng_folds_test.shape} | 제출 n-gram test − fold 평균 최대 차이 "
          f"{np.abs(ng_test - ng_folds_test.mean(0)).max():.3g}, − full 최대 차이 {np.abs(ng_test - ng_full_test).max():.3g} | "
          f"fold 평균과 full의 1순위가 다른 행 {int((ng_folds_test.mean(0).argmax(1) != ng_full_test.argmax(1)).sum())} / {len(test)}")
except Exception as e:  # noqa: BLE001
    print(f"H2 SAVE FAILED (test 점수): {type(e).__name__}: {e}")
if H41_PROXY is not None:  # v15-H2: 대리 행은 n-gram 점수(full, fold별)만 저장 (커밋 실행에서만)
    try:
        _px_full, _px_folds = h2_proxy_scores(ng_full_svc), H2_FOLD_PROXY[ngram_w]
        assert _px_full is not None and all(p is not None for p in _px_folds), "대리 점수 일부가 없습니다."
        np.savez(WORK_DIR / "h2_proxy_logits.npz", ng_full=_px_full, ng_folds=np.stack(_px_folds),
                 ids=H41_PROXY.id.astype(str).values.astype("U"))
        print(f"H2 대리 저장: {WORK_DIR / 'h2_proxy_logits.npz'} | {len(H41_PROXY):,}행, ng_folds {np.stack(_px_folds).shape} | {elapsed()}")
    except Exception as e:  # noqa: BLE001
        print(f"H2 PROXY FAILED (저장): {type(e).__name__}: {e}")
    # LoRA·DeBERTa 대리 로짓은 v14-H41 커널 출력(h41_proxy_logits.npz)과 모델이 같아 다시 계산하지 않습니다.
    # H41_PROXY를 비우면 뒤 셀의 h41_proxy(...) 호출과 h41_proxy_logits.npz 저장이 건너뛰어집니다.
    H41_PROXY = None
    print("H2 대리: LoRA·DeBERTa 대리 로짓은 다시 계산하지 않습니다 (뒤 셀의 H41 대리 호출 건너뜀).")
del ng_full_svc
del oof_by_weight
del X_pool, ng_pool, S_pool, w_pool  # Qwen과 DeBERTa를 올리기 전에 풀 행렬을 지웁니다.
H2_XP, H2_SP = None, None  # v15-H2
'''
sub(16, OLD16B, NEW16B)

for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"], c["execution_count"] = [], None
for i in SAME_CELLS:
    assert cells[i]["source"] == src["cells"][i]["source"], f"셀 {i}가 기준과 다릅니다."
text = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
OUT.write_text(text, encoding="utf-8")
KERNEL.parent.mkdir(parents=True, exist_ok=True)
KERNEL.write_text(text, encoding="utf-8")
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
print("저장:", OUT.relative_to(ROOT), md5(OUT), "|", KERNEL.relative_to(ROOT), md5(KERNEL), "| 같음:", md5(OUT) == md5(KERNEL))
assert md5(OUT) == md5(KERNEL)
assert SRC.read_bytes() == src_bytes, "기준 노트북이 바뀌었습니다."
print("기준 노트북 name_that_llm_v14_H41.ipynb md5 (바꾸지 않음):", hashlib.md5(src_bytes).hexdigest())
json.loads(OUT.read_text(encoding="utf-8"))

meta = json.load(open(META_SRC, encoding="utf-8"))
meta_src = json.loads(json.dumps(meta))
meta.update(id="blkbeansoymilk/name-that-llm-v15-h2", title="name-that-llm-v15-h2", code_file="name-that-llm-v15-h2.ipynb")
assert meta["is_private"] is True and meta["enable_gpu"] is True
META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("메타데이터:", META.relative_to(ROOT))
print(json.dumps(meta, indent=2, ensure_ascii=False))
diff_keys = sorted(k for k in set(meta) | set(meta_src) if meta.get(k) != meta_src.get(k))
print("v14-H41 메타데이터 대비 바뀐 키:", diff_keys)
assert diff_keys == ["code_file", "id", "title"], diff_keys

print("\n== 기준 노트북(name_that_llm_v14_H41.ipynb) 대비 코드 셀 diff")
n, changed = 0, []
for i, (a, b) in enumerate(zip(src["cells"], cells)):
    if b["cell_type"] != "code":
        continue
    d = list(difflib.unified_diff("".join(a["source"]).splitlines(), "".join(b["source"]).splitlines(), lineterm="", n=0))
    if d:
        changed.append(i)
        print(f"-- 셀 {i}")
        print("\n".join(d[2:]))
        n += sum(1 for l in d[2:] if l[:1] in "+-")
md = [i for i, (a, b) in enumerate(zip(src["cells"], cells)) if b["cell_type"] != "code" and a["source"] != b["source"]]
print(f"== 바뀐 코드 셀 {changed}, 코드에서 바뀐 줄 {n}개(+/- 합), 바뀐 마크다운 셀 {md}, 셀 수 {len(src['cells'])} -> {len(cells)}")
print(f"== 글자 그대로인 셀 {list(SAME_CELLS)}: 확인함")
assert changed == [8, 16], changed
assert md == [0], md
print("make_v15_H2 끝")
