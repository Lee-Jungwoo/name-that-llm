"""v14-H41 노트북: v11 + LoRA test 로짓 출처를 full → fold 5개 평균으로 (design.md 4.2·5장).

바탕: name_that_llm_v11.ipynb (고치지 않음). 바꾸는 것은 다음뿐입니다.
1. 셀 0 머리말 한 줄 (마크다운)
2. 셀 8 CFG: lora_test="folds" (주석 갱신)
3. 4.2 저장 (submission에는 영향 없음)
   - 셀 10 끝: 대리 행 읽기와 도우미 h41_proxy. 대리 계산은 KAGGLE_IS_COMPETITION_RERUN이 없고 len(test) < sinkhorn_min_rows일 때만.
     입력에 h41_proxy.parquet이 없으면 건너뜀. 실패는 try/except로 잡고 "H41 PROXY FAILED"를 찍음.
   - 셀 16: train 전체 SVC를 변수로 받아(값은 같음) 대리 행 n-gram 점수 계산.
   - 셀 18: cv_from_saved가 fold별 test 로짓을 H41_LORA_FOLDS에 남기고, fold마다 대리 행 LoRA 로짓 계산.
   - 셀 19: lora_test가 "folds"여도 full_test_logits를 불러 lora_full을 계산(제출에는 fold 평균), 대리 행 full 로짓,
     h41_test_logits.npz (lora_full, lora_folds[5,N,18], lora_test, ids) 저장.
   - 셀 22: 대리 행 DeBERTa full 로짓, h41_proxy_logits.npz (ng, lora_full, lora_folds, deb, ids) 저장.
마지막에 v11 노트북과 코드 셀을 줄 단위로 비교해 바뀐 줄을 출력합니다(R4).

사용: .venv/bin/python -I analysis_v14/H41_test_folds/make_v14_H41.py > analysis_v14/H41_test_folds/logs/make_v14_H41.log
  -> name_that_llm_v14_H41.ipynb, analysis_v14/H41_test_folds/kernel/name-that-llm-v14-h41.ipynb, kernel/kernel-metadata.json
"""
import ast
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SRC = ROOT / "name_that_llm_v11.ipynb"
OUT = ROOT / "name_that_llm_v14_H41.ipynb"
KERNEL = HERE / "kernel/name-that-llm-v14-h41.ipynb"
META_SRC = ROOT / "analysis_v11/v11_final/kernel/kernel-metadata.json"
META = HERE / "kernel/kernel-metadata.json"
PROXY_DS = "blkbeansoymilk/ntl-h41-proxy"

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
assert cells[0]["cell_type"] == "markdown" and get(0).startswith("> **v11 · v10 + H4 DeBERTa(Stage 1b)")
assert get(8).startswith("import gc, glob, json")
assert get(10).startswith("COMP = locate_competition_dir()")
assert get(16).startswith("FUNCTION_WORDS = set(")
assert get(18).startswith("import torch")
assert get(19).startswith("holdout_idx = cv_folds[0][1]")
assert get(22).startswith("deb_oof, deb_test = None, None")

# 1. 셀 0: 머리말 한 줄
put(0, "> **v14-H41 · v11 + LoRA test 로짓 출처를 train 전체 학습 모델 1개(full) → fold 모델 5개 평균으로 "
    "(`lora_test=\"folds\"`). 커밋 실행에서만 대리 test 행 로짓을 함께 저장(제출에는 영향 없음)** · 제출 전\n>\n"
    "> 만든 스크립트: `analysis_v14/H41_test_folds/make_v14_H41.py` (v11 노트북 + CFG 한 줄 + 로짓 저장). "
    "설계: `analysis_v14/H41_test_folds/design.md` 4.2·5장.\n>\n> ---\n>\n" + get(0))

# 2. 셀 8: CFG lora_test
sub(8, '    lora_test="full",            # 테스트 로짓: "folds" = fold 모델 5개 평균, "full" = train 전체로 Stage 2를 한 번 더 학습한 모델\n',
    '    lora_test="folds",           # 테스트 로짓: "folds" = fold 모델 5개 평균, "full" = train 전체로 Stage 2를 한 번 더 학습한 모델\n'
    '                                 # v14-H41: v11의 "full" → "folds". full 로짓도 계산해 h41_test_logits.npz에 저장(비교용, 제출에는 쓰지 않음)\n')

# 3-1. 셀 10 끝: 대리 행 읽기와 도우미
PROXY_LOAD = '''

# v14-H41: 대리 test 행(라벨 있는 풀 행, 데이터셋 ntl-h41-proxy)의 분기별 로짓을 커밋 실행에서만 계산해 저장합니다.
# 제출 경로에는 쓰지 않습니다. 실패해도 제출 경로는 그대로 가고, 로그에 "H41 PROXY FAILED"를 찍습니다.
H41_PROXY, H41_PX, H41_LORA_FOLDS = None, {}, []
H41_PROXY_ON = "KAGGLE_IS_COMPETITION_RERUN" not in os.environ and len(test) < CFG["sinkhorn_min_rows"]
if H41_PROXY_ON:
    try:
        _h41_path = find_optional("h41_proxy.parquet")
        if _h41_path is None:
            print("H41 대리: 입력에 h41_proxy.parquet이 없어 대리 계산을 건너뜁니다.")
        else:
            H41_PROXY = pd.read_parquet(_h41_path)
            H41_PROXY["text"] = H41_PROXY["text"].fillna("").astype(str)
            print(f"H41 대리: {_h41_path}, {len(H41_PROXY):,}행, 라벨 {H41_PROXY.model.nunique()}개")
    except Exception as e:  # noqa: BLE001
        H41_PROXY = None
        print(f"H41 PROXY FAILED (읽기): {type(e).__name__}: {e}")
else:
    print("H41 대리: 채점 재실행이거나 test가 커서 대리 계산을 하지 않습니다.")


def h41_proxy(key, fn):
    """대리 행 로짓 fn()을 H41_PX[key]에 둡니다(lora_folds는 덧붙임). 실패하면 대리 계산을 끄고 H41 PROXY FAILED를 찍습니다."""
    global H41_PROXY
    if H41_PROXY is None:
        return
    try:
        _t = time.time()
        out = np.asarray(fn(), dtype=np.float32)
        assert out.shape == (len(H41_PROXY), K), out.shape
        if key == "lora_folds":
            H41_PX.setdefault(key, []).append(out)
        else:
            H41_PX[key] = out
        print(f"H41 대리 {key}: {out.shape} ({time.time() - _t:.0f}초)")
    except Exception as e:  # noqa: BLE001
        H41_PROXY = None
        print(f"H41 PROXY FAILED ({key}): {type(e).__name__}: {e}")
'''
put(10, get(10).rstrip("\n") + PROXY_LOAD)

# 3-2. 셀 16: train 전체 SVC로 대리 행 n-gram 점수
sub(16, "ng_test = svc_scores(fit_svc(np.arange(len(train)), ngram_w), X_test, S_test)\n",
    "ng_full_svc = fit_svc(np.arange(len(train)), ngram_w)  # v14-H41: 대리 행 점수에도 쓰려고 변수로 받음 (값은 v11과 같음)\n"
    "ng_test = svc_scores(ng_full_svc, X_test, S_test)\n"
    "h41_proxy(\"ng\", lambda: svc_scores(ng_full_svc, vectorizer.transform(H41_PROXY.text),\n"
    "                                    stylo_raw(H41_PROXY.text) if use_stylo else None))  # v14-H41\n"
    "del ng_full_svc\n")

# 3-3. 셀 18: cv_from_saved가 fold별 test 로짓을 남기고 대리 행 fold 로짓 계산
sub(18, "        tests.append(predict_logits(model, tok, device, test.text.values))\n    return oof, np.mean(tests, axis=0)\n\n\ndef full_test_logits(",
    "        tests.append(predict_logits(model, tok, device, test.text.values))\n"
    "        h41_proxy(\"lora_folds\", lambda: predict_logits(model, tok, device, H41_PROXY.text.values))  # v14-H41\n"
    "    H41_LORA_FOLDS[:] = tests  # v14-H41: fold별 test 로짓 (h41_test_logits.npz의 lora_folds)\n"
    "    return oof, np.mean(tests, axis=0)\n\n\ndef full_test_logits(")

# 3-4. 셀 19: full 로짓은 늘 계산(저장용), 제출은 fold 평균
OLD19 = '''    if CFG["lora_test"] == "full":
        lora_test = full_test_logits(model, tok, device)
        print("테스트 로짓: train 전체로 학습한 모델 1개")
    else:
        print(f"테스트 로짓: fold 모델 {CFG['n_folds']}개 평균")
'''
NEW19 = '''    lora_full_test = full_test_logits(model, tok, device)  # v14-H41: "folds"여도 full 로짓을 계산해 저장 (비교용)
    h41_proxy("lora_full", lambda: predict_logits(model, tok, device, H41_PROXY.text.values))  # v14-H41
    if CFG["lora_test"] == "full":
        lora_test = lora_full_test
        print("테스트 로짓: train 전체로 학습한 모델 1개")
    else:
        print(f"테스트 로짓: fold 모델 {CFG['n_folds']}개 평균")
    try:  # v14-H41: 공개 test 행의 LoRA full·fold별 로짓 저장
        _folds = np.stack(H41_LORA_FOLDS)
        np.savez(WORK_DIR / "h41_test_logits.npz", lora_full=lora_full_test, lora_folds=_folds, lora_test=lora_test,
                 ids=test.id.astype(str).values.astype("U"))
        print(f"H41 저장: {WORK_DIR / 'h41_test_logits.npz'} lora_folds {_folds.shape} | 제출 LoRA test − fold 평균 최대 차이 "
              f"{np.abs(lora_test - _folds.mean(0)).max():.3g}, − full 최대 차이 {np.abs(lora_test - lora_full_test).max():.3g}")
    except Exception as e:  # noqa: BLE001
        print(f"H41 SAVE FAILED (test 로짓): {type(e).__name__}: {e}")
'''
sub(19, OLD19, NEW19)

# 3-5. 셀 22: 대리 행 DeBERTa full 로짓과 대리 로짓 저장
sub(22, "        deb_oof, deb_test = deb_from_saved(model, dtok, device, saved_oof)\n",
    "        deb_oof, deb_test = deb_from_saved(model, dtok, device, saved_oof)\n"
    "        h41_proxy(\"deb\", lambda: deb_predict(model, dtok, device, H41_PROXY.text.values))  # v14-H41 (deb_test=\"full\" 가중치)\n")
SAVE22 = '''
# v14-H41: 대리 행 로짓 저장 (커밋 실행에서만)
if H41_PROXY is not None:
    try:
        np.savez(WORK_DIR / "h41_proxy_logits.npz", ng=H41_PX["ng"], lora_full=H41_PX["lora_full"],
                 lora_folds=np.stack(H41_PX["lora_folds"]), deb=H41_PX["deb"], ids=H41_PROXY.id.astype(str).values.astype("U"))
        print(f"H41 대리 저장: {WORK_DIR / 'h41_proxy_logits.npz'} | {len(H41_PROXY):,}행, lora_folds "
              f"{np.stack(H41_PX['lora_folds']).shape} | {elapsed()}")
    except Exception as e:  # noqa: BLE001
        print(f"H41 PROXY FAILED (저장): {type(e).__name__}: {e}")
'''
put(22, get(22).rstrip("\n") + "\n" + SAVE22)

for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"], c["execution_count"] = [], None
text = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
OUT.write_text(text, encoding="utf-8")
KERNEL.parent.mkdir(parents=True, exist_ok=True)
KERNEL.write_text(text, encoding="utf-8")
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
print("저장:", OUT.relative_to(ROOT), md5(OUT), "|", KERNEL.relative_to(ROOT), md5(KERNEL), "| 같음:", md5(OUT) == md5(KERNEL))
assert md5(OUT) == md5(KERNEL)
assert SRC.read_bytes() == src_bytes, "v11 노트북이 바뀌었습니다."
print("v11 노트북 md5 (바꾸지 않음):", hashlib.md5(src_bytes).hexdigest())
json.loads(OUT.read_text(encoding="utf-8"))

meta = json.load(open(META_SRC, encoding="utf-8"))
meta_src = json.loads(json.dumps(meta))
meta.update(id="blkbeansoymilk/name-that-llm-v14-h41", title="name-that-llm-v14-h41", code_file="name-that-llm-v14-h41.ipynb")
meta["is_private"] = True
meta["dataset_sources"] = meta["dataset_sources"] + [PROXY_DS]
assert meta["enable_gpu"] is True
META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("메타데이터:", META.relative_to(ROOT))
print(json.dumps(meta, indent=2, ensure_ascii=False))
diff_keys = sorted(k for k in set(meta) | set(meta_src) if meta.get(k) != meta_src.get(k))
print("v11 메타데이터 대비 바뀐 키:", diff_keys)
assert diff_keys == ["code_file", "dataset_sources", "id", "title"], diff_keys

print("\n== v11 노트북 대비 코드 셀 diff")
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
assert changed == [8, 10, 16, 18, 19, 22], changed
assert md == [0], md
print("make_v14_H41 끝")
