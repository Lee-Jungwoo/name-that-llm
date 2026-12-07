"""v18-H6 후보 B: 우리 H11(Qwen3-14B-Base 앞 27층) test 추론을 혼자 도는 스크립트 h6_h11.py로 만든다.

v16-H7 제출 커널(analysis_v16/H7_ens14b/kernel_h7_s/ntl-v16-h7-s.py, LB 0.655에 쓴 판)에서 14B 경로의 함수·클래스와 CFG를
AST로 **원문 그대로** 떼어 오고, 앞(전역 준비)과 뒤(main: 검증 행 일치 → 시간 가드 fold 루프 → npz)만 새로 쓴다.
공개 노트북 안에서 subprocess로 돈다(공개 infer.py가 GPU를 비운 뒤, V1 GLM 셀 앞).

사용: .venv/bin/python analysis_v18/H6_public/make_h11_reader.py [원본 커널 .py] [출력 .py]
"""
import ast
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "analysis_v16/H7_ens14b/kernel_h7_s/ntl-v16-h7-s.py"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "h6_h11.py"

# (이름, 고르는 규칙): 같은 이름이 여러 번 정의되면 "last" = 마지막(커널에서 실제로 쓰인 것), 또는 본문에 든 문자열로 고름
WANT = [
    ("LoRALinear", "last"), ("add_lora", "last"), ("make_batches", "last"),
    ("tokenize_all", "TOK_CACHE"),   # 원문 토큰화(잠금 감싸개가 아닌 것)
    ("collate", "last"), ("h3k_sync", "last"), ("h3k_install_bnb", "last"), ("find_optional", "last"), ("elapsed", "last"),
    ("StyleClassifier14", "last"), ("h14_find_base", "last"), ("h14_tokenizer", "last"), ("_h14_fwd", "last"),
    ("h14_empty_cache", "last"), ("h14_predict_logits", "last"), ("h14_timed_predict", "last"), ("h14_build", "last"),
    ("h14_load_adapter", "last"), ("log_softmax_np", "last"), ("best_temperature", "last"),
]

PRELUDE = '''"""v18-H6 B: 우리 H11 판독기(Qwen3-14B-Base 앞 27층, v15-H11 fold 어댑터) test 추론 — 공개 노트북 안 subprocess.
생성: analysis_v18/H6_public/make_h11_reader.py (원본 {src} md5 {md5}). 가운데 함수·클래스·CFG는 그 커널의 원문입니다.
출력 npz: status(ok/skip), ids, labels(우리 순서), logits(fold 평균, 온도 전), T(H11 OOF 온도), folds, 기록 json.
"""
import argparse, gc, glob, hashlib, json, math, os, re, threading, time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import balanced_accuracy_score

T0 = time.time()
INPUT_ROOT = Path(os.environ.get("NTL_INPUT", "/kaggle/input"))
LABELS = {labels!r}
L2I = {{name: i for i, name in enumerate(LABELS)}}
K = len(LABELS)
H3 = dict(notes=[])
H3S_LOCK = threading.Lock()
TOK_STATS, TOK_CACHE, BAD_LOGITS = {{}}, {{}}, {{}}
H14_STATS, H14_BATCH, H14_TOK = {{}}, {{}}, {{}}
H14_STATS_LOCK, H14_TOK_LOCK = threading.Lock(), threading.Lock()


def h3k_mark(name):
    pass


def h3k_save():
    pass

'''

MAIN = r'''

# ======== v18-H6 main (새로 씀) ========
_c14 = CFG["h14"]


def _status(out, status, rec, **arrays):
    rec["status"] = status
    rec["total_s"] = time.time() - T0
    np.savez(out, status=np.array(status), rec=np.array(json.dumps(rec, ensure_ascii=False, default=str)), **arrays)
    print(f"[H6] {status}: {json.dumps(rec, ensure_ascii=False, default=str)[:1500]}", flush=True)
    print(f"== H6 H11 {status.upper()} ==", flush=True)


def main():
    global train, y, test
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="")
    ap.add_argument("--deadline", type=float, default=0.0, help="이 epoch 초까지 끝낼 fold만 시작 (0 = 없음)")
    ap.add_argument("--max-folds", type=int, default=3)
    ap.add_argument("--mode", default="fp16-split", choices=["fp16-split", "cpu"])
    ap.add_argument("--min-agree", type=float, default=0.98)
    ap.add_argument("--check-rows", type=int, default=0, help="검증 행 수 상한 (0 = fold 0 검증 행 전체)")
    a = ap.parse_args()
    rec = dict(mode=a.mode, max_folds=a.max_folds, deadline=a.deadline, min_agree=a.min_agree)
    try:
        train = pd.read_csv(a.train_csv)
        test = pd.read_csv(a.test_csv)
        y = train.model.map(L2I).values
        assert not np.isnan(y.astype(float)).any(), "train 라벨이 우리 LABELS 밖입니다."
        rec["test_rows"] = len(test)
        p_oof = find_optional(_c14["oof_file"])
        assert p_oof is not None, f"{_c14['oof_file']} 없음"
        z = np.load(p_oof)
        assert (z["ids"].astype(str) == train.id.astype(str).values).all() and (z["y"] == y).all(), "H11 OOF 순서가 train과 다릅니다."
        assert [str(v) for v in z["labels"]] == LABELS
        oof = z["oof"].astype(np.float64)
        fold_of = z["fold"].astype(int)
        T = best_temperature(oof, y)
        rec.update(oof_md5=hashlib.md5(p_oof.read_bytes()).hexdigest(), oof_ba=float(balanced_accuracy_score(y, oof.argmax(1))), T=T)
        paths = {k: find_optional(_c14["file"].format(k=k)) for k in range(5)}
        assert all(p is not None for p in paths.values()), f"H11 fold 어댑터 없음: {paths}"
        base = a.base or h14_find_base()
        assert base, "Qwen3-14B-Base 입력이 없습니다."
        if a.mode == "fp16-split":
            assert torch.cuda.device_count() >= 2, "GPU 두 장이 필요합니다."
            udevs = [torch.device("cuda:0"), torch.device("cuda:1")]
        else:
            udevs = [torch.device("cpu")]
        model, tok, info, in_dev = h14_build(base, a.mode, udevs)
        rec["build"] = {k: v for k, v in info.items() if not isinstance(v, (list, dict)) or k in ("units", "depths")}
        # 1) 검증: fold 0 어댑터로 fold 0 검증 행 → H11 OOF(bf16)와 1순위 일치
        h14_load_adapter(model, paths[0], fold=0)
        rows = np.where(fold_of == 0)[0]
        if a.check_rows:
            rows = rows[:a.check_rows]
        model.stats_tag = "chk"
        re_, s = h14_timed_predict(model, tok, in_dev, train.text.values[rows], "chk")
        model.stats_tag = None
        agree = float((re_.argmax(1) == oof[rows].argmax(1)).mean())
        st = H14_STATS.get("chk", {})
        s_row = s / max(len(rows), 1)
        rec["check"] = dict(rows=int(len(rows)), s=s, s_per_row=s_row, agree=agree, ba=float(balanced_accuracy_score(y[rows], re_.argmax(1))),
                            zero_rows=int(BAD_LOGITS.get("chk", 0)), h_nonfinite=int(st.get("nonfinite", -1)), h_maxabs=float(st.get("maxabs", float("nan"))))
        print(f"[H6] 검증 {rec['check']}", flush=True)
        if agree < a.min_agree or rec["check"]["zero_rows"] or rec["check"]["h_nonfinite"]:
            return _status(a.out, "skip", rec)
        # 2) 시간 가드 fold 루프 (fold 0은 이미 얹혀 있음)
        est = len(test) * s_row + 40.0
        rec["est_fold_s"] = est
        logits, done, skipped, dropped = {}, [], [], []
        for k in range(min(a.max_folds, 5)):
            if a.deadline and time.time() + est > a.deadline:
                skipped.append(k)
                print(f"[H6] SKIP fold {k}: 지금 + 예상 {est:.0f}초 > 마감", flush=True)
                break
            if k > 0:
                h14_load_adapter(model, paths[k], fold=k)
            tag = f"test{k}"
            model.stats_tag = tag
            out_k, sk = h14_timed_predict(model, tok, in_dev, test.text.values, tag)
            model.stats_tag = None
            st = H14_STATS.get(tag, {})
            bad = int(BAD_LOGITS.get(tag, 0)) + (int(st.get("nonfinite", 0)) != 0)
            print(f"[H6] fold {k}: {len(test)}행 {sk:.1f}초 ({sk / max(len(test), 1):.4f}초/행) 비정상 {bad} 최대 |h| {st.get('maxabs')}", flush=True)
            if bad:
                dropped.append(k)
                continue
            logits[k] = out_k
            done.append(k)
            est = max(est, sk + 40.0)
        rec.update(folds=done, skipped=skipped, dropped=dropped)
        if not done:
            return _status(a.out, "skip", rec)
        mean = np.mean([logits[k] for k in done], axis=0).astype(np.float64)
        return _status(a.out, "ok", rec, ids=test.id.astype(str).values.astype("U"), labels=np.array(LABELS), logits=mean, T=np.array(T),
                       folds=np.array(done))
    except Exception as e:  # noqa: BLE001  우리 쪽이 실패하면 공개 결과 그대로 (A와 같음)
        import traceback
        rec["error"] = f"{type(e).__name__}: {str(e)[:400]}"
        rec["trace"] = traceback.format_exc()[-1500:]
        return _status(a.out, "skip", rec)


if __name__ == "__main__":
    main()
'''


def pick(tree, src, name, rule):
    hits = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name]
    assert hits, name
    if rule == "last":
        node = hits[-1]
    else:
        node = [n for n in hits if rule in ast.get_source_segment(src, n)][0]
    seg = ast.get_source_segment(src, node)
    deco = "".join("@" + ast.get_source_segment(src, d) + "\n" for d in node.decorator_list)
    return deco + seg


def main():
    src = SRC.read_text()
    tree = ast.parse(src)
    ns = {}
    exec(compile(ast.Module([n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "LABELS"], []), "x", "exec"), ns)
    cfg_node = [n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "CFG"][0]
    parts = [PRELUDE.format(src=SRC.name, md5=hashlib.md5(src.encode()).hexdigest(), labels=ns["LABELS"])]
    parts.append("# ======== 원문: CFG (v16-H7 커널) ========\n" + ast.get_source_segment(src, cfg_node) + "\n")
    for name, rule in WANT:
        parts.append(f"\n\n# ======== 원문: {name} ========\n" + pick(tree, src, name, rule) + "\n")
    parts.append(MAIN)
    OUT.write_text("".join(parts))
    print(f"{OUT} ({len(''.join(parts).splitlines())}줄) <- {SRC} md5 {hashlib.md5(src.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
