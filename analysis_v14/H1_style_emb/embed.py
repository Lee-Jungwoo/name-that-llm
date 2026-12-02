"""실험 14-H1 문체 임베딩 (design.md 3.2, 재현 점검 R2·R3·R7). torch venv로 실행합니다(CPU만).

모델: out/v14/H1/styledistance/ (fetch_model.py가 받은 리비전 고정본). AutoModel·AutoTokenizer, use_safetensors=True, dtype=float32
(체크포인트는 bf16 저장. fp32로 올려 계산, 설계 8장 커널과 같은 fp32),
trust_remote_code는 쓰지 않습니다. 평균 풀링은 손으로: last_hidden_state를 attention mask로 평균 → 768차원 float32 (정규화 안 함).
tokenizer(text, truncation=True, max_length=512, padding=True), torch.set_num_threads(4), eval(), inference_mode(), 배치 32.
배치는 묶음(5,000행) 안에서 토큰 길이로 정렬해 만들고 원래 순서로 되돌립니다. 묶음마다 out/v14/H1/emb_parts/에 저장하고,
다시 돌리면 텍스트 sha1이 같은 묶음은 읽어서 이어 갑니다.
지문: train(analysis_v10/oof_v10.npz ids 순서) 2,699 / 풀 표본(out/v14/H1/pool_sample.parquet 순서) 36,000 / 공개 test 3.
저장: out/v14/H1/se_emb.npz.
R2: train 앞 64행을 배치 1과 배치 32(앞 64행 16개 + train에서 가장 긴 지문 16개)로 다시 계산해 저장값과 비교, 최대 절대 차이 ≤ 1e-4.
R3: 모델 카드 위젯 예시 1·2: cos(원문, 같은 문체·다른 내용) > cos(원문, 같은 내용·다른 문체)인지 (기록만).
R7: train_ids = oof_v10 ids, 모든 값 유한, 행 노름 > 0.

사용: out/v11/H4/smoke/venv/bin/python -I analysis_v14/H1_style_emb/embed.py
      --limit 32: train 앞 32행만(점검용, 출력 out/v14/H1/limit/, 풀·test 없음, 묶음 저장 없음).
"""
import argparse
import hashlib
import json
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MDIR = ROOT / "out/v14/H1/styledistance"
REV = "b7df5f0b0480773c097ba3121d83ca32b71015ca"
OUTD = ROOT / "out/v14/H1"
PART = 5000
MAXLEN, BS, THREADS = 512, 32, 4
DONE, FAIL = "### H1 임베딩 끝", "### H1 임베딩 실패"
# 모델 카드(README.md) widget 예시 1·2: (원문, 같은 문체·다른 내용, 같은 내용·다른 문체)
R3_EX = [
    ("Did you hear about the Wales wing? He'll h8 2 withdraw due 2 injuries from future competitions.",
     "We're raising funds 2 improve our school's storage facilities and add new playground equipment!",
     "Did you hear about the Wales wing? He'll hate to withdraw due to injuries from future competitions."),
    ("You planned the DesignMeets Decades of Design event; you executed it perfectly.",
     "We'll find it hard to prove the thief didn't face a real threat!",
     "You orchestrated the DesignMeets Decades of Design gathering; you actualized it flawlessly."),
]

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0)
args = ap.parse_args()
T0 = time.time()


def el():
    return f"[{(time.time() - T0) / 60:.1f}분]"


def log(*a):
    print(*a, flush=True)


def tf(v):
    return "참" if v else "거짓"


def sha1s(texts):
    h = hashlib.sha1()
    for t in texts:
        h.update(hashlib.sha1(t.encode("utf-8")).digest())
    return h.hexdigest()


def main():
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(1 if args.limit else THREADS)
    log(f"== 0. 입력 {el()}{' — LIMIT ' + str(args.limit) + '행 점검' if args.limit else ''}")
    log(f"  torch {torch.__version__}, transformers {transformers.__version__}, 스레드 {torch.get_num_threads()}, "
        f"CUDA 사용 {tf(torch.cuda.is_available())} (쓰지 않음)")
    sha = hashlib.sha256((MDIR / "model.safetensors").read_bytes()).hexdigest()
    log(f"  모델 {MDIR.relative_to(ROOT)} (리비전 {REV}), model.safetensors sha256 {sha}")
    tok = AutoTokenizer.from_pretrained(str(MDIR))
    model, info = AutoModel.from_pretrained(str(MDIR), use_safetensors=True, dtype=torch.float32, output_loading_info=True)
    model.eval()
    log(f"  토크나이저 {type(tok).__name__} | 모델 {type(model).__name__} | 읽기 정보: missing {info.get('missing_keys')}, "
        f"unexpected {info.get('unexpected_keys')}, mismatched {info.get('mismatched_keys')}")
    log("  (pooler 층은 평균 풀링에 쓰지 않음. last_hidden_state만 씀)")
    log(f"  가중치 dtype {next(model.parameters()).dtype} (체크포인트는 bf16 저장, config torch_dtype bfloat16. fp32로 올려 읽음: 값 손실 없음, "
        "Neoverse-N1은 bf16 행렬곱이 없어 bf16이면 느린 경로로 감)")

    def enc(batch):
        e = tok(batch, truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
        with torch.inference_mode():
            h = model(input_ids=e["input_ids"], attention_mask=e["attention_mask"]).last_hidden_state
            m = e["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return v.float().numpy()

    def ntok(texts):
        return np.array([len(x) for x in tok(list(texts), add_special_tokens=True, truncation=False)["input_ids"]])

    def embed(texts, bs=BS):
        texts = list(texts)
        L = np.minimum(ntok(texts), MAXLEN)
        order = np.argsort(-L, kind="stable")
        out = np.zeros((len(texts), 768), np.float32)
        for s in range(0, len(texts), bs):
            idx = order[s:s + bs]
            out[idx] = enc([texts[i] for i in idx])
        return out

    def embed_parts(name, texts):
        """PART행 묶음마다 저장·재사용. 반환 (X, 잘린 행 수, 토큰 수 배열)."""
        texts = list(texts)
        pdir = OUTD / ("limit/emb_parts" if args.limit else "emb_parts")
        pdir.mkdir(parents=True, exist_ok=True)
        Xs, nt = [], []
        t1 = time.time()
        for i, s in enumerate(range(0, len(texts), PART)):
            chunk = texts[s:s + PART]
            f = pdir / f"{name}_{i:03d}.npz"
            h = sha1s(chunk)
            n = ntok(chunk)
            if f.exists():
                z = np.load(f)
                if str(z["sha"]) == h and str(z["sha256"]) == sha and z["X"].shape == (len(chunk), 768):
                    Xs.append(z["X"])
                    nt.append(n)
                    log(f"  {name} 묶음 {i} ({s}~{s + len(chunk) - 1}): 저장된 {f.relative_to(ROOT)} 재사용 (텍스트 sha1 같음)")
                    continue
                log(f"  {name} 묶음 {i}: 저장된 파일과 텍스트·모델이 달라 다시 계산")
            ts = time.time()
            X = embed(chunk)
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez(tmp, X=X, sha=np.array(h), sha256=np.array(sha), start=np.array(s))
            tmp.replace(f)
            Xs.append(X)
            nt.append(n)
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
            log(f"  {name} 묶음 {i} ({s}~{s + len(chunk) - 1}): {len(chunk)}행 {time.time() - ts:.0f}초, 토큰 수 중앙값 "
                f"{int(np.median(n))}, 최대 {n.max()}, 잘림 {(n > MAXLEN).sum()} | 최대 RSS {rss:.2f}GB {el()}")
        n = np.concatenate(nt)
        return np.vstack(Xs), int((n > MAXLEN).sum()), n, time.time() - t1

    # ------------------------------------------------------------ 지문
    ids = np.asarray(np.load(ROOT / "analysis_v10/oof_v10.npz", allow_pickle=True)["ids"]).astype(str)
    train = pd.read_csv(ROOT / "data/name-that-llm/train.csv").set_index("id").loc[ids].reset_index()
    if args.limit:
        train = train.iloc[:args.limit]
    tr_text = train.text.astype(str).tolist()
    log(f"  train {len(train)}행 (oof_v10 ids 순서), 문자 수 최대 {max(map(len, tr_text))}")
    res = {}
    X_tr, nt_tr, ntoks_tr, sec_tr = embed_parts("train", tr_text)
    log(f"  train: 잘린 행 {nt_tr}개 (토큰 > {MAXLEN}), 토큰 수 최대 {ntoks_tr.max()}, {sec_tr:.0f}초 {el()}")
    if not args.limit:
        pool = pd.read_parquet(OUTD / "pool_sample.parquet")
        chk = pool.text.map(lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest())
        assert (chk.values == pool.text_sha1.values).all(), "pool_sample.parquet text_sha1이 맞지 않습니다."
        log(f"  풀 표본 {len(pool)}행 ({OUTD.relative_to(ROOT)}/pool_sample.parquet, text sha1 확인), 라벨별 "
            f"{pool.model.value_counts().min()}~{pool.model.value_counts().max()}")
        X_po, nt_po, ntoks_po, sec_po = embed_parts("pool", pool.text.tolist())
        log(f"  풀: 잘린 행 {nt_po}개, 토큰 수 중앙값 {int(np.median(ntoks_po))}, 최대 {ntoks_po.max()}, {sec_po:.0f}초 {el()}")
        test = pd.read_csv(ROOT / "data/name-that-llm/test.csv")
        ntoks_te = ntok(test.text.astype(str))
        X_te = embed(test.text.astype(str).tolist())
        log(f"  공개 test {len(test)}행: 잘린 행 {int((ntoks_te > MAXLEN).sum())}개, ids {test.id.tolist()}")
        res = dict(pool_ids=pool.id.astype(str).values, y_pool=pool.y.values.astype(np.int64), X_pool=X_po,
                   test_ids=test.id.astype(str).values, X_test=X_te, n_trunc_pool=np.array(nt_po),
                   n_trunc_test=np.array(int((ntoks_te > MAXLEN).sum())), sec_pool=np.array(sec_po))

    # ------------------------------------------------------------ R2
    log(f"\n== R2 결정성·패딩 무관 (train 앞 {min(64, len(tr_text))}행) {el()}")
    n2 = min(64, len(tr_text))
    X1 = np.vstack([enc([tr_text[i]]) for i in range(n2)])
    longest = np.argsort(-np.array([len(t) for t in train.text.astype(str)]))[:16] if len(tr_text) > 16 else np.arange(0)
    X32 = np.zeros((n2, 768), np.float32)
    for s in range(0, n2, 16):
        tgt = list(range(s, min(s + 16, n2)))
        batch = [tr_text[i] for i in tgt] + [tr_text[j] for j in longest]
        X32[tgt] = enc(batch)[:len(tgt)]
    d1, d32 = float(np.abs(X1 - X_tr[:n2]).max()), float(np.abs(X32 - X_tr[:n2]).max())
    ok2 = max(d1, d32) <= 1e-4
    log(f"  배치 1 − 저장값 최대 절대 차이 {d1:.3g}, 배치 32(긴 지문 {len(longest)}개와 섞음) − 저장값 {d32:.3g} (기준 ≤ 1e-4) -> "
        f"{'맞음' if ok2 else '틀림'}")

    # ------------------------------------------------------------ R3
    log(f"\n== R3 모델 카드 위젯 예시 (기록만) {el()}")
    readme = " ".join((MDIR / "README.md").read_text(encoding="utf-8").split())
    r3 = []
    for k, (src, sty, con) in enumerate(R3_EX, 1):
        inr = all(" ".join(s.split()) in readme for s in (src, sty, con))
        E = enc([src, sty, con]).astype(np.float64)
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        cs, cc = float(E[0] @ E[1]), float(E[0] @ E[2])
        r3.append(cs > cc)
        log(f"  예시 {k} (README widget 문장과 같음 {tf(inr)}): cos(원문, 같은 문체·다른 내용) {cs:.4f} vs "
            f"cos(원문, 같은 내용·다른 문체) {cc:.4f} -> 앞이 큼 {tf(cs > cc)}")
    log(f"  R3 -> {'참' if all(r3) else '거짓 (S2에 알림)'}")

    # ------------------------------------------------------------ R7
    log(f"\n== R7 정렬·유한·노름 {el()}")
    same_ids = (train.id.astype(str).values == ids[:len(train)]).all() and (args.limit or len(train) == len(ids))
    mats = {"X_train": X_tr, **({k: res[k] for k in ("X_pool", "X_test")} if res else {})}
    fin = {k: bool(np.isfinite(v).all()) for k, v in mats.items()}
    nmin = {k: float(np.linalg.norm(v, axis=1).min()) for k, v in mats.items()}
    ok7 = bool(same_ids) and all(fin.values()) and all(v > 0 for v in nmin.values())
    for k, v in mats.items():
        nr = np.linalg.norm(v, axis=1)
        log(f"  {k} {v.shape} {v.dtype}: 유한 {tf(fin[k])}, 행 노름 최소 {nmin[k]:.4f} / 평균 {nr.mean():.4f} / 최대 {nr.max():.4f}")
    log(f"  train_ids = oof_v10 ids (순서까지) {tf(same_ids)} -> R7 {'맞음' if ok7 else '틀림'}")

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    sv = dict(train_ids=train.id.astype(str).values, X_train=X_tr, n_trunc_train=np.array(nt_tr), revision=np.array(REV),
              safetensors_sha256=np.array(sha), torch_version=np.array(torch.__version__),
              transformers_version=np.array(transformers.__version__), sec_train=np.array(sec_tr), max_rss_gb=np.array(rss),
              limit=np.array(args.limit), r2_maxdiff=np.array(max(d1, d32)), r3=np.array(all(r3)), **res)
    out = OUTD / ("limit/se_emb_limit.npz" if args.limit else "se_emb.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **sv)
    log(f"\n== 저장 {out.relative_to(ROOT)} (키 {sorted(sv)}) | 최대 RSS {rss:.2f}GB | 걸린 시간 {(time.time() - T0) / 60:.1f}분")
    if not (ok2 and ok7):
        log(f"{FAIL}: 재현 점검 어긋남 (R2 {tf(ok2)}, R7 {tf(ok7)})")
        sys.exit(2)
    log(f"{DONE} {el()}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
