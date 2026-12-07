# v18-H5 제출 커널 칸: Qwen3-Embedding-8B native 전문가(동결 몸통 + 우리 fold 머리 5개)의 test 로그 확률. design.md 3.3.
# v17-H1 커널(H9 + H11 + V17H1)에 넣을 때 14B 둘이 끝난 **뒤** 부릅니다. 실패·시간 부족이면 None을 돌려주고 커널은 H5 없는 구성으로 갑니다.
# 이 칸은 qemb_lib(같은 커널 파일에 인라인)를 Q로 씁니다.
import time

import numpy as np


def h5_cell(Q, test_texts, train_df, elapsed_h, model_dir, heads_path, log=print, cpu=False):
    """돌려줌: (lp (n_test, 18) 로그 확률 또는 None, 기록 dict). 라벨 순서는 Q.LABELS."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    rec = dict(ran=False)
    ok, need = Q.h5_should_run(elapsed_h, len(test_texts))
    rec.update(elapsed_h=round(elapsed_h, 3), need_h=round(need, 3), time_ok=ok)
    if not ok:
        log(f"[H5] 건너뜀: 시간 규칙 (경과 {elapsed_h:.2f}h + 필요 {need:.2f}h > 8.5h)")
        return None, rec
    t0 = time.time()
    try:
        H = dict(np.load(heads_path, allow_pickle=True))
        assert [str(x) for x in H["labels"]] == Q.LABELS, "머리 라벨 순서 다름"
        tok = AutoTokenizer.from_pretrained(str(model_dir))
        if cpu or not torch.cuda.is_available():
            model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32)
        else:
            model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float16, device_map="auto",
                                              max_memory={i: "13GiB" for i in range(torch.cuda.device_count())})
        model.eval()
        rec["load_s"] = round(time.time() - t0, 1)
        # 일치 점검: fold 0 행 540개를 다시 뽑아 학습 때 임베딩과 비교 (design 3.3: 코사인 ≥ 0.999, 1순위 일치 ≥ 0.99)
        by_id = dict(zip(train_df.id.astype(str), train_df.text.astype(str)))
        chk_texts = [by_id[i] for i in H["chk_ids"].astype(str)]
        ids_c, _ = Q.tokenize(tok, chk_texts)
        Ec, _ = Q.embed(model, ids_c, log=log, every=10 ** 9)
        ref = H["chk_emb"].astype(np.float32)
        cos = (Ec * ref).sum(1) / np.linalg.norm(ref, axis=1)
        top = float((Q.heads_logprob(H, Ec).argmax(1) == Q.heads_logprob(H, ref).argmax(1)).mean())
        rec.update(chk_cos_min=float(cos.min()), chk_cos_mean=float(cos.mean()), chk_top1=top)
        log(f"[H5] 일치 점검 {len(ids_c)}행: 코사인 최소 {cos.min():.5f} 평균 {cos.mean():.5f}, 1순위 일치 {top:.4f}")
        if not (cos.min() >= 0.999 and top >= 0.99):
            log("[H5] 건너뜀: 일치 점검 실패")
            return None, rec
        t = time.time()
        ids_t, n_tr = Q.tokenize(tok, list(test_texts))
        Et, done = Q.embed(model, ids_t, log=log)
        assert done.all() and np.isfinite(Et).all(), "test 임베딩 비정상(넘침)"
        rec.update(test_rows=len(ids_t), test_trunc=n_tr, test_s_per_row=round((time.time() - t) / max(len(ids_t), 1), 4))
        lp = Q.heads_logprob(H, Et).astype(np.float32)
        rec.update(ran=True, total_s=round(time.time() - t0, 1))
        log(f"[H5] test {len(ids_t):,}행 {rec['test_s_per_row']:.3f}초/행, 합 {rec['total_s']:.0f}초")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return lp, rec
    except Exception as e:  # 실패하면 H5 없는 구성
        rec["error"] = repr(e)[:300]
        log(f"[H5] 건너뜀: 오류 {rec['error']}")
        return None, rec
