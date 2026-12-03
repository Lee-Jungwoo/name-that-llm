"""실험 14-H30 CPU selftest (design.md 3.3 T1~T4). GPU를 쓰지 않습니다(CUDA_VISIBLE_DEVICES="").

T1 fold 분할 = analysis_v4/oof_v4.npz fold, fold 0 540행, V11 OOF(ntl_deb_v11h4_oof.npz)의 ids·y·fold와 같음.
T2 작은 DeBERTa(out/v11/H4/smoke/tiny_base: 2층·hidden 32, 무작위 초기화, fp32, CPU)에서 S = 0 적응 -> 로짓이 적응 안 한 것과 같음 (최대 절대 차이 0).
T3 작은 DeBERTa, fp32, B = 8: step_grads(대리 손실, 마이크로 배치 누적 m = 2·4)의 LayerNorm 기울기
   = L = (1/B) Σ H(p_i) − λ H(p̄)를 한 번에(8행 한 forward) 역전파한 기울기. 상대 차이 < 1e-5.
   (머리 weight를 50배, LayerNorm weight·bias에 작은 잡음을 줘서 p가 균등에서 멀게 함. λ = 1과 0 둘 다)
T4 adapt() 3스텝(lr 1e-3) 뒤 LayerNorm 밖 파라미터(머리 포함) 바뀐 개수 0, LayerNorm 파라미터는 바뀜, requires_grad가 모두 True로 돌아옴.
덧: 배치 계획(B개, 한 배치 안 반복 없음), A_m3 행(30프롬프트 × 3 = 90행), 노트북 치환(amp float16, 풀 끔) 확인.
끝 표시: "== H30 selftest 통과 ==", 실패는 "== H30 selftest 실패 ==" (종료 코드 1).
사용: PY=/home/linux/jw/venv-ntl/bin/python; $PY -I analysis_v14/H30_tta/selftest_cpu.py
"""
import os
import sys
import time
import traceback
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
os.environ.setdefault("NTL_DEB_MODEL", str(ROOT / "out/v11/H4/smoke/tiny_base"))
os.environ.setdefault("NTL_WORK", str(ROOT / "out/v14/H30/selftest"))
import h30_gpu as H  # noqa: E402

T0 = time.time()
RES = []


def check(name, ok, txt):
    RES.append((name, bool(ok)))
    print(f"[{time.time() - T0:5.1f}초] {name}: {txt} -> {'통과' if ok else '실패'}", flush=True)


def main():
    import numpy as np
    import torch
    torch.manual_seed(0)
    H.set_env_defaults()
    g = H.run_cells()
    g["np"], g["torch"] = np, torch
    assert g["device"].type == "cpu"
    train, y, cv = g["train"], g["y"], g["cv_folds"]
    # T1
    v4 = np.load(ROOT / "analysis_v4/oof_v4.npz", allow_pickle=True)
    zv = np.load(ROOT / "out/v11/H4/ntl_deb_v11h4_oof.npz")
    f = np.zeros(len(y), dtype=int)
    for k, (_, b) in enumerate(cv):
        f[b] = k
    t1 = (f == v4["fold"]).all() and len(cv[0][1]) == 540 and (zv["ids"] == train.id.astype(str).values).all() and (zv["y"] == y).all() \
        and (zv["fold"] == f).all()
    check("T1 fold = oof_v4 fold, fold 0 540행, V11 OOF ids·y·fold 같음", t1, f"fold별 {[len(b) for _, b in cv]}")
    # 노트북 치환
    cells = H.load_cells()
    check("치환 amp/풀", cells["deb_defs"].count(H.AMP_OLD) == 1 and cells["data"].count(H.POOL_OLD) == 1 and g["pool"] is None
          and g["CFG"]["deb_grad_ckpt"] and g["CFG"]["deb_stage2_budget_h"] == 2.0 and g["DEB_FOLD_FILES"][0] == "ntl_deb_v14h30_fold0.pt"
          and g["DEB_CURVE_FILE"] == "deb_curve_v14h30.csv", "amp 줄·풀 줄 각 1개, pool None, CFG 덮어쓰기, 파일 이름")
    # 작은 DeBERTa
    model, tok = g["build_deberta"](os.environ["NTL_DEB_MODEL"], g["device"])
    g["_pad_id"] = tok.pad_token_id
    assert model.amp_dtype is None
    b0 = cv[0][1]
    ids_val = g["deb_tokenize"](tok, train.text.values[b0[:40]])
    # T2
    before = g["deb_predict"](model, tok, g["device"], None, ids_list=ids_val)
    hist = H.adapt(g, model, ids_val, np.arange(len(ids_val)), steps=0, B=8)
    after = g["deb_predict"](model, tok, g["device"], None, ids_list=ids_val)
    check("T2 S = 0 적응 -> 로짓 같음", len(hist) == 0 and np.abs(after - before).max() == 0, f"최대 절대 차이 {np.abs(after - before).max()}")
    # T3
    with torch.no_grad():
        model.head.weight.mul_(50.0)
        gen = torch.Generator().manual_seed(1)
        for p in H.ln_params(model, torch):
            p.add_(0.1 * torch.randn(p.shape, generator=gen))
    lnp = H.set_ln_only(model, torch)
    model.eval()
    idx = np.arange(8) + 3
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    n_ln = sum(p.numel() for p in lnp)
    for lam in (1.0, 0.0):
        model.zero_grad(set_to_none=True)
        ids, mask = g["deb_collate"](ids_val, idx, tok.pad_token_id, g["device"])
        p, h = H.entropy_terms(model(ids, mask), g["F"], torch)
        pbar = p.mean(0)
        L = h.mean() + lam * (pbar * torch.log(pbar)).sum()
        L.backward()
        ref = torch.cat([q.grad.flatten().clone() for q in lnp])
        pmax = float(p.max(1).values.mean())
        for m in (2, 4):
            model.zero_grad(set_to_none=True)
            Hh, Hbar = H.step_grads(g, model, ids_val, idx, lam, m, scaler)
            got = torch.cat([q.grad.flatten() for q in lnp])
            rel = float((got - ref).norm() / ref.norm())
            check(f"T3 λ {lam} m {m}: 대리 손실 누적 기울기 = L 기울기", rel < 1e-5 and float(ref.norm()) > 0,
                  f"상대 차이 {rel:.2e} | |∇L| {float(ref.norm()):.3e} | LayerNorm 파라미터 {n_ln}개 | 평균 max p {pmax:.3f} | "
                  f"L 재계산 {float(Hh.mean()) - lam * Hbar:.6f} vs {float(L):.6f}")
    model.zero_grad(set_to_none=True)
    for q in model.parameters():
        q.requires_grad_(True)
    # T4
    st0 = {n: q.detach().clone() for n, q in model.named_parameters()}
    ln_ids = {id(q) for q in H.ln_params(model, torch)}
    ln_names = {n for n, q in model.named_parameters() if id(q) in ln_ids}
    hist = H.adapt(g, model, ids_val, np.arange(len(ids_val)), steps=3, B=8, lr=1e-3, m=4)
    ch_out = [n for n, q in model.named_parameters() if n not in ln_names and not torch.equal(q.detach(), st0[n])]
    ch_ln = [n for n, q in model.named_parameters() if n in ln_names and not torch.equal(q.detach(), st0[n])]
    rg = all(q.requires_grad for q in model.parameters())
    check("T4 LayerNorm 밖 바뀜 0, LayerNorm 바뀜 > 0, requires_grad 복구", len(ch_out) == 0 and len(ch_ln) > 0 and rg and len(hist) == 3,
          f"LayerNorm 밖 바뀐 텐서 {len(ch_out)}개 {ch_out[:3]} | LayerNorm 바뀐 텐서 {len(ch_ln)}/{len(ln_names)}개 | "
          f"머리 바뀜 {not torch.equal(model.head.weight.detach(), st0['head.weight'])} | 스텝 기록 {[round(r['L'], 4) for r in hist]}")
    # 배치 계획과 A_m3 행
    ok = True
    for n, B in ((540, 32), (90, 32), (40, 8)):
        plan = H.batch_plan(n, B, 30, 0, np)
        ok &= all(len(b) == B and len(set(b.tolist())) == B and b.max() < n for b in plan)
    p1 = H.batch_plan(540, 32, 30, 0, np)
    p2 = H.batch_plan(540, 32, 30, 0, np)
    ok &= all((a == b).all() for a, b in zip(p1, p2)) and len(set(np.concatenate(p1[:16]).tolist())) == 512
    check("배치 계획 B개, 배치 안 반복 없음, 같은 seed 같음, 앞 16배치 반복 없음", ok, f"540행: 16배치 × 32 = 512행 뒤 새 순열")
    grp = g["groups"][b0]
    rs = [H.m3_rows(grp, d, np) for d in range(5)]
    okm = all(len(r) == 90 and len(set(r.tolist())) == 90 and all(c == 3 for c in np.unique(grp[r], return_counts=True)[1])
              and len(np.unique(grp[r])) == 30 for r in rs) and len({tuple(r) for r in rs}) == 5
    check("A_m3 행: 30프롬프트 × 3 = 90행, d마다 다름", okm, f"d0 앞 6개 {rs[0][:6].tolist()}")
    if all(o for _, o in RES):
        print(f"== H30 selftest 통과 == ({len(RES)}개 점검, {time.time() - T0:.1f}초)", flush=True)
    else:
        print(f"== H30 selftest 실패 == {[n for n, o in RES if not o]}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print("== H30 selftest 실패 ==", flush=True)
        sys.exit(1)
