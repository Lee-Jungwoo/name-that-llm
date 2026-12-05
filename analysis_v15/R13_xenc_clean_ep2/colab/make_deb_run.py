"""저장소 노트북(name_that_llm_v14_H22.ipynb) -> Colab용 실행 사본 out/v15/R13/run/clean_ep2.ipynb (재는 일 v15-R13: R8 clean seed 42를 2 epoch로).
(analysis_v15/R11_xenc_clean_s142/colab/make_deb_run.py를 복사해 seed 42, h22_epochs 2, h22_curve_points 20, 꼬리표 clean_ep2로 바꾸고,
 h22_train에 epoch 고리·이어 하기, 실행 셀에 epoch 경계(1 epoch 가중치·추론·이어 하기 파일·시간 점검)를 더했습니다. design.md 3장. 아래는 R11 설명 원문입니다.)
원 설명: Colab용 실행 사본 (재는 일 v15-R11, seed 142, 대리 행이 든 짝을 뺌).
(analysis_v15/R8_xenc_clean/colab/make_deb_run.py를 복사해 seed 42 -> 142, 꼬리표 clean -> clean_s142, 저장 위치만 바꿨습니다.
 R8 실행 사본 out/v15/R8/run/clean.ipynb와의 차이는 두 줄(NTL_CFG의 h22_seed, H22_TAG)뿐이고, 원 seed 142 실행 사본 out/v14/H22/run/s142.ipynb와의 차이는
 R8이 s42 사본에 더한 네 가지와 같습니다. 끝에서 두 diff를 찍고 줄 수를 확인합니다. T4c·대리 점수 셀의 원문(주석 포함)은 R8 것 그대로입니다.)
  1. 산출 이름: 꼬리표 s142 -> clean_s142, 가중치 xenc_seed142.pt -> xenc_clean_seed142.pt
  2. T4 뒤에 T4c: 대리 6,295행 sha1 목록(r8_cand_sha1.parquet)과 본문이 같은 지문이 든 짝을 빼고 r8_expect.json의 수와 같은지 확인
  3. 끝 표시 앞에 대리 순서쌍 점수(r8_px_<이름>.parquet -> r8_pxs_<이름>.parquet). 정의는 교차 인코더 정의 셀 끝에 더함
  4. NTL_CFG에 r8_expect
drive.mount 셀과 그림 셀만 빼고, fold는 Kaggle 커널의 분할(analysis_v4/oof_v4.npz의 fold)을 그대로 씁니다(T1 줄을 찍음). 이 부분은 R4·H22와 같습니다.
사용: make_deb_run.py all                                                  # out/v15/R11/run/clean_s142.ipynb + diff 출력
      make_deb_run.py <repo nb> <out nb> '<NTL_CFG 추가 JSON>' [<work dir>]   (추가 JSON은 점검용 덮어쓰기 등)"""
import ast, difflib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BASE = {"use_lora": False, "ngram_train_weights": [12.0]}
_E = json.loads((HERE.parent / "r8_expect.json").read_text(encoding="utf-8"))
R8_EXPECT = dict(scope=_E["scope"], scope_rows=_E["scope_rows"], pairs={n: {k: v[k] for k in ("first", "dropped", "kept", "val")} for n, v in _E["pairs"].items()})
TAG = "clean_ep2"  # v15-R13: 산출 이름 꼬리표 (R8은 "clean", R11은 "clean_s142")
RUNS = {TAG: {"h22_seed": 42, "r8_expect": R8_EXPECT, "h22_epochs": 2, "h22_curve_points": 20}}  # design.md 1·3장 (R8 clean과 다른 것: h22_epochs 1 -> 2, 곡선 격자를 132스텝으로 두려고 curve_points 10 -> 20)

# ---- 2. T4c (실행 셀, T4 뒤 · 검증 짝 나누기 앞)
R8_T4C = '''# v15-R8 (T4c): 실제 대리 6,295행(R7 표본)과 정규화 본문 sha1이 같은 지문이 든 짝을 뺍니다 (analysis_v15/R8_xenc_clean/design.md 3장)
_cs = set(pd.read_parquet(h22_find(R8_CAND)).sha1)
_ca, _cb = PT.ta.map(r8_norm_sha1).isin(_cs).values, PT.tb.map(r8_norm_sha1).isin(_cs).values
_v0 = PT.prompt_canon.map(lambda k: zlib.crc32(str(k).encode()) % CFG["h22_val_mod"] == 0).values
r8x, r8i = CFG.get("r8_expect"), {}
t4c = r8x is None or len(_cs) == r8x["scope_rows"]
for n in H22_NAMES:
    _m = (PT.pair == n).values
    r8i[n] = dict(first=int(_m.sum()), cand_a=int((_ca & _m).sum()), cand_b=int((_cb & _m).sum()), dropped=int(((_ca | _cb) & _m).sum()),
                  kept=int((~(_ca | _cb) & _m).sum()), val=int((~(_ca | _cb) & _m & _v0).sum()))
    okn = r8x is None or all(r8i[n][k] == r8x["pairs"][n][k] for k in ("first", "dropped", "kept", "val"))
    t4c &= okn
    print(f"T4c {n}: {r8i[n]['first']}짝 중 대리 행이 든 짝 {r8i[n]['dropped']}개를 뺌 (a 지문 {r8i[n]['cand_a']}, b 지문 {r8i[n]['cand_b']}) -> 남은 짝 {r8i[n]['kept']} "
          f"(검증 짝 {r8i[n]['val']}) | 기대 {r8x and r8x['pairs'][n]} -> {'맞음' if okn else '어긋남'}", flush=True)
PT = PT[~(_ca | _cb)].reset_index(drop=True)
_left = int((PT.ta.map(r8_norm_sha1).isin(_cs) | PT.tb.map(r8_norm_sha1).isin(_cs)).sum())
t4c &= _left == 0
print(f"T4c 합: 대리 행 sha1 {len(_cs):,}개 (기대 {r8x and r8x['scope_rows']}) | 뺀 짝 {sum(v['dropped'] for v in r8i.values()):,} / {sum(v['first'] for v in r8i.values()):,} "
      f"-> 남은 짝 {len(PT):,} | 남은 짝 중 대리 행과 본문이 같은 지문이 든 짝 {_left} (기대 0) -> {'맞음' if t4c else '어긋남'}", flush=True)
H22_TIMES["checks"]["T4c"] = dict(scope_rows=len(_cs), info=r8i, left=_left, kept=len(PT), ok=bool(t4c))
if not t4c:
    h22_save_times()
    h22_fail("T4c 어긋남: 대리 행을 뺀 짝 수")
'''

# ---- 3. 대리 순서쌍 점수: 정의(교차 인코더 정의 셀 끝)와 실행(끝 표시 앞)
R8_DEFS = '''

# ---- v15-R8 (analysis_v15/R8_xenc_clean/design.md 3·5장) ----
R8_CAND = "r8_cand_sha1.parquet"      # 실제 대리 6,295행의 정규화 본문 sha1 (prep_r8.py)
R8_PX_TEXTS = "r8_px_texts.parquet"   # 대리 행 본문 (id, text)


def r8_norm_sha1(s):
    """정규화 본문(소문자, 공백 하나)의 sha1. analysis_v15/R7_proxy_wide/make_proxy.py의 norm_sha1과 같은 식."""
    return hashlib.sha1(" ".join(str(s).lower().split()).encode("utf-8")).hexdigest()


def r8_px_run(xenc, dtok, device, prefix="r8_pxs_"):
    """입력 폴더의 r8_px_<이름>.parquet(열 id_i, id_j = 대리 행 id의 순서쌍)마다 머리 넷의 s를 계산해 WORK_DIR/r8_pxs_<이름>.parquet에 씁니다.
    이미 있는 것은 건너뜁니다. 순전파는 (i, j)마다 한 번(h22_score, 학습 뒤 가중치). 돌려주는 값: {이름: 정보}.
    v15-R13: prefix로 산출 이름 앞머리를 바꿈(1 epoch 끝은 "r8_pxs_e1_")."""
    files = [f for f in sorted(glob.glob(str(INPUT_ROOT / "**/r8_px_*.parquet"), recursive=True)) if Path(f).name != R8_PX_TEXTS]
    info = {}
    if not files:
        print("[R8-PX] 순서쌍 목록(r8_px_<이름>.parquet)이 입력에 없습니다.", flush=True)
        return info
    tx = pd.read_parquet(h22_find(R8_PX_TEXTS))
    assert tx.id.astype(str).is_unique, "r8_px_texts.parquet의 id가 겹칩니다."
    pos = {v: k for k, v in enumerate(tx.id.astype(str))}
    seqs = None
    for f in files:
        name = Path(f).stem[len("r8_px_"):]
        dst = WORK_DIR / f"{prefix}{name}.parquet"
        if dst.exists():
            print(f"[R8-PX] {name}: {dst.name}이 이미 있어 건너뜁니다.", flush=True)
            info[name] = dict(skipped=True)
            continue
        pr = pd.read_parquet(f)[["id_i", "id_j"]].astype(str).drop_duplicates().reset_index(drop=True)
        keys = set(zip(pr.id_i, pr.id_j))
        assert all((j_, i_) in keys for i_, j_ in keys), f"{Path(f).name}: 반대 순서가 없는 순서쌍이 있습니다."
        miss = sorted((set(pr.id_i) | set(pr.id_j)) - set(pos))
        assert not miss, f"{Path(f).name}: 본문이 없는 id {len(miss)}개 (예 {miss[:3]})"
        if seqs is None:
            seqs = H22Seqs(h22_tokenize(dtok, tx.text.astype(str).tolist()), dtok.cls_token_id, dtok.sep_token_id, dtok.pad_token_id, CFG["h22_max_len"])
        _t = time.time()
        s4 = h22_score(xenc, seqs, pr.id_i.map(pos).values.astype(int), pr.id_j.map(pos).values.astype(int), device)
        for k, n in enumerate(H22_NAMES):
            pr[f"s_{n}"] = s4[:, k]
        pr.to_parquet(str(dst) + ".tmp", index=False)
        os.replace(str(dst) + ".tmp", dst)
        info[name] = dict(pairs=len(pr), texts=len(set(pr.id_i) | set(pr.id_j)), seconds=time.time() - _t, md5=h22_md5(dst), list_md5=h22_md5(f))
        print(f"[R8-PX] {name}: 순서쌍 {len(pr):,}개 (지문 {info[name]['texts']:,}개) {info[name]['seconds']:.1f}초 -> {dst.name} | {elapsed()}", flush=True)
    return info
'''

R8_PX_CALL = '''# v15-R8: 대리 순서쌍 점수 (design.md 5장). 실패해도 위 산출은 남습니다
try:
    _t = time.time()
    H22_TIMES["r8_px"] = r8_px_run(xenc, dtok, device)
    H22_TIMES["stages_min"]["r8_px"] = (time.time() - _t) / 60
    print(f"== R8 PX DONE == {sorted(H22_TIMES['r8_px'])} | {elapsed()}", flush=True)
except Exception as e:  # noqa: BLE001
    H22_TIMES["r8_px_failed"] = f"{type(e).__name__}: {str(e)[:300]}"
    print(f"R8 PX FAILED: {H22_TIMES['r8_px_failed']}", flush=True)
h22_save_times()
'''


# ---- v15-R13 (design.md 3장): h22_train의 epoch 고리와 이어 하기 ----
R13_TRAIN_OLD_HEAD = """    cpath.unlink(missing_ok=True)
    model.train()
    log_curve()
    optim.zero_grad(set_to_none=True)
    log_every = max(1, n_steps // 40)
    micro = [np.arange(i, min(i + P, n)) for i in range(0, n, P)]
    for bi, batch in enumerate(micro):
"""
R13_TRAIN_NEW_HEAD = """    ep0 = 0  # v15-R13: epoch 고리와 이어 하기 (analysis_v15/R13_xenc_clean_ep2/design.md 3장)
    rpath = WORK_DIR / H22_FILES["resume"]
    if rpath.exists():
        ck = torch.load(rpath, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optim"])
        sched.load_state_dict(ck["sched"])
        if scaler.is_enabled():
            scaler.load_state_dict(ck["scaler"])
        step, running, skipped, overflow, n_mb, ep0 = ck["step"], ck["running"], ck["skipped"], ck["overflow"], ck["n_mb"], ck["epoch"]
        torch.set_rng_state(ck["rng_cpu"])
        if device.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        rec.update(ck["rec"])
        rec["resumed"] = dict(step=step, epoch=ep0, train_min_before=ck["train_secs"] / 60)
        start -= ck["train_secs"]
        del ck
        print(f"[H22-{H22_TAG}] 이어 하기: {rpath.name}에서 epoch {ep0}, 스텝 {step}/{n_steps}부터 (앞 학습 {rec['resumed']['train_min_before']:.1f}분, "
              f"lr {sched.get_last_lr()[0]:.3g})", flush=True)
    else:
        cpath.unlink(missing_ok=True)
        model.train()
        log_curve()
    model.train()
    optim.zero_grad(set_to_none=True)
    log_every = max(1, n_steps // 40)
    for ep in range(ep0, CFG["h22_epochs"]):
      order = np.arange(n) if ep == 0 else np.random.default_rng(H22_SEED + 1000 * ep).permutation(n)  # epoch 0은 원 순서(R8과 같음)
      micro = [order[i:i + P] for i in range(0, n, P)]
      print(f"[H22-{H22_TAG}] epoch {ep + 1}/{CFG['h22_epochs']} 시작: 스텝 {step}, 첫 짝 번호 {order[:4].tolist()}", flush=True)
      for bi, batch in enumerate(micro):
"""
R13_SECS = "    secs = time.time() - start\n"
R13_EPOCH_TAIL = """      if ep + 1 < CFG["h22_epochs"]:  # v15-R13: epoch 경계 (곡선 한 점, 1 epoch 산출, 이어 하기 파일, 시간 점검은 실행 셀의 h22_epoch_end)
          if step % val_every:
              log_curve()
          h22_epoch_end(model, optim, sched, scaler, dict(epoch=ep + 1, step=step, running=running, skipped=skipped, overflow=overflow,
                                                          n_mb=n_mb, rec=dict(rec)), start)
          model.train()
"""

# ---- v15-R13: 실행 셀의 epoch 경계 함수 (학습 앞에 둠)
R13_EPOCH_END = """# v15-R13 (design.md 3장): epoch 경계. 이어 하기 파일(fp32 모델·옵티마이저·일정·RNG) -> 1 epoch 가중치(fp16) -> 그 가중치로 OOF·검증 짝·대리 순서쌍 추론
#   -> fp32 상태로 되돌림 -> 시간 점검(남은 시간이 모자라면 epoch 2를 시작하지 않고 멈춤)
H22_E1 = dict(weights=f"xenc_clean_ep2e1_seed{H22_SEED}.pt", scores=f"xenc_scores_{H22_TAG}_e1.parquet", val=f"val_scores_{H22_TAG}_e1.parquet")


def h22_epoch_end(model, optim, sched, scaler, st, start):
    _t = time.time()
    train_secs = _t - start
    rp = WORK_DIR / H22_FILES["resume"]
    torch.save(dict(model=model.state_dict(), optim=optim.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict() if scaler.is_enabled() else None,
                    rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else None, train_secs=train_secs, **st),
               str(rp) + ".tmp")
    os.replace(str(rp) + ".tmp", rp)
    t_save = time.time() - _t
    e1w = WORK_DIR / H22_E1["weights"]
    h22_save_weights(model, e1w)
    bk = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    h22_load_weights(model, e1w)  # 학습 끝 추론과 같게: 저장된(fp16) 가중치로 추론
    model.eval()
    S1 = h22_score(model, SEQ, UIJ.i.values, UIJ.j.values, device)
    V1 = (h22_score(model, SEQ, VAL[0], VAL[1], device), h22_score(model, SEQ, VAL[1], VAL[0], device))
    _pos = {(i_, j_): k for k, (i_, j_) in enumerate(zip(UIJ.i.values, UIJ.j.values))}
    _row = np.array([_pos[(i_, j_)] for i_, j_ in zip(INF.i, INF.j)])
    _col = INF.pair.map({n: k for k, n in enumerate(H22_NAMES)}).values
    D1 = pd.DataFrame(dict(i=INF.i.values.astype(np.int64), j=INF.j.values.astype(np.int64), id_i=train.id.astype(str).values[INF.i.values],
                           id_j=train.id.astype(str).values[INF.j.values], pair=INF.pair.values, s=S1[_row, _col], s_s1h=S_S1H[_row, _col],
                           needed=INF.needed.values, true_pair=INF.true_pair.values))
    for k, n in enumerate(H22_NAMES):
        D1[f"s_{n}"] = S1[_row, k]
    D1.to_parquet(WORK_DIR / H22_E1["scores"], index=False)
    _vc = VAL[2]
    _r = np.arange(len(_vc))
    pd.DataFrame(dict(pair=[H22_NAMES[k] for k in _vc], prompt_canon=VP.prompt_canon.values, s_ab=V1[0][_r, _vc], s_ba=V1[1][_r, _vc],
                      s1h_ab=V_S1H[0][_r, _vc], s1h_ba=V_S1H[1][_r, _vc])).to_parquet(WORK_DIR / H22_E1["val"], index=False)
    _res = h22_val_eval(*V1, VAL[2])
    try:
        px = r8_px_run(model, dtok, device, prefix="r8_pxs_e1_")
    except Exception as e:  # noqa: BLE001
        px = dict(failed=f"{type(e).__name__}: {str(e)[:300]}")
        print(f"R8 PX E1 FAILED: {px['failed']}", flush=True)
    model.load_state_dict(bk)  # fp32 상태로 되돌림 (옵티마이저가 잡은 텐서에 제자리 복사)
    del bk
    gc.collect()
    model.train()
    infer_secs = time.time() - _t - t_save
    H22_TIMES["epoch1"] = dict(step=st["step"], train_min=train_secs / 60, resume_save_min=t_save / 60, infer_min=infer_secs / 60, val=_res,
                               md5={f: h22_md5(WORK_DIR / f) for f in (H22_E1["scores"], H22_E1["val"], H22_E1["weights"])}, r8_px=px,
                               resume_bytes=rp.stat().st_size)
    stop_at = float(os.environ.get("NTL_STOP_AT", "inf"))
    need = train_secs * 1.05 + infer_secs + 600
    left = stop_at - time.time()
    H22_TIMES["epoch1"]["guard"] = dict(left_min=left / 60, need_min=need / 60, go=bool(left >= need) and not CFG.get("h22_force_epoch_stop"))
    h22_save_times()
    print(f"[H22-{H22_TAG}] epoch 1 끝 (스텝 {st['step']}): 학습 {train_secs / 60:.1f}분, 이어 하기 파일 {rp.stat().st_size / 2**30:.2f}GiB {t_save:.0f}초, "
          f"1 epoch 추론·저장 {infer_secs / 60:.1f}분 | 검증 짝 대칭화 정확도 " + ", ".join(f"{k} {v[0]:.4f}" for k, v in _res.items())
          + f" | 대리 {sorted(px)} | 남은 시간 {left / 60:.1f}분, 필요 {need / 60:.1f}분 | {elapsed()}", flush=True)
    if not H22_TIMES["epoch1"]["guard"]["go"]:
        model.eval()
        raise H22Stop(f"epoch 경계 멈춤: 남은 시간 {left / 60:.1f}분 < 필요 {need / 60:.1f}분 (1 epoch 산출과 이어 하기 파일 {rp.name}는 남음)"
                      + (" [점검용 h22_force_epoch_stop]" if CFG.get("h22_force_epoch_stop") else ""))
    print("== H22 EPOCH1 DONE ==", elapsed(), flush=True)


"""


def rep(s, old, new, count=1):
    assert s.count(old) == count, (s.count(old), old[:60])
    return s.replace(old, new)


def make(src, dst, extra, WORK=None, r8=True):
    nb = json.load(open(src, encoding="utf-8"))
    cells = []
    for c in nb["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] != "code":
            continue
        if "drive.mount" in s or s.startswith("plt.rcParams.update"):
            continue
        if s.startswith("# Colab 전용 준비"):
            s = rep(s, """NTL_CFG='{"use_lora": false, "ngram_train_weights": [12.0]}'""", "NTL_CFG=" + repr(json.dumps({**BASE, **extra})))
            if WORK:
                s = rep(s, 'NTL_WORK="/content/out",', f'NTL_WORK={WORK!r},')
                s = rep(s, 'os.makedirs("/content/out", exist_ok=True)', f'os.makedirs({WORK!r}, exist_ok=True)')
        elif s.startswith("cv_folds = list("):
            s = rep(s, 'print(f"프롬프트 그룹 KFold BA: {quick_cv(cv_folds):.4f}")', '''# 실행 사본 전용: fold는 Kaggle 커널의 분할(oof_v4.npz의 fold)을 그대로 씁니다. scikit-learn 버전이 달라도 같은 분할이 됩니다.
_z = np.load(os.environ.get("NTL_FOLD_REF", "/content/run/oof_v4.npz"), allow_pickle=True)
assert (_z["y"] == y).all() and (_z["prompt_id"] == groups).all()
_f = np.zeros(len(train), dtype=int)
for _k, (_, _b) in enumerate(cv_folds):
    _f[_b] = _k
print("T1 StratifiedGroupKFold가 Kaggle 커널 분할과 같은가:", bool((_f == _z["fold"]).all()), "| scikit-learn", __import__("sklearn").__version__)
cv_folds = [(np.where(_z["fold"] != k)[0], np.where(_z["fold"] == k)[0]) for k in range(CFG["n_folds"])]''')
            s = rep(s, 'print(f"일반 KFold BA        : {quick_cv(random_folds):.4f}")\n', '')  # 학습과 무관한 TF-IDF 점검 두 번은 뺌
        elif r8 and s.startswith("# v14-H22: 쌍 교차 인코더 정의"):
            s = rep(s, 'H22_TAG = f"s{H22_SEED}"\n', f'H22_TAG = "{TAG}"  # v15-R8: 산출 이름 꼬리표 (H22는 f"s{{H22_SEED}}")\n')
            s = rep(s, 'weights=f"xenc_seed{H22_SEED}.pt"', 'weights=f"xenc_clean_ep2_seed{H22_SEED}.pt", resume=f"xenc_clean_ep2resume_seed{H22_SEED}.pt"')  # v15-R13
            s = rep(s, R13_TRAIN_OLD_HEAD, R13_TRAIN_NEW_HEAD)
            a, b = s.index(R13_TRAIN_NEW_HEAD) + len(R13_TRAIN_NEW_HEAD), s.index(R13_SECS)
            s = s[:a] + "".join(("  " + l if l.strip() else l) for l in s[a:b].splitlines(keepends=True)) + s[b:]  # 고리 몸통을 두 칸 들여씀
            s = rep(s, R13_SECS, R13_EPOCH_TAIL + R13_SECS)
            s = s.rstrip("\n") + "\n" + R8_DEFS
        elif r8 and s.startswith("# v14-H22 실행:"):
            s = rep(s, 'PT["val"] = PT.prompt_canon.map(', R8_T4C + 'PT["val"] = PT.prompt_canon.map(')
            s = rep(s, "# 학습 (가중치 파일이 있으면 건너뜀)\n", R13_EPOCH_END + "# 학습 (가중치 파일이 있으면 건너뜀)\n")  # v15-R13
            s = rep(s, 'print("== H22 TRAIN DONE ==", elapsed(), flush=True)', R8_PX_CALL + 'print("== H22 TRAIN DONE ==", elapsed(), flush=True)')
        c["source"] = s.splitlines(keepends=True)
        cells.append(c)
    assert "== H22 TRAIN DONE ==" in "".join(cells[-1]["source"])
    nb["cells"] = cells
    for c in cells:
        ast.parse("".join(c["source"]))
        c["outputs"], c["execution_count"] = [], None
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    json.dump(nb, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(dst, len(cells), "cells", {**BASE, **extra}, "work", WORK)


def code(path):
    return "\n#CELL\n".join("".join(c["source"]) for c in json.load(open(path, encoding="utf-8"))["cells"] if c["cell_type"] == "code").splitlines()


if __name__ == "__main__":
    if sys.argv[1] == "all":
        for name, extra in RUNS.items():
            make(ROOT / "name_that_llm_v14_H22.ipynb", ROOT / f"out/v15/R13/run/{name}.ipynb", extra)
        # R8 실행 사본 대비 diff: 지운 줄과 더한 줄을 모두 찍고, 지운 줄이 미리 정한 것뿐인지 확인
        pa, pb = "out/v15/R8/run/clean.ipynb", f"out/v15/R13/run/{TAG}.ipynb"
        d = [l for l in difflib.unified_diff(code(ROOT / pa), code(ROOT / pb), pa, pb, lineterm="", n=0)]
        minus = [l[1:] for l in d if l.startswith("-") and not l.startswith("---")]
        plus = [l[1:] for l in d if l.startswith("+") and not l.startswith("+++")]
        print(f"\n== R8 실행 사본 clean.ipynb 대비 diff: 지운 줄 {len(minus)}개, 더한 줄 {len(plus)}개")
        print("\n".join(l[:200] for l in d))
        allowed = ["NTL_CFG=", 'H22_TAG = "clean"', 'weights=f"xenc_clean_seed{H22_SEED}.pt"', "def r8_px_run(xenc, dtok, device):", "돌려주는 값: {이름: 정보}.\"\"\"",
                   'dst = WORK_DIR / f"r8_pxs_{name}.parquet"', "    micro = [np.arange(i, min(i + P, n)) for i in range(0, n, P)]",
                   "    cpath.unlink(missing_ok=True)", "    log_curve()"]  # 뒤 둘은 이어 하기의 else 아래로 옮김
        moved = [l for l in minus if ("  " + l) in plus or l in plus]  # 두 칸 들여써 다시 있거나(고리 몸통) 자리만 옮긴 줄
        other = [l for l in minus if l not in moved]
        bad = [l for l in other if not any(w in l for w in allowed)]
        print(f"== diff 확인: 지운 줄 {len(minus)}개 = 들여쓰기·자리만 바뀐 줄 {len(moved)}개 + 미리 정한 줄 {len(other) - len(bad)}개 + 그 밖 {len(bad)}개 {bad}")
        assert not bad, bad
        cfg8 = json.loads(ast.literal_eval(next(l for l in minus if "NTL_CFG=" in l).split("NTL_CFG=", 1)[1].strip().rstrip(",")))
        cfg13 = json.loads(ast.literal_eval(next(l for l in plus if "NTL_CFG=" in l).split("NTL_CFG=", 1)[1].strip().rstrip(",")))
        dk = {k: (cfg8.get(k), cfg13.get(k)) for k in set(cfg8) | set(cfg13) if cfg8.get(k) != cfg13.get(k)}
        print(f"== NTL_CFG가 R8과 다른 키: {dk}")
        assert dk == {"h22_epochs": (None, 2), "h22_curve_points": (None, 20)}, dk
    else:
        src, dst = sys.argv[1], sys.argv[2]
        extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
        make(src, dst, extra, sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None)
