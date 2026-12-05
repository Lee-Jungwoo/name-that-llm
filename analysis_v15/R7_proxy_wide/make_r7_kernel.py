"""재는 일 v15-R7 커널 만들기: B3k 커널(v15 + 8B 넷째 분기 + X 슬롯)을 복사해 대리 계산만 넓힌 대리 행으로 바꿉니다. 제출하지 않는 커널입니다.

바탕: analysis_v15/B3k_kernel/kernel/ntl-v15-b3k.ipynb (읽기만, 끝에서 md5 확인)
바꾸는 것 (design.md 3장). 제출 경로(공개 test 행의 블렌드·게이트·X 슬롯·중심화·Sinkhorn·제출 파일)는 B3k와 같습니다.
  셀 0  머리말 (마크다운)
  셀 8  CFG에 r7_* 키, b3_commit_stop_h 3.3 → 3.9
  셀 10 대리 행 파일을 r7_proxy.parquet(새 행)으로. H41 2,700행과 저장 로짓(r7_h41_saved.npz) 읽기, 도우미 r7_recheck·r7_save·r7_save_logits
  셀 16·18·19·24  분기마다 "H41 행 일부 다시 계산" 한 줄 (n-gram, 4B fold, 4B full, DeBERTa)
  셀 21 (8B)  대리 행 줄이기를 단(tier) 시간 규칙으로, fold마다 다시 계산과 로짓 저장
  셀 31 (X 슬롯 실행)  대리 부분을 표본 둘(A = 새 행, B = H41 + 새 행) × 구성 둘(v15 게이트 뒤, 8B 더하기 게이트 뒤)로
  셀 40 (요약)  대리 test 경로를 표본 둘 × 구성 넷(v15, v15 + X, 8B 더하기만, B3)으로, r7_proxy.npz·r7_report.json, 끝 표시 "== R7 DONE =="

사용: .venv/bin/python -I analysis_v15/R7_proxy_wide/make_r7_kernel.py > analysis_v15/R7_proxy_wide/logs/make_r7_kernel.log
"""
import ast
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SRC = ROOT / "analysis_v15/B3k_kernel/kernel/ntl-v15-b3k.ipynb"
META_SRC = ROOT / "analysis_v15/B3k_kernel/kernel/kernel-metadata.json"
KERNEL = HERE / "kernel/ntl-v15-r7-proxy.ipynb"
META = HERE / "kernel/kernel-metadata.json"
KID = "blkbeansoymilk/ntl-v15-r7-proxy"
PROXY_DS = "blkbeansoymilk/ntl-v15-r7-proxy-data"   # 새 대리 행(공개 데이터 행) + H41 2,700행의 저장 로짓(B3k 커널 출력). 가중치 없음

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


def cut(i, start, end, new):
    """셀 i에서 start로 시작하는 곳부터 end 바로 앞까지를 new로 바꿉니다(start·end는 한 번씩만 나와야 함)."""
    s = get(i)
    assert s.count(start) == 1 and s.count(end) == 1, (i, start[:50], s.count(start), end[:50], s.count(end))
    a, b = s.index(start), s.index(end)
    assert a < b
    put(i, s[:a] + new + s[b:])


assert len(cells) == 42
assert get(0).startswith("> **v15-B3k · 묶음 B3 제출 커널")
assert get(8).startswith("import gc, glob, json")
assert get(10).startswith("COMP = locate_competition_dir()")
assert get(16).startswith("FUNCTION_WORDS = set(")
assert get(18).startswith("import torch")
assert get(19).startswith("holdout_idx = cv_folds[0][1]")
assert get(21).startswith("# v15-B3k: 8B 넷째 분기")
assert get(24).startswith("deb_oof, deb_test = None, None")
assert get(31).startswith("# v15-B3k: X 슬롯 재분배 실행")
assert get(40).startswith("# v15-B3k: 요약")

# ---------------------------------------------------------------- 셀 0
put(0, "> **재는 일 v15-R7 · B3k 커널을 복사해 대리 test 행만 넓힘(H41 2,700행의 저장 로짓 + 새 행). 제출하지 않는 커널** · "
    "대리 표본 A(새 행)·B(H41 + 새 행)에서 v15, v15 + X 슬롯, 8B 더하기만, B3 경로의 1순위를 저장합니다.\n>\n"
    "> 만든 스크립트: `analysis_v15/R7_proxy_wide/make_r7_kernel.py`. 설계: `analysis_v15/R7_proxy_wide/design.md`. "
    "공개 test 행의 제출 경로는 B3k와 같습니다.\n>\n> ---\n>\n" + get(0))

# ---------------------------------------------------------------- 셀 8
sub(8, "    b3_commit_stop_h=3.3,        # 커밋 실행에서만: 이 값을 넘길 것 같으면 남은 대리 계산을 끔 (Kaggle GPU 사용량 묶기)\n",
    "    b3_commit_stop_h=3.9,        # 커밋 실행에서만: 이 값을 넘기면 남은 대리 계산을 끔 (v15-R7: 3.3 → 3.9, 마지막 장치. GPU 승인 4시간)\n")
sub(8, "    b3_proxy_rows=None,          # 8B·X 슬롯 대리 계산에 쓸 대리 행 수 (고르게 고름. None이면 전부)\n",
    "    b3_proxy_rows=None,          # (v15-R7에서는 쓰지 않음. 아래 단(tier) 시간 규칙이 대신함)\n"
    "    # v15-R7 (analysis_v15/R7_proxy_wide/design.md 3.1·5장)\n"
    "    r7_rc_batches=dict(q4=4, q8=6, deb=4), r7_rc_ng_rows=100,  # H41 행 다시 계산: 원래 호출의 배치를 통째로 고르는 개수 (4B 32행, 8B 16행, DeBERTa 32행 배치)\n"
    "    r7_t_fixed4=2003.0, r7_s4=0.0988, r7_s8=0.1632,  # B3k 커밋 실행 측정값: 4B 구간 끝까지의 고정 초, 4B·8B 행당 초(fold 하나)\n"
    "    r7_tail_h=0.3, r7_plan_h=3.6,  # 8B 시작 때 예상 끝이 r7_plan_h를 넘으면 8B 대리 계산과 대리 경로를 단 1 행만으로\n"
    "    r7_force_tier1=False,        # 점검용: 시간과 무관하게 단 1만\n")

# ---------------------------------------------------------------- 셀 10
sub(10, '        _h41_path = find_optional("h41_proxy.parquet")\n',
    '        _h41_path = find_optional("r7_proxy.parquet")  # v15-R7: 커널이 분기 로짓을 계산하는 대리 행 = 새 행 (H41 2,700행은 저장 로짓을 읽음)\n')
R7_HELPERS = '''

# v15-R7: H41 2,700행(저장 로짓을 읽음)과 다시 계산 도우미. 제출 경로에는 쓰지 않습니다. 실패하면 "R7 PROXY FAILED"를 찍습니다.
R7 = dict(recheck={}, recheck_rows={}, notes=[], sets={})
R7_H41, R7_SAVED, R7_RC_ROWS, R7_RC_OUT = None, None, {}, {}
if H41_PROXY is not None:
    try:
        assert "tier" in H41_PROXY.columns and H41_PROXY.id.is_unique, "r7_proxy.parquet에 tier 열이 없거나 id가 겹칩니다."
        _p = find_optional("h41_proxy.parquet")
        assert _p is not None, "h41_proxy.parquet이 입력에 없습니다."
        R7_H41 = pd.read_parquet(_p)
        R7_H41["text"] = R7_H41["text"].fillna("").astype(str)
        _p = find_optional("r7_h41_saved.npz")
        assert _p is not None, "r7_h41_saved.npz가 입력에 없습니다."
        with np.load(_p, allow_pickle=False) as _z:
            R7_SAVED = {k: _z[k] for k in _z.files}
        _n = len(R7_H41)
        assert (R7_SAVED["ids"] == R7_H41.id.astype(str).values).all(), "저장 로짓의 행 순서가 h41_proxy.parquet과 다릅니다."
        assert (R7_SAVED["y"] == R7_H41.model.map(L2I).values).all() and list(R7_SAVED["labels"]) == LABELS
        assert all(R7_SAVED[k].shape == (_n, K) for k in ("ng", "lora_full", "deb", "G3", "G4"))
        assert all(R7_SAVED[k].shape == (CFG["n_folds"], _n, K) for k in ("lora_folds", "b8_folds_s42", "b8_folds_s1042"))
        assert not set(R7_H41.id.astype(str)) & set(H41_PROXY.id.astype(str)), "새 행과 H41 행의 id가 겹칩니다."
        print(f"[R7] 새 행 {len(H41_PROXY):,}개 (단 1 {int((H41_PROXY.tier <= 1).sum()):,}) | H41 {_n:,}행 저장 로짓 {sorted(R7_SAVED)}")
    except Exception as e:  # noqa: BLE001
        R7_H41 = R7_SAVED = None
        R7["notes"].append(f"R7 PROXY FAILED (저장 로짓 읽기): {type(e).__name__}: {str(e)[:200]}")
        print(R7["notes"][-1], flush=True)


def r7_save():
    with open(WORK_DIR / "r7_report.json", "w", encoding="utf-8") as f:
        json.dump(R7, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def r7_recheck(key, fam, saved_fn, pred_fn, len_fn=None, bs=None, n_batches=None):
    """H41 2,700행 가운데 일부를 다시 계산해 저장 로짓 saved_fn()((2700, K))과 비교합니다. 기록만 하고 다른 값에 영향을 주지 않습니다.
    len_fn이 있으면 원래 2,700행 호출과 같은 배치(make_batches(lengths, bs, False))를 n_batches개 통째로 골라 **배치 하나씩 따로** 추론합니다
    (한 번의 추론 호출 = 원래 배치 하나의 행들이라, 같은 행끼리 같은 패딩 길이로 묶입니다. 길이가 같은 지문이 배치 경계에서 자리를 바꾸는 일도 없습니다)."""
    if R7_H41 is None or R7_SAVED is None or H41_PROXY is None:
        return
    try:
        _t = time.time()
        if fam not in R7_RC_ROWS:
            n = len(R7_H41)
            if len_fn is None:
                groups = [np.unique(np.round(np.linspace(0, n - 1, CFG["r7_rc_ng_rows"])).astype(int))]
                info = dict(rows=len(groups[0]))
            else:
                lengths = np.asarray(len_fn(R7_H41.text.values))
                batches = make_batches(lengths, bs, False)
                pick = np.unique(np.round(np.linspace(0, len(batches) - 1, n_batches + 2)[1:-1]).astype(int))
                groups = [np.sort(batches[i]) for i in pick]
                info = dict(rows=int(sum(len(g) for g in groups)), bs=bs, batches=len(batches), picked=pick.tolist(), sizes=[len(g) for g in groups],
                            pad_len=[int(lengths[g].max()) for g in groups])
            R7_RC_ROWS[fam], R7["recheck_rows"][fam] = groups, info
            print(f"[R7] 다시 계산할 H41 행 ({fam}): {info}", flush=True)
        rows = np.concatenate(R7_RC_ROWS[fam])
        out = np.concatenate([np.asarray(pred_fn(R7_H41.text.values[g]), dtype=np.float32) for g in R7_RC_ROWS[fam]])  # 배치 하나씩 따로
        ref = np.asarray(saved_fn())[rows]
        assert out.shape == ref.shape == (len(rows), K), (out.shape, ref.shape)
        d = np.abs(out - ref)
        R7["recheck"][key] = dict(fam=fam, rows=len(rows), maxdiff=float(d.max()), meandiff=float(d.mean()), p99diff=float(np.quantile(d, 0.99)),
                                  top1_diff=int((out.argmax(1) != ref.argmax(1)).sum()), s=time.time() - _t)
        R7_RC_OUT[key] = out
        print(f"[R7] 다시 계산 {key}: {len(rows)}행, 저장 로짓과 최대 차이 {d.max():.2e} (평균 {d.mean():.2e}), 1순위 다른 행 {R7['recheck'][key]['top1_diff']}개 "
              f"({time.time() - _t:.0f}초)", flush=True)
        r7_save()
    except Exception as e:  # noqa: BLE001
        R7["notes"].append(f"R7 RECHECK FAILED ({key}): {type(e).__name__}: {str(e)[:200]}")
        print(R7["notes"][-1], flush=True)


def r7_save_logits():
    """새 행의 분기별 로짓과 다시 계산한 H41 행 로짓을 지금까지 계산된 만큼 저장합니다(뒤 단계가 실패해도 남음)."""
    if H41_PROXY is None:
        return
    try:
        g = globals()
        d = {k: (np.stack(v) if isinstance(v, list) else v) for k, v in H41_PX.items()}
        d.update({f"b8_folds_{tag}": np.stack(v) for tag, v in g.get("B3_PX8", {}).items() if v})
        if "B3_PX_IDX" in g:
            d["b8_rows"] = g["B3_PX_IDX"]
        d.update({f"rc_{k}": v for k, v in R7_RC_OUT.items()})
        d.update({f"rcrows_{k}": np.concatenate(v) for k, v in R7_RC_ROWS.items()})
        np.savez(WORK_DIR / "r7_new_logits.npz", ids=H41_PROXY.id.astype(str).values.astype("U"), y=H41_PROXY.model.map(L2I).values,
                 tier=H41_PROXY.tier.values.astype(int), labels=np.array(LABELS), **d)
    except Exception as e:  # noqa: BLE001
        R7["notes"].append(f"R7 SAVE FAILED (새 행 로짓): {type(e).__name__}: {str(e)[:200]}")
        print(R7["notes"][-1], flush=True)
'''
put(10, get(10).rstrip("\n") + "\n" + R7_HELPERS)

# ---------------------------------------------------------------- 셀 16·18·19·24: 분기마다 다시 계산 한 줄
sub(16, "                                    stylo_raw(H41_PROXY.text) if use_stylo else None))  # v14-H41\n",
    "                                    stylo_raw(H41_PROXY.text) if use_stylo else None))  # v14-H41\n"
    'r7_recheck("ng", "ng", lambda: R7_SAVED["ng"], lambda t: svc_scores(ng_full_svc, vectorizer.transform(pd.Series(t)),\n'
    "                                                                    stylo_raw(pd.Series(t)) if use_stylo else None))  # v15-R7\n")
Q4 = ('lambda t: predict_logits(model, tok, device, t),\n{ind}           lambda t: [len(s) for s in tokenize_all(tok, t)[0]], '
      'CFG["batch_size"] * 2, CFG["r7_rc_batches"]["q4"])  # v15-R7\n')
sub(18, '        h41_proxy("lora_folds", lambda: predict_logits(model, tok, device, H41_PROXY.text.values))  # v14-H41\n',
    '        h41_proxy("lora_folds", lambda: predict_logits(model, tok, device, H41_PROXY.text.values))  # v14-H41\n'
    '        r7_recheck(f"lora_fold{k}", "q4", lambda: R7_SAVED["lora_folds"][k], ' + Q4.format(ind="        "))
sub(19, '    h41_proxy("lora_full", lambda: predict_logits(model, tok, device, H41_PROXY.text.values))  # v14-H41\n',
    '    h41_proxy("lora_full", lambda: predict_logits(model, tok, device, H41_PROXY.text.values))  # v14-H41\n'
    '    r7_recheck("lora_full", "q4", lambda: R7_SAVED["lora_full"], ' + Q4.format(ind="    ")
    + "    r7_save_logits()  # v15-R7\n")
sub(24, '        h41_proxy("deb", lambda: deb_predict(model, dtok, device, H41_PROXY.text.values))  # v14-H41 (deb_test="full" 가중치)\n',
    '        h41_proxy("deb", lambda: deb_predict(model, dtok, device, H41_PROXY.text.values))  # v14-H41 (deb_test="full" 가중치)\n'
    '        r7_recheck("deb", "deb", lambda: R7_SAVED["deb"], lambda t: deb_predict(model, dtok, device, t),\n'
    '                   lambda t: [len(s) for s in deb_tokenize(dtok, t)], CFG["deb_batch_size"] * 4, CFG["r7_rc_batches"]["deb"])  # v15-R7\n'
    "        r7_save_logits()  # v15-R7\n")

# ---------------------------------------------------------------- 셀 21: 8B. 단(tier) 시간 규칙, fold마다 다시 계산
cut(21, 'if B3_PX_ON and CFG["b3_proxy_rows"] and int(CFG["b3_proxy_rows"]) < len(B3_PX_IDX):\n', "B3_PX_N = len(B3_PX_IDX)\n",
    '''if B3_PX_ON:  # v15-R7: 시간 규칙 (design.md 5장). 8B를 시작할 때 예상 끝이 r7_plan_h를 넘으면 8B 대리 계산과 대리 경로를 단 1 행만으로
    try:
        _n, _el = len(H41_PROXY), time.time() - T0
        _rc4 = R7["recheck_rows"].get("q4", {}).get("rows", 0)
        _rc8 = CFG["r7_rc_batches"]["q8"] * CFG["b3_pred_bs"]
        _exp4 = CFG["r7_t_fixed4"] + 6 * (_n + _rc4) * CFG["r7_s4"]       # 이 자리까지의 예상 초 (B3k 측정값으로)
        _proj = (_el + (19 + 10 * (_n + _rc8) * CFG["r7_s8"]) * (_el / _exp4)) / 3600 + CFG["r7_tail_h"]
        _cut = bool(_proj > CFG["r7_plan_h"] or CFG["r7_force_tier1"])
        if _cut:
            B3_PX_IDX = np.where(H41_PROXY.tier.values <= 1)[0]
        R7["time_rule"] = dict(rows_all=_n, elapsed_s=_el, expected_s=_exp4, speed_ratio=_el / _exp4, projected_h=_proj, plan_h=CFG["r7_plan_h"],
                               forced=bool(CFG["r7_force_tier1"]), cut_to_tier1=_cut, rows_used=int(len(B3_PX_IDX)))
        print(f"[R7] 시간 규칙: 경과 {_el / 60:.1f}분 (예상 {_exp4 / 60:.1f}분, 비 {_el / _exp4:.2f}) → 예상 끝 {_proj:.2f}시간 "
              f"{'>' if _proj > CFG['r7_plan_h'] else '≤'} {CFG['r7_plan_h']}시간 → 8B 대리 행 {len(B3_PX_IDX):,}개"
              f"{' (단 1만)' if _cut else ' (전부)'}", flush=True)
    except Exception as e:  # noqa: BLE001
        R7["notes"].append(f"R7 TIME RULE FAILED (전부 계산): {type(e).__name__}: {str(e)[:200]}")
        print(R7["notes"][-1], flush=True)
''')
sub(21, "            rec = dict(seed=tag, fold=k, file=str(p), md5=md5, load_s=load_s, test_rows=len(test), test_s=test_s,\n",
    "            if B3_PX_ON:  # v15-R7: H41 행 일부(원래 배치 통째)를 이 fold 어댑터로 다시 계산해 저장 로짓과 비교, 새 행 로짓 저장\n"
    '                r7_recheck(f"b8_{tag}_fold{k}", "q8", lambda: R7_SAVED[f"b8_folds_{tag}"][k],\n'
    '                           lambda t: predict_logits(model, tok8, device, t, CFG["b3_pred_bs"]),\n'
    '                           lambda t: [len(s) for s in tokenize_all(tok8, t)[0]], CFG["b3_pred_bs"], CFG["r7_rc_batches"]["q8"])\n'
    "                r7_save_logits()\n"
    "            rec = dict(seed=tag, fold=k, file=str(p), md5=md5, load_s=load_s, test_rows=len(test), test_s=test_s,\n")

# ---------------------------------------------------------------- 셀 31: X 슬롯 실행의 대리 부분
X3_PREP = '''# v15-R7 대리 표본 (커밋 실행에서만): A = 새 행, B = H41 2,700행(저장 로짓) + 새 행. 표본마다 블렌드 → 게이트 → 묶음 → X 슬롯 구조(구성 둘)
R7_SETS = {}
if B3_PX_ON and H41_PROXY is not None and R7_SAVED is not None and b3_proxy_room():
    try:
        _ix = B3_PX_IDX
        _tags = [t for t, _ in CFG["b3_seeds"]]
        assert b8_oof is not None and list(B3_PX8) == _tags and all(len(v) == CFG["n_folds"] for v in B3_PX8.values()), (
            f"8B 대리 fold가 모자랍니다: {({t: len(v) for t, v in B3_PX8.items()})}")
        _T = dict(ng=T_NG, lora=T_LORA, deb=T_DEB, b8=T_B8)
        _new = dict(ng=H41_PX["ng"][_ix], lora=np.mean(H41_PX["lora_folds"], axis=0)[_ix], deb=H41_PX["deb"][_ix],
                    b8=np.mean([np.mean(v, axis=0) for v in B3_PX8.values()], axis=0))
        _old = dict(ng=R7_SAVED["ng"], lora=np.mean(R7_SAVED["lora_folds"], axis=0), deb=R7_SAVED["deb"],
                    b8=np.mean([np.mean(R7_SAVED[f"b8_folds_{t}"], axis=0) for t in _tags], axis=0))
        assert all(v.shape == (len(_ix), K) for v in _new.values()) and all(v.shape == (len(R7_H41), K) for v in _old.values())
        _chk = float(np.abs(b3_gate_path(test_lps, weights) - test_lp_gate).max())  # b3_gate_path가 5-1장 셀과 같은 값을 내는지
        assert _chk < 1e-9, f"b3_gate_path와 5-1장 셀의 test 게이트 뒤 값이 다릅니다: 최대 차이 {_chk:.3g}"

        def r7_gates(lg):
            """분기 로짓 → (v15 구성 게이트 뒤 G3, 8B 더하기 구성 게이트 뒤 G4). B3k 커널의 대리 계산과 같은 식."""
            lps4 = {k: log_softmax_np(lg[k], _T[k]) for k in ("ng", "lora", "deb", "b8")}
            return b3_gate_path({k: lps4[k] for k in ("ng", "lora", "deb")}, CFG["blend3"]), b3_gate_path(lps4, weights)

        _g3h, _g4h = r7_gates(_old)  # 저장 로짓으로 계산한 H41 2,700행의 게이트 뒤 값이 B3k 커널이 저장한 값과 같은지
        R7["h41_gate"] = dict(G3_maxdiff=float(np.abs(_g3h - R7_SAVED["G3"]).max()), G4_maxdiff=float(np.abs(_g4h - R7_SAVED["G4"]).max()),
                              G3_top1_diff=int((_g3h.argmax(1) != R7_SAVED["G3"].argmax(1)).sum()),
                              G4_top1_diff=int((_g4h.argmax(1) != R7_SAVED["G4"].argmax(1)).sum()), gate_fn_maxdiff=_chk)
        print(f"[R7] H41 2,700행 게이트 뒤 값 재현 (저장 로짓 → 이 커널의 게이트): {R7['h41_gate']}", flush=True)
        _yn, _yh = H41_PROXY.model.map(L2I).values[_ix], R7_H41.model.map(L2I).values
        _tn, _idn, _idh = H41_PROXY.text.values[_ix].tolist(), H41_PROXY.id.astype(str).values[_ix], R7_H41.id.astype(str).values
        _sets = dict(A=dict(lg=_new, texts=_tn, ids=_idn, y=_yn, part=np.ones(len(_ix), dtype=int)),
                     B=dict(lg={k: np.concatenate([_old[k], _new[k]]) for k in _new}, texts=R7_H41.text.tolist() + _tn,
                            ids=np.concatenate([_idh, _idn]), y=np.concatenate([_yh, _yn]),
                            part=np.concatenate([np.zeros(len(R7_H41), dtype=int), np.ones(len(_ix), dtype=int)])))
        for _nm, _S in _sets.items():
            _t = time.time()
            _S["G3"], _S["G4"] = r7_gates(_S.pop("lg"))
            _S["cl"] = topic_clusters(_S["texts"], CFG["cluster_distance"])
            _cl_s = time.time() - _t
            for _c, _G in (("v15", _S["G3"]), ("b3", _S["G4"])):
                _st, _nA, _pairs, _cap = b3_x_plan(_G, _S["cl"])
                B3_JOBS[f"r7_{_nm}_{_c}"] = dict(texts=_S["texts"], pairs=_pairs, strict=False, st=_st, nA=_nA, capped=_cap, G=_G, cl=_S["cl"])
                print(f"[R7] X 슬롯 표본 {_nm} ({len(_S['texts']):,}행) 구성 {_c}: 묶음 {len(np.unique(_S['cl']))}개 | A {_nA} | "
                      f"X {({n: len(_st[n][0]) for n in NAMES})} | 순서쌍 {len(_pairs):,}개 | 묶음 계산 {_cl_s:.0f}초 | {elapsed()}", flush=True)
            R7_SETS[_nm] = _S
    except Exception as e:  # noqa: BLE001
        R7_SETS = {}
        for _k in [k for k in B3_JOBS if k.startswith("r7_")]:
            B3_JOBS.pop(_k)
        R7["notes"].append(f"R7 PROXY FAILED (표본 준비): {type(e).__name__}: {str(e)[:200]}")
        print(R7["notes"][-1], flush=True)
else:
    print("[R7] 대리 표본: 하지 않음 (채점 재실행이거나 대리 계산이 꺼짐)")
r7_save()

'''
cut(31, "# 대리 행 (커밋 실행에서만): 분기별 대리 로짓 → 블렌드 → 게이트 → X 슬롯 구조\n", "try:\n    if device.type == \"cuda\":\n        torch.cuda.reset_peak_memory_stats()\n",
    X3_PREP)
X3_APPLY = '''for _nm, _S in R7_SETS.items():  # v15-R7: 표본마다 구성 둘에 X 슬롯 적용 (T·β는 B3k 상수)
    try:
        for _c, _g in (("v15", "G3x"), ("b3", "G4x")):
            _job = B3_JOBS[f"r7_{_nm}_{_c}"]
            assert not _job.get("failed"), f"교차 인코더 실패: {_job.get('failed')}"
            _S[_g], _ = b3_x_apply(_job["G"], _job["st"], b3_x_cdict(_job["pairs"], _job["s"]), x_T, CFG["b3_x_beta"])
            _S[f"x_{_c}"] = b3_x_summary(_job["G"], _S[_g], _job["st"], _job["nA"], _job["pairs"], _job["capped"])
            _S[f"pairs_{_c}"], _S[f"s_{_c}"] = _job["pairs"], np.stack(_job["by_seed"])
            print(f"[R7] X 슬롯 적용 표본 {_nm} 구성 {_c}: X {_S[f'x_{_c}']['x_total']}개 / {len(_S['y']):,}행 ({_S[f'x_{_c}']['X']}), "
                  f"1순위가 바뀐 지문 {_S[f'x_{_c}']['changed']}개")
    except Exception as e:  # noqa: BLE001
        _S["failed"] = f"{type(e).__name__}: {str(e)[:200]}"
        R7["notes"].append(f"R7 PROXY FAILED (X 슬롯 적용, 표본 {_nm}): {_S['failed']}")
        print(R7["notes"][-1], flush=True)
'''
cut(31, 'if "proxy" in B3_JOBS and not B3_JOBS["proxy"].get("failed"):\n', 'b3_mark("xslot")\n', X3_APPLY)
sub(31, "test_lp_gate = test_lp   # 게이트 뒤, X 슬롯 전\nB3_JOBS, B3_PXP = {}, None\n", "test_lp_gate = test_lp   # 게이트 뒤, X 슬롯 전\nB3_JOBS, B3_PXP = {}, None  # v15-R7: B3_PXP는 쓰지 않음(None 그대로)\n")

# ---------------------------------------------------------------- 셀 40: 요약의 대리 부분과 끝 표시
X4_PROXY = '''# 2. v15-R7 대리 test 경로 (커밋 실행에서만): 표본 A·B에서 v15, v15 + X 슬롯, 8B 더하기만, B3의 전체 test 경로 1순위
R7_OUT = {}
for _nm, _S in R7_SETS.items():
    if _S.get("failed") or "G3x" not in _S or "G4x" not in _S:
        continue
    try:
        _cl, _y = _S["cl"], _S["y"]
        _preds = dict(v15=b3_final_path(_S["G3"], cl=_cl), v15x=b3_final_path(_S["G3x"], cl=_cl),
                      b3_noX=b3_final_path(_S["G4"], cl=_cl), b3=b3_final_path(_S["G4x"], cl=_cl))
        _ba = {k: float(balanced_accuracy_score(_y, v)) for k, v in _preds.items()}
        R7["sets"][_nm] = dict(rows=int(len(_y)), rows_h41=int((_S["part"] == 0).sum()), rows_new=int((_S["part"] == 1).sum()), ba=_ba,
                               ba_gate={k: float(balanced_accuracy_score(_y, _S[g].argmax(1))) for k, g in (("v15", "G3"), ("v15x", "G3x"), ("b3_noX", "G4"), ("b3", "G4x"))},
                               diff_v15={k: float((v != _preds["v15"]).mean()) for k, v in _preds.items()}, x_v15=_S["x_v15"], x_b3=_S["x_b3"],
                               clusters=int(len(np.unique(_cl))), counts={k: np.bincount(v, minlength=K).tolist() for k, v in _preds.items()})
        _o = dict(ids=np.asarray(_S["ids"]).astype("U"), y=_y, part=_S["part"], clusters=_cl, G3=_S["G3"], G3x=_S["G3x"], G4=_S["G4"], G4x=_S["G4x"])
        for _c in ("v15", "b3"):
            _o[f"pair_i_{_c}"] = np.array([p[0] for p in _S[f"pairs_{_c}"]], dtype=int)
            _o[f"pair_j_{_c}"] = np.array([p[1] for p in _S[f"pairs_{_c}"]], dtype=int)
            _o[f"pair_name_{_c}"] = np.array([p[2] for p in _S[f"pairs_{_c}"]], dtype="U")
            _o[f"s_by_seed_{_c}"] = _S[f"s_{_c}"]
        _o.update({f"pred_{k}": v for k, v in _preds.items()})
        R7_OUT.update({f"{_nm}_{k}": v for k, v in _o.items()})
        print(f"[R7] 대리 test 경로 표본 {_nm} {len(_y):,}행: BA v15 {_ba['v15']:.4f} | v15 + X {_ba['v15x']:.4f} | 8B 더하기만 {_ba['b3_noX']:.4f} | "
              f"B3 {_ba['b3']:.4f} | v15와 1순위 다른 비율 8B만 {R7['sets'][_nm]['diff_v15']['b3_noX']:.4f}, B3 {R7['sets'][_nm]['diff_v15']['b3']:.4f}", flush=True)
    except Exception as e:  # noqa: BLE001
        R7["sets"].pop(_nm, None)
        R7["notes"].append(f"R7 PROXY FAILED (대리 test 경로, 표본 {_nm}): {type(e).__name__}: {str(e)[:200]}")
        print(R7["notes"][-1], flush=True)
if R7_OUT:
    np.savez(WORK_DIR / "r7_proxy.npz", labels=np.array(LABELS), **R7_OUT)
else:
    print("[R7] 대리 test 경로: 없음")
r7_save_logits()
r7_save()

'''
cut(40, "# 2. 대리 test 경로 (커밋 실행에서만): v15 구성과 B3 구성의 전체 test 경로\n", "# 3. 커널 안 OOF 점검 (커밋 실행에서만): 서버 기대값(select_w.py)과 비교\n", X4_PROXY)
sub(40, 'b3_save()\nprint("== B3K DONE ==", flush=True)\n',
    'b3_save()\n'
    '# v15-R7: 끝 표시. 표본 A·B가 모두 있고 R7 알림이 없을 때만 DONE\n'
    'R7["marks"], R7["b8_proxy_s_per_row"], R7["notes_b3"] = B3["marks"], B3.get("b8_proxy_s_per_row"), B3["notes"]\n'
    'R7["ok"] = bool(set(R7["sets"]) == {"A", "B"} and not R7["notes"] and (WORK_DIR / "r7_proxy.npz").exists())\n'
    'r7_save()\n'
    '_rc = {k: round(v["maxdiff"], 6) for k, v in R7["recheck"].items()}\n'
    'print(f"[R7] 다시 계산 최대 차이: {_rc}")\n'
    'print(f"[R7] 알림 {len(R7[\'notes\'])}개 {R7[\'notes\']} | 시간 규칙 {R7.get(\'time_rule\')}")\n'
    'print("== R7 DONE ==" if R7["ok"] else "== R7 INCOMPLETE ==", flush=True)\n')

# ---------------------------------------------------------------- 저장과 확인
for c in cells:
    if c["cell_type"] == "code":
        ast.parse("".join(c["source"]))
        c["outputs"], c["execution_count"] = [], None
text = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
KERNEL.parent.mkdir(parents=True, exist_ok=True)
KERNEL.write_text(text, encoding="utf-8")
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
print("저장:", KERNEL.relative_to(ROOT), md5(KERNEL))
assert SRC.read_bytes() == src_bytes, "B3k 노트북이 바뀌었습니다."
print("B3k 커널 노트북 md5 (바꾸지 않음):", hashlib.md5(src_bytes).hexdigest())

meta = json.load(open(META_SRC, encoding="utf-8"))
meta_src = json.loads(json.dumps(meta))
meta.update(id=KID, title=KID.split("/")[1], code_file=KERNEL.name)
meta["dataset_sources"] = meta["dataset_sources"] + [PROXY_DS]
assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is False and meta["kernel_sources"] == []
own = KID.split("/")[0]
assert all(d.split("/")[0] == own for d in meta["dataset_sources"]), "우리 계정 밖의 dataset 입력이 있습니다."
assert meta["model_sources"] == ["qwen-lm/qwen-3/Transformers/4b-base/1", "qwen-lm/qwen-3/Transformers/8b-base/1"]
META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("메타데이터:", META.relative_to(ROOT))
print(json.dumps(meta, indent=2, ensure_ascii=False))
diff_keys = sorted(k for k in set(meta) | set(meta_src) if meta.get(k) != meta_src.get(k))
print("B3k 커널 메타데이터 대비 바뀐 키:", diff_keys)
assert diff_keys == ["code_file", "dataset_sources", "id", "title"], diff_keys

print("\n== B3k 커널 노트북 대비 셀 diff")
n, changed = 0, []
for i, (a, b) in enumerate(zip(src["cells"], cells)):
    if a["source"] == b["source"]:
        continue
    changed.append((b["cell_type"], i))
    if b["cell_type"] != "code":
        continue
    d = list(difflib.unified_diff("".join(a["source"]).splitlines(), "".join(b["source"]).splitlines(), lineterm="", n=0))
    print(f"-- 셀 {i}")
    print("\n".join(d[2:]))
    n += sum(1 for l in d[2:] if l[:1] in "+-")
print(f"== 바뀐 셀 {changed}, 바뀐 코드 줄 {n}개(+/- 합), 셀 수 {len(src['cells'])} -> {len(cells)}")
assert changed == [("markdown", 0)] + [("code", i) for i in (8, 10, 16, 18, 19, 21, 24, 31, 40)], changed
assert len(cells) == len(src["cells"])
# 제출 경로 셀은 B3k와 같음: 블렌드(26), 게이트(28), X 슬롯 정의(30), 중심화(35), Sinkhorn(37), 제출(39)
for i in (14, 23, 26, 28, 30, 33, 35, 37, 39):
    assert src["cells"][i]["source"] == cells[i]["source"], i
# 셀 31(X 슬롯 실행)에서 test에 적용하는 부분은 그대로: 대리 부분 밖의 줄이 B3k와 같음
a31, b31 = "".join(src["cells"][31]["source"]), get(31)
for part in ("x_clusters = topic_clusters(test.text.tolist(), CFG[\"cluster_distance\"])", "B3[\"xenc\"] = b3_x_score_all(B3_JOBS)",
             "test_lp, _zx = b3_x_apply(test_lp_gate, _job[\"st\"], _c, x_T, CFG[\"b3_x_beta\"])"):
    assert a31.count(part) == 1 and b31.count(part) == 1, part
t0, t1 = a31.index("try:\n    if device.type == \"cuda\":\n        torch.cuda.reset_peak_memory_stats()\n"), a31.index('if "proxy" in B3_JOBS and not B3_JOBS["proxy"].get("failed"):\n')
assert a31[t0:t1] in b31, "셀 31의 test X 슬롯 적용 부분이 바뀌었습니다."
print("제출 경로 셀 14·23·26·28·30·33·35·37·39와 셀 31의 test X 슬롯 적용 부분은 B3k와 같음")
print("make_r7_kernel 끝")
