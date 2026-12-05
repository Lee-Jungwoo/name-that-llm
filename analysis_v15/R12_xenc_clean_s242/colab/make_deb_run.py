"""저장소 노트북(name_that_llm_v14_H22.ipynb) -> Colab용 실행 사본 out/v15/R12/run/clean_s242.ipynb (재는 일 v15-R12, seed 242, 대리 행이 든 짝을 뺌).
(analysis_v15/R8_xenc_clean/colab/make_deb_run.py를 복사해 seed 42 -> 242, 꼬리표 clean -> clean_s242, 저장 위치만 바꿨습니다.
 R8 실행 사본 out/v15/R8/run/clean.ipynb와의 차이는 두 줄(NTL_CFG의 h22_seed, H22_TAG)뿐이고, 원 seed 242 실행 사본 out/v15/R4/run/s242.ipynb(R4, H22 s142 사본과 seed 한 줄만 다름)와의 차이는
 R8이 s42 사본에 더한 네 가지와 같습니다. 끝에서 두 diff를 찍고 줄 수를 확인합니다. T4c·대리 점수 셀의 원문(주석 포함)은 R8 것 그대로입니다.)
  1. 산출 이름: 꼬리표 s242 -> clean_s242, 가중치 xenc_seed242.pt -> xenc_clean_seed242.pt
  2. T4 뒤에 T4c: 대리 6,295행 sha1 목록(r8_cand_sha1.parquet)과 본문이 같은 지문이 든 짝을 빼고 r8_expect.json의 수와 같은지 확인
  3. 끝 표시 앞에 대리 순서쌍 점수(r8_px_<이름>.parquet -> r8_pxs_<이름>.parquet). 정의는 교차 인코더 정의 셀 끝에 더함
  4. NTL_CFG에 r8_expect
drive.mount 셀과 그림 셀만 빼고, fold는 Kaggle 커널의 분할(analysis_v4/oof_v4.npz의 fold)을 그대로 씁니다(T1 줄을 찍음). 이 부분은 R4·H22와 같습니다.
사용: make_deb_run.py all                                                  # out/v15/R12/run/clean_s242.ipynb + diff 출력
      make_deb_run.py <repo nb> <out nb> '<NTL_CFG 추가 JSON>' [<work dir>]   (추가 JSON은 점검용 덮어쓰기 등)"""
import ast, difflib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BASE = {"use_lora": False, "ngram_train_weights": [12.0]}
_E = json.loads((HERE.parent / "r8_expect.json").read_text(encoding="utf-8"))
R8_EXPECT = dict(scope=_E["scope"], scope_rows=_E["scope_rows"], pairs={n: {k: v[k] for k in ("first", "dropped", "kept", "val")} for n, v in _E["pairs"].items()})
TAG = "clean_s242"  # v15-R12: 산출 이름 꼬리표 (R8은 "clean")
RUNS = {TAG: {"h22_seed": 242, "r8_expect": R8_EXPECT}}  # design.md 1·3장 (나머지는 노트북 기본값, v15-R4 s242·v15-R8 clean과 같음)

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


def r8_px_run(xenc, dtok, device):
    """입력 폴더의 r8_px_<이름>.parquet(열 id_i, id_j = 대리 행 id의 순서쌍)마다 머리 넷의 s를 계산해 WORK_DIR/r8_pxs_<이름>.parquet에 씁니다.
    이미 있는 것은 건너뜁니다. 순전파는 (i, j)마다 한 번(h22_score, 학습 뒤 가중치). 돌려주는 값: {이름: 정보}."""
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
        dst = WORK_DIR / f"r8_pxs_{name}.parquet"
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
            s = rep(s, 'weights=f"xenc_seed{H22_SEED}.pt"', 'weights=f"xenc_clean_seed{H22_SEED}.pt"')
            s = s.rstrip("\n") + "\n" + R8_DEFS
        elif r8 and s.startswith("# v14-H22 실행:"):
            s = rep(s, 'PT["val"] = PT.prompt_canon.map(', R8_T4C + 'PT["val"] = PT.prompt_canon.map(')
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
            make(ROOT / "name_that_llm_v14_H22.ipynb", ROOT / f"out/v15/R12/run/{name}.ipynb", extra)

        def udiff(pa, pb):
            d = [l for l in difflib.unified_diff(code(ROOT / pa), code(ROOT / pb), pa, pb, lineterm="", n=0)]
            return d, [l for l in d if l.startswith("-") and not l.startswith("---")], [l for l in d if l.startswith("+") and not l.startswith("+++")]

        # (가) R8 실행 사본 대비: 두 줄뿐 (seed, 꼬리표)
        d, minus, plus = udiff("out/v15/R8/run/clean.ipynb", f"out/v15/R12/run/{TAG}.ipynb")
        print(f"\n== R8 실행 사본 clean.ipynb 대비 diff: 지운 줄 {len(minus)}개, 더한 줄 {len(plus)}개")
        print("\n".join(l[:230] for l in d))
        assert len(minus) == 2 and len(plus) == 2, (len(minus), len(plus))
        assert '"h22_seed": 42' in minus[0] and '"h22_seed": 242' in plus[0] and minus[0].replace('"h22_seed": 42', '"h22_seed": 242')[1:] == plus[0][1:], (minus[0], plus[0])
        assert minus[1][1:].startswith('H22_TAG = "clean"  #') and plus[1][1:] == minus[1][1:].replace('"clean"', f'"{TAG}"', 1), (minus[1], plus[1])
        print("== diff 확인 (가): R8 clean.ipynb와 다른 줄은 2개(NTL_CFG의 h22_seed 42 -> 242, H22_TAG clean -> clean_s242) 뿐")
        # (나) 원 seed 242 실행 사본(R4) 대비: R8이 s42 사본에 더한 네 가지와 같음
        d, minus, plus = udiff("out/v15/R4/run/s242.ipynb", f"out/v15/R12/run/{TAG}.ipynb")
        print(f"\n== R4 실행 사본 s242.ipynb 대비 diff: 지운 줄 {len(minus)}개, 더한 줄 {len(plus)}개")
        print("\n".join(l[:230] for l in d))
        want = len(R8_T4C.splitlines()) + len(R8_DEFS.rstrip("\n").splitlines()) + len(R8_PX_CALL.splitlines()) + 3  # 바뀐 줄 3개(NTL_CFG, H22_TAG, weights)
        assert len(minus) == 3 and len(plus) == want, (len(minus), len(plus), want)
        print(f"== diff 확인 (나): 바뀐 줄 3개(NTL_CFG, H22_TAG, 가중치 이름) + 더한 줄 {want - 3}개(T4c {len(R8_T4C.splitlines())}, 정의 {len(R8_DEFS.rstrip(chr(10)).splitlines())}, 대리 점수 호출 {len(R8_PX_CALL.splitlines())}) 뿐")
    else:
        src, dst = sys.argv[1], sys.argv[2]
        extra = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
        make(src, dst, extra, sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None)
