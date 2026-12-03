"""v15-H2 공용 (P0-a, P0-c): 새 노트북 name_that_llm_v15_H2.ipynb의 셀을 로컬 CPU에서 그대로 exec하기 위한 준비.

- 입력 폴더 out/v15/H2/p0/input/ (심볼릭 링크): 대회 데이터, 고정 풀(data/open-pool, 231,036행), 대리 집합(out/v14/H41/proxy).
  노트북 셀이 NTL_INPUT 아래에서 glob으로 파일을 찾으므로(data/ 아래에는 풀 판이 여럿 있음) 판을 하나만 넣어 둡니다.
- fold: 로컬 sklearn의 StratifiedGroupKFold 분할은 커널과 달라서 커널이 저장한 fold(out/v11/final_kernel_out/ntl_lora_v9_oof.npz 키 fold)로 바꿉니다.
- 셀 14(검증 셀)는 그대로 먼저 실행합니다. LinearSVC에 random_state가 없어 앞에서 몇 번 fit했는지가 뒤 fit의 시드를 정합니다
  (analysis_v8/verify_v8.py와 같은 순서).
- MemoryWatch: analysis_v8/verify_v8.py의 것에 구간 최댓값(fit마다)을 더했습니다. MemAvailable이 2GB 아래면 프로세스를 끝냅니다.
"""
import ast
import glob
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NB = ROOT / "name_that_llm_v15_H2.ipynb"
NB_BASE = ROOT / "name_that_llm_v14_H41.ipynb"
OUT = ROOT / "out/v15/H2"
INPUT = OUT / "p0/input"
POOL_SRC = ROOT / "data/open-pool/ntl_open_pool.parquet"
POOL_MD5 = "10d1c13b5a9f9a8c3c2cf64a1d4508b8"  # 고정 풀(11/18 판, 231,036행). analysis_v11/H9_aug_gemini/h9_pool.py와 같은 값
PROXY_SRC = ROOT / "out/v14/H41/proxy/h41_proxy.parquet"
PROXY_MD5 = "5a71a9e42639fd1796724cf6651f3c60"  # analysis_v14/H41_test_folds/result.md 1장
KERNEL_FOLD = ROOT / "out/v11/final_kernel_out/ntl_lora_v9_oof.npz"
V15_OUT = ROOT / "out/v14/H41/kernel_out"
EST_GB, MARGIN_GB, ABORT_GB = 8.5, 2.5, 2.0
SMOKE = bool(os.environ.get("H2_SMOKE"))  # 코드 경로 점검용: 풀 표본을 라벨당 150개로 줄임 (숫자는 의미 없음, 산출물은 p0_smoke/)
T0 = time.time()


def say(*a):
    print(*a, flush=True)


def mins():
    return f"{(time.time() - T0) / 60:.1f}분"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def cells_of(path=NB):
    nb = json.load(open(path, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"]]


def mem_available_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 2**20
    return float("inf")


class MemoryWatch(threading.Thread):
    """1초마다 RssAnon 최댓값(전체·구간)과 MemAvailable 최솟값을 기록하고, MemAvailable이 ABORT_GB 아래면 프로세스를 끝냅니다."""

    def __init__(self):
        super().__init__(daemon=True)
        self.anon, self.part, self.min_avail = 0.0, 0.0, float("inf")
        self.start()

    def run(self):
        while True:
            for line in open("/proc/self/status"):
                if line.startswith("RssAnon"):
                    v = int(line.split()[1]) / 2**20
                    self.anon, self.part = max(self.anon, v), max(self.part, v)
            avail = mem_available_gb()
            self.min_avail = min(self.min_avail, avail)
            if avail < ABORT_GB:
                print(f"중단: MemAvailable {avail:.1f}GB < {ABORT_GB}GB (이 프로세스 RssAnon {self.anon:.1f}GB)", flush=True)
                os._exit(4)
            time.sleep(1)

    def reset_part(self):
        self.part = 0.0


def check_memory():
    avail = mem_available_gb()
    if SMOKE:
        say(f"SMOKE: 메모리 예상치 확인을 건너뜀 (MemAvailable {avail:.1f}GB)")
        return MemoryWatch()
    if avail < EST_GB + MARGIN_GB:
        say(f"시작하지 않음: 예상 최대 메모리 {EST_GB}GB + 여유 {MARGIN_GB}GB > MemAvailable {avail:.1f}GB")
        sys.exit(3)
    say(f"예상 최대 메모리 {EST_GB}GB, MemAvailable {avail:.1f}GB")
    return MemoryWatch()


def setup_input():
    """입력 폴더를 만들고(심볼릭 링크) NTL_INPUT을 둡니다. 풀·대리 파일이 하나씩이고 md5가 맞는지 확인합니다."""
    for d in ("open-pool", "ntl-h41-proxy"):
        (INPUT / d).mkdir(parents=True, exist_ok=True)
    links = ((INPUT / "name-that-llm", ROOT / "data/name-that-llm"),
             (INPUT / "open-pool/ntl_open_pool.parquet", POOL_SRC),
             (INPUT / "ntl-h41-proxy/h41_proxy.parquet", PROXY_SRC))
    for link, target in links:
        if link.is_symlink():
            assert Path(os.readlink(link)) == target, f"{link}가 {os.readlink(link)}를 가리킴 (기대 {target})"
        else:
            assert not link.exists(), f"{link}가 링크가 아닌 파일로 있음"
            link.symlink_to(target)
    for name, want in (("ntl_open_pool.parquet", POOL_MD5), ("h41_proxy.parquet", PROXY_MD5)):
        hits = sorted(glob.glob(str(INPUT / f"**/{name}"), recursive=True))
        if len(hits) != 1:
            sys.exit(f"멈춤: {INPUT} 아래 {name}이 하나가 아님: {hits}")
        got = md5(hits[0])
        if got != want:
            sys.exit(f"멈춤: {hits[0]} md5 {got} (기대 {want})")
        say(f"입력 {name}: {Path(hits[0]).resolve().relative_to(ROOT)}, md5 {got} 일치")
    os.environ["NTL_INPUT"] = str(INPUT)
    os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
    os.environ["NTL_CFG"] = json.dumps({"ngram_pool_per_label": 150}) if SMOKE else "{}"


def setup_cells(work):
    """셀 8·10·14를 노트북 순서대로 exec하고 fold를 커널 분할로 바꿉니다. 돌려줌: (G, 셀 소스 목록, 커널 fold 배열)."""
    import matplotlib
    matplotlib.use("Agg")
    import numpy as np
    src, base = cells_of(NB), cells_of(NB_BASE)
    for i in (10, 14, 24, 26, 30, 32, 34):
        assert src[i] == base[i], f"셀 {i}가 기준 노트북과 다릅니다."
    kinds = [c["cell_type"] for c in json.load(open(NB, encoding="utf-8"))["cells"]]
    for s, kind in zip(src, kinds):
        if kind == "code":
            ast.parse(s)
    assert src[8].startswith("import gc, glob, json") and src[10].startswith("COMP = locate_competition_dir()")
    assert src[14].startswith("cv_folds = ") and src[16].startswith("FUNCTION_WORDS = set(")
    say(f"노트북 {NB.name} md5 {md5(NB)} | 셀 10·14·24·26·30·32·34는 기준(v14-H41)과 글자 그대로")
    setup_input()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    os.environ["NTL_WORK"] = str(work)
    G = {"__name__": "ntl"}
    for i in (8, 10, 14):
        say(f"-- 셀 {i} 실행 [{mins()}]")
        exec(compile(src[i], f"<cell {i}>", "exec"), G)
    cfg = G["CFG"]
    say("CFG:", {k: cfg[k] for k in ("ngram_pool_per_label", "ngram_pool_balance", "ngram_train_weights", "stylo_alpha", "svc_c",
                                     "ngram_test", "n_folds", "seed")})
    assert cfg["ngram_test"] == "folds" and len(G["test"]) == 3 and (SMOKE or len(G["pool"]) == 231036), (cfg["ngram_test"], len(G["test"]), len(G["pool"]))
    assert G["H41_PROXY_ON"] and G["H41_PROXY"] is not None and len(G["H41_PROXY"]) == 2700
    z = np.load(KERNEL_FOLD)
    assert (z["ids"] == G["train"].id.astype(str).values).all() and (z["y"] == G["y"]).all()
    fold = z["fold"].astype(int)
    same = all((fold[b] == k).all() for k, (_, b) in enumerate(G["cv_folds"]))
    G["cv_folds"] = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(cfg["n_folds"])]
    g = G["train"].prompt_id.values
    assert all(len(set(g[a]) & set(g[b])) == 0 for a, b in G["cv_folds"]), "커널 fold가 프롬프트 단위가 아닙니다."
    say(f"fold: 커널 분할({KERNEL_FOLD.relative_to(ROOT)} 키 fold)로 바꿈. 로컬 StratifiedGroupKFold 분할과 같은가: {same} | "
        f"fold별 행 수 {[len(b) for _, b in G['cv_folds']]}")
    return G, src, fold


def split_cell16(s):
    """셀 16 소스를 세 조각으로: A 정의·벡터화, B fold 5번 + train 전체 fit + 저장, C 풀 행렬 삭제."""
    k1, k2 = "weight_grid = ", "del X_pool, ng_pool, S_pool, w_pool"
    assert s.count(k1) == 1 and s.count(k2) == 1
    i, j = s.index(k1), s.index(k2)
    assert i < j
    return s[:i], s[i:j], s[j:]
