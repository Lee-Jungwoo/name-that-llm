"""R98 공백 자동 조종 (v22-H11, S8 38회 4.1 R98) — Claude 없이 서버에서 도는 공개 판 실측 감시 + R80 관문 바이트 사본 자동 제출.

한 번 부르면 `tick` 하나: (1) 마지막 실측 뒤 MEASURE_S(1h)가 지났으면 실측 회차, (2) 띄운 사본(inflight)이 있으면 그 상태 보기.
pub_measured_watch.sh가 5분마다 부르고, 상한(리셋 + 3h)이 되면 'AUTOPILOT END'를 쓰고 끝냄.

실측 회차:
  - `kaggle kernels list --competition name-that-llm --sort-by dateRun`에서 PUB_WATCH(ops_check.py) 저자 커널 중 48h 안 실행된 것 →
    GetKernelViewModel(익명 공개 웹 API, 조회만; ops_check._pub_web_fns = v21-H86 web_scores.py session·call)로 현재 판 · best 판 실측.
    한 커널 한 줄씩 out/v22/autopilot/measured.log.
  - 우리 최고 = max(우리 COMPLETE LB, 채점 중(PENDING) 우리 사본 설명의 'public 0.7xx' 원본 실측, EXPECT 표). 실측 ≥ 우리 최고 + 0.001인
    (ref, 판)은 `kaggle kernels pull -m <ref>/<판>` → out/v22/autopilot/<owner>__<slug>_v<판>/ (ipynb · kernel-metadata · diff · meta.json ·
    license 줄) → R80 자동 관문 5개:
      ① V27 계열: %%writefile 모듈 중 kirilltym V27과 바이트 같은 것 ≥ 35개
      ② 입력: competition = name-that-llm만, dataset · model · kernel 출처가 우리 커널이 이미 붙인 것이거나 우리 키로 보이는 공개 것,
         원본 인터넷 꺼짐 · GPU 켜짐
      ③ 노트북 · 셀 파싱(ast) · 우리 빌드의 코드 셀 = 원본 바이트, %%writefile 몸 sha256(끝 줄바꿈 포함) = 원본
      ④ pip 설치가 조용히 실패하지 않음(capture_output + check 없음, 또는 인터넷 꺼진 `!pip install`에 --no-index 없음 → FAIL)
      ⑤ 이미 낸 우리 사본(H8 · H9 · H10 · Avkir · 자동 조종 사본)과 채점 경로가 다름(주석 · 빈 줄 · `if FAST_COMMIT:` 덩어리 빼고 비교)
    모두 PASS이고 이 UTC 날에 자동 제출이 없고 띄운 사본이 없으면(그리고 --dry-run이 아니면) make_h9.py 꼴 바이트 사본
    (metadata.kaggle = H8 5키, kernel-metadata 입력 = 원본 출처) → expq kaggle_kernel push. 하나라도 FAIL이면 기록만.
띄운 사본 보기: Kaggle에 직접 status → COMPLETE면 출력 받기 · submission.parquet 확인 · 다른 판 지움 · expq kaggle_submit
  (s1_decision true, 메시지 'R98 autopilot byte copy of <ref> v<ver> (public <score>)'). 노트북 판이 QUEUED 10분이면 R45″ 스크립트 판을
  같은 셀 바이트로 하나 더 띄움. ERROR/CANCEL은 버림, 12h 안 COMPLETE 없으면 둘 다 지우고 제출 없음.

R98′(v23-H1, 12-15): 감시 대상은 웹 API ListKernels(점수 순 · 날짜 순 각 2쪽)에서 저자 무관으로 고름 — 목록 best ≥ 문턱 · 기억한 kernel id ·
  PUB_WATCH 48h(우선순위) · 상위 근처(≥ 우리 최고 − 0.003) · 48h 안 점수 없음, 한 회차 조회 ≤ 30. 처리 키는 id<kernel id>/<판>.

사용: .venv/bin/python -I tools/workflow/pub_measured_watch.py tick [--dry-run] [--force-measure]
키는 출력하지 않음. 받은 노트북은 실행하지 않음(파싱만).
"""
import argparse
import ast
import datetime as dt
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "workflow"))
import ops_check  # noqa: E402  (PUB_WATCH · _pub_web_fns · pub_viewmodel_scores · _pub_utc_ts)

OUT = ROOT / "out/v22/autopilot"
STATE = OUT / "state.json"
WLOG = OUT / "watch.log"
MLOG = OUT / "measured.log"
KAGGLE = str(ROOT / ".venv/bin/kaggle")
PY = str(ROOT / ".venv/bin/python")
COMP = "name-that-llm"
OWN = "blkbeansoymilk"
S1_DISPATCH = "ctx_e33261833b1a"
MEASURE_S = 3600
HOURS = 48
MARGIN = 0.001
COMP_ID = 170484
LIST_SORTS = ("SCORE_DESCENDING", "DATE_RUN")  # R98′(v23-H1): 웹 목록 쪽
LIST_PAGES = 2
NEAR = 0.003  # 목록 best ≥ 우리 최고 − NEAR면 감시 (상위 근처)
VM_MAX = 30  # 한 회차 판 조회(GetKernelViewModel) 최대 수
V27 = ROOT / "analysis_v21/H41_kirilltym/src/lora-glm-exact-prompt-matching-in-2-18-sets.ipynb"
V27_MIN = 35
H8 = ROOT / "analysis_v22/H8_banany4/kernel_H8"
OUR_COPIES = {  # 이미 낸 우리 사본 (게이트 ⑤) — 자동 조종 사본은 state에서 더함
    "Avkir": ROOT / "analysis_v21/H41_kirilltym/kernel_Avkir/ntl-v21-h41-avkir.ipynb",
    "H8": ROOT / "analysis_v22/H8_banany4/kernel_H8/ntl-v22-h8-banany4.ipynb",
    "H9": ROOT / "analysis_v22/H9_areebbb/kernel_H9/ntl-v22-h9-koz51.ipynb",
    "H10": ROOT / "analysis_v22/H10_banany2/kernel_H10/ntl-v22-h10-banany2.ipynb",
}
# 설명에 'public 0.7xx'가 없는 채점 중 사본의 원본 실측 (59887986 = banany338 V4 사본, 원본 실측 0.738)
EXPECT = {"byte copy of banany338 V4": 0.738}
PULL_MAX_MB = 100
QUEUED_SCRIPT_MIN = 10
INFLIGHT_MAX_H = 12
ORCA = os.path.expanduser("~/.orca/cli/bin/orca")
DONE_MARKER = "Public example only. Three placeholders check the file format."


def now_s():
    return dt.datetime.now().strftime("%F %T")


def say(msg):
    OUT.mkdir(parents=True, exist_ok=True)
    line = f"[{now_s()}] {msg}"
    print(line, flush=True)
    with WLOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def notify(subject, body):
    try:
        p = subprocess.run([ORCA, "orchestration", "send", "--to", f"dispatch:{S1_DISPATCH}", "--type", "status",
                            "--subject", subject[:120], "--body", body[:1500]],
                           capture_output=True, text=True, timeout=60)
        say(f"orca status sent rc={p.returncode}: {subject[:80]}")
    except Exception as e:
        say(f"orca send failed ({type(e).__name__})")


def load_state():
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {"last_measure": 0, "handled": {}, "submit_days": [], "inflight": None, "copies": []}


def save_state(st):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, ensure_ascii=False))
    tmp.replace(STATE)


def kg(args, timeout=120):
    try:
        p = subprocess.run([KAGGLE] + args, capture_output=True, text=True, timeout=timeout, cwd=str(ROOT))
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, f"timeout {timeout}s"


# ---------------- notebook helpers ----------------
def src(c):
    s = c.get("source", "")
    return "".join(s) if isinstance(s, list) else s


def nb_parts(nb):
    files, code = {}, []
    for c in nb.get("cells", []):
        if c.get("cell_type") != "code":
            continue
        s = src(c)
        if s.startswith("%%writefile"):
            head, _, body = s.partition("\n")
            files[head.split()[-1].split("/")[-1]] = body
        else:
            code.append(s)
    return files, code


def norm_path(nb):
    """채점 경로 비교용: 모든 코드 셀, 전체 주석 줄 · 빈 줄 · `if FAST_COMMIT:` 덩어리(맨 왼쪽) 뺌."""
    out = []
    for c in nb.get("cells", []):
        if c.get("cell_type") != "code":
            continue
        skip = False
        for line in src(c).split("\n"):
            if skip:
                if line == "" or line[:1] in (" ", "\t") or line.lstrip().startswith("#"):
                    continue
                skip = False
            if re.match(r"if\s+FAST_COMMIT\s*:", line):
                skip = True
                continue
            st = line.strip()
            if not st or st.startswith("#"):
                continue
            out.append(line.rstrip())
    return "\n".join(out)


# ---------------- measurement ----------------
def our_best():
    rc, txt = kg(["competitions", "submissions", COMP, "--format", "json", "--page-size", "40"], 120)
    if rc != 0:
        return None, f"submissions rc {rc}: {txt.strip().splitlines()[-1:] }"
    try:
        subs = json.loads(txt[txt.index("["):])
    except ValueError:
        return None, "submissions JSON 못 읽음"
    best, why = 0.0, ""
    for s in subs:
        st = s.get("status", "")
        if "COMPLETE" in st and s.get("publicScore"):
            try:
                v = float(s["publicScore"])
            except ValueError:
                continue
            if v > best:
                best, why = v, f"COMPLETE {s['ref']} {v:.3f}"
        elif "PENDING" in st:
            d = s.get("description") or ""
            m = re.search(r"public (0\.7\d\d)", d)
            v = float(m.group(1)) if m else max([x for k, x in EXPECT.items() if k in d] or [0.0])
            if v > best:
                best, why = v, f"PENDING {s['ref']} 원본 실측 {v:.3f}"
    today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    n_today = sum(1 for s in subs if (s.get("date") or "").startswith(today))
    return (best, why, n_today), ""


def watch_refs_cli():
    """옛 감시(R98): kaggle CLI 목록에서 PUB_WATCH 저자 · 48h 안 실행 → [(t, ref, title)]."""
    rc, txt = kg(["kernels", "list", "--competition", COMP, "--sort-by", "dateRun", "--page-size", "100", "--csv"], 120)
    if rc != 0 or "ref," not in txt:
        return None, f"kernels list rc {rc}: {txt.strip()[-120:]}"
    import csv
    import io
    rows = []
    for r in csv.DictReader(io.StringIO(txt[txt.index("ref,"):])):
        ref = (r.get("ref") or "").strip()
        t = ops_check._pub_utc_ts(r.get("lastRunTime") or "")
        if "/" in ref and ref.split("/")[0].lower() in ops_check.PUB_WATCH and t and time.time() - t <= HOURS * 3600:
            rows.append((t, ref, " ".join((r.get("title") or "").split())))
    rows.sort(reverse=True)
    return rows, ""


def web_list():
    """R98′: 웹 API ListKernels(점수 순 1 ~ 2쪽 + 날짜 순 1 ~ 2쪽) → {kernel id: {ref, best, t, title}}, 오류."""
    got = {}
    with tempfile.TemporaryDirectory(prefix="r98_list_") as d:
        try:
            session, call = ops_check._pub_web_fns(d, 20)
            cj, tok = session()
        except Exception as e:
            return None, f"웹 세션 실패 ({type(e).__name__})"
        nerr = 0
        for sort in LIST_SORTS:
            for page in range(1, LIST_PAGES + 1):
                try:
                    r = call(cj, tok, "kernels.KernelsService/ListKernels", {"kernelFilterCriteria": {"search": "", "listRequest": {
                        "competitionId": COMP_ID, "sortBy": sort, "pageSize": 50, "group": "EVERYONE", "page": page}}})
                except Exception:
                    r = None
                ks = (r or {}).get("kernels") if isinstance(r, dict) else None
                if not ks:
                    nerr += 1
                for k in ks or []:
                    try:
                        kid = int(k["id"])
                        ref = k["author"]["userName"] + "/" + k["currentUrlSlug"]
                    except (KeyError, TypeError, ValueError):
                        continue
                    t = ops_check._pub_utc_ts((k.get("lastRunTime") or k.get("scriptVersionDateCreated") or "").replace("T", " "))
                    got[kid] = dict(ref=ref, best=k.get("bestPublicScore"), t=t, title=" ".join((k.get("title") or "").split()))
                time.sleep(1.2)
    if not got:
        return None, f"웹 목록 0개 (빈 쪽 {nerr}/{len(LIST_SORTS) * LIST_PAGES})"
    return got, (f"빈 쪽 {nerr}" if nerr else "")


def watch_refs(st, best, thr):
    """R98′(v23-H1): 감시 = 웹 목록 점수 순 전체에서 고름(저자 무관), kernel id로 기억. PUB_WATCH는 우선순위로만.
    [(우선, t, ref, title, kid, 목록 best)]를 우선순위 순으로 최대 VM_MAX개, 요약 dict, 오류."""
    lst, werr = web_list()
    old, cerr = watch_refs_cli()
    if lst is None and old is None:
        return None, {}, f"웹 목록 {werr}; CLI 목록 {cerr}"
    lst = lst or {}
    mem = st.setdefault("kernels", {})
    now = time.time()
    for kid, k in lst.items():  # 기억한 id의 ref · best를 목록으로 새로 고침 (slug 바뀌어도 따라감)
        m = mem.get(str(kid))
        if m is not None:
            if m.get("ref") != k["ref"]:
                say(f"kernel id {kid}: slug 바뀜 {m.get('ref')} → {k['ref']}")
            m.update(ref=k["ref"], best=k["best"], last_seen=now)
    ref2kid = {k["ref"]: kid for kid, k in lst.items()}
    cand = {}

    def add(pri, t, ref, title, kid, lb, why):
        key = kid if kid is not None else ref
        if key not in cand or cand[key][0] > pri:
            cand[key] = (pri, -(t or 0), ref, title, kid, lb, why)

    for kid, k in lst.items():
        b, t = k["best"], k["t"]
        recent = t is not None and now - t <= HOURS * 3600
        if b is not None and b >= thr - 1e-9:
            add(0, t, k["ref"], k["title"], kid, b, "목록≥문턱")
            mem.setdefault(str(kid), dict(ref=k["ref"], best=b, first=now, last_seen=now, title=k["title"][:80]))
        elif k["ref"].split("/")[0].lower() in ops_check.PUB_WATCH and recent:
            add(2, t, k["ref"], k["title"], kid, b, "PUB_WATCH")
        elif b is not None and b >= best - NEAR - 1e-9:
            add(3, t, k["ref"], k["title"], kid, b, "상위 근처")
        elif b is None and recent:
            add(4, t, k["ref"], k["title"], kid, b, "48h·점수 없음")
    for skid, m in mem.items():  # 기억한 id (목록에서 빠져도)
        add(1, m.get("last_seen"), m["ref"], m.get("title", ""), int(skid), m.get("best"), "기억 id")
    for t, ref, title in old or []:  # 옛 감시(CLI)도 그대로 넣음
        add(2, t, ref, title, ref2kid.get(ref), (lst.get(ref2kid.get(ref)) or {}).get("best"), "PUB_WATCH")
    rows, seen = [], set()
    for r in sorted(cand.values(), key=lambda x: (x[0], x[1])):  # 같은 ref 두 번 조회하지 않음
        if r[2] not in seen:
            seen.add(r[2])
            rows.append(r)
    info = dict(listed=len(lst), cand=len(rows), over_thr=sum(1 for r in rows if r[0] == 0), mem=len(mem),
                by={w: sum(1 for r in rows if r[6] == w) for w in ("목록≥문턱", "기억 id", "PUB_WATCH", "상위 근처", "48h·점수 없음")},
                werr=werr, cerr=cerr, top=sorted(((k["best"], k["ref"]) for k in lst.values() if k["best"] is not None), reverse=True)[:5])
    return [(r[0], -r[1], r[2], r[3], r[4], r[5]) for r in rows[:VM_MAX]], info, ""


def viewmodels(refs):
    res = {}
    with tempfile.TemporaryDirectory(prefix="r98_web_") as d:
        try:
            session, call = ops_check._pub_web_fns(d, 20)
            cj, tok = session()
        except Exception as e:
            return None, f"웹 세션 실패 ({type(e).__name__})"
        for ref in refs:
            u, s = ref.split("/", 1)
            try:
                vm = call(cj, tok, "kernels.LegacyKernelsService/GetKernelViewModel", {"authorUserName": u, "kernelSlug": s})
            except Exception as e:
                res[ref] = {"err": type(e).__name__}
                continue
            if not isinstance(vm, dict) or "kernel" not in vm:
                res[ref] = {"err": "응답 없음/꼴 다름"}
                continue
            r = ops_check.pub_viewmodel_scores(vm)
            k = vm.get("kernel") or {}
            r["license"] = next((str(v) for kk, v in k.items() if "licen" in kk.lower() and v), None)
            r["kid"] = k.get("id")
            res[ref] = r
            time.sleep(1.5)
    return res, ""


# ---------------- gates ----------------
KNOWN_SRC = None


def known_sources():
    global KNOWN_SRC
    if KNOWN_SRC is None:
        KNOWN_SRC = set()
        for p in list(ROOT.glob("analysis_v2[0-9]/*/kernel_*/kernel-metadata.json")) + list(OUT.glob("*/kernel*/kernel-metadata.json")):
            try:
                m = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            for k in ("dataset_sources", "model_sources", "kernel_sources"):
                KNOWN_SRC.update((k, x) for x in m.get(k) or [])
    return KNOWN_SRC


def visible(kind, ref):
    with tempfile.TemporaryDirectory(prefix="r98_src_") as d:
        if kind == "dataset_sources":
            rc, _ = kg(["datasets", "files", ref, "--page-size", "1"], 60)
        elif kind == "model_sources":
            rc, _ = kg(["models", "instances", "versions", "files", ref, "--page-size", "1"], 60)
        else:
            rc, _ = kg(["kernels", "pull", ref, "-p", d], 90)
    return rc == 0


def gates(nb, meta, built_text, submitted):
    g = {}
    files, _ = nb_parts(nb)
    v27f, _ = nb_parts(json.loads(V27.read_text()))
    same = sorted(n for n in files if n in v27f and files[n] == v27f[n])
    g["1_v27"] = (len(same) >= V27_MIN, f"V27 바이트 같은 모듈 {len(same)}/{len(files)} (문턱 {V27_MIN})")
    # ②
    bad = []
    if sorted(meta.get("competition_sources") or []) != [COMP]:
        bad.append(f"competition_sources {meta.get('competition_sources')}")
    newv = []
    for k in ("dataset_sources", "model_sources", "kernel_sources"):
        for x in meta.get(k) or []:
            if (k, x) in known_sources():
                continue
            if visible(k, x):
                newv.append(x)
            else:
                bad.append(f"{k[:-8]} {x} 안 보임(private?)")
    # 판 설정은 pull -m의 kernel-metadata로 봄 (노트북 안 metadata.kaggle은 옛 값일 수 있음: V51은 GPU 꺼짐 · 인터넷 켜짐으로 적혀 있음)
    if meta.get("enable_internet") is not False:
        bad.append(f"원본 enable_internet {meta.get('enable_internet')}")
    if meta.get("enable_gpu") is not True or meta.get("enable_tpu"):
        bad.append(f"원본 GPU {meta.get('enable_gpu')} TPU {meta.get('enable_tpu')}")
    nsrc = sum(len(meta.get(k) or []) for k in ("dataset_sources", "model_sources", "kernel_sources"))
    g["2_inputs"] = (not bad, f"출처 {nsrc}개, 새로 보인 공개 {len(newv)}{(' ' + str(newv[:4])) if newv else ''}"
                     + (f"; FAIL {bad[:4]}" if bad else ""))
    # ③
    why = []
    try:
        built = json.loads(built_text)
        bf, _ = nb_parts(built)
        if [src(c) for c in built["cells"] if c["cell_type"] == "code"] != [src(c) for c in nb["cells"] if c["cell_type"] == "code"]:
            why.append("코드 셀 바이트 다름")
        sh = lambda s: hashlib.sha256(s.encode()).hexdigest()
        if {n: sh(b) for n, b in bf.items()} != {n: sh(b) for n, b in files.items()}:
            why.append("%%writefile sha 다름")
        npy = 0
        for c in built["cells"]:
            if c["cell_type"] != "code":
                continue
            s = src(c)
            if s.startswith("%%writefile"):
                if s.split("\n", 1)[0].endswith(".py"):
                    ast.parse(s.split("\n", 1)[1] if "\n" in s else "")
                    npy += 1
                continue
            ast.parse("\n".join(l for l in s.split("\n") if not l.lstrip().startswith(("!", "%"))))
            npy += 1
    except SyntaxError as e:
        why.append(f"파싱 실패: {e.msg} line {e.lineno}")
        npy = -1
    except Exception as e:
        why.append(f"빌드 못 읽음 {type(e).__name__}")
        npy = -1
    g["3_parse"] = (not why, f"python 셀 {npy} 파싱, writefile {len(files)}개 sha = 원본" if not why else "; ".join(why))
    # ④
    pipbad, npip = [], 0
    for c in nb.get("cells", []):
        if c.get("cell_type") != "code":
            continue
        s = src(c)
        if not re.search(r"pip['\"]?\s*,?\s*['\"]?install|pip install", s):
            continue
        npip += 1
        for m in re.finditer(r"subprocess\.(run|call|Popen)\((.*?)\)\s*$", s, re.S | re.M):
            body = m.group(2)
            if "pip" in body and "capture_output" in body and "check=True" not in body:
                pipbad.append("subprocess pip capture_output, check 없음")
        for line in s.split("\n"):
            if re.match(r"\s*[!%]\s*pip\s+install", line) and "--no-index" not in line and "/kaggle/input" not in line:
                pipbad.append(f"인터넷 꺼진 `{line.strip()[:50]}`")
        if "capture_output" in s and "check=True" not in s and "returncode" not in s:
            pipbad.append("pip 셀 capture_output, check/returncode 없음")
    g["4_pip"] = (not pipbad, f"pip 셀 {npip}개" + (f"; FAIL {sorted(set(pipbad))[:3]}" if pipbad else " 문제 없음"))
    # ⑤
    me = norm_path(nb)
    hits = [k for k, p in submitted.items() if p.exists() and norm_path(json.loads(p.read_text())) == me]
    g["5_path"] = (not hits, "이미 낸 사본과 다름 (" + ", ".join(submitted) + ")" if not hits else f"채점 경로 같음: {hits}")
    return g


# ---------------- pull · diff · build ----------------
def slug_of(ref, ver):
    o, s = ref.split("/", 1)
    s = re.sub("^name-?that-?llm-?", "", s.lower())
    return f"ntl-r98-{re.sub('[^a-z0-9]', '', o.lower())[:10]}-{re.sub('[^a-z0-9]', '', s.lower())[:12]}-v{ver}"


def pull(ref, ver, d):
    raw = d / "pull"
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)
    rc, txt = kg(["kernels", "pull", "-m", f"{ref}/{ver}", "-p", str(raw)], 180)
    if rc != 0:
        return None, f"pull rc {rc}: {txt.strip()[-120:]}"
    size = sum(p.stat().st_size for p in raw.rglob("*") if p.is_file())
    if size > PULL_MAX_MB * 2 ** 20:
        shutil.rmtree(raw)
        return None, f"pull {size / 2 ** 20:.0f}MB > {PULL_MAX_MB}MB (지움)"
    meta = json.loads((raw / "kernel-metadata.json").read_text())
    code = raw / meta.get("code_file", "")
    if not code.is_file() or not code.name.endswith(".ipynb"):
        return None, f"노트북 아님 ({meta.get('kernel_type')}, {code.name})"
    return (meta, code), ""


def last_copy(st):
    cands = [(p.stat().st_mtime, p) for p in OUR_COPIES.values() if p.exists()]
    cands += [(c.get("t", 0), ROOT / c["ipynb"]) for c in st.get("copies", []) if (ROOT / c["ipynb"]).exists()]
    return max(cands)[1]


def write_diff(nb, base_nb, base_name, path):
    tf, tc = nb_parts(nb)
    bf, bc = nb_parts(base_nb)
    cnt = lambda d, ch: sum(l.startswith(ch) and not l.startswith(ch * 3) for l in d)
    lines, summ = [], []
    chg = sorted(n for n in tf if n in bf and tf[n] != bf[n])
    new = sorted(n for n in tf if n not in bf)
    gone = sorted(n for n in bf if n not in tf)
    for n in chg + new + gone:
        d = list(difflib.unified_diff(bf.get(n, "").split("\n"), tf.get(n, "").split("\n"), f"{base_name}/{n}", f"cand/{n}", lineterm="", n=1))
        summ.append(f"{n} +{cnt(d, '+')} -{cnt(d, '-')}")
        lines += [f"### module {n}"] + d
    d = list(difflib.unified_diff("\n".join(bc).split("\n"), "\n".join(tc).split("\n"), f"{base_name}/code", "cand/code", lineterm="", n=1))
    lines += ["### non-writefile code"] + d
    path.write_text("\n".join(lines) + "\n")
    return (f"vs {base_name}: modules same {sum(1 for n in tf if n in bf and tf[n] == bf[n])}, changed {len(chg)}, new {len(new)}, "
            f"gone {len(gone)}; non-writefile +{cnt(d, '+')} -{cnt(d, '-')}; " + ", ".join(summ[:8]))


def build(nb, meta, d, slug):
    h8nb = json.loads((H8 / "ntl-v22-h8-banany4.ipynb").read_text())
    nb2 = json.loads(json.dumps(nb))
    nb2.setdefault("metadata", {})["kaggle"] = h8nb["metadata"]["kaggle"]
    text = json.dumps(nb2, ensure_ascii=False, indent=1) + "\n"
    kd = d / "kernel"
    kd.mkdir(parents=True, exist_ok=True)
    (kd / f"{slug}.ipynb").write_text(text, encoding="utf-8")
    m = json.loads((H8 / "kernel-metadata.json").read_text())
    m.update(id=f"{OWN}/{slug}", title=slug, code_file=f"{slug}.ipynb", is_private=True, enable_internet=False, enable_gpu=True)
    for k in ("dataset_sources", "model_sources", "kernel_sources", "competition_sources"):
        m[k] = list(meta.get(k) or [])
    (kd / "kernel-metadata.json").write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n")
    return text, kd


def build_script(d, slug):
    """R45″ (make_h10s.py 꼴): 같은 코드 셀 바이트를 스크립트 커널로. 셸 매직(!, %)이 있으면 None."""
    kd = d / "kernel"
    nbt = (kd / f"{slug}.ipynb").read_bytes()
    cells = [src(c) for c in json.loads(nbt)["cells"] if c["cell_type"] == "code"]
    for s in cells:
        body = s.split("\n", 1)[1] if s.startswith("%%writefile") else s
        if not s.startswith("%%writefile") and any(l.lstrip().startswith(("!", "%")) for l in body.split("\n")):
            return None
    nsha = hashlib.sha256(nbt).hexdigest()
    sslug = slug[:48] + "s"
    runner = f'''# R98 autopilot (script form, R45''): code cells of {slug}.ipynb (sha256 {nsha}) run in order.
import json, os, sys, traceback
CELLS = json.loads({json.dumps(json.dumps(cells, ensure_ascii=True))})
os.chdir("/kaggle/working") if os.path.isdir("/kaggle/working") else None
G = {{"__name__": "__main__", "__builtins__": __builtins__, "display": print}}
for i, src in enumerate(CELLS):
    head, _, body = src.partition("\\n")
    if head.startswith("%%writefile"):
        name = head.split()[-1]
        with open(name, "w", encoding="utf-8") as fh:
            fh.write(body)
        print(f"Writing {{name}}", flush=True)
        continue
    exec(compile(src, f"<cell {{i}}>", "exec"), G)
    sys.stdout.flush()
'''
    ns = {}
    exec(runner.split("os.chdir")[0], ns)
    assert ns["CELLS"] == cells
    sd = d / "kernel_s"
    sd.mkdir(exist_ok=True)
    (sd / f"{sslug}.py").write_text(runner, encoding="utf-8")
    m = json.loads((kd / "kernel-metadata.json").read_text())
    m.update(id=f"{OWN}/{sslug}", title=sslug, code_file=f"{sslug}.py", kernel_type="script")
    (sd / "kernel-metadata.json").write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n")
    return sd, sslug


def expq_submit(req, path):
    path.write_text(json.dumps(req, indent=2, ensure_ascii=False) + "\n")
    try:
        p = subprocess.run([PY, "tools/exp_queue/expq.py", "submit", "--file", str(path.relative_to(ROOT))],
                           capture_output=True, text=True, timeout=180, cwd=str(ROOT))
        return p.returncode, ((p.stdout or "") + (p.stderr or "")).strip()[-300:]
    except subprocess.TimeoutExpired:
        return 124, "expq submit timeout"


def kernel_req(d, kd, slug, ref, ver, score, tag=""):
    rel = lambda p: str(p.relative_to(ROOT))
    dl = d / f"kernel_out{tag}"
    code = (kd / json.loads((kd / "kernel-metadata.json").read_text())["code_file"]).read_text()
    req = dict(requester_name="S1", requester_dispatch=S1_DISPATCH, kind="kaggle_kernel",
               title=f"[R98 자동 조종{tag and ' R45″ 스크립트 판'}] {ref} v{ver}(공개 실측 {score:.3f}) 셀 바이트 사본, R80 관문 5 PASS. FAST_COMMIT 짧은 경로, T4",
               job_id=f"r98_{slug.replace('-', '_')}{tag}"[:80], kernel_dir=rel(kd), download_dir=rel(dl),
               outputs=[rel(dl / "submission.parquet")], fail_marker="Traceback (most recent call last)", timeout_h=0.5)
    if DONE_MARKER in code:
        req["done_marker"] = DONE_MARKER
    return expq_submit(req, d / f"req_kernel{tag}.json")


# ---------------- tick ----------------
def measure(st, dry):
    ob, err = our_best()
    if err:
        say(f"우리 최고 못 읽음: {err} → 이번 회차 건너뜀")
        return
    best, why, n_today = ob
    thr = round(best + MARGIN, 4)
    rows, info, err = watch_refs(st, best, thr)
    if err:
        say(f"공개 목록 못 읽음: {err}")
        return
    st["last_measure"] = time.time()
    say(f"감시 목록: 웹 {info['listed']}개(점수·날짜 순 {LIST_PAGES}쪽씩) · 후보 {info['cand']} → 조회 {len(rows)} · "
        f"고른 이유 {info['by']} · 기억 id {info['mem']} · 목록 최고 {info['top'][:3]}"
        + (f" · 웹 {info['werr']}" if info['werr'] else "") + (f" · CLI {info['cerr']}" if info['cerr'] else ""))
    if not rows:
        say(f"실측 회차: 감시 0 · 우리 최고 {best:.3f} ({why})")
        return
    res, err = viewmodels([r[2] for r in rows])
    if err:
        say(f"실측 조회 실패: {err}")
        return
    hits = []
    with MLOG.open("a", encoding="utf-8") as f:
        for pri, t, ref, title, kid, lb in rows:
            r = res.get(ref) or {"err": "결과 없음"}
            if r.get("err"):
                f.write(f"{now_s()}\t{ref}\tERR {r['err']}\n")
                continue
            kid = kid or r.get("kid")
            if kid and str(kid) in st.get("kernels", {}):
                st["kernels"][str(kid)]["ref"] = ref
            cur, b = r.get("cur"), r.get("best")
            cs = "cur ?" if not cur else f"cur v{cur[0]} " + (f"{cur[1]:.3f}" if cur[1] is not None else ("채점 중" if cur[2] else "제출 없음"))
            bs = "best ?" if not b or b[1] is None else f"best v{b[0]} {b[1]:.3f}"
            ts = f"{dt.datetime.fromtimestamp(t, dt.timezone.utc):%m-%d %H:%M}Z" if t else "?"
            f.write(f"{now_s()}\t{ref}\t{cs}\t{bs}\tour_best {best:.3f}\tthr {thr:.3f}\tlic {r.get('license')}\t"
                    f"run {ts}\tid {kid}\tpri {pri}\t{title[:60]}\n")
            for pv in (b, cur):
                if pv and pv[0] and pv[1] is not None and pv[1] >= thr - 1e-9 and (ref, pv[0]) not in [(h[0], h[1]) for h in hits]:
                    hits.append((ref, pv[0], pv[1], r.get("license"), kid, pri))
                    if kid:  # 문턱을 넘은 판의 커널은 id로 기억
                        st.setdefault("kernels", {}).setdefault(str(kid), dict(ref=ref, best=pv[1], first=time.time(),
                                                                              last_seen=time.time(), title=title[:80]))
    say(f"실측 회차: {len(rows)}개 커널 · 우리 최고 {best:.3f} ({why}) · 문턱 {thr:.3f} · 걸린 판 {len(hits)}"
        + (": " + ", ".join(f"{h[0]} v{h[1]} {h[2]:.3f}" for h in hits) if hits else "") + f" · 오늘(UTC) 우리 제출 {n_today}")
    # 받기 순서: 실측 높은 것부터, 같으면 PUB_WATCH(우선 2) 먼저
    for ref, ver, score, lic, kid, pri in sorted(hits, key=lambda h: (-h[2], h[5] != 2)):
        key = f"id{kid}/{ver}" if kid else f"{ref}/{ver}"
        if key in st["handled"] or f"{ref}/{ver}" in st["handled"]:
            continue
        handle(st, ref, ver, score, lic, dry, key)


def handle(st, ref, ver, score, lic, dry, key=None):
    key = key or f"{ref}/{ver}"
    d = OUT / f"{ref.replace('/', '__')}_v{ver}"
    d.mkdir(parents=True, exist_ok=True)
    got, err = pull(ref, ver, d)
    if err:
        n = st.setdefault("pull_tries", {}).get(key, 0) + 1
        st["pull_tries"][key] = n
        say(f"{key} 받기 실패 ({n}/3): {err}")
        if n >= 3:  # 세 번 실패면 이 판은 끝(기록만); 그 전엔 다음 회차에 다시
            st["handled"][key] = {"t": time.time(), "score": score, "result": f"pull 3번 실패: {err}"}
        return
    meta, code = got
    raw = code.read_bytes()
    nb = json.loads(raw)
    (d / f"{code.stem}.ipynb").write_bytes(raw)
    slug = slug_of(ref, ver)
    text, kd = build(nb, meta, d, slug)
    base = last_copy(st)
    dsum = write_diff(nb, json.loads(base.read_text()), base.stem, d / f"diff_vs_{base.stem}.diff")
    v27sum = write_diff(nb, json.loads(V27.read_text()), "V27", d / "diff_vs_V27.diff")
    licl = [l.strip()[:160] for c in nb.get("cells", []) for l in src(c).split("\n") if re.search(r"licen[cs]e|apache|\bmit\b", l, re.I)][:5]
    (d / "license.txt").write_text(f"viewmodel license: {lic}\nnotebook mentions:\n" + "\n".join(licl) + "\n")
    submitted = dict(OUR_COPIES)
    submitted.update({c["slug"]: ROOT / c["ipynb"] for c in st.get("copies", []) if c.get("submitted")})
    g = gates(nb, meta, text, submitted)
    ok = all(v[0] for v in g.values())
    gl = " | ".join(f"{k} {'PASS' if v[0] else 'FAIL'}: {v[1]}" for k, v in g.items())
    m = dict(ref=ref, ver=ver, score=score, license=lic, pulled_sha256=hashlib.sha256(raw).hexdigest(),
             built_sha256=hashlib.sha256(text.encode()).hexdigest(), slug=slug, diff_last=dsum, diff_v27=v27sum,
             gates={k: [v[0], v[1]] for k, v in g.items()}, all_pass=ok, t=now_s(), dry=dry)
    (d / "meta.json").write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n")
    say(f"{key} 실측 {score:.3f} → {d.relative_to(ROOT)} · {dsum[:160]} · 관문 {'ALL PASS' if ok else 'FAIL'}: {gl}")
    rec = {"t": time.time(), "score": score, "dir": str(d.relative_to(ROOT)), "all_pass": ok, "result": "gates fail, 기록만"}
    if ok:
        today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        if dry:
            rec["result"] = "dry-run, push 안 함"
            say(f"{key} 관문 ALL PASS — dry-run이라 push · 제출 안 함 (실제 회차가 다시 봄)")
            return
        if st.get("inflight"):
            rec["result"] = f"띄운 사본 있음({st['inflight']['slug']}) → 다음 회차"
            say(f"{key} ALL PASS, 그러나 {rec['result']}")
            return
        if today in st["submit_days"]:
            rec["result"] = f"UTC {today} 자동 제출 칸 씀 → 다음 UTC 날"
            say(f"{key} ALL PASS, 그러나 {rec['result']}")
            return
        rc, out = kernel_req(d, kd, slug, ref, ver, score)
        say(f"{key} push 요청 expq rc={rc}: {out[-200:]}")
        if rc != 0:
            rec["result"] = f"expq kernel 요청 실패 rc {rc}"
        else:
            st["inflight"] = dict(key=key, ref=ref, ver=ver, score=score, slug=slug, dir=str(d.relative_to(ROOT)), t=time.time(),
                                  queued_since=None, script=None, alive=[f"{OWN}/{slug}"])
            st.setdefault("copies", []).append(dict(slug=slug, ipynb=str((kd / f"{slug}.ipynb").relative_to(ROOT)), t=time.time(), submitted=False))
            rec["result"] = "push 함"
            notify(f"R98 자동 조종: {ref} v{ver} 실측 {score:.3f} 사본 push", f"관문 ALL PASS. {gl[:900]} · dir {d.relative_to(ROOT)}")
    st["handled"][key] = rec


def kstatus(k):
    rc, txt = kg(["kernels", "status", k], 120)
    return (txt.strip().splitlines() or [""])[-1]


def track(st):
    inf = st["inflight"]
    d = ROOT / inf["dir"]
    for k in list(inf["alive"]):
        s = kstatus(k)
        say(f"inflight {k}: {s[-120:]}")
        if "COMPLETE" in s:
            n = "s" if k.endswith(f"/{inf.get('script')}") else "n"
            out = d / f"kernel_out_watch_{n}"
            shutil.rmtree(out, ignore_errors=True)
            out.mkdir(parents=True)
            kg(["kernels", "output", k, "-p", str(out)], 1800)
            sub = out / "submission.parquet"
            try:
                p = subprocess.run([PY, "-I", "-c", f"import pandas as pd;print(len(pd.read_parquet({str(sub)!r})))"],
                                   capture_output=True, text=True, timeout=120)
                rows = int(p.stdout.strip())
            except Exception:
                rows = None
            if rows is None:
                say(f"{k} COMPLETE인데 submission.parquet 없음 → 버림")
                inf["alive"].remove(k)
                continue
            for o in inf["alive"]:
                if o != k and "COMPLETE" not in kstatus(o):
                    rc, txt = kg(["kernels", "delete", "-y", o], 120)
                    say(f"다른 판 지움 {o} rc={rc}")
            today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
            if today in st["submit_days"]:
                say(f"{k} COMPLETE, 그러나 UTC {today} 자동 제출 칸 이미 씀 → 제출 안 함(기록만)")
                inf["alive"] = []
                break
            req = dict(requester_name="S1", requester_dispatch=S1_DISPATCH, kind="kaggle_submit",
                       title=f"R98 자동 조종 제출: {k} v1 = {inf['ref']} v{inf['ver']} 셀 바이트 사본 (공개 실측 {inf['score']:.3f}), R80 관문 5 PASS",
                       job_id=f"r98_{inf['slug'].replace('-', '_')}_submit"[:80], s1_decision=True, competition=COMP, kernel=k,
                       kernel_version=1, file="submission.parquet",
                       message=f"R98 autopilot byte copy of {inf['ref']} v{inf['ver']} (public {inf['score']:.3f})")
            rc, outx = expq_submit(req, d / "req_submit.json")
            say(f"{k} COMPLETE rows {rows} → expq submit rc={rc}: {outx[-200:]}")
            if rc == 0:
                st["submit_days"].append(today)
                for c in st.get("copies", []):
                    if c["slug"] == inf["slug"]:
                        c["submitted"] = True
                notify(f"R98 자동 조종 제출: {inf['ref']} v{inf['ver']} ({inf['score']:.3f})", f"{k} COMPLETE rows {rows}, expq submit: {outx[-300:]}")
            inf["alive"] = []
            break
        if "ERROR" in s or "CANCEL" in s:
            say(f"{k} 버림 ({s[-80:]})")
            inf["alive"].remove(k)
        elif "QUEUED" in s and not k.endswith("s") and inf.get("script") is None:
            inf["queued_since"] = inf.get("queued_since") or time.time()
            if time.time() - inf["queued_since"] >= QUEUED_SCRIPT_MIN * 60:
                r = build_script(d, inf["slug"])
                if r is None:
                    inf["script"] = "none"
                    say("R45″ 스크립트 판 못 만듦(셸 매직) → 노트북만 기다림")
                else:
                    sd, sslug = r
                    rc, out = kernel_req(d, sd, sslug, inf["ref"], inf["ver"], inf["score"], tag="_s")
                    say(f"노트북 QUEUED {QUEUED_SCRIPT_MIN}분 → R45″ 스크립트 판 {sslug} expq rc={rc}: {out[-150:]}")
                    inf["script"] = sslug
                    if rc == 0:
                        inf["alive"].append(f"{OWN}/{sslug}")
    if inf["alive"] and time.time() - inf["t"] > INFLIGHT_MAX_H * 3600:
        for k in inf["alive"]:
            kg(["kernels", "delete", "-y", k], 120)
        say(f"inflight {INFLIGHT_MAX_H}h 안 COMPLETE 없음 → {inf['alive']} 지움, 제출 없음")
        inf["alive"] = []
    if not inf["alive"]:
        st.setdefault("done", []).append(inf)
        st["inflight"] = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tick"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force-measure", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    st = load_state()
    if st.get("inflight") and not a.dry_run:
        track(st)
        save_state(st)
    if a.dry_run:  # 기록(watch.log · measured.log · 판 폴더)만, state는 안 바꿈 → 실제 첫 회차가 곧바로 실측
        say("DRY-RUN 회차 (push · 제출 0, state 안 씀)")
        measure(st, True)
        return
    if a.force_measure or time.time() - st.get("last_measure", 0) >= MEASURE_S - 60:
        measure(st, False)
    save_state(st)


if __name__ == "__main__":
    main()
