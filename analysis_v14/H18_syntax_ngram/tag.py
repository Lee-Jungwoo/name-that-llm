"""실험 14-H18 태깅 (design.md 3.1·3.3절, 6.3절 R7 (i)~(iii)). venv out/v14/H18/venv_spacy의 python으로 실행합니다(표준 라이브러리 + spaCy).

입력: 공유 .venv 쪽 h18_fit.py가 만든 jsonl.gz (줄마다 {"k": 행 키, "t": 지문}).
출력: jsonl.gz (줄마다 {"k": 행 키, "tag", "frame", "dep", "arc": 뷰 문자열(공백으로 이은 기호), "nt": spaCy 토큰 수, "ns": 문장 수,
      "nsp": 공백 토큰 수}), 그리고 tags/meta.json의 단계 항목(버전, 파이프, 행 수, 시간, 최대 RSS).
지문 원문은 로그에 쓰지 않습니다.

뷰 (설계 3.3절, 실험 전 고정). 문장(doc.sents)마다 앞에 <s>.
  TAG(t)  = t.tag_ (PTB). 공백 토큰(t.is_space)은 줄바꿈 2개 이상 NL2, 1개 NL, 아니면 SP.
  tag     : TAG(t)
  frame   : 공백 토큰은 TAG 규칙, t.lower_ ∈ FW이면 t.lower_, t.is_punct면 t.text, 아니면 TAG(t)
  dep     : 공백 토큰은 TAG 규칙, 아니면 t.dep_
  arc     : 공백 아닌 토큰마다 {t.pos_}>{t.dep_}>{t.head.pos_}{d}, d = 머리가 왼쪽 L / 오른쪽 R / 자기 자신 0
  기호 안에 공백 문자가 있으면(뷰는 공백으로 나뉘므로) 그 문자를 "␣"로 바꾸고 개수를 셉니다(meta: ws_in_symbol).
FW = v11 노트북 n-gram 셀의 FUNCTION_WORDS (아래 문자열은 노트북 셀과 같은 글자; h18_fit.py selftest가 노트북 값과 같은지 확인).

사용 (저장소 루트에서):
  out/v14/H18/venv_spacy/bin/python -I analysis_v14/H18_syntax_ngram/tag.py run --inp <in.jsonl.gz> --out <out.jsonl.gz> --stage <이름> [--n_process 2]
  out/v14/H18/venv_spacy/bin/python -I analysis_v14/H18_syntax_ngram/tag.py selftest --inp <in.jsonl.gz> [--n 200]
끝 표시 "### H18 tag <stage> 끝" / "### H18 tag selftest 끝", 실패 "### H18 실패".
"""
import argparse
import gzip
import json
import os
import re
import resource
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "out/v14/H18/tags/meta.json"
FAIL = "### H18 실패"
SPACY_VER, MODEL_VER = "3.8.18", "3.8.0"
PIPES = ["tok2vec", "tagger", "parser", "attribute_ruler"]
BATCH = 64
FUNCTION_WORDS = set("""a an the and or but if while although because as so than that which who whom whose this these
those it its they them their he him his she her we us our you your i me my of in on at by for with from to into over
under about between through during not no nor is are was were be been being has have had do does did will would can
could may might must shall should very more most such only own same just also""".split())
WS = re.compile(r"\s")
VIEWS = ("tag", "frame", "dep", "arc")


def log(*a):
    print(*a, flush=True)


def maxrss_gb():
    s = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    c = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20
    return round(s, 3), round(c, 3)


def load_nlp():
    import spacy
    nlp = spacy.load("en_core_web_sm", exclude=["ner", "lemmatizer"])
    nlp.max_length = 2_000_000
    return spacy, nlp


def sym(s, cnt):
    if WS.search(s):
        cnt[0] += 1
        return WS.sub("␣", s)
    return s


def tag_sym(t):
    if t.is_space:
        n = t.text.count("\n")
        return "NL2" if n >= 2 else "NL" if n == 1 else "SP"
    return t.tag_


def views(doc, cnt):
    out = {v: [] for v in VIEWS}
    ns = nsp = 0
    for sent in doc.sents:
        ns += 1
        for v in VIEWS:
            out[v].append("<s>")
        for t in sent:
            ts = sym(tag_sym(t), cnt)
            out["tag"].append(ts)
            if t.is_space:
                nsp += 1
                out["frame"].append(ts)
                out["dep"].append(ts)
                continue
            lw = t.lower_
            out["frame"].append(lw if lw in FUNCTION_WORDS else sym(t.text, cnt) if t.is_punct else ts)
            out["dep"].append(sym(t.dep_, cnt))
            h = t.head
            d = "L" if h.i < t.i else "R" if h.i > t.i else "0"
            out["arc"].append(sym(f"{t.pos_}>{t.dep_}>{h.pos_}{d}", cnt))
    r = {v: " ".join(out[v]) for v in VIEWS}
    r.update(nt=len(doc), ns=ns, nsp=nsp)
    return r


def read_inp(path):
    keys, texts = [], []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            keys.append(j["k"])
            texts.append(j["t"])
    return keys, texts


def tag_all(nlp, texts, n_process):
    cnt = [0]
    res = [views(doc, cnt) for doc in nlp.pipe(texts, batch_size=BATCH, n_process=n_process)]
    return res, cnt[0]


def update_meta(stage, entry):
    META.parent.mkdir(parents=True, exist_ok=True)
    m = json.loads(META.read_text()) if META.exists() else {}
    m[stage] = entry
    tmp = META.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1))
    os.replace(tmp, META)


def env_info(spacy, nlp):
    return dict(spacy=spacy.__version__, model=nlp.meta.get("version"), model_name=nlp.meta.get("name"), pipes=list(nlp.pipe_names),
                python=sys.version.split()[0], n_process_batch=BATCH)


def cmd_run(a):
    t0 = time.time()
    spacy, nlp = load_nlp()
    info = env_info(spacy, nlp)
    assert info["spacy"] == SPACY_VER and info["model"] == MODEL_VER and sorted(info["pipes"]) == sorted(PIPES), info
    keys, texts = read_inp(a.inp)
    log(f"tag {a.stage}: {len(keys):,}행 ({a.inp}) | spaCy {info['spacy']}, en_core_web_sm {info['model']}, 파이프 {info['pipes']}, n_process {a.n_process}")
    t1 = time.time()
    res, nws = tag_all(nlp, texts, a.n_process)
    sec = time.time() - t1
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for k, r in zip(keys, res):
            f.write(json.dumps({"k": k, **r}, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    nt = [r["nt"] for r in res]
    ns = [r["ns"] for r in res]
    rs = maxrss_gb()
    entry = dict(**info, n_process=a.n_process, rows=len(keys), out=str(out.relative_to(ROOT)), tag_sec=round(sec, 1),
                 total_sec=round(time.time() - t0, 1), tokens=int(sum(nt)), sents=int(sum(ns)), ws_in_symbol=nws,
                 maxrss_self_gb=rs[0], maxrss_children_gb=rs[1], empty_docs=int(sum(1 for x in nt if x == 0)),
                 time=time.strftime("%Y-%m-%d %H:%M:%S"))
    update_meta(a.stage, entry)
    log(f"tag {a.stage}: 태깅 {sec:.1f}초 ({len(keys) / max(sec, 1e-9):.1f}행/초), 토큰 {sum(nt):,} (행당 {sum(nt) / max(len(nt), 1):.1f}), "
        f"문장 {sum(ns):,}, 빈 지문 {entry['empty_docs']}, 기호 안 공백 {nws} | 최대 RSS 본 프로세스 {rs[0]}GB, 자식 {rs[1]}GB -> {out}")
    log(f"### H18 tag {a.stage} 끝 [{(time.time() - t0) / 60:.1f}분]")


def cmd_selftest(a):
    t0 = time.time()
    spacy, nlp = load_nlp()
    info = env_info(spacy, nlp)
    ok = {}
    ok["R7i"] = info["spacy"] == SPACY_VER and info["model"] == MODEL_VER and sorted(info["pipes"]) == sorted(PIPES)
    log(f"R7 (i) spaCy {info['spacy']} (기대 {SPACY_VER}), en_core_web_sm {info['model']} (기대 {MODEL_VER}), 파이프 {info['pipes']} "
        f"(기대 {PIPES} 4개) -> {'맞음' if ok['R7i'] else '틀림'}")
    keys, texts = read_inp(a.inp)
    keys, texts = keys[:a.n], texts[:a.n]
    t1 = time.time()
    r1, w1 = tag_all(nlp, texts, 1)
    s1 = time.time() - t1
    t1 = time.time()
    r2, w2 = tag_all(nlp, texts, 2)
    s2 = time.time() - t1
    diff = sum(1 for x, y in zip(r1, r2) if x != y)
    ok["R7ii"] = diff == 0 and len(r1) == len(r2) == len(texts)
    log(f"R7 (ii) {len(texts)}행을 프로세스 1개({s1:.1f}초)·2개({s2:.1f}초)로 태깅: 뷰 문자열·수가 다른 행 {diff}개 (기대 0) -> "
        f"{'맞음' if ok['R7ii'] else '틀림'}")
    bad = 0
    for r in r1:
        n = {v: len(r[v].split()) if r[v] else 0 for v in VIEWS}
        exp = dict(tag=r["nt"] + r["ns"], frame=r["nt"] + r["ns"], dep=r["nt"] + r["ns"], arc=r["nt"] - r["nsp"] + r["ns"])
        bad += n != exp
    ok["R7iii"] = bad == 0
    log(f"R7 (iii) 뷰별 기호 수 = spaCy 토큰 수 + 문장 표시 수 (arc는 공백 토큰 뺌): 어긋난 행 {bad}개 (기대 0), 기호 안 공백 {w1} -> "
        f"{'맞음' if ok['R7iii'] else '틀림'}")
    nt = sum(r["nt"] for r in r1)
    vocab = {v: len({s for r in r1 for s in r[v].split()}) for v in VIEWS}
    log(f"  참고: 토큰 {nt:,} (행당 {nt / max(len(r1), 1):.1f}), 문장 {sum(r['ns'] for r in r1):,}, 뷰별 서로 다른 기호 수 {vocab}, "
        f"프로세스 1개 속도 {len(texts) / max(s1, 1e-9):.1f}행/초")
    rs = maxrss_gb()
    update_meta("selftest", dict(**info, rows=len(texts), sec_np1=round(s1, 1), sec_np2=round(s2, 1), ok=ok, vocab=vocab,
                                 maxrss_self_gb=rs[0], maxrss_children_gb=rs[1], time=time.strftime("%Y-%m-%d %H:%M:%S")))
    allok = all(ok.values())
    log(f"== tag selftest 판정: {ok} -> {'모두 맞음' if allok else '어긋남'} | 최대 RSS {rs}GB")
    if not allok:
        log(f"{FAIL}: R7 어긋남")
        sys.exit(2)
    log(f"### H18 tag selftest 끝 [{(time.time() - t0) / 60:.1f}분]")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--inp", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--stage", required=True)
    r.add_argument("--n_process", type=int, default=2)
    s = sp.add_parser("selftest")
    s.add_argument("--inp", required=True)
    s.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    {"run": cmd_run, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print(FAIL, flush=True)
        sys.exit(1)
