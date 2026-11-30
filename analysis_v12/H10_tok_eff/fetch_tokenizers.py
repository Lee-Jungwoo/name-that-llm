"""실험 12-H10 1단계: 토크나이저 파일 6개(+ Kimi LICENSE) 받기 (design.md 3.1, 재현 점검 R2a).

- HF 파일은 커밋을 고정한 URL(https://huggingface.co/<repo>/resolve/<commit>/<file>)로, o200k·cl100k는 openaipublic URL로 받습니다.
- 받는 곳: out/v12/H10/tokenizers/<키>/<파일>. 각 파일의 sha256·크기·URL·받은 시각을 out/v12/H10/tokenizers/manifest.json과
  로그(analysis_v12/H10_tok_eff/logs/fetch.log, 덧붙여 씀)에 적습니다.
- sha256이 설계 3.1 표와 다르면 그 자리에서 멈추고(종료 코드 2) 실패를 적습니다(R2a). 다른 파일을 더 받지 않습니다.
- 받은 파일은 데이터로만 다룹니다(import·실행하지 않음). Kimi tokenization_kimi.py는 받지 않습니다.
- 이미 같은 sha256의 파일이 있으면 다시 받지 않습니다(기존 파일을 덮어쓰지 않음). sha256이 다른 파일이 있으면 멈춥니다.
표준 라이브러리만 씁니다. 사용: .venv/bin/python -I analysis_v12/H10_tok_eff/fetch_tokenizers.py (저장소 루트에서)
"""
import datetime as dt
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/v12/H10/tokenizers"
LOG = ROOT / "analysis_v12/H10_tok_eff/logs/fetch.log"
HF = "https://huggingface.co/{repo}/resolve/{commit}/{file}"
OAI = "https://openaipublic.blob.core.windows.net/encodings/{file}"
UA = "Mozilla/5.0 (compatible; research-fetch/1.0)"

# 설계 3.1 표 (고정). size None = 표에 크기 없음(확인하지 않음)
SPECS = [
    dict(key="glm", repo="zai-org/GLM-5.3-Flash", commit="46a050bec13002ad29ee795c16e61cf4fa3c4a9c", file="tokenizer.json",
         size=20217442, sha256="19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d", license="MIT (repo 태그)",
         lib="tokenizers"),
    dict(key="qwen", repo="Qwen/Qwen3.8-27B", commit="37561816e66b5b9153b1b64c10968c18c1e6f4a0", file="tokenizer.json",
         size=12809320, sha256="0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3", license="Apache-2.0",
         lib="tokenizers"),
    dict(key="gemma", repo="google/gemma-4-E4B", commit="11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd", file="tokenizer.json",
         size=32156872, sha256="7b512484de7440c449024ae8686cb8dbab12f2cf59bb53aaa89760cd6d86320a", license="Apache-2.0",
         lib="tokenizers"),
    dict(key="kimi", repo="moonshotai/Kimi-K3", commit="c7945ea0e737dcaddd22c68ddb7639b1407c081c", file="tiktoken.model",
         size=2795286, sha256="b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103",
         license="other (Modified MIT, repo LICENSE 함께 받음)", lib="tiktoken"),
    dict(key="o200k", repo=None, commit=None, file="o200k_base.tiktoken", size=None,
         sha256="446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d", license="MIT (tiktoken)", lib="tiktoken"),
    dict(key="cl100k", repo=None, commit=None, file="cl100k_base.tiktoken", size=None,
         sha256="223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7", license="MIT (tiktoken)", lib="tiktoken"),
]
# 참고 파일 (sha256 기준 없음, 기록만)
EXTRA = [dict(key="kimi", repo="moonshotai/Kimi-K3", commit="c7945ea0e737dcaddd22c68ddb7639b1407c081c", file="LICENSE")]

_logf = None


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _logf.write(s + "\n")
    _logf.flush()


def url_of(s):
    return HF.format(**s) if s.get("repo") else OAI.format(**s)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(url, dest):
    """임시 파일에 받은 뒤 이름을 바꿈. 반환 (sha256, 크기, 최종 URL)."""
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    h = hashlib.sha256()
    n = 0
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        final = r.geturl()
        for b in iter(lambda: r.read(1 << 20), b""):
            f.write(b)
            h.update(b)
            n += len(b)
    return tmp, h.hexdigest(), n, final


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    now = lambda: dt.datetime.now().astimezone().isoformat(timespec="seconds")  # noqa: E731
    log(f"### {now()} H10 토크나이저 받기 시작 -> {OUT.relative_to(ROOT)}")
    man = dict(created=now(), files=[], extra=[])
    ok = True
    for s in SPECS + EXTRA:
        is_extra = s in EXTRA
        d = OUT / s["key"]
        d.mkdir(exist_ok=True)
        dest = d / s["file"]
        url = url_of(s)
        if dest.exists():
            sha, n, final, how, at = sha_file(dest), dest.stat().st_size, url, "이미 있음(다시 받지 않음)", \
                dt.datetime.fromtimestamp(dest.stat().st_mtime).astimezone().isoformat(timespec="seconds")
            tmp = None
        else:
            tmp, sha, n, final = download(url, dest)
            how, at = "받음", now()
        exp = s.get("sha256")
        match = (sha == exp) if exp else None
        size_ok = (n == s["size"]) if s.get("size") else None
        rec = dict(key=s["key"], file=s["file"], path=str(dest.relative_to(ROOT)), url=url, final_url=final.split("?")[0],
                   repo=s.get("repo"), commit=s.get("commit"), size=n, sha256=sha, fetched_at=at, how=how)
        if not is_extra:
            rec.update(expected_sha256=exp, sha256_match=match, expected_size=s.get("size"), size_match=size_ok,
                       license=s["license"], lib=s["lib"])
        log(f"  [{s['key']}] {s['file']}: {how} {at} | {n:,} B | sha256 {sha}"
            + ("" if is_extra else f" | 설계값과 {'같음' if match else '다름'}"
               + ("" if size_ok is None else f", 크기 {'같음' if size_ok else '다름'}"))
            + f" | {url}")
        if not is_extra and not (match and size_ok is not False):
            ok = False
            if tmp is not None:
                bad = d / (s["file"] + ".sha_mismatch")
                os.replace(tmp, bad)
                log(f"  R2a 어긋남: 받은 파일을 {bad.relative_to(ROOT)}로 남기고 멈춥니다 (설계 {exp})")
            else:
                log(f"  R2a 어긋남: 기존 파일 sha256이 설계값과 다릅니다 (설계 {exp})")
            break
        if tmp is not None:
            os.replace(tmp, dest)
        (man["extra"] if is_extra else man["files"]).append(rec)
    man["r2a_ok"] = ok
    (OUT / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  manifest: {(OUT / 'manifest.json').relative_to(ROOT)} (파일 {len(man['files'])}개, 참고 {len(man['extra'])}개)")
    if ok:
        log(f"  R2a sha256 6개 모두 설계 3.1 표와 같음 -> 맞음")
        log(f"### {now()} H10 토크나이저 받기 끝")
    else:
        log(f"### {now()} H10 토크나이저 받기 실패 (R2a)")
        sys.exit(2)


if __name__ == "__main__":
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as _f:
        _logf = _f
        main()
