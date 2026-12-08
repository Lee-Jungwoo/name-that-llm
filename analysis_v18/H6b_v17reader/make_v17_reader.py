"""v18-H6b: V17H1 판독기 스크립트 h6b_v17.py를 v18-H6 h6_h11.py에서 만든다 (design 1·2장).

V17H1은 H11과 몸통(Qwen3-14B-Base)·구조(L27A)·토크나이저(H11 데이터셋 파일 두 개)·계산 방식(fp16 두 장)이 같고 어댑터·OOF만 다르다
(v17-H1 커널 make_k.py의 h17 설정 = h14 설정에서 file·oof_file만 바꾼 것과 같음). 그래서 CFG h14의 파일 이름 두 곳만 바꾸고
나머지 글자는 그대로 둔다(바뀐 곳이 정확히 둘임을 assert). 맨 위 설명에 한 줄을 더한다.

사용: .venv/bin/python -I analysis_v18/H6b_v17reader/make_v17_reader.py
"""
import difflib
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "analysis_v18/H6_public/h6_h11.py"
OUT = HERE / "h6b_v17.py"
SUBS = [("'file': 'ntl_lora_v15h11_fold{k}_s42.pt'", "'file': 'ntl_lora_v17h1_fold{k}_s42.pt'"),
        ("'oof_file': 'ntl_lora_v15h11_oof.npz'", "'oof_file': 'ntl_lora_v17h1_oof.npz'")]
HEAD_OLD = '"""v18-H6 B: 우리 H11 판독기(Qwen3-14B-Base 앞 27층, v15-H11 fold 어댑터) test 추론 — 공개 노트북 안 subprocess.\n'
HEAD_NEW = ('"""v18-H6b B′·C″: 우리 V17H1 판독기(Qwen3-14B-Base 앞 27층, v17-H1 fold 어댑터 = H11 Stage 1 + 한 epoch) test 추론 — 공개 노트북 안 subprocess.\n'
            '(analysis_v18/H6b_v17reader/make_v17_reader.py가 h6_h11.py에서 CFG h14의 어댑터·OOF 파일 이름 두 곳만 바꿔 만듦. 아래 설명의 "H11"은 V17H1로 읽음.)\n'
            'v18-H6 원래 설명: 우리 H11 판독기(Qwen3-14B-Base 앞 27층, v15-H11 fold 어댑터) test 추론 — 공개 노트북 안 subprocess.\n')


def build(src_text):
    t = src_text
    assert t.count(HEAD_OLD) == 1, "h6_h11.py 머리말이 예상과 다릅니다."
    t = t.replace(HEAD_OLD, HEAD_NEW)
    for a, b in SUBS:
        assert t.count(a) == 1, f"h6_h11.py에 {a}가 정확히 한 번 있어야 합니다."
        t = t.replace(a, b)
    return t


def changed_lines(a, b):
    return [l for l in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0) if l[:1] in "+-" and not l.startswith(("+++", "---"))]


def main():
    s = SRC.read_text()
    t = build(s)
    ch = changed_lines(s, t)
    # 머리말 1줄 → 3줄, CFG 한 줄(h14 dict 한 줄에 두 이름이 다 있음) → 1줄
    assert sum(1 for l in ch if l.startswith("-")) == 2 and sum(1 for l in ch if l.startswith("+")) == 4, ch
    OUT.write_text(t)
    print(f"{OUT.name} <- {SRC.relative_to(ROOT)} md5 {hashlib.md5(s.encode()).hexdigest()} | 결과 md5 {hashlib.md5(t.encode()).hexdigest()} | 바뀐 줄 -2 +4")


if __name__ == "__main__":
    main()
