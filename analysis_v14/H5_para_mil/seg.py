"""실험 14-H5 문장 창 분할 규칙 (design.md 3.1절, 실험 전 고정. S2 작성, S3는 import만 합니다).

train·test·풀 지문에는 줄바꿈이 없습니다(S2 셈: train 2,699행 0개, 풀 0개). 그래서 '문단' = 연속 문장 창입니다.
  1. 문장 = 노트북 문체 셀과 같은 SENT_RE로 text.strip()을 나눈 빈 아닌 조각.
  2. 창 수 m = clip(round_half_up(문장 수 / SENT_PER_WIN), 1, MAX_WIN).
  3. 문장을 순서대로 m개 창에 고르게 나눔(np.array_split: 앞 창이 한 문장 더 많음). 창 텍스트 = 문장들을 공백 하나로 이음.
  4. 어떤 창의 단어 수(공백 기준)가 MIN_WORDS보다 작고 m > 1이면 m을 1 줄여 3부터 다시 합니다.
"""
import re
import numpy as np

SENT_RE = re.compile(r"(?<=[.!?])\s+")  # 노트북 문체 셀과 같음
SENT_PER_WIN = 3
MAX_WIN = 6
MIN_WORDS = 12


def m_of(n_sents):
    return int(min(max(int(np.floor(n_sents / SENT_PER_WIN + 0.5)), 1), MAX_WIN))


def split_windows(text):
    sents = [s for s in SENT_RE.split(str(text).strip()) if s]
    if not sents:
        return [str(text)]
    m = m_of(len(sents))
    while True:
        wins = [" ".join(sents[i] for i in idx) for idx in np.array_split(np.arange(len(sents)), m)]
        if m == 1 or min(len(w.split()) for w in wins) >= MIN_WORDS:
            return wins
        m -= 1


def n_windows(n_sents, n_words):
    """문장 수·단어 수만으로 창 수를 근사합니다(풀 캐시 셈용, 4번 규칙은 단어가 고르게 퍼졌다고 보고 근사)."""
    m = m_of(n_sents)
    while m > 1 and n_words / m < MIN_WORDS:
        m -= 1
    return m
