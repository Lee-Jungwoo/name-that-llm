# v21-H47 결과: Kaggle Benchmarks 할당량으로 학습 글 생성 — **규칙으로 막힘, 멈춤**

- design `2130f8d`. 판정 제안: **닫음(규칙 관문 FAIL)**. smoke · 본 생성 0글. AI 할당량 사용 $0.00013(모델 id 확인 1토큰 요청만).

## 1. 규칙 관문 (FAIL)
대회 호스트 MartynaPlomecka가 Discussion #752084에 직접 답했습니다(서버에서 12-13 07:4x에 다시 받음, `logs/thread_live.log`).

| 날짜 | 원문 |
|---|---|
| 2026-10-28 | "Kaggle Benchmarks quota: The Benchmarks proxy quota is reserved for benchmark evaluation runs, not for generating competition training data" |
| 2026-10-29 | "It is not the intent of the Benchmarks proxy quota to be used for non-benchmarking work; however, we will not penalize participants who have already used it" · "Public community datasets on Kaggle (including those generated via the proxy) are fine to train on." |

- 그 뒤 뒤집는 호스트 답은 없습니다(12-10까지 글 19개). '평가용으로만 쓰기'를 묻는 글(11-06 Ahmad Mahmoud, 12-01 kuma-s)과 '판정 뒤 프록시로 만든 공개 행'을 묻는 글(11-26)에도 아직 답이 없습니다.
- 우리 문서에도 이미 같은 판정이 있습니다: `docs/09_aug_pairs.md` §1 "신규 학습 데이터 생성 중단(비용 $0.00)".
- 그래서 우리 계정으로 프록시 글을 만들어 학습에 쓰는 일은 규칙 위반입니다(10-28 뒤 사용분은 소급 면제 대상도 아님). 공개 데이터셋에 남이 올린 프록시 글은 학습에 써도 됩니다(10-29). 다만 판정 뒤 생성 행(Open Pool `flag_kb_proxy_after_ruling`)은 여전히 미답입니다.

## 2. 할당량 · 접근 경로 (조사값)
- `kaggle benchmarks quota`(Kaggle CLI 2.2.5): 하루 $10.00 · 월 $100.00, 사용 $0.00(`logs/quota_0.log`). 확인 요청 뒤에도 표시는 $0.00이었습니다(갱신 지연, 추정).
- 길 둘:
  - (a) `kaggle benchmarks auth` → OpenAI 호환 프록시 `<MODEL_PROXY_URL>/openapi/chat/completions`, 토큰 수명 1시간. `/models` 목록 끝점은 없습니다(404). temperature는 kbench가 끔(support_temperature False).
  - (b) Benchmarks task(`kaggle b t push` → `kaggle b t run -m <slug>` → `kaggle b t download`)는 Kaggle 쪽 노트북에서 돕니다. 쓸 수 있는 모델은 `kaggle b t models`가 보여 줍니다(41개, `logs/models_list.log`).
- 값(1토큰 요청 usage에서 거꾸로 셈): gemini-3-flash-preview 입력 $0.5/M · 출력 $3/M 토큰(생각 토큰 17개가 출력으로 셈). 대회 글 1개(약 200 출력 + 생각 0 ~ 1,000토큰)는 $0.0006 ~ $0.004. 그러면 $10/일로 하루 약 2,500 ~ 15,000글입니다(추정, 모델마다 다름). 배치 할인 · 캐시 할인은 문서에 없습니다.

## 3. 대회 라벨 ↔ 모델 id 표
(b) = `kaggle b t models` 목록(Benchmarks task 실행), (a) = 우리 로컬 토큰 1토큰 요청(`logs/probe_ids_local.log`). 대화형 Kaggle 노트북 env(`LLMS_AVAILABLE`)는 규칙 관문 FAIL이라 커널을 띄워 보지 않았습니다.

| 대회 라벨 | (b) task 목록 | (a) 로컬 프록시 | 판정 |
|---|---|---|---|
| claude-fable-5 | 없음 | 404 | 없음 |
| claude-opus-4-6 | claude-opus-4-6-default | 404 | 같음(b만) |
| claude-opus-4-8 | claude-opus-4-8-default | 404 | 같음(b만) |
| claude-opus-5 | claude-opus-5-default | 404 | 같음(b만) |
| claude-sonnet-5 | claude-sonnet-5-default | 200 `anthropic/claude-sonnet-5@default` | 같음 |
| gemini-3.1-pro-preview | gemini-3.1-pro-preview | 404 | 같음(b만) |
| gemini-3.6-flash | gemini-3.6-flash | 200 `google/gemini-3.6-flash` | 같음 |
| gemini-3.7-flash | 없음 | 404(-preview도) | **없음**(Google이 10-08부터 3.7 → 3.8로 돌림, 호스트 11-26) |
| gemini-3.8-flash | gemini-3.8-flash | 404 | 같음(b만) |
| glm-5.3 / glm-5.3-flash | 없음 | 404(zai · zai-org · z-ai · zhipu · thudm) | 없음 |
| gpt-5.5 | gpt-5.5-2026-04-23 | 404 | 같음(b만) |
| gpt-5.6-luna / sol / terra | gpt-5.6-luna · -sol · -terra | 404 | 같음(b만) |
| gpt-6-astra | gpt-6-astra | 404 | 같음(b만) |
| kimi-k3 | kimi-k3.1-pro | 404 | 근사(다른 판) |
| qwen3.8-max | 없음 | 404 | 없음 |

요약: 같은 판 12 / 18(b), 로컬 토큰 2 / 18. GLM 둘 · Qwen · Kimi · fable-5 · gemini-3.7은 어느 길에도 없습니다. 원했던 Gemini 3.7 형제는 어디에도 없습니다.

## 4. smoke · 본 생성
- **하지 않음**(규칙 관문 FAIL). 커널도 만들지 않았습니다.
- 본 생성 제안: **없음.** 대신 쓸 수 있는 것: (i) 남이 올린 공개 프록시 생성 데이터셋(10-29 허용; 판정 뒤 행은 미답이라 빼는 판 · 넣는 판 대조 필요), (ii) 유료 API 예외는 Anthropic 크레딧(v21-H46)뿐.
- 호스트에게 다시 묻는 것은 사용자 결정 사항입니다(기본값: 묻지 않음).

## 자원 · 삭제함
- AI 할당량 $0.00012675(30개 id 확인 + 5개 첫 확인, 'ok' 한 단어 응답, 저장 안 함). 서버 CPU 약 1분, GPU 0, Kaggle 커널 0, 제출 0.
- 삭제함: `out/v21/H47/.env.kbench`(프록시 토큰, 약 0.3KB, 수명 1시간). 키는 로그 · 커밋에 없습니다(auth 출력의 끝 4글자도 가림).
- 파일: `kb_api.py`(프록시 도우미, 키 런타임 읽기), `probe_ids.py`, `logs/`.
