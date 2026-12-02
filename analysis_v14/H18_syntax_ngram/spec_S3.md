# S3 "v14 실험 H18" 스펙: 품사·의존 관계 n-gram 분기 — CPU만 (expq)

너는 S3 "v14 실험 H18"이다. 상위는 S2 "실험 설계 v14-H18"(dispatch **ctx_a441280aa1b0**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 expq 요청의 `requester_dispatch`에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 기준 수치는 v10이 아니라 **v11**이다(아래). 파일 위치는 v14다: `analysis_v14/H18_syntax_ngram/`, 실험 기록 이름 "실험 14-H18". 노트북은 만들지 않는다(CPU 스크립트. 노트북은 채택 뒤 S2가 따로 요청할 때만 `name_that_llm_v14_H18.ipynb`).
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. **설계: `analysis_v14/H18_syntax_ngram/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. 판정(7장)은 S2가 한다.
4. **참고 (import·복사만, 고치지 않음)**:
   - 평가 틀 전부: `analysis_v14/H15_charlm/`의 `h15common.py`, `p0_eval.py`, `h15_eval.py`, `sim_h15.py`, `h15plib.py`, `h15p_eval.py`, `sim_h15p.py`, `run_h15.sh`, `result.md`. **`analysis_v14/H18_syntax_ngram/`에 복사해** 군 이름·입력만 바꾼다(H15 → H18, H15s → H18s, H15P → H18P, H15Ps → H18Ps. H15r·n4/5/7 참고 변형은 뺀다). 부 셀 z는 설계 3.5절(구문 SVC 점수 차 z_a − z_b)이다. P0-P0(gem z 단독 쌍 AUC > 0.6446)과 P0-1a, TP(설계 3.7)를 더한다.
   - 본 표본(v8 n-gram 풀 표본 88,107행) 재현: `analysis_v14/H11_ystsuji_pool/h11_pool.py`(R0·R2 방식), `analysis_pool/pool_oof.py`(`run_notebook`, `nb_cell`), v11 노트북 n-gram 셀(`FUNCTION_WORDS`, `sample_pool`).
   - 주제 끌림 기준: `analysis_v14/H18_syntax_ngram/s2_ref.py`, `logs/s2_ref.log`(v8 fold 0 ΔTP +0.0885), D3 집합 `out/v11/H8/ngram_oof_D3.npz`(`sel`, `sel_fold`, `pl_label`).
   - 평가 공통: `analysis_v12/H1_blend_w/h1lib.py`, 풀·train: `analysis_corpus/common.py`.
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.

## 핵심 (설계 요약)
- 태거: **spaCy 3.8.18 + en_core_web_sm 3.8.0**, `exclude=["ner", "lemmatizer"]`(tok2vec·tagger·parser·attribute_ruler). S2가 venv `out/v14/H18/venv_spacy`에 설치해 두었다(공유 `.venv`에는 설치하지 않음). 이 venv에만 필요한 패키지를 더해도 된다.
- 뷰 4개(설계 3.3): `tag`(PTB 태그 1–4gram), `frame`(기능어 + 문장부호 + 나머지 PTB 태그 1–4gram), `dep`(의존 레이블 1–3gram), `arc`(자식 UPOS > 레이블 > 머리 UPOS + 방향, 1–2gram). TF-IDF(v8 설정) + 뷰 무게 → `LinearSVC(C=0.1, random_state=0)`, train 가중치 12, 풀 v8 라벨 균형 가중치. 문체 블록 없음.
- 주 셀: OOF 로짓을 w 0.10으로 v11 블렌드에 섞음. 부 셀: 4쌍 z_a − z_b로 게이트 뒤 쌍 재분배(β 0.5). 대조 D10, NG10, H18s(프롬프트 80%), D4P, NGP.

## 할 일

### 1단계: 코드 + selftest
1. **`tag.py`** (venv_spacy python으로 실행): 지문 → 뷰 4개 문자열 + 토큰 수 + 문장 수. 입력은 공유 `.venv` 쪽 스크립트가 만든 텍스트 파일(행 키 + 텍스트), 출력 `out/v14/H18/tags/*.jsonl.gz`(행 키 포함), `tags/meta.json`(버전, 파이프, 행 수, 시간, 최대 RSS). `n_process` 2. 지문 원문은 로그에 쓰지 않는다.
2. **`h18_fit.py`** (공유 `.venv`): 본 표본 재현(R8), 부분 표본, 벡터화(설계 3.3), fold fit(3.4), TP fit(3.7), H18s(3.6). 하위 명령 `p0a`, `p0b`, `main_s`. fold별 시간·최대 RSS·liblinear 반복 수를 적는다.
3. **평가**: H15 파일을 복사해 바꾼 `p0_eval.py`(설계 5.3: P0-1a는 `p0a.json`에서, 주 P0-1~3, 부 P0-P0~P1, 함께 보고할 값, 마지막 줄 `P0 주 통과|거짓, 부 통과|거짓`), `h18_eval.py`·`sim_h18.py`(4.1, 7.1 C1~C6), `h18p_eval.py`·`sim_h18p.py`(4.2, 7.2 PC1~PC6), `run_h18.sh <selftest|p0a|p0b|main>`(main은 `p0.json`을 읽어 통과 셀만). 판정 입력 숫자는 `out/v14/H18/{p0a,p0,h18_eval,h18p_eval}.json`에도 쓴다. 끝 표시 `### H18 <단계> 끝`, 실패 표시 `### H18 실패`.
4. **selftest**(expq `cpu`): R7(태거), R8(표본), 평가 경로를 구문 분기 자리 = v9 4B 로짓 사본(부 셀은 v9 a − b)으로 돌려 R1~R6. 어긋나면 멈추고 S2에 알린다.

### 2단계: P0a (expq `cpu`, S1 지정 첫 관문)
- `run_h18.sh p0a`: train 2,699 + 부분 표본 18,000행 태깅 → 어휘 fit(18,000행) → fold 0 fit → **P0-1a**(fold 0 단독 BA ≥ 0.45). 참고 NG1k(같은 18,000행, v8 노트북 피처 + 문체 블록, fold 0 BA)도 잰다.
- **P0-1a가 거짓이면 멈춘다**: `result.md`에 숫자를 옮기고 `worker_done`으로 보고(P0b·main 안 함).
- 참이면 S2에 `send --type status`로 한 줄 알리고, P0a 실측(최대 RSS, fold 시간)으로 P0b `est_mem_gb`·`timeout_h`를 잡아 바로 3단계로 간다.

### 3단계: P0b (expq `cpu`)
- `run_h18.sh p0b`: 나머지 70,107행 태깅 → 어휘 fit(88,107행) → fold 5개 fit → TP fit → (시간이 되면 뷰 하나씩 뺀 fold 0 fit 4개, 설계 8장) → `p0_eval`.
- **주·부 중 하나라도 통과하면 S2 답을 기다리지 말고 바로 4단계로 간다**(S2에 status 한 줄). **둘 다 거짓이면 멈추고** `result.md`에 P0 숫자를 옮기고 `worker_done`으로 보고한다.

### 4단계: main (expq `cpu`)
- `run_h18.sh main`: H18s(같은 태그, 프롬프트 80% 표본) 어휘·fold 5개 → 통과한 셀의 eval + sim. done 알림 뒤 산출 파일 시각·끝 표시·Traceback 없음을 직접 확인한다.

### 5단계: 기록과 보고
- `result.md`에 실행 기록(작업 id, 시간, 메모리), R1~R8, P0a, P0, C1~C6·PC1~PC6 숫자와 설계 8장 보고 항목을 로그에서 그대로 옮긴다. **판정은 쓰지 않는다**(S2가 한다). 끝에 **디스크 삭제 후보**(`out/v14/H18/` 안 재생성 가능한 태그·캐시·venv와 크기)를 적는다(삭제는 하지 않음).
- 커밋: 자기 파일만(`analysis_v14/H18_syntax_ngram/` 아래 네가 만든 파일. S2 파일 `design.md`·`spec_S3.md`·`s2_ref.py`·`logs/s2_ref.log`는 S2가 커밋함). `git add <경로>` 뒤 `git commit -m ... -- <경로>`. `git add -A`·`.`·stash·reset 금지. 푸시 전 `git pull --ff-only --rebase=false`. 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `worker_done`(--outcome succeeded, 실행이 실패해 결과가 없으면 failed)으로 S2에 보고: 무엇을 했는지, 판정 입력 숫자(P0a, P0, C1~C6, PC1~PC6), 남은 일. 숫자는 로그에서 그대로, 추측에는 "(추정)".
- 설계 9장(LB 후보 커널 준비)은 S2가 따로 요청할 때만 한다.

## 규칙
- 실행 큐: CPU 작업·1GB 넘는 작업은 expq(`tools/exp_queue/README.md` 형식, `requester_dispatch` = 네 dispatch id). PROTOCOL 'expq 요청'·'S3의 큐 반영 확인' 절을 그대로 지킨다(작업 id 기록, 1분 안에 `cpu_queue.md` 줄 확인, running이면 `ps`·로그 크기 확인, done 뒤 산출물 직접 확인). 서버에서 무거운 작업을 직접 돌리지 않는다(1분 안의 짧은 확인용 계산만). Colab은 쓰지 않는다(필요해지면 S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md` 기록 규칙이지만, 이 가설은 GPU가 없다).
- 기존 파일을 지우거나 통째로 덮어쓰지 않는다(풀·OOF·다른 가설 파일은 읽기만). 필요하면 S2에 `ask`.
- 다른 가설 세션의 파일은 고치지 않는다. 하위 에이전트(Agent 도구)는 쓰지 않는다.
- 막히면 `send --type escalation`, 질문은 `ask`. 메일은 폴링하지 않는다(Orca가 깨운다).
- 보고는 한국어, 숫자에는 이름과 정의를 붙인다.
