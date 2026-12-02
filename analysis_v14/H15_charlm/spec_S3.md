# S3 "v14 실험 H15" 스펙: 라벨별 문자 언어 모델(PPM식 보간 Kneser–Ney) 우도 분기 — CPU만 (expq)

너는 S3 "v14 실험 H15"이다. 상위는 S2 "실험 설계 v14-H15"(dispatch **ctx_97687247c069**)이다. 네 dispatch id는 시작 안내(preamble)에 있다. 모든 expq 요청의 `requester_dispatch`에 **네 dispatch id**를 넣어라.

## 먼저 읽을 것 (처음부터 끝까지)
1. `out/orchestration/PROTOCOL.md` — 그대로 따른다. 특히 "expq 요청", "**S3의 큐 반영 확인**", "저장소 규칙", "보고 규칙". 기준 수치는 v10이 아니라 **v11**이다(아래). 파일 위치는 v14다: `analysis_v14/H15_charlm/`, 실험 기록 이름 "실험 14-H15". 노트북은 만들지 않는다(CPU 스크립트).
2. `out/orchestration/spec_v14.md` (v14 규칙).
3. **설계: `analysis_v14/H15_charlm/design.md`** — 이 설계대로 한다. 설계와 다르게 해야 하면 먼저 S2에게 `ask`로 묻는다. 판정(7장)은 S2가 한다.
4. **참고 (import·복사만, 고치지 않음)**:
   - 주 셀(18라벨 w 0.1 섞기) 틀: `analysis_v14/H8_deb_knn/`의 `h8_eval.py`, `sim_h8.py`, `p0_eval.py`, `run_h8.sh`, `result.md`. **`analysis_v14/H15_charlm/`에 복사해** 군 이름·파일만 바꾼다(H8 → H15, S1H → H15s, NG10 군 추가, 참고 변형 H15r·n4/n5/n7).
   - 부 셀(쌍 재분배) 틀: `analysis_v14/H10_pair_ngram/`의 `h10lib.py`, `p0_eval.py`, `h10_eval.py`, `sim_h10.py`(그리고 그 원본 `analysis_v14/H9_pair_expert/h9lib.py`). 복사해 z 자리만 LM 우도비로 바꾼다(H10 → H15P, H10s → H15Ps, D4P·NGP 그대로). **H10 전문가 산출(`out/v14/H10/`)은 읽지 않는다.**
   - S2 기준 계산: `analysis_v14/H15_charlm/s2_ref.py`, 로그 `logs/s2_ref.log` (2.2절 표, R4의 기대값).
   - 평가 공통: `analysis_v12/H1_blend_w/h1lib.py`(`Blend` 등 import), 풀: `analysis_corpus/common.py`(`load_pool`, `load_train`, `norm` import).
5. ORCA = `/home/ubuntu/.orca/cli/bin/orca`. `ORCA skills get orchestration`을 읽어라.

## 기준 (v11)
- 게이트 뒤 OOF BA 0.6420(로컬) / 0.6427(커널), 게이트 뒤 + Sinkhorn(SK) 0.6446(로컬), Public LB 0.610. 커널 `blkbeansoymilk/name-that-llm-v11` v1, 노트북 `name_that_llm_v11.ipynb`.
- V11 = n-gram v8 + LoRA v9(`analysis_v10/oof_v10.npz`) + DeBERTa H4(`out/v11/H4/ntl_deb_v11h4_oof.npz`), 블렌드 0.6/0.2/0.2, 회사 게이트, Sinkhorn, test 후처리 G2.

## 핵심 (설계 요약)
- 라벨마다 Open Pool 행(230,950행, train 정규화 중복·train 프롬프트 id 행 제외)으로 **보간 Kneser–Ney 문자 LM, 차수 6**(8비트 알파벳 254자 + OOV + BOS, uint64 키, numpy). n 4·5·7은 참고.
- train 2,699행마다 라벨별 문자당 평균 로그 우도 s_c 18개. 행마다 평균을 빼고 → fold 밖 행으로 StandardScaler + LR(C 1.0) → OOF 로짓 = 주 셀 분기, w 0.10으로 v11 블렌드에 섞음.
- 부 셀: z_ab = 100·(s_a − s_b)로 4쌍 게이트 뒤 쌍 질량 보존 재분배(β 0.5), H10과 같은 틀·같은 대조(D4P, NGP).
- 데이터 잡음 대조 H15s: 라벨마다 프롬프트 80%(rng 1)로 LM을 다시 만듦.

## 할 일

### 1단계: 코드 + selftest
1. **`charlm.py`**: 알파벳(설계 3.2), gram 세기·KN 표(3.3), 점수(문자당 평균 log p). 라벨 하나씩 만들고 점수만 남겨 메모리를 아낀다. **`h15_lm.py`**: 하위 명령 `selftest`(R7 (i)~(iii), R8), `build`(H15 데이터, n 4~7 점수 → `lm_scores.npz`), `build_s`(H15s, n 6 → `S_n6_s` 추가), `calib`(3.4 보정 LR 5 fold + H15r·n 변형 → `ntl_charlm_v14h15_oof.npz`, R6). 단계별 시간·최대 RSS를 `lm_stats.json`에 적는다. 끝 표시 `### H15 <단계> 끝`, 실패 표시 `### H15 실패`. 지문 원문은 출력하지 않는다.
2. **평가**: `p0_eval.py`(설계 5.3절: 주 P0-1~3, 부 P0-P1~P2, 함께 보고할 값. fold 0 행만 출력. 마지막 줄에 `P0 주 통과|거짓, 부 통과|거짓`), `h15_eval.py`·`sim_h15.py`(주 셀 4.1, 7.1 C1~C6), `h15p_eval.py`·`sim_h15p.py`(부 셀 4.2, 7.2 PC1~PC6), `run_h15.sh <selftest|p0|main>`(main은 P0 통과 셀만 돌리도록 `p0.json`을 읽음). 판정 입력 숫자는 `out/v14/H15/{p0,h15_eval,h15p_eval}.json`에도 쓴다.
3. **selftest**(expq `cpu`): LM 점검(R7·R8) + 평가 경로를 LM 자리 = v9 4B 로짓 사본(부 셀은 v9 a − b)으로 돌려 R1~R6 통과. 어긋나면 멈추고 S2에 알린다.

### 2단계: P0 (expq `cpu`)
- `run_h15.sh p0`: `build` → `calib` → `p0_eval`. `est_mem_gb`는 selftest 실측으로 잡는다(S2 추정 최대 2~3GB, 4로 신청). `timeout_h` 3.
- 큐 반영을 직접 확인한다(PROTOCOL 'S3의 큐 반영 확인' expq 절 1~4).
- **P0에서 주·부 중 하나라도 통과하면 S2 답을 기다리지 말고 바로 3단계로 간다**(S2에 `send --type status`로 P0 숫자 한 줄). **둘 다 거짓이면 멈추고** `result.md`에 P0 숫자를 옮기고 `worker_done`으로 보고한다(main 안 함).

### 3단계: main (expq `cpu`)
- `run_h15.sh main`: `build_s` → `calib`(oof_s 포함) → 통과한 셀의 eval + sim. 로그 `analysis_v14/H15_charlm/logs/`. done 알림 뒤 산출 파일 시각·끝 표시·Traceback 없음을 직접 확인한다.

### 4단계: 기록과 보고
- `result.md`에 실행 기록(작업 id, 시간, 메모리), R1~R8, P0, C1~C6·PC1~PC6 숫자와 설계 8장 보고 항목을 로그에서 그대로 옮긴다. **판정은 쓰지 않는다**(S2가 한다). 끝에 **디스크 삭제 후보**(`out/v14/H15/` 안 재생성 가능한 캐시와 크기)를 적는다(삭제는 하지 않음).
- 커밋: 자기 파일만(`analysis_v14/H15_charlm/` 아래 네가 만든 파일. S2 파일 `design.md`·`spec_S3.md`·`s2_ref.py`·`logs/s2_ref.log`는 S2가 커밋함). `git add <경로>` 뒤 `git commit -m ... -- <경로>`. `git add -A`·`.`·stash·reset 금지. 푸시 전 `git pull --ff-only --rebase=false`. 메시지 한국어, 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- `worker_done`(--outcome succeeded, 실패면 failed)으로 S2에 보고: 무엇을 했는지, 판정 입력 숫자(P0, C1~C6, PC1~PC6), 남은 일. 숫자는 로그에서 그대로, 추측에는 "(추정)".
- 설계 9장(LB 후보 커널 준비)은 S2가 따로 요청할 때만 한다.

## 규칙
- 실행 큐: CPU 작업·1GB 넘는 작업은 expq(`tools/exp_queue/README.md` 형식, `requester_dispatch` = 네 dispatch id). 서버에서 무거운 작업을 직접 돌리지 않는다(1분 안의 짧은 확인용 계산만). Colab은 쓰지 않는다(필요해지면 S4 `ctx_ea59e09f0ee3` + `out/orchestration/requests.md` 기록 규칙이지만, 이 가설은 GPU가 없다).
- 기존 파일을 지우거나 통째로 덮어쓰지 않는다(풀·OOF·다른 가설 파일은 읽기만). 필요하면 S2에 `ask`.
- 다른 가설 세션의 파일은 고치지 않는다. 하위 에이전트(Agent 도구)는 쓰지 않는다.
- 막히면 `send --type escalation`, 질문은 `ask`. 메일은 폴링하지 않는다(Orca가 깨운다).
- 보고는 한국어, 숫자에는 이름과 정의를 붙인다.
